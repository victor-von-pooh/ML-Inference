"""
今のやり方と簡単なやり方を, 先の期を予測する推論パッケージと同じ期間で測る

比べる相手だけがまだ分からない値を使うと, 使えるモデルを使えないと言ってしまう.
そこで相手の答えも, 予測を出した時点で分かっている値だけから作る
"""
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from ml_eda import Data, profile

from ml_inference.baseline import check_baseline, current_from_baseline
from ml_inference.bundle import Bundle, load_bundle
from ml_inference.evaluation import EvaluationRows
from ml_inference.measure import (
    VALUE_METRICS, PeriodRows, checked_metrics, evaluation_input, item_keys,
    number_values, period_result, period_rows, value_pairs
)
from ml_inference.predict import lead_step
from ml_inference.recent import (
    Ahead, learned_shape, series_columns, shifted_places
)
from ml_inference.written import read_times

# 簡単なやり方の種類. usual は系列ごとのふだんの値をいつも答え, season は前の
# 周期の同じ所 (前の週の同じ曜日など) と同じ値を答える
USUAL, SEASON = "usual", "season"
USUAL_VALUES = ("mean", "median")


def past_answers(
    rows: EvaluationRows, form: Ahead, by: list[str], rule: dict,
    available_lag: int
) -> tuple[np.ndarray, list[int]]:
    """
    前の期の値を使う今のやり方の答えを, 分かっている値だけから作る関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    form: Ahead
        何期先の何を予測するか (正解の列は 1 つ)
    by: list[str]
        系列を分ける列 (決まりに書いてあれば, 決まりのほうを使う)
    rule: dict
        今のやり方の決まり (type は lag か mean)
    available_lag: int
        予測を出す時点で, 目的の値が何期前の分まで分かっているか

    Returns
    ----------
    found: tuple[np.ndarray, list[int]]
        (評価のデータの行の数, 予測の数) の答え (作れなければ NaN) と, 先の
        期ごとの何期前の値か (平均なら空)
    """
    name = form.targets[0]
    rule = {
        **rule, "target": name, "time": rule.get("time") or form.time,
        "by": rule.get("by") or by,
        "freq": rule.get("freq") or f"{int(form.step.total_seconds())}s",
    }
    # 何期前まで分かっているかはモデルの 1 期で数える (決まりの freq で数えると
    # まだ分からない値を使ってしまう)
    freq, unknown = pd.to_timedelta(rule["freq"]), form.step * available_lag
    if rule["type"] == "mean":
        # 予測を出す時点で 1 度だけ求め, どの先の期にも同じ値を答える
        gap = max(-(-unknown // freq), 1)
        values = current_from_baseline(rows.frame, rule, gap=gap)
        answers = np.column_stack([values] * len(form.shifts))
        return answers, []

    # まだ分からなければ, 分かっている値になるまで k 期ずつさかのぼる. 一番
    # 新しい値に替えると違う曜日の値になり, 相手が弱くなるため
    cycle = freq * int(rule["periods"])
    parts, backs = [], []
    for shift in form.shifts:
        ahead = form.step * shift
        times = max(-(-(ahead + unknown) // cycle), 1)
        backs.append(times * int(rule["periods"]))
        back = cycle * times - ahead
        parts.append(
            current_from_baseline(rows.frame, {
                **rule, "periods": 1, "freq": f"{int(back.total_seconds())}s"
            }) if back else number_values(rows.frame[name], f"列 {name}")
        )
    answers = np.column_stack(parts)

    return answers, backs


def series_values(
    bundle: Bundle, rows: EvaluationRows, data: Data, places: np.ndarray,
    form: Ahead, until: pd.Timestamp
) -> pd.DataFrame:
    """
    予測するデータの行ごとの時刻, 系列, 目的の値と, 使える値かを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    rows: EvaluationRows
        評価のデータ
    data: Data
        予測するデータ
    places: np.ndarray
        data の行ごとの, 評価のデータの行の位置
    form: Ahead
        何期先の何を予測するか (正解の列は 1 つ)
    until: pd.Timestamp
        この時刻までの値を使う

    Returns
    ----------
    table: pd.DataFrame
        data の行の順の time, series (系列の番号), value, known (until までの
        値で, 前処理で除く行ではないか)
    """
    frame = data.frame.reset_index(drop=True)
    columns = series_columns(lead_step(bundle))
    name = form.targets[0]
    table = pd.DataFrame({
        "time": read_times(frame[form.time]),
        "series": frame.groupby(columns, dropna=False, sort=False).ngroup()
        if columns else 0,
        "value": number_values(rows.frame[name], f"列 {name}")[places],
    })
    table["known"] = (
        table.index.isin(learned_shape(bundle, frame).index)
        & (table["time"] <= until) & table["value"].notna()
    )

    return table


def season_periods(table: pd.DataFrame, step: pd.Timedelta) -> int:
    """
    目的の値が何期ごとに繰り返すかを, データの分析と同じ決まりで返す関数

    Parameters
    ----------
    table: pd.DataFrame
        series_values の値
    step: pd.Timedelta
        1 期の長さ

    Returns
    ----------
    periods: int
        期の数 (はっきりした繰り返しが無ければ 1)
    """
    # 分析と同じく, 行が一番多い系列で求める
    known = table[table["known"]]
    if known.empty:
        return 1
    longest = known["series"].value_counts(sort=False).idxmax()
    values = known[known["series"] == longest].groupby("time")["value"].mean()
    # 分析は行の数で数えるので, 抜けた期を詰めると 7 日ごとの繰り返しが 6 期
    # ごとになる. 平均で埋めて暦の間隔で数える
    values = values.resample(step, origin="start").mean()
    values = values.fillna(values.mean())
    spread = float(values.std(ddof=0))
    if spread == 0:
        return 1
    # 種類の少ない整数の列は分析が分類とみなすので, 自己相関の変わらない範囲で
    # 整数でない値にして渡す
    scaled = (values - values.min()) / spread + 0.5
    found = profile(Data("timeseries", pd.DataFrame({
        "time": scaled.index, "value": scaled.to_numpy(),
    }), roles={"time": "time"}))["timeseries"]["columns"]
    periods = found.get("value", {}).get("period") or 1

    return periods


def checked_answers(answers: Any, form: Ahead, columns: list[str]) -> Any:
    """
    渡された答えの形を確かめて返す関数

    Parameters
    ----------
    answers: Any
        measure_period_answers の answers の 1 つ
    form: Ahead
        何期先の何を予測するか
    columns: list[str]
        評価のデータの列

    Returns
    ----------
    checked: Any
        辞書はそのまま, いつも同じ答えは float64 の並び

    Raises
    ----------
    ValueError
        答えの数が予測する期の数と違う場合と, 決まりを使えない場合
    """
    if not isinstance(answers, dict):
        fixed = np.atleast_1d(np.asarray(answers, dtype=np.float64))
        if fixed.shape not in ((1,), (len(form.shifts),)):
            raise ValueError(
                f"答えの数 ({fixed.size:,}) が、予測する期の数 "
                f"({len(form.shifts):,}) と違います。"
            )
        return fixed
    if answers.get("type") == USUAL:
        if answers.get("value") not in USUAL_VALUES:
            raise ValueError(f"{USUAL} の value は {'、'.join(USUAL_VALUES)} "
                             "のどれかにしてください。")
        return answers
    errors = [] if answers.get("type") == SEASON else check_baseline(
        answers, columns
    )
    if errors:
        raise ValueError("".join(errors))

    return answers


def period_answers(
    bundle: Bundle, rows: EvaluationRows, data: Data, places: np.ndarray,
    found: PeriodRows, answers: Any, available_lag: int
) -> tuple[np.ndarray, Optional[int], list[int]]:
    """
    渡された答えを, 予測の行と先の期ごとの値にする関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    rows: EvaluationRows
        評価のデータ
    data: Data
        予測するデータ
    places: np.ndarray
        data の行ごとの, 評価のデータの行の位置
    found: PeriodRows
        学習に使った時期より後に予測を出した行
    answers: Any
        checked_answers の値
    available_lag: int
        予測を出す時点で, 目的の値が何期前の分まで分かっているか

    Returns
    ----------
    made: tuple[np.ndarray, Optional[int], list[int]]
        (found の行の数, 予測の数) の答え (作れなければ NaN), 繰り返しの期の
        数 (season だけ), 先の期ごとの何期前の値か (season と lag だけ)
    """
    form, lines, periods = found.form, found.lines, None
    shape = (len(lines), len(form.shifts))
    if not isinstance(answers, dict):
        return np.broadcast_to(answers, shape), None, []

    # 列は当てる期の行の値 (その行がいつ書かれるかはデータからは分からない)
    if answers["type"] == "column":
        name = answers["column"]
        values = number_values(rows.frame[name], f"今のやり方の列 {name}")
        aims = shifted_places(bundle, data, places)[lines]
        return np.where(aims >= 0, values[aims], np.nan), None, []

    # 簡単なやり方は学習に使った時期の値から決める (期間の中の値を使うと相手
    # だけがモデルの知らない値を使うことになる)
    if answers["type"] in (USUAL, SEASON):
        table = series_values(bundle, rows, data, places, form,
                              found.until - form.step * available_lag)
        if answers["type"] == USUAL:
            levels = table[table["known"]].groupby("series")["value"].agg(
                answers["value"]
            )
            values = table["series"].map(levels).to_numpy(dtype=np.float64)
            return np.broadcast_to(values[lines][:, None], shape), None, []
        periods = season_periods(table, form.step)
        answers = {"type": "lag", "periods": periods}

    values, backs = past_answers(
        rows, form, series_columns(lead_step(bundle)), answers, available_lag
    )

    return values[places[lines]], periods, backs


def measure_period_answers(
    bundle: Union[str, Path, Bundle],
    source: Union[str, Path, pd.DataFrame, Data], answers: Sequence[Any],
    metrics: Union[str, Sequence[str]], period: dict,
    options: Optional[dict] = None, target: Optional[str] = None,
    id_column: Union[str, Sequence[str], None] = None,
    available_lag: int = 1
) -> list[dict]:
    """
    今のやり方や簡単なやり方の答えを, 推論パッケージと同じ正解と比べる関数

    件の数え方と識別子は measure_bundle に period を渡したときと同じなので,
    同じ件どうしで差を数えられる. 推論はしない

    Parameters
    ----------
    bundle: Union[str, Path, Bundle]
        比べる推論パッケージかそのディレクトリ
    source: Union[str, Path, pd.DataFrame, Data]
        評価のデータ (measure_bundle に渡すものと同じ)
    answers: Sequence[Any]
        比べる相手の並び. 1 つの相手は次のどれか
        - {"type": "usual", "value": "mean" か "median"}: 系列ごとの, 学習に
          使った時期の平均か中央値
        - {"type": "season"}: 前の周期の同じ所と同じ値
        - 今のやり方の決まりの辞書 (current_from_baseline の baseline). lag,
          mean, column が使える (column は予測を出す時点までに決めた値の列)
        - いつも同じ値 (先の期ごとの並びでもよい)
    metrics: Union[str, Sequence[str]]
        指標の名前の並び (mae, rmse)
    period: dict
        recent_period の値
    options: Optional[dict] = None
        評価のデータの読み込みの設定 (推論パッケージの設定に上書きする)
    target: Optional[str] = None
        正解の列 (目的変数が 1 つなら省ける)
    id_column: Union[str, Sequence[str], None] = None
        件の識別子の列 (measure_bundle と同じ)
    available_lag: int = 1
        予測を出す時点で, 目的の値が何期前の分まで分かっているか (その日の値が
        分かっているなら 0)

    Returns
    ----------
    results: list[dict]
        answers の順の, period を渡した measure_bundle と同じ形の結果. 答えを
        作れなかった件は left_out の failed に入る. ほかに次の 2 つ
        - periods: season の繰り返しの期の数 (season でなければ None)
        - backs: season と lag の, 先の期ごとの何期前の値か (ほかは空)

    Raises
    ----------
    ValueError
        測れない指標, 正解の列が 1 つに決まらない, 答えの数が予測する期の数と
        違う, 今のやり方の決まりを使えない場合
    NoRecentPeriod
        渡した period を, この推論パッケージに使えない場合
    """
    # 指標と, 分かっている期の確認
    names = checked_metrics(metrics, VALUE_METRICS, None)
    if isinstance(available_lag, bool) or not isinstance(
        available_lag, (int, np.integer)
    ) or available_lag < 0:
        raise ValueError("何期前の分まで分かっているかは 0 以上の整数にして"
                         "ください。")
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)

    # 予測を出した行と, その正解
    rows, data, places, same = evaluation_input(bundle, source, options)
    found = period_rows(bundle, rows, data, places, target, same, period)
    if len(found.form.targets) != 1:
        raise ValueError(
            "目的変数が 2 つ以上あります。正解の列を 1 つ選んでください。"
        )
    columns = [str(name) for name in rows.frame]
    checked = [checked_answers(one, found.form, columns) for one in answers]
    ids = item_keys(rows, id_column, None, None)
    keys = [{**ids[place], **mark}
            for place, mark in zip(places[found.lines], found.marks)]

    # 予測の代わりに, 渡された答えと比べる
    has = ~np.isnan(found.truth).any(axis=1)
    results = []
    for one in checked:
        guess, periods, backs = period_answers(
            bundle, rows, data, places, found, one, int(available_lag)
        )
        ok = ~np.isnan(guess).any(axis=1)
        kept = ok & has
        counted = period_result(rows, keys, found, {
            "ok": ok, "has": has, "learned": np.zeros(len(kept), dtype=bool),
            "checked": True, "unknown": [],
            "pairs": value_pairs(names, found.truth[kept], guess[kept]),
        })
        results.append({**counted, "periods": periods, "backs": backs})

    return results
