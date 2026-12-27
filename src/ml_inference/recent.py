"""
どの推論パッケージも学習に使っていない, いちばん新しい期間を選ぶ

時刻の順に分けて学習したモデルは, 学習に使った最後の時刻より後のデータを見て
いない. 比べる推論パッケージの全てが見ていない期間をデータから選び, その期間に
出した予測だけを数えれば, 評価に使う行を前もって取り分けなくても公平に比べ
られる. 近い日の予測は似た外れ方をするので, 期間を 1 週間などのまとまりに区切り,
1 行ずつを別々の件として数えないようにする
"""
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from ml_eda import LEARNED_SPLITS, STEPS, Data

from ml_inference.bundle import Bundle
from ml_inference.learned import (
    learned_rows, read_learned, read_learned_columns
)
from ml_inference.learned_types import learned_marks
from ml_inference.predict import lead_step
from ml_inference.shaped import shape_steps
from ml_inference.truth import INPUT_MARK
from ml_inference.written import read_times

# 評価のデータの行の位置を, 前処理の間だけ運ぶ列の名前
PLACE = "__evaluation_place"

# まとまりの長さを切り上げる単位 (曜日の違いと, 1 日の中の時間帯の違いが, どの
# まとまりにも同じだけ入るように)
DAY = pd.Timedelta(days=1)
WEEK = pd.Timedelta(days=7)

# 測った結果の groups に入れる, まとまりの名前
PERIOD_GROUP = "period"

# 期間を選べる分割の方法
TIME_ORDER_SPLIT = "time"

# 期間に, 測る推論パッケージと合っているかを確かめるために残す項目
FORM_KEYS = ("horizon", "mode", "freq", "targets")

# いつまでのデータで学習したかが分からないときに, 測らない理由
UNKNOWN_END = "いつまでのデータで学習したかが分からないので、測りません。"

# 学習に使った行の記録が無い場合
NO_RECORD = (
    "この推論パッケージには、学習に使った行の記録がありません。"
    f"{UNKNOWN_END}同じデータで分析からやり直し、学習し直した推論パッケージを"
    "使ってください。"
)

# 表を整える前処理があり, 学習に使った行の記録が残っていない場合
SHAPED_RECORD = (
    "この推論パッケージは、前処理で日付を埋めるか行をまとめているので、学習に"
    f"使った行の記録がありません。{UNKNOWN_END}先に日付を埋めるか行をまとめた"
    "表をファイルにし、そのファイルで分析からやり直してください。"
)

# 期間を選んだ推論パッケージと, 予測するものが違う場合
OTHER_FORM = (
    "推論パッケージによって、予測する列か、何期先を予測するかが違うので、同じ"
    "予測どうしを比べられません。予測する列と、何期先を予測するかをそろえて"
    "学習してください。"
)


class NoRecentPeriod(ValueError):
    """
    どの推論パッケージも学習に使っていない期間を選べない理由
    """

    def __init__(self, reason: str, place: Optional[int] = None):
        # 親クラスのコンストラクタを呼び出す
        super(NoRecentPeriod, self).__init__(reason)

        # 理由のある推論パッケージの, 渡された並びの中の位置を保存 (全体の
        # 理由なら None)
        self.place = place


@dataclass(frozen=True)
class Ahead:
    # 時刻の列
    time: str
    # 1 期の長さ
    step: pd.Timedelta
    # 何期先までか
    horizon: int
    # point (horizon 期先だけ) か range (1 期先から horizon 期先の全て)
    mode: str
    # 正解の列 (評価のデータの列の名前)
    targets: tuple[str, ...]

    @property
    def reach(self) -> pd.Timedelta:
        """
        予測を出した時刻から, 最も先の正解の時刻までの長さを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        reach: pd.Timedelta
            長さ
        """
        reach = self.step * self.horizon

        return reach

    def record(self) -> dict[str, Any]:
        """
        期間に残す, 予測するものの説明を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        record: dict[str, Any]
            FORM_KEYS の項目
        """
        record = {
            "horizon": self.horizon, "mode": self.mode,
            "freq": self.step.isoformat(), "targets": list(self.targets),
        }

        return record


def ahead_form(bundle: Bundle) -> Ahead:
    """
    推論パッケージが何期先の何を予測するかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    form: Ahead
        何期先の何を予測するか

    Raises
    ----------
    NoRecentPeriod
        時刻の順に分けて学習し, 時刻の列で数えた先の数を予測する推論
        パッケージでない場合と, 学習に使った行の記録が残らない前処理の場合
    """
    step = lead_step(bundle)
    recipe = bundle.dataset.recipe if bundle.dataset is not None else {}
    if bundle.form not in ("value", "distribution") or step is None or (
        not step.get("time")
    ):
        raise NoRecentPeriod(
            "新しい期間で測れるのは、時刻の列で数えて何期か先の数を予測する"
            "推論パッケージだけです。"
        )
    if (recipe.get("split") or {}).get("method") != TIME_ORDER_SPLIT:
        raise NoRecentPeriod(
            "この推論パッケージは、データを時刻の順に分けずに学習しているので、"
            "学習に使っていない期間がありません。分析で時刻の順に分けて、学習"
            "し直してください。"
        )
    if shape_steps(bundle.dataset):
        raise NoRecentPeriod(SHAPED_RECORD)

    # 全ての先の期を予測するデータセットの正解の列 (y_lead1 など) は, 元の
    # 目的変数から作ったもの
    mode = str(step.get("mode", "point"))
    targets = [recipe["target"]] if mode == "range" else bundle.targets
    form = Ahead(
        str(step["time"]), pd.to_timedelta(step.get("freq", "1D")),
        int(step["horizon"]), mode, tuple(map(str, targets))
    )

    return form


def shifted_places(
    data: Data, places: np.ndarray, step: dict
) -> np.ndarray:
    """
    予測の行ごとに, 先の期の正解がどの行にあるかを返す関数

    Parameters
    ----------
    data: Data
        予測するデータ
    places: np.ndarray
        data の行ごとの, 評価のデータの行の位置
    step: dict
        正解を先へずらす手順

    Returns
    ----------
    targets: np.ndarray
        (data の行の数, 予測する期の数) の, 正解のある行の位置 (予測する期の
        どれかの行が無ければ, その行は全て -1)

    Raises
    ----------
    ValueError
        同じ系列に同じ時刻の行がある場合
    """
    # 学習のときと同じ手順で, 正解の代わりに行の位置をずらす
    params = {key: value for key, value in step.items()
              if key not in ("op", "state")}
    moved = STEPS["lead"].apply(
        data.frame.assign(**{PLACE: places}),
        {**params, "column": PLACE, "others": []}, {}
    )
    names = [PLACE] if step.get("mode", "point") == "point" else [
        f"{PLACE}_lead{shift}" for shift in range(1, step["horizon"] + 1)
    ]
    targets = np.full((len(places), len(names)), -1, dtype=np.int64)
    targets[moved.index.to_numpy()] = moved[names].to_numpy(dtype=np.int64)

    # 2 つの行の正解が同じ行なら, どの予測の正解かが決まらない
    known = targets[(targets >= 0).all(axis=1)]
    if any(len(np.unique(column)) != len(column) for column in known.T):
        raise ValueError(
            "同じ系列に同じ時刻の行があり、どの予測がどの正解に当たるかを"
            "決められません。系列と時刻が重ならない表を渡してください。"
        )

    return targets


def learned_until(
    bundle: Bundle, form: Ahead, data: Data, texts: pd.DataFrame, same: bool
) -> pd.Timestamp:
    """
    推論パッケージが学習に使った, 最後の正解の時刻を返す関数

    学習用と検証用の行の記録をデータの行と照らし, いちばん新しい行を探す.
    正解はその行から先の期にある. 記録の無い行を 1 行ずつ学習に使っていない
    とみなすと, 分割の境目で外した行 (学習した時期の途中にある) まで数えて
    しまうので, 時刻で区切る

    Parameters
    ----------
    bundle: Bundle
        時刻の順に分けて学習した推論パッケージ
    form: Ahead
        何期先の何を予測するか
    data: Data
        予測するデータ
    texts: pd.DataFrame
        データの行ごとの, CSV に書かれている文字 (CSV でなければ空)
    same: bool
        学習のデータと同じ形式のファイルか

    Returns
    ----------
    until: pd.Timestamp
        最後の正解の時刻

    Raises
    ----------
    NoRecentPeriod
        学習に使った行の記録が無いか, いちばん新しい行がデータに見つから
        ない場合
    """
    # 時刻の列も比べる記録だけ (時刻が違えば別の行と分かる)
    known = read_learned(bundle.dataset.path)
    columns = read_learned_columns(bundle.dataset.path)
    if known is None or columns is None or form.time not in columns:
        raise NoRecentPeriod(NO_RECORD)
    splits = learned_rows(known, data.frame, columns)
    if splits is None:
        absent = [name for name in columns if name not in data.frame.columns]
        raise NoRecentPeriod(
            f"渡されたデータに、学習のときにあった列 ({'、'.join(absent[:3])}) "
            f"がありません。{UNKNOWN_END}学習のときの列も入れたファイルを渡して"
            "ください。"
        )
    marks, _, missing = learned_marks(
        bundle, data, pd.DataFrame({
            f"learned{INPUT_MARK}": "", "learned": splits
        }), texts, same
    )

    # 時刻の順の分割では, 最後の分割にいちばん新しい行がある. 1 行でも見つから
    # なければ, その行のほうが新しいかもしれない (前の分割の古い行は, データから
    # 消えていてもよい)
    newest = next((
        known[name] for name in reversed(LEARNED_SPLITS) if known.get(name)
    ), set())
    lost = len(newest & missing)
    times = read_times(data.frame[form.time].reset_index(drop=True))[marks]
    if lost or times.dropna().empty:
        raise NoRecentPeriod(
            f"学習に使った行のうち、新しい側の {lost or len(newest):,} 行が、"
            f"渡されたデータに見つかりません。{UNKNOWN_END}学習に使った期間の行"
            "を、値と日付の書き方を変えずに入れたファイルを渡してください。新しい"
            "行と列は足して構いません。"
        )
    until = times.max() + form.reach

    return until


def block_length(form: Ahead) -> pd.Timedelta:
    """
    1 つのまとまりとして数える期間の長さを返す関数

    先の期の予測は, 出した時刻が近いと同じ日を予測するので一緒に外れる.
    まとまりは, 予測する先の期より短くしない

    Parameters
    ----------
    form: Ahead
        何期先の何を予測するか

    Returns
    ----------
    length: pd.Timedelta
        最も先の期までの長さを, 日より細かい記録なら 1 日の倍数に, 週より
        細かい記録なら 1 週間の倍数に切り上げたもの
    """
    if form.step >= WEEK:
        return form.reach
    unit = WEEK if form.step >= DAY else DAY
    length = unit * -(-form.reach // unit)

    return length


def period_of(
    form: Ahead, ends: Sequence[pd.Timestamp], last: pd.Timestamp
) -> dict[str, Any]:
    """
    学習に使った最後の時刻から, 測る期間とまとまりを決める関数

    Parameters
    ----------
    form: Ahead
        何期先の何を予測するか
    ends: Sequence[pd.Timestamp]
        推論パッケージごとの, 学習に使った最後の正解の時刻
    last: pd.Timestamp
        正解の分かる予測を出した, 最後の時刻 (無ければ欠損)

    Returns
    ----------
    period: dict[str, Any]
        start, end, blocks, days, learned_until と, FORM_KEYS の項目

    Raises
    ----------
    NoRecentPeriod
        まとまりを 1 つも作れない場合
    """
    # 後ろから区切り, 1 つに足りない古い側の端は使わない (正解が 1 つも無ければ
    # last は欠損)
    length = block_length(form)
    spare = pd.Timedelta(0) if pd.isna(last) else (
        max(last - max(ends), pd.Timedelta(0))
    )
    blocks = spare // length
    days = length / DAY
    if not blocks:
        raise NoRecentPeriod(
            "どの推論パッケージも学習に使っていない期間が "
            f"{spare / DAY:g} 日分しかありません。測るには {days:g} 日分以上が"
            "要ります。新しい行を足したファイルで測り直してください。"
        )
    period = {
        "start": (last - length * blocks + form.step).isoformat(),
        "end": last.isoformat(), "blocks": int(blocks),
        "days": int(days) if days.is_integer() else days,
        "learned_until": [end.isoformat() for end in ends], **form.record(),
    }

    return period


def check_period(
    period: dict[str, Any], form: Ahead, until: pd.Timestamp, version: str
) -> None:
    """
    渡された期間を, この推論パッケージとデータに使えるかを確かめる関数

    Parameters
    ----------
    period: dict[str, Any]
        recent_period の値
    form: Ahead
        何期先の何を予測するか
    until: pd.Timestamp
        学習に使った最後の正解の時刻
    version: str
        評価のデータの中身の印

    Returns
    ----------
    None

    Raises
    ----------
    NoRecentPeriod
        予測するものが違うか, 学習に使った時期が期間に入る場合
    ValueError
        期間を選んだデータと違うデータの場合
    """
    if period["data_version"] != version:
        raise ValueError(
            "期間を選んだときと、データの中身が違います。このデータで期間を"
            "選び直してください。"
        )
    if form.record() != {key: period[key] for key in FORM_KEYS}:
        raise NoRecentPeriod(OTHER_FORM)
    if until >= pd.Timestamp(period["start"]):
        raise NoRecentPeriod(
            "この推論パッケージは、測る期間の一部を学習に使っています。この推論"
            "パッケージも入れて、期間を選び直してください。"
        )


def period_blocks(
    period: dict[str, Any], times: pd.Series
) -> list[Optional[str]]:
    """
    予測を出した時刻ごとに, どのまとまりに入るかを返す関数

    Parameters
    ----------
    period: dict[str, Any]
        recent_period の値
    times: pd.Series
        予測を出した時刻

    Returns
    ----------
    names: list[Optional[str]]
        まとまりの最初の時刻 (ISO 8601 の文字. 期間に入らない時刻は None)
    """
    # 最後の時刻から何番目のまとまりか
    end = pd.Timestamp(period["end"])
    length = pd.Timedelta(days=period["days"])
    start = pd.Timestamp(period["start"])
    names: list[Optional[str]] = []
    for time in times:
        order = -1 if pd.isna(time) or time > end else (end - time) // length
        inside = 0 <= order < period["blocks"]
        names.append((
            start + length * (period["blocks"] - 1 - order)
        ).isoformat() if inside else None)

    return names


def period_series(
    period: dict[str, Any], step: dict, frame: pd.DataFrame,
    times: pd.Series
) -> dict[str, Any]:
    """
    期間の中の系列 (店など) を数える関数

    Parameters
    ----------
    period: dict[str, Any]
        period_of の値
    step: dict
        正解を先へずらす手順
    frame: pd.DataFrame
        予測するデータ
    times: pd.Series
        行ごとの, 予測を出した時刻 (正解の分からない行は欠損)

    Returns
    ----------
    series: dict[str, Any]
        系列を分ける列の名前 (columns) と, 系列の数 (count)
    """
    by = step.get("by") or []
    columns = [by] if isinstance(by, str) else list(by)
    inside = [name is not None for name in period_blocks(period, times)]
    count = len(frame.loc[inside, columns].drop_duplicates()) if (
        columns
    ) else 1
    series = {"columns": columns, "count": count}

    return series
