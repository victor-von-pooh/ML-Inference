"""
推論パッケージや今のやり方を, 決まった評価のデータで測る

予測を正解と比べ, 1 件ごとの分子と分母を返す所までを受け持つ. 数をまとめて
値と信頼区間にするのは ML-Quest (ml_quest.measured) で, ここで返す形は
その引数にそのまま渡せる. 後から足したモデルも同じデータで測り, 同じ件
どうしで差を数えられるように, 識別子は外す件を外す前の並びから決める
"""
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from ml_eda import (
    LEARNED_SPLITS, SEGMENTS_COLUMN, STEPS, Data, row_digests
)

from ml_inference.baseline import current_from_baseline
from ml_inference.bundle import Bundle, load_bundle
from ml_inference.decision import group_key
from ml_inference.evaluation import (
    EvaluationRows, evaluation_rows, is_dated, item_groups, item_ids,
    item_times, needed_column, read_times
)
from ml_inference.learned import (
    learned_rows, read_learned, read_learned_columns
)
from ml_inference.predict import (
    OK, PREPROCESSED, TABLE_KINDS, lead_step, load_source,
    predict, shaped_source
)
from ml_inference.scores import item_scores, text_errors
from ml_inference.shaped import shape_steps
from ml_inference.truth import (
    INPUT_MARK, TRUTH_METRICS, is_blank, truth_items
)

# 評価で測れる指標. 種類 (クラス, 値, 文) ごとの, 1 件ごとに分子と分母に
# 分けられるもの (名前は ML-Quest の指標の名前. precision と recall は
# ML-Quest の一覧に無いので, その他の指標として書く名前)
CLASS_METRICS = ("accuracy", "loss", "precision", "recall")
VALUE_METRICS = ("mae", "rmse")
TEXT_METRICS = ("cer",)

# 出力の形ごとの, 測れる指標
FORM_METRICS = {
    "class": CLASS_METRICS, "value": VALUE_METRICS,
    "distribution": VALUE_METRICS, "position": VALUE_METRICS,
    **{form: (metric,) for form, metric in TRUTH_METRICS.items()},
}

# 陽性のクラスが要る指標
POSITIVE_METRICS = ("precision", "recall")

# 全ての件をまとめて求めるので 1 件ごとに分けられない指標と, 代わりに
# 使える指標
WHOLE_METRICS = {
    "f1": POSITIVE_METRICS, "auc": ("loss", *POSITIVE_METRICS),
    "roc_auc": ("loss", *POSITIVE_METRICS),
    "average_precision": POSITIVE_METRICS,
    "precision_at_k": ("precision",), "r2": ("rmse", "mae"),
    "bleu": ("cer",), "chrf": ("cer",), "iou": (), "miou": (), "map": (),
    "fid": (), "column_distance": (), "silhouette": (), "qini": (),
}

# 学習のときに目的変数の値を書き換え, クラスの名前を変える表の手順
LABEL_STEPS = ("condition", "cast", "normalize_text", "label_encode")

# 評価のデータの行の位置を, 前処理の間だけ運ぶ列の名前
PLACE = "__evaluation_place"

# 行の対応を決められないときの文
UNMATCHED = (
    "この推論パッケージの読み込みの設定で読んだ行が、評価のデータの行と"
    "合わないので、どの行が同じ件かを決められません。評価のデータの読み込みの"
    "設定 (options) を渡してください。"
)


def checked_metrics(
    metrics: Union[str, Sequence[str]], choices: Sequence[str],
    positive: Any
) -> list[str]:
    """
    指標の名前を確かめ, 並びにして返す関数

    Parameters
    ----------
    metrics: Union[str, Sequence[str]]
        指標の名前の並び (1 つなら名前だけでもよい)
    choices: Sequence[str]
        測れる指標の名前
    positive: Any
        陽性のクラス (無ければ None)

    Returns
    ----------
    names: list[str]
        重なりを除いた指標の名前

    Raises
    ----------
    ValueError
        指標が無いか, 測れない指標があるか, 陽性のクラスが要る場合
    """
    names = list(dict.fromkeys(
        [metrics] if isinstance(metrics, str) else metrics
    ))
    if not names:
        raise ValueError("測る指標を 1 つ以上選んでください。")
    for name in names:
        if name in choices:
            continue

        # 分けられない指標は理由と代わり, 他は測れる指標の一覧
        whole = name in WHOLE_METRICS
        instead = [other for other in WHOLE_METRICS.get(name, ())
                   if other in choices] or list(choices)
        raise ValueError(
            (f"{name} は全ての件をまとめて求める指標で、1 件ごとの数に分け"
             "られないので、評価では測れません。" if whole else
             f"この評価では {name} を測れません。")
            + f"代わりに {'、'.join(instead)} を選んでください。"
        )
    needing = [name for name in names if name in POSITIVE_METRICS]
    if needing and is_blank(positive):
        raise ValueError(
            f"{'、'.join(needing)} を測るには、陽性のクラス (positive) を"
            "選んでください。"
        )

    return names


def measurable_metrics(bundle: Bundle) -> tuple[str, ...]:
    """
    推論パッケージを評価で測れる指標の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    choices: tuple[str, ...]
        指標の名前

    Raises
    ----------
    ValueError
        まだ評価で測れない種類の推論パッケージの場合
    """
    # 1 件に 1 つの正解がある, データセットから作った推論パッケージだけ
    special = (
        bundle.from_rank or bundle.from_search or bundle.from_group
        or bundle.from_anomaly or bundle.from_uplift or bundle.from_price
        or bundle.from_demand or bundle.from_items or bundle.from_ready
        or bundle.from_noise
    )
    if special or bundle.form not in FORM_METRICS:
        raise ValueError(
            "この種類の推論パッケージは、まだ評価で測れません。推論した結果の"
            "予測を答えの並びとして渡すと測れます。"
        )
    choices = FORM_METRICS[bundle.form]

    return choices


def file_places(loaded: Data, frame: pd.DataFrame) -> np.ndarray:
    """
    推論パッケージの読み込みで読んだ行が, 評価のデータのどの行かを返す関数

    Parameters
    ----------
    loaded: Data
        推論パッケージの読み込みで読んだデータ (時系列は時刻の順に並べ
        替わっている)
    frame: pd.DataFrame
        同じファイルを, 書かれた順のまま読んだ表

    Returns
    ----------
    places: np.ndarray
        読んだ行ごとの, 評価のデータの行の位置

    Raises
    ----------
    ValueError
        行の数が違うか, 行の中身が合わない場合
    """
    # 時系列の並べ替え (ML-EDA の読み込みと同じく, 同じ時刻の行は書かれた
    # 順, 時刻の無い行は最後)
    time = loaded.roles.get("time")
    if len(loaded.frame) != len(frame):
        raise ValueError(UNMATCHED)
    places = np.arange(len(frame))
    if loaded.kind == "timeseries" and time is not None:
        if time not in frame.columns:
            raise ValueError(UNMATCHED)
        times = read_times(frame[time])
        places = times.sort_values(kind="stable").index.to_numpy()

    # 両方にある列の値で, 対応が正しいかを確かめる (読み込みが型を変える
    # 日時の列と, 欠損を空の文字にする文の列は除く)
    names = [
        name for name in loaded.frame.columns
        if name in frame.columns and name != loaded.roles.get("text")
        and not pd.api.types.is_datetime64_any_dtype(loaded.frame[name])
    ]
    moved = frame.iloc[places].reset_index(drop=True)
    if row_digests(moved, names) != row_digests(loaded.frame, names):
        raise ValueError(UNMATCHED)

    return places


def shaped_places(
    bundle: Bundle, loaded: Data, places: np.ndarray, count: int
) -> tuple[Data, np.ndarray]:
    """
    表を整える手順をかけ, 整えた行が評価のデータのどの行かを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    loaded: Data
        表を整える前のデータ
    places: np.ndarray
        loaded の行ごとの, 評価のデータの行の位置
    count: int
        評価のデータの行の数

    Returns
    ----------
    shaped: tuple[Data, np.ndarray]
        整えたデータと, その行ごとの評価のデータの行の位置 (記録の無い日を
        埋めた行は -1)

    Raises
    ----------
    ValueError
        複数の行を 1 行にまとめるか, 目的変数の値を変える場合
    """
    ops = shape_steps(bundle.dataset)
    if not ops or loaded.source.get(PREPROCESSED) is True:
        return loaded, places

    # 位置の列を足して整える. まとめた行には最初の行の位置が, 埋めた行には
    # 前の日の位置が入る
    marked = replace(
        loaded, frame=loaded.frame.assign(**{PLACE: places})
    )
    data = shaped_source(bundle, marked)
    found = data.frame[PLACE].to_numpy(dtype=np.int64)
    data = replace(data, frame=data.frame.drop(columns=PLACE))
    found = np.where(pd.Series(found).duplicated(), -1, found)

    # 行をまとめると件が変わるので, 1 行ずつの対応が残る場合だけ
    if int((found >= 0).sum()) != count:
        raise ValueError(
            "この推論パッケージは前処理で行をまとめてから予測するので、評価の"
            "データの行ごとの正解と比べられません。先に同じ単位にまとめた表を"
            "評価のデータにしてください。"
        )
    target = bundle.dataset.target
    if target in data.frame.columns and target in loaded.frame.columns:
        order = np.argsort(places)[found[found >= 0]]
        before = pd.to_numeric(
            loaded.frame[target].iloc[order], errors="coerce"
        ).to_numpy(dtype=float)
        after = pd.to_numeric(
            data.frame[target][found >= 0], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.array_equal(before, after, equal_nan=True):
            raise ValueError(
                f"この推論パッケージは前処理で目的変数 {target} を数え直す"
                "ので、評価のデータの正解と比べられません。"
            )

    return data, found


def target_places(
    bundle: Bundle, data: Data, places: np.ndarray
) -> np.ndarray:
    """
    予測の行ごとに, 正解が評価のデータのどの行にあるかを返す関数

    正解を先へずらした推論パッケージは, 予測する行ではなく何期か先の行の
    値を予測する. 正解のある行を件にすると, ずらしていないモデルとも同じ
    正解どうしで比べられる

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        予測するデータ (表を整えた後)
    places: np.ndarray
        data の行ごとの, 評価のデータの行の位置

    Returns
    ----------
    targets: np.ndarray
        data の行ごとの, 正解のある行の位置 (先の行が無ければ -1)

    Raises
    ----------
    ValueError
        時刻でずらしていないか, 複数の期を予測する推論パッケージの場合
    """
    # 前処理を済ませた分割の正解は, ずらした後の値
    step = lead_step(bundle)
    if step is None or data.source.get(PREPROCESSED) is True:
        return places
    if not step.get("time") or step.get("mode", "point") != "point":
        raise ValueError(
            "先の期を予測する推論パッケージは、時刻の列で数えて 1 つの期を"
            "予測するものだけを評価で測れます。"
        )

    # 学習のときと同じ手順で, 正解の代わりに行の位置をずらす
    params = {key: value for key, value in step.items()
              if key not in ("op", "state")}
    moved = STEPS["lead"].apply(
        data.frame.assign(**{PLACE: places}),
        {**params, "column": PLACE, "others": []}, {}
    )
    targets = np.full(len(places), -1, dtype=np.int64)
    targets[moved.index.to_numpy()] = moved[PLACE].to_numpy(dtype=np.int64)

    return targets


def learned_marks(
    bundle: Bundle, data: Data, table: pd.DataFrame
) -> Optional[np.ndarray]:
    """
    予測の表の行ごとに, 学習に使った件かを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        予測したデータ
    table: pd.DataFrame
        predict の表

    Returns
    ----------
    marks: Optional[np.ndarray]
        行ごとの真偽値 (照らし合わせられなければ None)
    """
    # 書き出した分割は名前で分かる (前処理の後の値なので, 元の行の指紋と
    # は比べられない)
    if data.source.get(PREPROCESSED) is True:
        marks = np.full(
            len(table), data.source.get("split") in LEARNED_SPLITS
        )
        return marks

    # 渡したデータに元からある learned の列は, 照らし合わせの結果ではない
    if "learned" not in table.columns or (
        "learned" in data.frame.columns
        and f"learned{INPUT_MARK}" not in table.columns
    ):
        return None
    marks = np.array(
        [not is_blank(value) for value in table["learned"]], dtype=bool
    )
    columns = read_learned_columns(bundle.dataset.path)
    if columns is None or data.kind not in TABLE_KINDS:
        return marks

    # 日時を文字のまま持つ表は, 学習のときの読み込みと同じく日時に変えても
    # 比べる (指紋は書き方の違いで一致しなくなるため)
    dated = {
        name: read_times(data.frame[name]) for name in columns
        if not pd.api.types.is_datetime64_any_dtype(data.frame[name])
        and is_dated(data.frame[name])
    }
    if dated:
        found = learned_rows(
            read_learned(bundle.dataset.path), data.frame.assign(**dated),
            columns
        )
        marks |= np.array([bool(name) for name in found], dtype=bool)

    return marks


def trained_labels(bundle: Bundle, values: pd.Series) -> pd.Series:
    """
    正解の列に, 学習のときにクラスの名前を変えた手順をかける関数

    Parameters
    ----------
    bundle: Bundle
        分類の推論パッケージ
    values: pd.Series
        前処理の前の正解の列

    Returns
    ----------
    labels: pd.Series
        クラスの名前と比べられる値 (条件で 2 つに分けた目的変数なら,
        分けた後の値)
    """
    # 目的変数を書き換える手順だけを順に
    target = bundle.dataset.target
    frame = pd.DataFrame({target: values})
    for spec in bundle.dataset.recipe.get("steps", []):
        state = spec.get("state") or {}
        names = [spec.get("column")] if spec["op"] == "condition" else (
            state.get("columns") or []
        )
        if spec["op"] not in LABEL_STEPS or target not in names:
            continue
        params = {key: value for key, value in spec.items()
                  if key not in ("op", "state")}
        if "columns" in params:
            params["columns"] = [target]
        made = STEPS[spec["op"]].apply(
            frame, params, {**state, "columns": [target]}
        )
        # 型を文字に変える手順は欠損も文字にするので, 欠損に戻す (欠損かで
        # 分ける条件の手順は, 欠損の行にも答えがある)
        if spec["op"] != "condition":
            made = made.astype(object).where(frame.notna(), None)
        frame = made
    labels = frame[target]

    return labels


def label_names(values: Any) -> np.ndarray:
    """
    クラスの値を, 比べられる名前にする関数

    Parameters
    ----------
    values: Any
        値の並び

    Returns
    ----------
    names: np.ndarray
        名前の文字 (整数の小数は整数の文字. 空の値は None) の配列
    """
    names = np.empty(len(values), dtype=object)
    names[:] = [None if is_blank(value) else group_key(value)
                for value in values]

    return names


def number_values(values: Any, what: str) -> np.ndarray:
    """
    値の並びを数にする関数

    Parameters
    ----------
    values: Any
        値の並び
    what: str
        エラーの文に出す, 値の呼び方

    Returns
    ----------
    numbers: np.ndarray
        float64 の数 (空の値と, 数として読めない値は NaN)

    Raises
    ----------
    ValueError
        空でない値があるのに, 数が 1 つも無い場合
    """
    column = pd.Series(list(values), dtype=object)
    numbers = pd.to_numeric(column, errors="coerce").to_numpy(
        dtype=np.float64, copy=True
    )
    numbers[~np.isfinite(numbers)] = np.nan
    if np.isnan(numbers).all() and not all(map(is_blank, column)):
        raise ValueError(f"{what}に数がありません。数の列を選んでください。")

    return numbers


def share_scores(metric: str, share: np.ndarray) -> np.ndarray:
    """
    正解のクラスに付けた確率から, 分類の指標の 1 件ごとの数を求める関数

    Parameters
    ----------
    metric: str
        accuracy か loss
    share: np.ndarray
        正解のクラスの確率 (答えがクラスだけなら, 当たりは 1, 外れは 0)

    Returns
    ----------
    scores: np.ndarray
        1 件ごとの数
    """
    # 正解のクラスと, それ以外の 2 列で item_scores に渡す (モデルの知らない
    # クラスが正解の件も, 確率 0 の件として同じ式で数えるため)
    scores = item_scores(
        metric, np.column_stack([share, 1 - share]),
        np.zeros(len(share), dtype=np.int64), "probabilities"
    )

    return scores


def class_pairs(
    names: list[str], truth: np.ndarray, guess: np.ndarray,
    chance: Optional[np.ndarray], positive: Optional[str]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    分類の指標の, 1 件ごとの分子と分母を求める関数

    Parameters
    ----------
    names: list[str]
        指標の名前
    truth: np.ndarray
        正解のクラスの名前
    guess: np.ndarray
        予測したクラスの名前
    chance: Optional[np.ndarray]
        正解のクラスに付けた確率 (loss を測らなければ None)
    positive: Optional[str]
        陽性のクラスの名前

    Returns
    ----------
    pairs: dict[str, tuple[np.ndarray, np.ndarray]]
        指標の名前から分子と分母. precision の分母は陽性と予測した件,
        recall の分母は正解が陽性の件
    """
    # precision と recall は, 当たった件のうち分母に入る件が分子
    hit = (guess == truth).astype(np.float64)
    ones = np.ones(len(truth))
    pairs = {}
    for name in names:
        if name == "accuracy":
            pairs[name] = (share_scores(name, hit), ones)
        elif name == "loss":
            pairs[name] = (share_scores(name, chance), ones)
        else:
            base = (guess if name == "precision" else truth) == positive
            pairs[name] = (hit * base, base.astype(np.float64))

    return pairs


def value_pairs(
    names: list[str], truth: np.ndarray, guess: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    値の指標の, 1 件ごとの分子と分母を求める関数

    Parameters
    ----------
    names: list[str]
        指標の名前
    truth: np.ndarray
        (件数, 正解の列の数) の正解
    guess: np.ndarray
        truth と同じ形の予測

    Returns
    ----------
    pairs: dict[str, tuple[np.ndarray, np.ndarray]]
        指標の名前から分子と分母. 分子は正解の列で足した絶対誤差か 2 乗
        誤差, 分母は正解の列の数 (学習のスクリプトと同じく列で平均する)
    """
    width = np.full(len(truth), float(truth.shape[1]))
    pairs = {
        name: (item_scores(name, guess, truth).sum(axis=1), width)
        for name in names
    }

    return pairs


def require_known(
    labels: np.ndarray, classes: Sequence[str], what: str, other: str
) -> None:
    """
    クラスの名前が 1 つも合わない (別の書き方の列を比べている) ときに止める
    関数

    Parameters
    ----------
    labels: np.ndarray
        名前の並び (空の値は None)
    classes: Sequence[str]
        比べる相手の名前
    what: str
        エラーの文に出す, labels の呼び方
    other: str
        エラーの文に出す, classes の呼び方

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        名前があるのに, 1 つも相手に無い場合
    """
    found = list(dict.fromkeys(name for name in labels if name is not None))
    if found and not set(found) & set(classes):
        raise ValueError(
            f"{what} ({'、'.join(found[:3])} など) が、{other} "
            f"({'、'.join(list(classes)[:3])} など) のどれとも合いません。"
            "同じ書き方の列を選んでください。"
        )


def positive_name(
    names: list[str], positive: Any, classes: Sequence[str]
) -> Optional[str]:
    """
    陽性のクラスの名前を確かめて返す関数

    Parameters
    ----------
    names: list[str]
        指標の名前
    positive: Any
        渡された陽性のクラス
    classes: Sequence[str]
        選べるクラスの名前

    Returns
    ----------
    name: Optional[str]
        陽性のクラスの名前 (使う指標が無ければ None)

    Raises
    ----------
    ValueError
        クラスに無い場合
    """
    if not set(names) & set(POSITIVE_METRICS):
        return None
    name = group_key(positive)
    if name not in classes:
        raise ValueError(
            f"陽性のクラス {name} がありません。{'、'.join(classes[:5])}"
            f"{' など' if len(classes) > 5 else ''}から選んでください。"
        )

    return name


def truth_values(
    rows: EvaluationRows, data: Data, places: np.ndarray, target: str
) -> pd.Series:
    """
    評価のデータの行ごとの, 正解の値を返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    data: Data
        予測したデータ
    places: np.ndarray
        data の行ごとの, 評価のデータの行の位置
    target: str
        正解の列

    Returns
    ----------
    values: pd.Series
        正解の値. 評価のデータに列が無く, 推論パッケージの読み込みの設定が
        作る列なら, 作った列の値
    """
    if target in rows.frame.columns or target not in data.frame.columns:
        values = needed_column(rows.frame, target, "正解")
        return values
    inside = places >= 0
    values = pd.Series([None] * len(rows.frame), dtype=object)
    values.iloc[places[inside]] = data.frame[target][inside].to_numpy(
        dtype=object
    )

    return values


def column_counts(
    bundle: Bundle, rows: EvaluationRows, data: Data, places: np.ndarray,
    table: pd.DataFrame, names: list[str], target: Optional[str],
    positive: Any
) -> dict:
    """
    クラスか値の予測を正解と比べ, 件ごとの状態と数を返す関数

    Parameters
    ----------
    bundle: Bundle
        クラスか値の推論パッケージ
    rows: EvaluationRows
        評価のデータ
    data: Data
        予測したデータ
    places: np.ndarray
        data の行ごとの, 評価のデータの行の位置
    table: pd.DataFrame
        predict の表
    names: list[str]
        指標の名前
    target: Optional[str]
        正解の列 (None なら推論パッケージの目的変数)
    positive: Any
        陽性のクラス

    Returns
    ----------
    counts: dict
        評価のデータの行ごとの真偽値 ok (予測できたか), has (正解が
        あるか), learned (学習に使った件か. 照らし合わせられなければ
        None) と, 比べる件だけの pairs (指標の名前から分子と分母)

    Raises
    ----------
    ValueError
        正解の列が無いか, 正解と予測の書き方が合わない場合
    """
    # 正解のある行から, それを予測した行を引く
    count = len(rows.frame)
    aims = target_places(bundle, data, places)
    inside = aims >= 0
    if len(np.unique(aims[inside])) != int(inside.sum()):
        raise ValueError(
            "同じ系列に同じ時刻の行があり、どの予測がどの正解に当たるかを"
            "決められません。系列と時刻が重ならない表を渡してください。"
        )
    lines = np.full(count, -1, dtype=np.int64)
    lines[aims[inside]] = np.flatnonzero(inside)
    predicted = (table["status"] == OK).to_numpy()
    ok = (lines >= 0) & predicted[lines]
    marks = learned_marks(bundle, data, table)
    learned = None if marks is None else (lines >= 0) & marks[lines]

    # 正解 (分類はクラスの名前, 値は元の単位)
    targets = [target] if target is not None else bundle.targets
    if not targets:
        raise ValueError("正解の列 (target) を選んでください。")
    columns = [truth_values(rows, data, places, name) for name in targets]
    fresh = ok if learned is None else ok & ~learned
    if bundle.form == "class":
        raw = columns[0] if data.source.get(PREPROCESSED) is True else (
            trained_labels(bundle, columns[0])
        )
        truth = label_names(raw)
        classes = bundle.classes
        require_known(truth, classes, f"正解の列 {targets[0]} の値",
                      "推論パッケージのクラス")
        chosen = positive_name(names, positive, classes)
        has = np.array([name is not None for name in truth], dtype=bool)
        kept = fresh & has
        part = table.iloc[lines[kept]]
        chance = part[[f"p:{name}" for name in classes]].to_numpy(
            dtype=np.float64
        )
        codes = pd.Index(classes).get_indexer(truth[kept])
        chance = np.where(
            codes >= 0, chance[np.arange(len(part)), codes], 0.0
        )
        pairs = class_pairs(
            names, truth[kept], part["prediction"].to_numpy(dtype=object),
            chance, chosen
        )
    else:
        truth = np.column_stack([
            number_values(values, f"正解の列 {name}")
            for values, name in zip(columns, targets)
        ])
        has = ~np.isnan(truth).any(axis=1)
        kept = fresh & has
        many = [f"prediction:{name}" for name in targets]
        found = many if many[0] in table.columns else ["prediction"]
        guess = table[found].iloc[lines[kept]].to_numpy(dtype=np.float64)
        pairs = value_pairs(names, truth[kept], guess)
    counts = {"ok": ok, "has": has, "learned": learned, "pairs": pairs}

    return counts


def truth_counts(
    bundle: Bundle, data: Data, table: pd.DataFrame, target: Optional[str]
) -> dict:
    """
    文, 時間の区間, 音声の予測を正解と比べ, 件ごとの状態と数を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text, segments, audio のどれかの推論パッケージ
    data: Data
        予測したデータ
    table: pd.DataFrame
        predict の表
    target: Optional[str]
        正解の列 (None なら推論パッケージの目的変数)

    Returns
    ----------
    counts: dict
        column_counts と同じ形

    Raises
    ----------
    ValueError
        正解と比べられない場合
    """
    # 正解の列は, 学習のときの手順が読む列だけ
    own = SEGMENTS_COLUMN if bundle.form == "segments" else (
        bundle.dataset.target
    )
    if target not in (None, own):
        raise ValueError(
            f"この推論パッケージの正解は列 {own} から読みます。評価のデータの"
            "列の名前をそろえてください。"
        )

    # 照らし合わせの結果でない learned の列は使わない
    if learned_marks(bundle, data, table) is None:
        table = table.drop(columns="learned", errors="ignore")
    found = truth_items(bundle, table, data)
    if found["reason"] is not None:
        raise ValueError(found["reason"])
    counts = {
        "ok": found["ok"], "has": found["has"], "learned": found["learned"],
        "pairs": {TRUTH_METRICS[bundle.form]: (found["errors"],
                                               found["totals"])},
    }

    return counts


def gathered(
    rows: EvaluationRows, keys: list[dict], counts: dict
) -> dict:
    """
    件ごとの状態と数を, 測った結果の形にまとめる関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    keys: list[dict]
        行ごとの id, groups, at
    counts: dict
        column_counts の結果

    Returns
    ----------
    result: dict
        measure_bundle の結果
    """
    # 数えなかった理由は, 予測できない, 正解が無い, 学習に使ったの順に 1 つ
    ok, has, learned = counts["ok"], counts["has"], counts["learned"]
    used = np.zeros(len(ok), dtype=bool) if learned is None else (
        ok & has & learned
    )
    left_out = {
        "failed": int((~ok).sum()), "unlabeled": int((ok & ~has).sum()),
        "learned": int(used.sum()),
    }

    # 分母が 0 で分子だけがある件は, 分子と分母の組で渡せないので空にして
    # 数だけ残す
    items = []
    lost = {name: 0 for name in counts["pairs"]}
    for order, place in enumerate(np.flatnonzero(ok & has & ~used)):
        values: dict[str, Optional[list[float]]] = {}
        for name, (tops, unders) in counts["pairs"].items():
            top, under = float(tops[order]), float(unders[order])
            values[name] = [top, under]
            if under == 0 and top != 0:
                values[name] = None
                lost[name] += 1
        items.append({**keys[place], "values": values})
    result = {
        "items": items, "left_out": left_out, "unit": rows.unit,
        "data_version": rows.version, "learned_checked": learned is not None,
        "no_denominator": lost,
    }

    return result


def item_keys(
    rows: EvaluationRows, id_column: Union[str, Sequence[str], None],
    group_column: Optional[str], time_column: Optional[str]
) -> list[dict]:
    """
    行ごとの識別子, まとまり, 時刻を返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    id_column: Union[str, Sequence[str], None]
        識別子の列
    group_column: Optional[str]
        まとまりの列
    time_column: Optional[str]
        時刻の列

    Returns
    ----------
    keys: list[dict]
        id, groups, at の辞書
    """
    keys = [
        {"id": name, "groups": groups, "at": at}
        for name, groups, at in zip(
            item_ids(rows.frame, id_column),
            item_groups(rows.frame, group_column),
            item_times(rows.frame, time_column)
        )
    ]

    return keys


def measure_bundle(
    bundle: Union[str, Path, Bundle],
    source: Union[str, Path, pd.DataFrame, Data, dict],
    metrics: Union[str, Sequence[str]], options: Optional[dict] = None,
    target: Optional[str] = None,
    id_column: Union[str, Sequence[str], None] = None,
    group_column: Optional[str] = None, time_column: Optional[str] = None,
    positive: Any = None, batch_size: int = 256, device: str = "cpu"
) -> dict:
    """
    推論パッケージを評価のデータで測り, 1 件ごとの数を返す関数

    同じ評価のデータを同じ渡し方 (場所, 表, ML-EDA で読んだデータのどれか)
    で測れば, どの推論パッケージでも同じ件に同じ識別子が付く

    Parameters
    ----------
    bundle: Union[str, Path, Bundle]
        推論パッケージかそのディレクトリ
    source: Union[str, Path, pd.DataFrame, Data, dict]
        評価のデータ. infer の source と同じものを渡せる
    metrics: Union[str, Sequence[str]]
        指標の名前の並び. 分類は accuracy, loss (cross-entropy),
        precision, recall, 値は mae, rmse, 文は cer, 時間の区間は
        segment_error, 音声は si_sdr
    options: Optional[dict] = None
        評価のデータの読み込みの設定 (推論パッケージの設定に上書きする)
    target: Optional[str] = None
        正解の列. 省くと推論パッケージの目的変数. 値は前処理の前の単位で
        比べる (標準化や対数をかけて学習した推論パッケージも, 予測を元の
        単位に戻してから比べる)
    id_column: Union[str, Sequence[str], None] = None
        件の識別子の列 (複数なら値をつなぐ). 省くと評価のデータの中の位置
        (0 から). 時刻の順に並べ替えて読む推論パッケージでも, ファイルに
        書かれた順で数える
    group_column: Optional[str] = None
        まとまり (同じ人の行など) の列
    time_column: Optional[str] = None
        件の時刻の列
    positive: Any = None
        precision と recall の陽性のクラス. 陽性と予測した件は, 予測した
        クラスが陽性の件 (結論のしきい値は使わない)
    batch_size: int = 256
        1 回に渡す件数
    device: str = "cpu"
        使うデバイス

    Returns
    ----------
    result: dict
        items, left_out, unit, data_version は ml_quest.measured の同じ
        名前の引数に渡せる
        - items: 1 件ごとの id, groups, at, values (指標の名前から
          [分子, 分母]. rmse の分子は 2 乗誤差). 数えた件だけ
        - left_out: 数えなかった件の数. failed (予測できなかった件),
          unlabeled (正解の無い件), learned (学習に使った件)
        - unit: 数えた単位の名前 (表は行, 画像と音声は件)
        - data_version: 評価のデータの中身の印. 置き場所やファイルの形式を
          変えても同じで, 値か行の順が変わると変わる
        - learned_checked: 学習に使った件かを照らし合わせられたか. 偽なら
          left_out の learned が 0 でも, 学習に使った件が混ざりうる
        - no_denominator: 指標ごとの, 分母が 0 で分子だけがあるので values
          を None にした件の数 (正解の区間が無い音声に区間を付けた件など)

    Raises
    ----------
    ValueError
        測れない指標か推論パッケージの場合, 正解の列が無いか予測と書き方が
        合わない場合, 識別子が空か重なる場合, 行の対応を決められない場合
    """
    # 指標の確認
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    names = checked_metrics(metrics, measurable_metrics(bundle), positive)

    # 評価のデータの並びと, 推論パッケージが予測する行の対応
    loaded = load_source(bundle, source, options)
    rows = evaluation_rows(source, options, loaded)
    keys = item_keys(rows, id_column, group_column, time_column)
    places = file_places(loaded, rows.frame) if (
        isinstance(source, (str, Path))
    ) else np.arange(len(rows.frame))
    data, places = shaped_places(bundle, loaded, places, len(rows.frame))

    # 予測を正解と比べる
    table = predict(bundle, data, batch_size=batch_size, device=device)
    counts = truth_counts(bundle, data, table, target) if (
        bundle.form in TRUTH_METRICS
    ) else column_counts(bundle, rows, data, places, table, names, target,
                         positive)
    result = gathered(rows, keys, counts)

    return result


def chance_table(answers: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    クラスごとの確率の表を, クラスの名前と確率の配列にする関数

    Parameters
    ----------
    answers: pd.DataFrame
        列がクラス, 行が件の確率の表

    Returns
    ----------
    found: tuple[np.ndarray, np.ndarray]
        クラスの名前と, (件数, クラスの数) の確率 (空の値のある行は全て
        NaN)

    Raises
    ----------
    ValueError
        列が無いか重なる場合と, 確率でない値がある場合
    """
    classes = label_names(answers.columns)
    if not len(classes) or len(set(classes)) != len(classes):
        raise ValueError(
            "確率の表は、クラスごとに 1 つずつの列にしてください。"
        )
    chance = np.column_stack([
        number_values(answers.iloc[:, place], f"確率の列 {name}")
        for place, name in enumerate(classes)
    ])
    chance[np.isnan(chance).any(axis=1)] = np.nan
    known = chance[~np.isnan(chance).any(axis=1)]
    if (known < 0).any() or (np.abs(known.sum(axis=1) - 1) > 1e-3).any():
        raise ValueError(
            "確率の表は、行ごとの和が 1 になる 0 以上の数にしてください。"
        )

    return classes, chance


def class_answers(
    names: list[str], truth: np.ndarray, answers: Any, positive: Any
) -> tuple[np.ndarray, dict]:
    """
    クラスの答えを正解と比べる関数

    Parameters
    ----------
    names: list[str]
        指標の名前
    truth: np.ndarray
        正解のクラスの名前 (空の値は None)
    answers: Any
        クラスの値の並びか, クラスごとの確率の表
    positive: Any
        陽性のクラス

    Returns
    ----------
    found: tuple[np.ndarray, dict]
        行ごとの答えがあるかと, 答えも正解もある件の pairs

    Raises
    ----------
    ValueError
        loss を測るのに確率が無い場合と, 正解と書き方が合わない場合
    """
    # 確率の表は, 最も大きいクラスを答えにする
    chance = None
    if isinstance(answers, pd.DataFrame):
        classes, table = chance_table(answers)
        ok = ~np.isnan(table).any(axis=1)
        guess = np.full(len(table), None, dtype=object)
        guess[ok] = classes[table[ok].argmax(axis=1)]
        codes = pd.Index(classes).get_indexer(truth)
        chance = np.where(
            codes >= 0, table[np.arange(len(table)), codes], 0.0
        )
    elif "loss" in names:
        raise ValueError(
            "loss を測るには、答えをクラスごとの確率の表で渡してください。"
            "答えがクラスだけなら accuracy を選んでください。"
        )
    else:
        guess = label_names(answers)
        classes = guess
        ok = np.array([name is not None for name in guess], dtype=bool)
    has = np.array([name is not None for name in truth], dtype=bool)
    known = [name for name in dict.fromkeys([*truth, *classes])
             if name is not None]
    if has.any():
        require_known(classes, list(dict.fromkeys(truth[has])), "答えの値",
                      "正解の値")
    chosen = positive_name(names, positive, known)
    kept = ok & has
    pairs = class_pairs(
        names, truth[kept], guess[kept],
        None if chance is None else chance[kept], chosen
    )
    found = (ok, pairs)

    return found


def answer_values(
    frame: pd.DataFrame, answers: Any, target: str
) -> Union[pd.Series, pd.DataFrame]:
    """
    渡された答えを, 評価のデータの行と同じ並びの値にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        評価のデータの表
    answers: Any
        measure_answers の answers
    target: str
        正解の列

    Returns
    ----------
    values: Union[pd.Series, pd.DataFrame]
        行ごとの答えか, 確率の表 (行の名前は 0 からの位置)

    Raises
    ----------
    ValueError
        列が無いか, 行の数が違う場合
    """
    # 列の名前か, 今のやり方の決まり
    if isinstance(answers, str):
        values = needed_column(frame, answers, "答え")
        return values
    if isinstance(answers, dict):
        values = current_from_baseline(frame, answers, target)
        return values

    # 行と同じ数の並びか表
    if len(answers) != len(frame):
        raise ValueError(
            f"答えの数 ({len(answers):,}) が、評価のデータの行の数 "
            f"({len(frame):,}) と違います。"
        )
    values = answers.reset_index(drop=True) if (
        isinstance(answers, pd.DataFrame)
    ) else pd.Series(list(answers), dtype=object)

    return values


def measure_answers(
    source: Union[str, Path, pd.DataFrame, Data], answers: Any,
    metrics: Union[str, Sequence[str]], target: str,
    options: Optional[dict] = None,
    id_column: Union[str, Sequence[str], None] = None,
    group_column: Optional[str] = None, time_column: Optional[str] = None,
    positive: Any = None
) -> dict:
    """
    今のやり方や簡単なやり方の答えを評価のデータで測り, 1 件ごとの数を
    返す関数

    識別子とデータの中身の印は measure_bundle と同じ決まりで付くので, 推論
    パッケージの結果と同じ件どうしで比べられる

    Parameters
    ----------
    source: Union[str, Path, pd.DataFrame, Data]
        評価のデータ
    answers: Any
        答え. 次のどれか
        - 答えの並び (評価のデータの行と同じ順. 場所を渡した場合は,
          ファイルに書かれた行の順)
        - 答えが入っている評価のデータの列の名前
        - 今のやり方の決まりの辞書 (current_from_baseline の baseline)
        - 列がクラスで, 値が確率の表 (分類だけ. loss を測るとき)
        空の答えは, 予測できなかった件として数える
    metrics: Union[str, Sequence[str]]
        指標の名前の並び. accuracy, loss, precision, recall か, mae, rmse
        か, cer (種類の違う指標は一緒に測れない)
    target: str
        正解の列
    options: Optional[dict] = None
        評価のデータの読み込みの設定
    id_column: Union[str, Sequence[str], None] = None
        件の識別子の列 (measure_bundle と同じ)
    group_column: Optional[str] = None
        まとまりの列
    time_column: Optional[str] = None
        件の時刻の列
    positive: Any = None
        precision と recall の陽性のクラス

    Returns
    ----------
    result: dict
        measure_bundle と同じ形. 学習に使った件は無いので, left_out の
        learned は 0 で, learned_checked は真

    Raises
    ----------
    ValueError
        測れない指標の場合, 列が無い場合, 答えの数が行の数と違う場合,
        答えと正解の書き方が合わない場合
    """
    # 指標の種類は 1 つだけ
    kinds = (CLASS_METRICS, VALUE_METRICS, TEXT_METRICS)
    names = checked_metrics(metrics, sum(kinds, ()), positive)
    kind = next(kind for kind in kinds if names[0] in kind)
    other = [name for name in names if name not in kind]
    if other:
        raise ValueError(
            f"{names[0]} と {other[0]} は答えの種類が違うので、一緒に測れ"
            "ません。別々に測ってください。"
        )

    # 評価のデータの並びと答え
    rows = evaluation_rows(source, options)
    keys = item_keys(rows, id_column, group_column, time_column)
    column = needed_column(rows.frame, target, "正解")
    values = answer_values(rows.frame, answers, target)
    if isinstance(values, pd.DataFrame) and kind != CLASS_METRICS:
        raise ValueError(
            "表で渡せる答えは、クラスごとの確率だけです。値と文は、答えの"
            "並びで渡してください。"
        )

    # 種類ごとの, 正解との比べ方
    if kind == CLASS_METRICS:
        truth = label_names(column)
        has = np.array([name is not None for name in truth], dtype=bool)
        ok, pairs = class_answers(names, truth, values, positive)
    elif kind == VALUE_METRICS:
        known = number_values(column, f"正解の列 {target}")
        guess = number_values(values, "答え")
        ok, has = ~np.isnan(guess), ~np.isnan(known)
        kept = ok & has
        pairs = value_pairs(names, known[kept][:, None],
                            guess[kept][:, None])
    else:
        ok = values.notna().to_numpy()
        has = np.array([not is_blank(value) for value in column], dtype=bool)
        kept = ok & has
        pairs = {"cer": text_errors(
            [str(value) for value in values[kept]],
            [str(value) for value in column[kept]]
        )}
    result = gathered(rows, keys, {
        "ok": ok, "has": has, "learned": np.zeros(len(ok), dtype=bool),
        "pairs": pairs,
    })

    return result
