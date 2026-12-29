"""
推論パッケージや今のやり方を, 決まった評価のデータで測る

予測を正解と比べ, 1 件ごとの分子と分母を返す所までを受け持つ. 数をまとめて
値と信頼区間にするのは ML-Quest (ml_quest.measured) で, ここで返す形は
その引数にそのまま渡せる. 後から足したモデルも同じデータで測り, 同じ件
どうしで差を数えられるように, 識別子は外す件を外す前の並びから決める
"""
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from ml_eda import Data, row_digests

from ml_inference.baseline import current_from_baseline
from ml_inference.bundle import Bundle, load_bundle
from ml_inference.class_labels import (
    check_truth_labels, class_names, label_names, matched_names, number_name,
    reads_both_ways, require_known
)
from ml_inference.evaluation import (
    EvaluationRows, evaluation_rows, is_dated, item_groups, item_ids,
    item_times, needed_column, zero_led
)
from ml_inference.learned_types import learned_marks
from ml_inference.mask_pairs import (
    mask_metrics, mask_value, overlap_counts, read_pairs
)
from ml_inference.predict import (
    OK, PREPROCESSED, copied_lines, lead_step, load_source, predict,
    refuse_rebuilt, shaped_source
)
from ml_inference.recent import (
    OTHER_FORM, PERIOD_GROUP, PLACE, Ahead, NoRecentPeriod, ahead_form,
    check_period, learned_until, period_blocks, period_of, period_series,
    series_columns, shifted_places
)
from ml_inference.scores import item_scores, text_errors
from ml_inference.shaped import COPIED, shape_steps
from ml_inference.truth import is_blank
from ml_inference.written import (
    as_words, group_key, read_times, through_loader
)

# 評価で測れる指標. 種類 (クラス, 値, 文) ごとの, 1 件ごとに分子と分母に
# 分けられるもの (名前は ML-Quest の指標の名前. precision と recall は
# ML-Quest の一覧に無いので, その他の指標として書く名前). 画像の領域の指標は
# mask_pairs.py
CLASS_METRICS = ("accuracy", "loss", "precision", "recall")
VALUE_METRICS = ("mae", "rmse")
TEXT_METRICS = ("cer",)

# 出力の形ごとの, 測れる指標
FORM_METRICS = {
    "class": CLASS_METRICS, "value": VALUE_METRICS,
    "distribution": VALUE_METRICS, "position": VALUE_METRICS,
    "text": TEXT_METRICS,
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
    "bleu": ("cer",), "chrf": ("cer",), "miou": ("iou",), "map": (),
    "fid": (), "column_distance": (), "silhouette": (), "qini": (),
}

# 正解を, モデルの見る長さや音の細かさにそろえてから比べる指標. そろえ方を
# モデルに依らずに決めないと公平に比べられないので, まだ測らない
LATER_METRICS = ("segment_error", "si_sdr")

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
        if name in WHOLE_METRICS:
            reason = (
                f"{name} は全ての件をまとめて求める指標で、1 件ごとの数に分け"
                "られないので、評価では測れません。"
            )
        elif name in LATER_METRICS:
            reason = f"{name} は、まだ評価で測れません。"
        else:
            reason = f"この評価では {name} を測れません。"
        instead = [other for other in WHOLE_METRICS.get(name, ())
                   if other in choices] or list(choices)
        raise ValueError(
            f"{reason}代わりに {'、'.join(instead)} を選んでください。"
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
    # 画像の領域
    if bundle.from_items and bundle.form == "mask":
        choices = mask_metrics(bundle)
        return choices

    # 1 件に 1 つの正解がある, データセットから作った推論パッケージだけ
    special = (
        bundle.from_rank or bundle.from_search or bundle.from_group
        or bundle.from_anomaly or bundle.from_uplift or bundle.from_price
        or bundle.from_demand or bundle.from_items or bundle.from_ready
        or bundle.from_noise or bundle.from_points or bundle.from_takes
        or bundle.from_tables or bundle.from_language
    )
    if special or bundle.form not in FORM_METRICS:
        raise ValueError(
            "この種類の推論パッケージは、まだ評価で測れません。測れるのは、"
            "クラス、値、文、画像の領域を予測する推論パッケージです。"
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


def timed_source(
    bundle: Bundle, loaded: Data, places: np.ndarray, options: dict
) -> tuple[Data, np.ndarray]:
    """
    時系列の推論パッケージに渡す行を, 学習のときと同じく時刻の順にする関数

    場所を渡すと読み込みが並べ替えるが, 表は渡した順のままなので, 行の順で
    値をずらす手順 (lag) が違う行の値を使ってしまう

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    loaded: Data
        表を整える前のデータ
    places: np.ndarray
        loaded の行ごとの, 評価のデータの行の位置
    options: dict
        評価のデータの読み込みの設定

    Returns
    ----------
    timed: tuple[Data, np.ndarray]
        時刻の順のデータと, その行ごとの評価のデータの行の位置

    Raises
    ----------
    ValueError
        行の順で値をずらすのに, 時刻の列が分からない場合
    """
    # 読み込みが並べ替えたものと, 時刻の順で学習していないものはそのまま
    if bundle.kind != "timeseries" or "time" in loaded.roles or (
        loaded.source.get(PREPROCESSED) is True
    ):
        return loaded, places

    # 選んだ時刻の列, 読み込みの推定, 1 つだけの日時の列の順に探す
    frame = loaded.frame
    recorded = bundle.dataset.info.get("source") or {}
    merged = {**(recorded.get("options") or {}), **options}
    name = merged.get("time_column")
    if name not in frame.columns:
        dated = [other for other in frame.columns if is_dated(frame[other])]
        name = through_loader(frame, {}).roles.get("time") if dated else None
        if name is None and len(dated) == 1:
            name = dated[0]
    if name is not None:
        order = read_times(frame[name]).sort_values(
            kind="stable"
        ).index.to_numpy()
        timed = replace(
            loaded, frame=frame.iloc[order].reset_index(drop=True)
        )
        return timed, places[order]
    if any(spec["op"] == "lag" and not spec.get("time")
           for spec in bundle.dataset.recipe.get("steps", [])):
        raise ValueError(
            "この推論パッケージは前の行の値を使って予測しますが、評価のデータ"
            "の時刻の列が分からないので、行を時刻の順に並べられません。時刻の"
            "列 (options の time_column) を選んでください。"
        )

    return loaded, places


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
        時刻でずらしていないか, 複数の期を予測する推論パッケージの場合と,
        同じ系列に同じ時刻の行がある場合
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

    targets = shifted_places(bundle, data, places)[:, 0]

    return targets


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
        same = [other for other in classes
                if number_name(other) == number_name(name) is not None]
        name = same[0] if len(same) == 1 else name
    if name not in classes:
        raise ValueError(
            f"陽性のクラス {name} がありません。{'、'.join(classes[:5])}"
            f"{' など' if len(classes) > 5 else ''}から選んでください。"
        )

    return name


def truth_column(
    bundle: Bundle, rows: EvaluationRows, name: str, split: bool
) -> pd.Series:
    """
    評価のデータに書いてある正解の値を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    rows: EvaluationRows
        評価のデータ
    name: str
        正解の列
    split: bool
        書き出した分割か

    Returns
    ----------
    values: pd.Series
        書いてある値. 書き出した分割は前処理の後の値なので, クラスの番号は
        前処理の前の名前に戻す

    Raises
    ----------
    ValueError
        列が無い場合
    """
    if name not in rows.frame.columns and bundle.form == "class":
        # 画像と音声は, クラスのフォルダに分けるほうが表を書くより易しい
        way = "を入れた列を足して" if rows.unit == "行" else (
            "のフォルダに分けて置いて"
        )
        raise ValueError(
            f"評価のデータに正解の列 {name} がありません。この推論パッケージは "
            f"{'、'.join(class_names(bundle)[:5])} のどれかを答えるので、"
            f"同じ名前{way}ください。"
        )
    values = needed_column(rows, name, "正解")
    if split and bundle.form == "class":
        known = dict(zip(bundle.classes, class_names(bundle)))
        values = pd.Series(
            [known.get(label) for label in label_names(values)], dtype=object
        )

    return values


def text_counts(
    truth: pd.Series, guess: list[str], typed: bool
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    文の指標の, 1 件ごとの分子と分母を求める関数

    Parameters
    ----------
    truth: pd.Series
        正解の文
    guess: list[str]
        予測した文
    typed: bool
        正解が数として渡されたか

    Returns
    ----------
    pairs: dict[str, tuple[np.ndarray, np.ndarray]]
        cer の分子 (誤った文字の数) と分母 (正解の文字の数)

    Raises
    ----------
    ValueError
        正解が数になっていて, 先頭の 0 が落ちたかを決められない場合
    """
    if typed and any(map(zero_led, guess)):
        raise ValueError(
            "正解の列が数として読まれているので、0 で始まる答えと比べられま"
            "せん。正解の列を文字のまま持つ表か、CSV のファイルを渡して"
            "ください。"
        )
    pairs = {"cer": text_errors(guess, list(truth))}

    return pairs


def bundle_counts(
    bundle: Bundle, rows: EvaluationRows, data: Data, places: np.ndarray,
    table: pd.DataFrame, names: list[str], target: Optional[str],
    positive: Any, same: bool
) -> dict:
    """
    推論パッケージの予測を正解と比べ, 件ごとの状態と数を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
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
    same: bool
        学習のデータと同じ形式のファイルか

    Returns
    ----------
    counts: dict
        評価のデータの行ごとの真偽値 ok (予測できたか), has (正解が
        あるか), learned (学習に使った件か), copied (重複とみなされて別の
        行の値で予測した件か) と, checked (照らし合わせられたか), 比べる
        件だけの pairs (指標の名前から分子と分母), unknown (答えに無い
        クラスが正解だった件の名前), split_target (正解か陽性のクラスが
        分ける前の値とも読めるか)

    Raises
    ----------
    ValueError
        正解の列が無いか, 正解と予測の書き方が合わない場合
    """
    # 正解のある行から, それを予測した行を引く
    count = len(rows.frame)
    aims = target_places(bundle, data, places)
    inside = aims >= 0
    lines = np.full(count, -1, dtype=np.int64)
    lines[aims[inside]] = np.flatnonzero(inside)
    ok = (lines >= 0) & (table["status"] == OK).to_numpy()[lines]

    # 学習に使った件 (埋めた行には書かれた文字が無い)
    texts = rows.texts.reindex(places).reset_index(drop=True)
    marks, checked, _ = learned_marks(bundle, data, table, texts, same)
    learned = (lines >= 0) & marks[lines]
    copied = (lines >= 0) & copied_lines(bundle, data)[lines]
    counts = {"ok": ok, "learned": learned, "copied": copied,
              "checked": checked, "unknown": [], "split_target": False}

    # 正解は評価のデータに書いてある値. 予測を同じ書き方と単位にして比べる
    targets = bundle.targets if target is None else [target]
    if not targets or not set(targets) <= set(bundle.targets):
        raise ValueError(
            f"{target} は、この推論パッケージの目的変数ではありません。正解の"
            f"列は {'、'.join(bundle.targets)} から選んでください。評価の"
            "データで名前が違う場合は、列の名前をそろえてください。"
        )
    split = data.source.get(PREPROCESSED) is True
    columns = [truth_column(bundle, rows, name, split) for name in targets]
    if bundle.form == "class":
        classes = class_names(bundle)
        truth = matched_names(columns[0], classes)
        if not split:
            check_truth_labels(bundle, rows.frame[targets[0]], truth, classes)
        require_known(truth, classes, f"正解の列 {targets[0]} の値",
                      "推論パッケージのクラス")
        chosen = positive_name(names, positive, classes)

        # 書き出した分割の正解は分けた後の値と決まっているので, どちらとも
        # 読めるのは陽性のクラスだけ
        doubt = rows.frame[targets[0]] if not split else pd.Series(
            [] if chosen is None else [chosen], dtype=object
        )
        counts["split_target"] = reads_both_ways(
            bundle, doubt, truth if not split else doubt.to_numpy(), classes
        )
        has = np.array([name is not None for name in truth], dtype=bool)
        kept = ok & has & ~learned
        part = table.iloc[lines[kept]]
        codes = pd.Index(classes).get_indexer(truth[kept])
        chance = part[[f"p:{name}" for name in bundle.classes]].to_numpy(
            dtype=np.float64
        )
        chance = np.where(
            codes >= 0, chance[np.arange(len(part)), codes], 0.0
        )
        renamed = dict(zip(bundle.classes, classes))
        guess = np.array([renamed[name] for name in part["prediction"]],
                         dtype=object)
        counts["pairs"] = class_pairs(names, truth[kept], guess, chance,
                                      chosen)
        counts["unknown"] = truth[kept][codes < 0].tolist()
    elif bundle.form == "text":
        words = rows.words(targets[0])
        has = words.notna().to_numpy()
        kept = ok & has & ~learned

        # 予測の文は欠損だけを空の文にし, 空白は残す
        guess = ["" if is_blank(value) and not isinstance(value, str)
                 else str(value)
                 for value in table["prediction"].iloc[lines[kept]]]
        counts["pairs"] = text_counts(
            words[kept], guess, rows.lost_zeros(targets[0])
        )
    else:
        truth = np.column_stack([
            number_values(values, f"正解の列 {name}")
            for values, name in zip(columns, targets)
        ])
        has = ~np.isnan(truth).any(axis=1)
        kept = ok & has & ~learned
        many = [f"prediction:{name}" for name in targets]
        found = many if many[0] in table.columns else ["prediction"]
        guess = table[found].iloc[lines[kept]].to_numpy(dtype=np.float64)
        counts["pairs"] = value_pairs(names, truth[kept], guess)
    counts["has"] = has

    return counts


def ahead_truth(
    bundle: Bundle, form: Ahead, rows: EvaluationRows, data: Data,
    places: np.ndarray
) -> np.ndarray:
    """
    予測の行ごとの, 先の期の正解の値を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    form: Ahead
        何期先の何を予測するか
    rows: EvaluationRows
        評価のデータ
    data: Data
        予測するデータ
    places: np.ndarray
        data の行ごとの, 評価のデータの行の位置

    Returns
    ----------
    truth: np.ndarray
        (data の行の数, 予測の数) の正解 (先の行が無いか, 値が空なら NaN)
    """
    aims = shifted_places(bundle, data, places)
    parts = []
    for name in form.targets:
        values = number_values(
            truth_column(bundle, rows, name, False), f"正解の列 {name}"
        )
        parts.append(np.where(aims >= 0, values[aims], np.nan))
    truth = np.hstack(parts)

    return truth


@dataclass(frozen=True)
class PeriodRows:
    """
    学習に使った時期より後で, 期間の最後までに予測を出した行

    Attributes
    ----------
    form: Ahead
        何期先の何を予測するか (正解の列は, 測るもの)
    until: pd.Timestamp
        学習に使った最後の正解の時刻
    lines: np.ndarray
        予測するデータの中の行の位置 (評価のデータに書かれた順)
    marks: list[dict]
        行ごとの groups と at (期間に入らない行の groups は空)
    inside: np.ndarray
        行ごとの, 期間に入るか. 入らないのは, 期間の始まりより前の行
    truth: np.ndarray
        (行の数, 予測の数) の正解 (分からなければ NaN)
    series: np.ndarray
        行ごとの, 系列の番号 (0 から)
    """
    form: Ahead
    until: pd.Timestamp
    lines: np.ndarray
    marks: list[dict]
    inside: np.ndarray
    truth: np.ndarray
    series: np.ndarray


def period_rows(
    bundle: Bundle, rows: EvaluationRows, data: Data, places: np.ndarray,
    target: Optional[str], same: bool, period: dict
) -> PeriodRows:
    """
    学習に使った時期より後に予測を出した行と, その予測の正解を返す関数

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
    target: Optional[str]
        正解の列 (None なら予測する全ての列)
    same: bool
        学習のデータと同じ形式のファイルか
    period: dict
        recent_period の値

    Returns
    ----------
    found: PeriodRows
        期間の中の行と, 学習に使った時期の後だが期間の始まりより前の行

    Raises
    ----------
    ValueError
        期間を使えない場合と, 正解の列が無いか目的変数でない場合
    """
    # 期間に, この推論パッケージが学習に使った時期が入らないことの確認
    form = ahead_form(bundle)
    texts = rows.texts.reindex(places).reset_index(drop=True)
    until = learned_until(bundle, form, data, texts, same)
    check_period(period, form, until, rows.version)
    if target is not None and target not in form.targets:
        raise ValueError(
            f"{target} は、この推論パッケージの目的変数ではありません。正解の"
            f"列は {'、'.join(form.targets)} から選んでください。"
        )

    # 学習に使った時期の行は, 前の期の値として予測に使うだけで, 数えなかった件
    # にも入れない
    times = read_times(data.frame[form.time].reset_index(drop=True))
    unused = (times > until) & (times <= pd.Timestamp(period["end"]))
    lines = np.flatnonzero(unused.to_numpy())
    lines = lines[np.argsort(places[lines])]
    blocks = period_blocks(period, times.iloc[lines])
    marks = [
        {"groups": {} if block is None else {PERIOD_GROUP: block},
         "at": time.isoformat()}
        for block, time in zip(blocks, times.iloc[lines])
    ]
    if target is not None:
        form = replace(form, targets=(target,))
    columns = series_columns(lead_step(bundle))
    part = data.frame.iloc[lines]
    found = PeriodRows(
        form=form, until=until, lines=lines, marks=marks,
        inside=np.array([block is not None for block in blocks], dtype=bool),
        truth=ahead_truth(bundle, form, rows, data, places)[lines],
        series=part.groupby(columns, dropna=False, sort=False).ngroup(
        ).to_numpy() if columns else np.zeros(len(lines), dtype=np.int64)
    )

    return found


def counted_part(counts: dict, chosen: np.ndarray) -> dict:
    """
    行ごとの状態と数を, 選んだ行だけにする関数

    Parameters
    ----------
    counts: dict
        bundle_counts と同じ形の数
    chosen: np.ndarray
        行ごとの, 残すか

    Returns
    ----------
    part: dict
        同じ形の数
    """
    kept = counts["ok"] & counts["has"] & ~counts["learned"]
    part = {
        **counts,
        **{name: counts[name][chosen]
           for name in ("ok", "has", "learned", "copied") if name in counts},
        "pairs": {name: tuple(np.asarray(one)[chosen[kept]] for one in pair)
                  for name, pair in counts["pairs"].items()},
    }

    return part


def period_result(
    rows: EvaluationRows, keys: list[dict], found: PeriodRows, counts: dict
) -> dict:
    """
    期間の中の件と数を, 測った結果の形にまとめる関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    keys: list[dict]
        found の行ごとの id, groups, at
    found: PeriodRows
        学習に使った時期より後に予測を出した行
    counts: dict
        found の行ごとの, bundle_counts と同じ形の数

    Returns
    ----------
    result: dict
        measure_bundle の結果 (recut も入る)
    """
    parts = [
        gathered(rows, [key for key, one in zip(keys, chosen) if one],
                 counted_part(counts, chosen))
        for chosen in (found.inside, ~found.inside)
    ]

    # 時刻ごとの, 数えなかった行の数と, 正解の分かる系列
    table = pd.DataFrame({
        "at": [mark["at"] for mark in found.marks],
        "failed": ~counts["ok"], "unlabeled": counts["ok"] & ~counts["has"],
        "series": np.where(counts["has"], found.series, -1),
    })
    times = [
        {"at": at, "failed": int(part["failed"].sum()),
         "unlabeled": int(part["unlabeled"].sum()),
         "series": sorted({int(one) for one in part["series"] if one >= 0})}
        for at, part in table.groupby("at", sort=True)
    ]
    result = {**parts[0],
              "recut": {"items": parts[1]["items"], "times": times}}

    return result


def period_counts(
    bundle: Bundle, rows: EvaluationRows, data: Data, places: np.ndarray,
    table: pd.DataFrame, names: list[str], target: Optional[str],
    same: bool, period: dict
) -> tuple[PeriodRows, dict]:
    """
    学習に使った時期より後に出した予測だけを正解と比べ, 件ごとの状態と数を
    返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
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
        正解の列 (None なら予測する全ての列)
    same: bool
        学習のデータと同じ形式のファイルか
    period: dict
        recent_period の値

    Returns
    ----------
    counted: tuple[PeriodRows, dict]
        予測を出した行と, その行ごとの, bundle_counts と同じ形の数

    Raises
    ----------
    ValueError
        期間を使えない場合と, 正解の列が無いか目的変数でない場合
    """
    found = period_rows(bundle, rows, data, places, target, same, period)
    form, lines, truth = found.form, found.lines, found.truth

    # 1 つの行から予測した全ての期を, 1 件にまとめて比べる
    heads = bundle.targets if form.mode == "range" else form.targets
    many = [f"prediction:{name}" for name in heads]
    part = table.iloc[lines]
    ok = (part["status"] == OK).to_numpy()
    has = ~np.isnan(truth).any(axis=1)
    kept = ok & has
    guess = part[many if many[0] in part.columns else ["prediction"]][
        kept
    ].to_numpy(dtype=np.float64)
    counts = {
        "ok": ok, "has": has, "learned": np.zeros(len(lines), dtype=bool),
        "copied": copied_lines(bundle, data)[lines], "checked": True,
        "unknown": [], "pairs": value_pairs(names, truth[kept], guess),
    }

    return found, counts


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
        bundle_counts の結果

    Returns
    ----------
    result: dict
        measure_bundle の結果
    """
    # 数えなかった理由は, 予測できない, 正解が無い, 学習に使ったの順に 1 つ
    ok, has, learned = counts["ok"], counts["has"], counts["learned"]
    kept = ok & has & ~learned
    left_out = {
        "failed": int((~ok).sum()), "unlabeled": int((ok & ~has).sum()),
        "learned": int((ok & has & learned).sum()),
    }
    items = [
        {**keys[place], "values": {
            name: [float(tops[order]), float(unders[order])]
            for name, (tops, unders) in counts["pairs"].items()
        }}
        for order, place in enumerate(np.flatnonzero(kept))
    ]
    unknown = counts["unknown"]
    result = {
        "items": items, "left_out": left_out, "unit": rows.unit,
        "data_version": rows.version, "learned_checked": counts["checked"],
        "unknown_classes": None if unknown is None else dict(
            Counter(unknown).most_common()
        ),
        "split_target": counts.get("split_target", False),
    }

    # 数えた件のうち, 別の行の値で予測した件 (infer と同じく, 無ければ入れ
    # ない)
    if "copied" in counts and (kept & counts["copied"]).any():
        result[COPIED] = int((kept & counts["copied"]).sum())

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
            item_ids(rows, id_column), item_groups(rows, group_column),
            item_times(rows, time_column)
        )
    ]

    return keys


def evaluation_input(
    bundle: Bundle, source: Any, options: Optional[dict]
) -> tuple[EvaluationRows, Data, np.ndarray, bool]:
    """
    評価のデータと, 推論パッケージが予測する行の対応を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    source: Any
        measure_bundle の source
    options: Optional[dict]
        評価のデータの読み込みの設定

    Returns
    ----------
    found: tuple[EvaluationRows, Data, np.ndarray, bool]
        書かれた順の評価のデータ, 予測するデータ, 予測するデータの行ごとの,
        評価のデータの行の位置, 学習のデータと同じ形式のファイルか

    Raises
    ----------
    ValueError
        行の対応か時刻の順を決められない場合
    """
    loaded = load_source(bundle, source, options)
    rows = evaluation_rows(source, options, loaded)
    places = file_places(loaded, rows.frame) if (
        isinstance(source, (str, Path))
    ) else np.arange(len(rows.frame))
    loaded = as_words(bundle, loaded, rows.texts.reindex(places).reset_index(
        drop=True
    ))
    loaded, places = timed_source(bundle, loaded, places, options or {})
    data, places = shaped_places(bundle, loaded, places, len(rows.frame))
    recorded = bundle.dataset.info.get("source") or {}
    same = recorded.get("loader") is not None and (
        loaded.source.get("loader") == recorded["loader"]
    )

    return rows, data, places, same


def recent_period(
    bundles: Sequence[Union[str, Path, Bundle]],
    source: Union[str, Path, pd.DataFrame, Data],
    options: Optional[dict] = None
) -> dict:
    """
    どの推論パッケージも学習に使っていない, いちばん新しい期間を選ぶ関数

    時刻の順に分けて学習し, 何期か先の数を予測する推論パッケージどうしを,
    評価に使う行を前もって取り分けずに比べるときに使う. 値を measure_bundle
    の period に渡すと, その期間に出した予測だけを測る. 新しい行の増えた
    データを渡すと期間も新しいほうへ動くので, 比べる推論パッケージは毎回,
    同じデータと同じ期間で測り直す

    Parameters
    ----------
    bundles: Sequence[Union[str, Path, Bundle]]
        比べる推論パッケージかそのディレクトリの並び
    source: Union[str, Path, pd.DataFrame, Data]
        評価のデータ. 学習に使った行も, 取り除かずに渡す (いつまでのデータで
        学習したかを探すためと, 前の期の値として予測に使うため)
    options: Optional[dict] = None
        評価のデータの読み込みの設定 (推論パッケージの設定に上書きする)

    Returns
    ----------
    period: dict
        - start, end: 測る予測を出した, 最初と最後の時刻 (ISO 8601 の文字.
          予測した全ての期の正解が分かるものの中から)
        - blocks, days: まとまりの数と, 1 つのまとまりの日数. 日数は, 予測
          する最も先の期までの長さを, 1 日以上なら 1 週間の倍数に, 1 日に
          満たなければ 1 日に切り上げたもの
        - narrow: 信頼区間が実際より狭めに出やすいか. 予測する先が 1 日に
          満たないと真. 外れ方が何日も続くと, 1 日ごとのまとまりどうしも
          似るため
        - learned_until: 推論パッケージごとの, 学習に使った最後の正解の時刻.
          この後に出した予測だけが期間に入る
        - series: 期間の中の系列 (店など) の, 列の名前 (columns) と数 (count)
        - horizon, mode, freq, targets: 何期先の何を予測するか (mode は,
          horizon 期先だけなら point, 1 期先からの全てなら range)
        - data_version: 評価のデータの中身の印 (measure_bundle と同じ)

    Raises
    ----------
    NoRecentPeriod
        期間を選べない場合. 1 つの推論パッケージの理由なら, その位置が place
        に入る
        - 時刻の順に分けて学習し, 時刻の列で数えた先の数を予測するもので
          ない
        - 学習に使った最後の時刻が分からない (学習に使った行の記録が無いか,
          記録のいちばん新しい行がデータに見つからない)
        - 同じ系列に同じ時刻の行があり, どの正解を予測したかが決まらない
        - 先へずらした後の目的変数の値で, 行を絞って学習している
        - 推論パッケージによって, 予測する列か先の期が違う
        - 学習に使っていない期間が, 1 つのまとまりに足りない
    ValueError
        推論パッケージを渡していない場合と, データを読めない場合
    """
    loaded = [bundle if isinstance(bundle, Bundle) else load_bundle(bundle)
              for bundle in bundles]
    if not loaded:
        raise ValueError("比べる推論パッケージを 1 つ以上渡してください。")

    # 同じ期を予測する推論パッケージどうしだけ
    forms = []
    for place, bundle in enumerate(loaded):
        try:
            forms.append(ahead_form(bundle))
        except NoRecentPeriod as error:
            raise NoRecentPeriod(str(error), place) from error
    if any(form.record() != forms[0].record() for form in forms):
        raise NoRecentPeriod(OTHER_FORM)

    # 推論パッケージごとの, 学習に使った最後の時刻と, 正解の分かる予測を
    # 出した時刻
    ends, origins = [], []
    for place, (bundle, form) in enumerate(zip(loaded, forms)):
        rows, data, places, same = evaluation_input(bundle, source, options)
        texts = rows.texts.reindex(places).reset_index(drop=True)
        try:
            ends.append(learned_until(bundle, form, data, texts, same))
            truth = ahead_truth(bundle, form, rows, data, places)
        except NoRecentPeriod as error:
            raise NoRecentPeriod(str(error), place) from error
        times = read_times(data.frame[form.time].reset_index(drop=True))
        times = times.where(~np.isnan(truth).any(axis=1))
        origins.append(times)

    # 全ての推論パッケージの, 学習に使った最後の時刻より後
    period = period_of(forms[0], ends, origins)
    period["series"] = period_series(
        period, lead_step(loaded[-1]), data.frame, times
    )
    period["data_version"] = rows.version

    return period


def measure_masks(
    bundle: Bundle, source: Any, names: list[str], options: Optional[dict],
    columns: dict, positive: Any, batch_size: int, device: str
) -> dict:
    """
    画像の領域を予測する推論パッケージを, 画像と領域の組で測る関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    source: Any
        画像と領域のフォルダの場所
    names: list[str]
        指標の名前
    options: Optional[dict]
        組の読み込みの設定
    columns: dict
        item_keys に渡す, 識別子とまとまりと時刻の列
    positive: Any
        IoU を測るクラス
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    result: dict
        measure_bundle の結果

    Raises
    ----------
    ValueError
        クラスを選べない場合と, 画像と領域を組にできない場合
    """
    value = mask_value(bundle, positive)
    pairs = read_pairs(bundle, source, options)
    keys = item_keys(pairs.rows, **columns)
    counts, unknown = overlap_counts(
        bundle, pairs, value, names, batch_size, device
    )
    result = {**gathered(pairs.rows, keys, counts), "unknown_values": unknown}

    return result


def measure_bundle(
    bundle: Union[str, Path, Bundle],
    source: Union[str, Path, pd.DataFrame, Data, dict],
    metrics: Union[str, Sequence[str]], options: Optional[dict] = None,
    target: Optional[str] = None,
    id_column: Union[str, Sequence[str], None] = None,
    group_column: Optional[str] = None, time_column: Optional[str] = None,
    positive: Any = None, batch_size: int = 256, device: str = "cpu",
    period: Optional[dict] = None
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
        評価のデータ. infer の source と同じものを渡せる. 画像の領域を予測する
        推論パッケージは, 画像の images と領域の masks を並べて置いたフォルダ
        (中の images の場所でもよい)
    metrics: Union[str, Sequence[str]]
        指標の名前の並び. 分類は accuracy, loss (cross-entropy),
        precision, recall, 値は mae, rmse, 文は cer, 画像の領域は iou.
        iou は, 1 件の分子が重なりの画素数, 分母が和の画素数 (予測にも正解にも
        無い画像は両方 0). 背景 (値 0) と, 推論パッケージの答えに無い値の
        画素は数えない. miou は, 背景のほかのクラスが 1 つで iou と同じ値に
        なるときだけ選べる
    options: Optional[dict] = None
        評価のデータの読み込みの設定 (推論パッケージの設定に上書きする).
        画像の領域では masks (領域のフォルダが images の隣に無いときの
        場所), mask_suffix (領域の名前の終わりに付く文字), groups (画像の
        拡張子を除いた名前からまとまりへの辞書. group_column に group を選ぶ
        とき) だけ
    target: Optional[str] = None
        正解の列. 推論パッケージの目的変数の 1 つで, 省くと全ての目的変数.
        書いてある値をそのまま正解にし, 予測のほうを正解の単位や書き方に
        戻して比べる. 数を 2 つに分けて学習した推論パッケージなら, 分けた
        後の名前を入れておく. 画像の領域では省く (領域のファイルが正解)
    id_column: Union[str, Sequence[str], None] = None
        件の識別子の列 (複数なら値をつなぐ). 省くと評価のデータの中の位置
        (0 から). 時刻の順に並べ替えて読む推論パッケージでも, ファイルに
        書かれた順で数える. 画像の領域では画像の名前の順で, id を選ぶと
        画像の名前になる
    group_column: Optional[str] = None
        まとまり (同じ人の行など) の列
    time_column: Optional[str] = None
        件の時刻の列
    positive: Any = None
        precision と recall の陽性のクラス. 陽性と予測した件は, 予測した
        クラスが陽性の件 (結論のしきい値は使わない). iou では, 測るクラスの
        名前か領域の値 (背景のほかのクラスが 1 つなら省ける)
    batch_size: int = 256
        1 回に渡す件数
    device: str = "cpu"
        使うデバイス
    period: Optional[dict] = None
        recent_period の値. 渡すと, その期間に出した予測だけを測る (値を予測
        する推論パッケージだけ). 1 件は予測を出した 1 行で, 1 期先から N 期
        先の全てを予測する推論パッケージなら, 分子は N 期の誤差の和, 分母は
        N. 識別子は予測を出した行のもの, at は予測を出した時刻, groups は
        期間を区切ったまとまりになるので, group_column は選べない

    Returns
    ----------
    result: dict
        items, left_out, unit, data_version は ml_quest.measured の同じ
        名前の引数に渡せる
        - items: 1 件ごとの id, groups, at, values (指標の名前から
          [分子, 分母]. rmse の分子は 2 乗誤差). 数えた件だけ
        - left_out: 数えなかった件の数. failed (予測できなかった件),
          unlabeled (正解の無い件), learned (学習に使った件). period を
          渡すと, 期間の外の行は入れない
        - unit: 数えた単位の名前 (表は行, 画像と音声は件)
        - data_version: 評価のデータの中身の印. 置き場所やファイルの形式を
          変えても同じで, 値か行の順が変わると変わる
        - learned_checked: 学習に使った件かを照らし合わせられたか. 偽なら
          left_out の learned が 0 でも, 学習に使った件が混ざりうる (指紋の
          無い推論パッケージと, 日付の書き方や番号の先頭の 0 が分からず,
          学習のときの値に戻せない場合)
        - unknown_classes: 推論パッケージの答えに無いクラスが正解だった件の
          数 (正解の名前から件数への辞書). 外れとして数えている. 学習に無い
          クラスのほか, No と「no 」のような書き方の違いもここに出る
        - split_target: 正解を, 条件で 2 つに分けた後の値として読んだことを
          知らせるか. 目的変数を「0 なら 1」のように分けて学習した推論
          パッケージで, 渡された正解が分ける前の値とも分けた後の値とも読め,
          どちらと読むかで結果が変わるなら真. 分ける前の値を渡していたら,
          正解の列を分けた後の値に直して測り直す. 書き出した分割の正解は
          分けた後の値と決まっているので, 陽性のクラスがどちらとも読めるとき
          だけ真. 分ける前の値で選んでいたら, 分けた後の値で選び直す
        - copied_rows: items のうち, 前処理が重複とみなし, 自分と違う行の
          値で予測した件の数. 推論でも同じ予測が返るので, 外さずに測る. 自分
          の正解と合わずに誤差が大きく見えることがある (無いか, ML-EDA が
          古くて数えられなければキーを入れない)
        - unknown_values: 画像の領域だけの, 推論パッケージの答えに無い値が
          正解にある画像の数 (領域の値から画像の数への辞書). その画素は, 学習の
          段階と同じく数えていない
        - recut: period を渡したときだけの, 違う期間で測ったほかの結果と, 重なる
          期間に切りそろえるための記録. items は, 学習に使った時期の後だが期間
          の始まりより前の件 (groups は空). times は, その日も含めた時刻ごと
          の, 数えなかった行の数 (failed, unlabeled) と, 正解の分かる系列の番号
          (series)

    Raises
    ----------
    ValueError
        測れない指標か推論パッケージの場合, 正解の列が無いか予測と書き方か
        単位が合わない場合, 識別子が空か重なる場合, 行の対応か時刻の順を
        決められない場合
    NoRecentPeriod
        渡した period を, この推論パッケージに使えない場合 (学習に使った時期
        が期間に入る場合など)
    """
    # 指標の確認
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    names = checked_metrics(metrics, measurable_metrics(bundle), positive)
    if bundle.from_items:
        if period is not None:
            # 期間で測れない理由の文を返す
            ahead_form(bundle)
        if target not in (None, bundle.info["items"]["target"]):
            raise ValueError(
                f"正解の列 {target} は選べません。画像の領域の正解は、組にした"
                "領域のファイルから読みます。"
            )
        columns = {"id_column": id_column, "group_column": group_column,
                   "time_column": time_column}
        result = measure_masks(bundle, source, names, options, columns,
                               positive, batch_size, device)
        return result
    refuse_rebuilt(bundle, source, "評価")
    if period is not None and group_column is not None:
        raise ValueError(
            "期間を区切ったまとまりで数えるので、まとまりの列は選べません。"
        )

    # 評価のデータの並びと, 推論パッケージが予測する行の対応
    rows, data, places, same = evaluation_input(bundle, source, options)
    keys = item_keys(rows, id_column, group_column, time_column)

    # 予測を正解と比べる
    table = predict(bundle, data, batch_size=batch_size, device=device)
    if period is None:
        result = gathered(rows, keys, bundle_counts(
            bundle, rows, data, places, table, names, target, positive, same
        ))
    else:
        found, counts = period_counts(
            bundle, rows, data, places, table, names, target, same, period
        )
        result = period_result(rows, [
            {**keys[place], **mark}
            for place, mark in zip(places[found.lines], found.marks)
        ], found, counts)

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
    names: list[str], values: pd.Series, answers: Any, positive: Any
) -> dict:
    """
    クラスの答えを正解と比べる関数

    Parameters
    ----------
    names: list[str]
        指標の名前
    values: pd.Series
        正解の列 (書いてある値)
    answers: Any
        クラスの値の並びか, クラスごとの確率の表
    positive: Any
        陽性のクラス

    Returns
    ----------
    counts: dict
        行ごとの真偽値 ok (答えがあるか), has (正解があるか) と, 答えも正解
        もある件の pairs, unknown (確率の表に無いクラスが正解だった件の
        名前. 答えの並びでは, ありうる答えが分からないので None)

    Raises
    ----------
    ValueError
        loss を測るのに確率が無い場合と, 正解と書き方が合わない場合
    """
    # 確率の表は, 最も大きいクラスを答えにする
    if isinstance(answers, pd.DataFrame):
        classes, table = chance_table(answers)
        ok = ~np.isnan(table).any(axis=1)
        guess = np.full(len(table), None, dtype=object)
        guess[ok] = classes[table[ok].argmax(axis=1)]
    elif "loss" in names:
        raise ValueError(
            "loss を測るには、答えをクラスごとの確率の表で渡してください。"
            "答えがクラスだけなら accuracy を選んでください。"
        )
    else:
        table = None
        guess = label_names(answers)
        ok = np.array([name is not None for name in guess], dtype=bool)
        classes = np.array(list(dict.fromkeys(guess[ok])), dtype=object)

    # 正解と答えの, 数の書き方の違いだけを合わせる
    truth = matched_names(values, classes)
    has = np.array([name is not None for name in truth], dtype=bool)
    require_known(truth, classes, "正解の値", "答えの値")
    chosen = positive_name(names, positive, list(dict.fromkeys(
        [*truth[has], *classes]
    )))
    kept = ok & has
    chance, unknown = None, None
    if table is not None:
        codes = pd.Index(classes).get_indexer(truth[kept])
        chance = np.where(
            codes >= 0, table[kept][np.arange(len(codes)), codes], 0.0
        )
        unknown = truth[kept][codes < 0].tolist()
    counts = {
        "ok": ok, "has": has, "unknown": unknown,
        "pairs": class_pairs(names, truth[kept], guess[kept], chance,
                             chosen),
    }

    return counts


def answer_values(
    rows: EvaluationRows, answers: Any, target: str, words: bool
) -> Union[pd.Series, pd.DataFrame]:
    """
    渡された答えを, 評価のデータの行と同じ並びの値にする関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    answers: Any
        measure_answers の answers
    target: str
        正解の列
    words: bool
        文の答えか (列に書かれている文字のまま使う)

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
        values = needed_column(rows, answers, "答え")
        return rows.words(answers) if words else values
    if isinstance(answers, dict):
        values = current_from_baseline(rows.frame, answers, target)
        return values

    # 行と同じ数の並びか表
    if len(answers) != len(rows.frame):
        raise ValueError(
            f"答えの数 ({len(answers):,}) が、評価のデータの行の数 "
            f"({len(rows.frame):,}) と違います。"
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
        正解の列 (書いてある値をそのまま正解にする)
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
        learned は 0 で, learned_checked は真. unknown_classes は確率の表に
        無いクラスが正解だった件の数で, 答えの並びでは, ありうる答えが分から
        ないので None. split_target は, 学習のときの分け方が無いので偽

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
    column = needed_column(rows, target, "正解")
    values = answer_values(rows, answers, target, kind == TEXT_METRICS)
    if isinstance(values, pd.DataFrame) and kind != CLASS_METRICS:
        raise ValueError(
            "表で渡せる答えは、クラスごとの確率だけです。値と文は、答えの"
            "並びで渡してください。"
        )

    # 種類ごとの, 正解との比べ方
    if kind == CLASS_METRICS:
        counts = class_answers(names, column, values, positive)
    elif kind == VALUE_METRICS:
        known = number_values(column, f"正解の列 {target}")
        guess = number_values(values, "答え")
        ok, has = ~np.isnan(guess), ~np.isnan(known)
        kept = ok & has
        counts = {"ok": ok, "has": has, "unknown": [], "pairs": value_pairs(
            names, known[kept][:, None], guess[kept][:, None]
        )}
    else:
        truth = rows.words(target)
        ok, has = values.notna().to_numpy(), truth.notna().to_numpy()
        kept = ok & has
        counts = {"ok": ok, "has": has, "unknown": [], "pairs": text_counts(
            truth[kept], [group_key(value) for value in values[kept]],
            rows.lost_zeros(target)
        )}
    result = gathered(rows, keys, {
        **counts, "learned": np.zeros(len(rows.frame), dtype=bool),
        "checked": True,
    })

    return result
