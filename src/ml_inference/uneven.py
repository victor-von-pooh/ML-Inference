"""
長さの違う配列をそろえて学習したモデルの推論で, 答えを渡した件の長さに戻し, 切った件
を伝える

学習で 1 件を 300 コマにそろえたモデルは, 200 コマの件にも 300 コマの答えを出す. 後
ろの 100 コマは埋めた所への答えなので除く. 400 コマの件では, 前処理が 300 コマだけを
残すので, 答えもその部分だけになる. そろえ方はデータセットの説明にある
"""
from dataclasses import replace
from math import ceil
from typing import Any, Callable, Iterator, Optional

import numpy as np
import pandas as pd
from ml_eda import Data

from ml_inference.arrays import (
    channel_first, matching_side, raw_axes, raw_shape
)
from ml_inference.bundle import Bundle

# 配列の長さをそろえる, 読み込みの設定
LENGTH_OPTIONS = ("item_length", "length_fill", "length_cut")

# 短い件の埋め方 (ML-EDA の length_fill)
FILLS = ("mean", "zero", "edge")

# 残す位置の呼び方 (ML-EDA の length_cut)
PLACES = {"start": "先頭", "center": "真ん中"}

# 渡したデータに同じ名前の列があるときに, 元の長さの列の前に付ける文字
OTHER_NAME = "array_"

# named_sides が正解の配列に付ける名前 (列の名前にはならない)
TARGET = ""

# 入力と正解の配列を, 1 件ずつ読む関数の名前
LOADERS = {"input": "item_loader", "target": "file_loader"}


def fitted_side(side: Optional[dict]) -> dict:
    """
    配列の説明から, 長さのそろえ方を返す関数

    Parameters
    ----------
    side: Optional[dict]
        dataset.yaml か読み込みの記録の, 1 種類の配列の説明 (無ければ None)

    Returns
    ----------
    fitted: dict
        axis (元の並びの軸の番号), length, fill, cut, column (元の長さの列). 長さを
        そろえていなければ空
    """
    fitted = (side or {}).get("fitted") or {}

    return fitted


def named_sides(
    source: dict, arrays: Optional[dict], target: bool = False
) -> Iterator[tuple[Optional[str], dict]]:
    """
    入力と組の配列の説明を, 列の名前と一緒に返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録
    arrays: Optional[dict]
        入力と正解の配列の説明
    target: bool = False
        正解の配列も返すか

    Returns
    ----------
    sides: Iterator[tuple[Optional[str], dict]]
        組の配列の列 (入力は None, 正解は TARGET) と説明
    """
    yield None, (arrays or {}).get("input") or {}
    if target:
        yield TARGET, (arrays or {}).get("target") or {}
    for item in source.get("paired_arrays") or []:
        yield item["column"], item


def fit_length(item: np.ndarray, fitted: dict) -> np.ndarray:
    """
    1 件の配列の長さを, 学習のときと同じそろえ方で決まった長さにする関数

    1 件 1 ファイルの配列で ML-EDA がすることと同じ. ML-EDA の公開の名前だけを使う決
    まりのため, 写しを持つ. 同じ値で埋めることはテストで確かめる

    Parameters
    ----------
    item: np.ndarray
        元の軸の並びの 1 件 (小数か複素数)
    fitted: dict
        そろえ方

    Returns
    ----------
    even: np.ndarray
        長い件は切り, 短い件は後ろを, その件の平均 (item_mean) か, 0 か, 端の値で埋
        めた配列

    Raises
    ----------
    ValueError
        知らない埋め方の場合 (違う値で埋めると, 学習と違う答えになる)
    """
    if fitted["fill"] not in FILLS:
        raise ValueError(
            f"短い件の埋め方「{fitted['fill']}」で学習した推論パッケージは、このバ"
            "ージョンでは推論できません。ML-Inference を新しくしてください。"
        )
    axis, length = fitted["axis"], fitted["length"]
    spare = item.shape[axis] - length
    first = spare // 2 if spare > 0 and fitted["cut"] == "center" else 0
    kept = item[(slice(None),) * axis + (slice(first, first + length),)]
    if fitted["fill"] == "mean":
        blank = np.repeat(item_mean(kept, axis), max(-spare, 0), axis)
        even = np.concatenate([kept, blank], axis)
    else:
        widths = [(0, 0)] * item.ndim
        widths[axis] = (0, max(-spare, 0))
        even = np.pad(kept, widths, mode=(
            "edge" if fitted["fill"] == "edge" else "constant"
        ))

    return even


def item_mean(item: np.ndarray, axis: int) -> np.ndarray:
    """
    1 件の配列の平均を, ほかの軸の位置ごと (チャンネルごとなど) に返す関数

    Parameters
    ----------
    item: np.ndarray
        1 件の配列 (小数か複素数)
    axis: int
        平均する軸

    Returns
    ----------
    mean: np.ndarray
        axis の長さが 1 の, item と同じ型の平均. NaN と無限大は数えず, 数える値が無
        い位置は 0
    """
    good = np.isfinite(item)
    total = np.where(good, item, 0).sum(
        axis, keepdims=True,
        dtype=np.complex128 if np.iscomplexobj(item) else np.float64
    )
    mean = total / np.maximum(good.sum(axis, keepdims=True), 1)

    return mean.astype(item.dtype)


def even_item(
    item: np.ndarray, axis: Optional[int], side: dict
) -> np.ndarray:
    """
    1 件の配列を, 学習と同じ長さと軸の並びにする関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の 1 件
    axis: Optional[int]
        読んだときの, 元の並びでのチャンネルの軸
    side: dict
        dataset.yaml の, 同じ配列の説明

    Returns
    ----------
    even: np.ndarray
        学習の軸で (チャンネル, 空間...) に並べた, 長さをそろえた 1 件
    """
    # メモリーの並びが違うと, 同じ値でもモデルの計算の丸めが変わる
    even = np.ascontiguousarray(channel_first(
        fit_length(raw_axes(item, axis), fitted_side(side)),
        side["channel_axis"]
    ))

    return even


def even_loader(
    load: Callable[[Any], np.ndarray], axis: Optional[int], side: dict
) -> Callable[[Any], np.ndarray]:
    """
    1 件を読む関数を, even_item の並びで読む関数にする関数

    Parameters
    ----------
    load: Callable[[Any], np.ndarray]
        件の番号か場所から, 1 件を読む関数
    axis: Optional[int]
        読んだときの, 元の並びでのチャンネルの軸
    side: dict
        dataset.yaml の, 同じ配列の説明

    Returns
    ----------
    read: Callable[[Any], np.ndarray]
        学習と同じ長さと軸の並びで読む関数
    """
    return lambda place: even_item(load(place), axis, side)


def same_lengths(data: Data, info: dict) -> Data:
    """
    全ての件を並べたファイルの配列も, 学習と同じ長さで読むデータにする関数

    1 件 1 ファイルの配列は, ML-EDA が読むときにそろえる. 並べたファイルでは, どの
    件も同じ長さなので, その長さを元の長さとする. 組の配列は, 前処理が入力データの手順でそ
    ろえるので, 元の長さの列だけを足す

    Parameters
    ----------
    data: Data
        読んだデータ
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身

    Returns
    ----------
    even: Data
        長さだけが学習と違えば, 学習の長さで読むデータ. 他は渡したデータのまま
    """
    arrays = dict(data.source.get("arrays") or {})
    paired = [*(data.source.get("paired_arrays") or [])]
    recorded = {item["column"]: item for item in (
        (info.get("source") or {}).get("paired_arrays") or []
    )}
    columns: dict[str, str] = {}
    lengths, loaders = {}, {}
    for held, key, side in [
        *((arrays, key, info["arrays"].get(key)) for key in arrays),
        *((paired, place, recorded.get(item["column"]))
          for place, item in enumerate(paired))
    ]:
        found = held[key]
        if not found or not can_fit(found, side):
            continue

        # 学習で同じ長さだった配列は, 元の長さの列も 1 つ (新しいデータで違えば, 入力
        # の長さ)
        fitted = fitted_side(side)
        column = columns.setdefault(
            fitted["column"], free_name(fitted["column"], data.frame)
        )
        lengths.setdefault(column, file_shape(found)[fitted["axis"]])
        held[key] = {**found, "fitted": {**fitted, "column": column}}
        name = None if held is paired else LOADERS[key]
        if name is not None and getattr(data, name) is not None:
            # 短い件の形からは, 学習と違うチャンネルの軸に決まることもある
            loaders[name] = even_loader(
                getattr(data, name), found["channel_axis"], side
            )
            held[key] |= {
                "channel_axis": side["channel_axis"],
                "shape": (side.get("coarsened") or side)["shape"]
            }
    if not lengths:
        return data
    even = replace(data, frame=data.frame.assign(**lengths), **loaders,
                   source={**data.source, "arrays": arrays,
                           **({"paired_arrays": paired} if paired else {})})

    return even


def file_shape(side: dict) -> tuple:
    """
    配列の説明から, ファイルの 1 件の形を返す関数

    Parameters
    ----------
    side: dict
        dataset.yaml か読み込みの記録の, 1 種類の配列の説明

    Returns
    ----------
    shape: tuple
        元の軸の並びの形 (学習で長さをそろえた配列では, そろえた後. 前処理で格子を粗
        くした配列では, 粗くする前)
    """
    # 組の配列は, 元の軸の並びのまま書いてある
    shape = raw_shape(side) if "channel_axis" in side else (
        tuple(side["shape"])
    )

    return shape


def can_fit(found: dict, side: Optional[dict]) -> bool:
    """
    並べたファイルの件を, 学習と同じ長さにそろえられるかを返す関数

    Parameters
    ----------
    found: dict
        読み込みの記録の, 1 種類の配列の説明
    side: Optional[dict]
        同じ配列の, 学習のときの説明 (無ければ None)

    Returns
    ----------
    fits: bool
        学習と同じ形か, そろえる軸の長さだけが違えば True. ML-EDA がもうそろえた配
        列と, 長さが 1 の配列では False (件の後に足した, 長さ 1 の軸のことがあるた
        め)
    """
    fitted = fitted_side(side)
    if not fitted or fitted_side(found):
        return False
    shape, learned, axis = file_shape(found), file_shape(side), fitted["axis"]
    fits = len(shape) == len(learned) and shape[axis] > 1 and (
        (*shape[:axis], *shape[axis + 1:])
        == (*learned[:axis], *learned[axis + 1:])
    )

    return fits


def free_name(name: str, frame: pd.DataFrame) -> str:
    """
    表に無い列の名前を返す関数

    Parameters
    ----------
    name: str
        付けたい名前
    frame: pd.DataFrame
        渡したデータの表

    Returns
    ----------
    free: str
        同じ名前の列があれば, 前に OTHER_NAME を付けた名前
    """
    free = name
    while free in frame.columns:
        free = f"{OTHER_NAME}{free}"

    return free


def item_lengths(data: Data, info: dict) -> dict[str, np.ndarray]:
    """
    渡した件の元の長さを, 学習のときの元の長さの列から引けるようにする関数

    Parameters
    ----------
    data: Data
        読んだデータ
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身

    Returns
    ----------
    lengths: dict[str, np.ndarray]
        学習のときの列の名前から, 件ごとの元の長さ (分からない件は NaN)
    """
    given = dict(named_sides(data.source, data.source.get("arrays"), True))
    lengths: dict[str, np.ndarray] = {}
    for column, side in named_sides(info.get("source") or {},
                                    info.get("arrays"), True):
        fitted, held = fitted_side(side), fitted_side(given.get(column))
        if fitted and held:
            lengths.setdefault(fitted["column"], pd.to_numeric(
                data.frame[held["column"]], errors="coerce"
            ).to_numpy(np.float64))

    return lengths


def used_sides(bundle: Bundle) -> Iterator[tuple[str, dict]]:
    """
    モデルが使う, 長さをそろえた配列の呼び方とそろえ方を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    sides: Iterator[tuple[str, dict]]
        画面での呼び方と, そろえ方
    """
    info, plan = bundle.dataset.info, bundle.input_plan().values()
    names = {item.get("material") for item in plan
             if "material" in item or item["source"] == "items"}
    columns = {None if name is None else item["column"]: name
               for name, item in [(None, {}), *(
                   (item["name"], item)
                   for item in bundle.added_materials.values()
                   if item["kind"] == "array"
               )] if name in names}
    for column, side in named_sides(info.get("source") or {},
                                    info.get("arrays")):
        fitted = fitted_side(side)
        if fitted and column in columns:
            yield "入力の配列" if column is None else (
                f"「{column}」の配列"
            ), fitted


def tell_cut(
    bundle: Bundle, data: Data, keep: np.ndarray
) -> tuple[list[str], list[str]]:
    """
    配列の一部だけに答えた件の理由と, 結果に添える文を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読み込んだデータ
    keep: np.ndarray
        行ごとの予測したか

    Returns
    ----------
    reasons: list[str]
        行ごとの理由 (全体に答えた件と, 予測しなかった件は空)
    sentences: list[str]
        結果に添える文 (元の長さの違う配列ごとに 1 つ. 切った件が無ければ空)
    """
    reasons, sentences = [""] * len(data.frame), []
    if bundle.kind != "array" or bundle.dataset is None:
        return reasons, sentences
    lengths = item_lengths(data, bundle.dataset.info)
    for label, fitted in used_sides(bundle):
        # 元の長さが同じ配列は, 同じ件で同じことを 2 度は言わない
        counts = lengths.pop(fitted["column"], None)
        if counts is None:
            continue
        size, place = fitted["length"], PLACES[fitted["cut"]]
        cut = keep & (counts > size)
        for row in np.flatnonzero(cut):
            reasons[row] += (
                f"{label}の長さは {int(counts[row]):,} ですが、{place}の "
                f"{size:,} だけから答えを出しています。"
            )
        if cut.any():
            sentences.append(
                f"{int(cut.sum()):,} 件の{label}は、学習でそろえた長さの "
                f"{size:,} より長いので、{place}の {size:,} だけから答えを出し"
                "ています。残りの部分は使っていないので、全体の答えが要るときは"
                f"、{size:,} ごとのファイルに分けて渡してください。"
            )

    return reasons, sentences


def answer_side(bundle: Bundle) -> dict:
    """
    長さをそろえた答えの, 元になった配列の説明を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が array の推論パッケージ

    Returns
    ----------
    side: dict
        答えと同じ形の, 学習の配列の説明 (長さをそろえたものでなければ空)
    """
    side = matching_side(bundle.dataset.info, bundle.output_info)
    fits = fitted_side(side) and (
        bundle.output_info["channel_axis"] == side["channel_axis"]
    )
    found = side if fits else {}

    return found


def kept_points(side: dict, count: float) -> int:
    """
    元の長さの件の答えに残す点の数を返す関数

    Parameters
    ----------
    side: dict
        answer_side が返す説明
    count: float
        件の元の長さ

    Returns
    ----------
    points: int
        残す点の数 (1 以上). 格子を粗くした答えでは, 元の値を 1 つでも使った点まで
    """
    fitted, coarsened = fitted_side(side), side.get("coarsened")
    kept = min(count, fitted["length"])
    if coarsened is None:
        return int(kept)

    # 真ん中に近い 1 点を取り出したときは, その点が埋めた所にあれば残さない
    cell = coarsened["cells"][fitted["axis"] - (side["channel_axis"] == 0)]
    first = cell // 2 if coarsened["method"] == "point" else 0
    points = max(ceil((kept - first) / cell), 1)

    return points


def trim_answers(
    bundle: Bundle, data: Data, answers: list, keep: np.ndarray
) -> tuple[list, list[str]]:
    """
    答えの配列から, 埋めた所への答えを除く関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読み込んだデータ
    answers: list
        予測した件だけの, 元の軸の並びの答え
    keep: np.ndarray
        行ごとの予測したか

    Returns
    ----------
    trimmed: tuple[list, list[str]]
        渡した件の長さにした答え (学習でそろえた長さまで) と, 結果に添える文 (答え
        の元の長さが, 渡したデータから分からないときだけ)
    """
    side = {} if bundle.dataset is None else answer_side(bundle)
    if not side:
        return answers, []
    answered = fitted_side(side)
    lengths = item_lengths(data, bundle.dataset.info)
    counts = lengths.get(answered["column"])
    if counts is None:
        short = any(
            (lengths[fitted["column"]][keep] < fitted["length"]).any()
            for _, fitted in used_sides(bundle) if fitted["column"] in lengths
        )
        told = [
            "答えの元の長さは、渡したデータからは分かりません。どの件の答えも、学習"
            f"でそろえた長さの {answered['length']:,} のままです。短い件の答えの後"
            "ろには、埋めた所への答えも入っています。"
        ] if short else []
        return answers, told
    trimmed = [
        np.asarray(answer)[
            (slice(None),) * answered["axis"]
            + (slice(kept_points(side, count)),)
        ] if np.isfinite(count) else answer
        for answer, count in zip(answers, counts[keep])
    ]

    return trimmed, []


def same_part(target: np.ndarray, answer: np.ndarray) -> np.ndarray:
    """
    正解の配列から, 答えのある所だけを取り出す関数

    埋めた所を除いた答えと比べるため. 答えは, いつも先頭から並ぶ

    Parameters
    ----------
    target: np.ndarray
        学習の形にそろえた正解
    answer: np.ndarray
        比べる答え (target と同じ並び)

    Returns
    ----------
    part: np.ndarray
        答えと同じ形の正解 (軸の数が違えば, 渡したもの)
    """
    if target.ndim != answer.ndim:
        return target
    part = target[tuple(slice(size) for size in answer.shape)]

    return part
