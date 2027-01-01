"""
式で求めた値を, 渡したデータの, 件と組にした配列の値と比べる部分

点群の 1 点ずつの圧力のような値は, データセットの正解の配列でなく, 件と組にした配列に入っ
ている. 点群では, 手順をかける前の全ての点の値と, 渡した点の順に比べる
"""
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from ml_eda import Data, Dataset

from ml_inference.arrays import (
    array_errors, by_channels, item_shape, point_materials
)
from ml_inference.point_answers import with_steps
from ml_inference.sentences import inner

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 渡したデータが, 推論したときと違うときの理由の文
MOVED = "渡したデータが、推論したときと違うので、正解と比べていません。"

# 答えの配列の無い表 (書き出した結果を読んだものなど) を渡されたときの理由の文
NO_OUTPUT = (
    "予測の表に求めた値 (output の列) が無いので、正解と比べていません (infer か "
    "predict の表を渡してください)。"
)


def value_names(dataset: Dataset, name: str, count: int) -> list[str]:
    """
    点ごとの値の, 1 点の値の名前を返す関数

    Parameters
    ----------
    dataset: Dataset
        学習に使ったデータセット
    name: str
        入力データの名前
    count: int
        1 点の値の数

    Returns
    ----------
    names: list[str]
        点群のファイルの列から集めた値なら, 列の名前. ほかは, 1 つなら入力データの名前で,
        2 つ以上なら「値 1」から
    """
    read = (dataset.info.get("source") or {}).get("paired_arrays") or []
    inside = next((item.get("columns_inside") for item in read
                   if item.get("name") == name), None) or []
    names = [str(column) for column in inside] if (
        len(inside) == count
    ) else [name] if count == 1 else [
        f"値 {number}" for number in range(1, count + 1)
    ]

    return names


def read_target(
    dataset: Dataset, data: Data, row: int, truth: dict, whole: bool
) -> np.ndarray:
    """
    渡したデータの 1 件から, 学習で比べた配列の値を読む関数

    Parameters
    ----------
    dataset: Dataset
        学習に使ったデータセット
    data: Data
        渡したデータ
    row: int
        件の番号
    truth: dict
        比べた配列の記録 (paired_truth)
    whole: bool
        点群の点ごとの値で, 渡した全ての点の値を返すか (False なら, 学習と同じ手順が
        選んだ点の値)

    Returns
    ----------
    target: np.ndarray
        学習の 1 件と同じ並びの配列 (点ごとの値は (点の数, 1 点の値の数))

    Raises
    ----------
    ValueError
        値を読めない場合 (理由の文をそのまま比べない理由にする)
    """
    pointed = truth["source"] in point_materials(dataset)
    asked = with_steps(dataset, []) if pointed and whole else dataset
    place = data.frame[truth["column"]].iloc[row]
    try:
        target = asked.transform_material(
            truth["source"], place, data.source,
            cloud=data.load_item(row) if pointed else None
        )
    except Exception as error:
        raise ValueError(
            f"正解の値 {place} を読めないので、正解と比べていません "
            f"({inner(error)})。"
        ) from error

    return target


def item_errors(
    answer: Any, target: np.ndarray, names: list[str], pointed: bool,
    place: Any
) -> list[dict]:
    """
    1 件の答えと正解の値から, 誤差を返す関数

    Parameters
    ----------
    answer: Any
        答えの配列
    target: np.ndarray
        正解の値の配列
    names: list[str]
        1 点の値の名前 (点ごとの値でなければ 1 つ)
    pointed: bool
        点群の点ごとの値か
    place: Any
        理由の文に出す, 正解の値の場所

    Returns
    ----------
    errors: list[dict]
        array_errors の結果 (全体と, 1 点の値が 2 つから 8 つなら値ごと)

    Raises
    ----------
    ValueError
        形が違うか, 正解に数でない値がある場合 (理由の文をそのまま比べない理由にする)
    """
    estimate = np.asarray(answer)
    if estimate.shape != target.shape:
        raise ValueError(
            f"正解の値 {place} の形が、答えと違うので、正解と比べていません "
            f"(正解は {target.shape}、答えは {estimate.shape})。"
        )
    if pointed:
        # 位置が数でない点には答えが無い. 残りを, 値の軸を先頭にして比べる
        known = np.isfinite(estimate).all(axis=1)
        estimate, target = estimate[known].T, target[known].T
    else:
        estimate, target = estimate[None], target[None]
    try:
        errors = [
            array_errors(estimate[None], target[None], apart)
            for apart in ((False, True) if by_channels(names) else (False,))
        ]
    except ValueError as error:
        raise ValueError(
            f"正解の値 {place} と比べられません ({inner(error)})。"
        ) from error

    return errors


def paired_scores(
    bundle: "Bundle", picked: pd.DataFrame, column: str, rows: np.ndarray,
    truth: dict, data: Data, whole: bool
) -> tuple[list[dict], list[str]]:
    """
    比べる件の答えと, 件と組にした配列の値から, 1 件ごとの誤差を返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    picked: pd.DataFrame
        比べる件の予測の表 (output の列に答え)
    column: str
        予測の表の, 正解の値の場所の列
    rows: np.ndarray
        比べる件の, 渡したデータでの行の位置
    truth: dict
        比べた配列の記録 (paired_truth)
    data: Data
        渡したデータ
    whole: bool
        点群の答えが, 渡した全ての点の順に並んでいるか

    Returns
    ----------
    errors: list[dict]
        件ごとの array_errors の結果 (全体と, 1 点の値が 2 つから 8 つなら値ごと)
    names: list[str]
        値の名前

    Raises
    ----------
    ValueError
        比べられない場合 (理由の文をそのまま比べない理由にする)
    """
    if "output" not in picked.columns:
        raise ValueError(NO_OUTPUT)
    dataset, name = bundle.dataset, truth["source"]
    held = data.frame.get(truth["column"], pd.Series(dtype=object))
    places = held.iloc[rows].tolist() if len(held) > rows.max() else []
    if [*map(str, places)] != [*map(str, picked[column])]:
        raise ValueError(MOVED)
    pointed = name in point_materials(dataset)
    names = value_names(
        dataset, name, item_shape(dataset.info, name)[-1]
    ) if pointed else [name]
    parts = [
        item_errors(answer, read_target(dataset, data, int(row), truth, whole),
                    names, pointed, place)
        for row, answer, place in zip(rows, picked["output"], places)
    ]
    errors = [
        {name: np.concatenate([part[name] for part in kind])
         for name in kind[0]}
        for kind in zip(*parts)
    ]

    return errors, names
