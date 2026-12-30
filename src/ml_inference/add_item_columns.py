"""
画像や音声のほかに表の列も使うモデルで, 列の値のために評価に足せない件を見つける

空の値を平均で埋める前処理や, 知らない番号をどの番号でもないとみなす前処理があると,
値が空の件や, 番号の列に「不明」と書いた件も予測できてしまう. 予測できるかだけでは
見つからないので, モデルが学習した値と比べる
"""
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ml_inference.add_item_reasons import value_text
from ml_inference.bundle import Bundle
from ml_inference.evaluation import is_dated
from ml_inference.folder_sides import (
    ReadFolder, material_columns, text_materials
)
from ml_inference.truth import is_blank
from ml_inference.written import read_times


def number_marks(values: pd.Series) -> np.ndarray:
    """
    値ごとに, 数として読めるかを返す関数

    Parameters
    ----------
    values: pd.Series
        表に書いてある文字

    Returns
    ----------
    marks: np.ndarray
        真偽値 (空の値と, 無限大は False)
    """
    marks = np.isfinite(pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    ))

    return marks


def value_faults(
    known: pd.Series, values: pd.Series, text: bool = False
) -> dict[str, np.ndarray]:
    """
    モデルが学習した値とは種類の違う値を見つける関数

    Parameters
    ----------
    known: pd.Series
        モデルが学習した件の, 1 つの列の値
    values: pd.Series
        足す件の, 同じ列の値
    text: bool = False
        文の列か (空の文は, 学習した値にあっても予測できない)

    Returns
    ----------
    faults: dict[str, np.ndarray]
        「空の」「数でない」「日付でない」から, 件ごとの, 当てはまるか. 文の列で
        なければ, 学習した値にも空があるとき, 空は違いとみなさない. 学習した値が
        全て数か日付でなければ, 空のほかは見ない
    """
    past = known.map(is_blank).to_numpy(dtype=bool)
    blank = values.map(is_blank).to_numpy(dtype=bool)
    faults = {} if past.any() and not text else {"空の": blank}
    known = known[~past].reset_index(drop=True)
    if known.empty:
        return faults
    if number_marks(known).all():
        faults["数でない"] = ~blank & ~number_marks(values)
    elif is_dated(known):
        times = read_times(values.reset_index(drop=True))
        faults["日付でない"] = ~blank & times.isna().to_numpy(dtype=bool)

    return faults


def column_marks(
    bundle: Bundle, trained: ReadFolder, folder: ReadFolder
) -> tuple[dict[str, np.ndarray], dict[tuple[str, str], np.ndarray]]:
    """
    列の値のために足せない件を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    trained: ReadFolder
        モデルの学習に渡したフォルダ
    folder: ReadFolder
        足すデータ

    Returns
    ----------
    found: tuple[dict[str, np.ndarray], dict[tuple[str, str], np.ndarray]]
        add_item_reasons.CAUSES の columns (値が空か, 種類が違う) と dropped
        (値の種類は同じなのに, 前処理で除かれるか, 前処理をかけられない) の, 件
        ごとの真偽値と, 列の名前と value_faults の鍵の組から, 当てはまる件. 列を
        使わないモデルでは, どちらも空の辞書
    """
    names = material_columns(bundle)
    if not names:
        return {}, {}
    texts = set(text_materials(bundle).values())
    faults = {
        (name, state): items for name in names
        for state, items in value_faults(
            trained.rows.frame[name][trained.learned],
            folder.rows.frame[name], name in texts
        ).items() if items.any()
    }

    # 中身は読めるのに予測できない件は, 列の値のせい
    known = np.zeros(len(folder.paths), dtype=bool)
    for items in faults.values():
        known = known | items
    readable = np.array([digest is not None for digest in folder.digests],
                        dtype=bool)
    causes = {"columns": known, "dropped": folder.failed & readable & ~known}

    return causes, faults


def column_example(
    folder: ReadFolder, faults: dict[tuple[str, str], np.ndarray]
) -> Callable[[int], str]:
    """
    値が空か種類の違う件の, 列と値を書く関数を作る関数

    Parameters
    ----------
    folder: ReadFolder
        足すデータ
    faults: dict[tuple[str, str], np.ndarray]
        column_marks の 2 つ目の値

    Returns
    ----------
    example: Callable[[int], str]
        足す件の位置を渡すと, 例の文を返す関数
    """
    def example(index: int) -> str:
        name = next(name for (name, _), items in faults.items()
                    if items[index])
        value: Any = folder.rows.frame[name].iloc[index]
        return value_text(folder.paths[index], f"列 {name} ", value)

    return example


def dropped_example(folder: ReadFolder) -> Callable[[int], str]:
    """
    前処理をかけられない件の, 予測できない理由を書く関数を作る関数

    Parameters
    ----------
    folder: ReadFolder
        足すデータ

    Returns
    ----------
    example: Callable[[int], str]
        足す件の位置を渡すと, 例の文を返す関数
    """
    def example(index: int) -> str:
        reason = folder.reasons[index].removesuffix("。")
        return f"{folder.paths[index]}。理由は「{reason}」"

    return example
