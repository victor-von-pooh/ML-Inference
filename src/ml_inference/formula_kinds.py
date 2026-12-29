"""
測ったデータを表で渡す式に, 種類の番号の代わりに名前を渡せるようにする部分

文字の列 (材質など) は, 学習では種類に付けた番号で計算する. 番号は使う人の表に無い
ので, 学習に使ったデータセットの種類の名前を定義に残し, 名前でも番号でも読む
"""
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from ml_inference.formula_columns import chosen_columns

# 種類の名前を番号に直す前処理. 学習に無い種類と空は -1 になる
ENCODED = "label_encode"

# 定義の ui の中の, 渡す名前からデータセットの列の名前と, 種類の名前の並び
COLUMNS, KINDS = "columns", "kinds"

# 文の中に並べる種類の数の上限
LISTED_KINDS = 10


def told_columns(spec: Mapping) -> dict[str, str]:
    """
    データの値をそのまま渡す名前の, データセットの列の名前を返す関数

    Parameters
    ----------
    spec: Mapping
        式の定義

    Returns
    ----------
    columns: dict[str, str]
        渡す名前から, 列の名前 (ML-Found が書いていなければ空)
    """
    columns = (spec.get("ui") or {}).get(COLUMNS) or {}

    return columns


def with_kinds(spec: dict, recipe: Optional[Mapping]) -> dict:
    """
    渡す名前ごとの種類の名前を, 学習に使ったデータセットのレシピから探して定義に足す
    関数

    Parameters
    ----------
    spec: dict
        測ったデータを渡す式の定義 (変えない)
    recipe: Optional[Mapping]
        学習に使ったデータセットのレシピ (無ければ None)

    Returns
    ----------
    told: dict
        ui の kinds に, 渡す名前から番号の順の種類の名前を足した定義 (種類の名前
        を番号に直した列を渡さないなら, 元の定義)
    """
    encoded = encoded_kinds((recipe or {}).get("steps") or [])
    found = {name: encoded[column]
             for name, column in told_columns(spec).items()
             if column in encoded}
    kinds = {name: values for name, values in found.items()
             if fits(spec["inputs"].get(name), values)}
    told = {**spec, "ui": {**spec["ui"], KINDS: kinds}} if kinds else spec

    return told


def encoded_kinds(steps: list[dict]) -> dict[str, list[str]]:
    """
    種類の名前を番号に直した列と, 番号の順の名前を集める関数

    Parameters
    ----------
    steps: list[dict]
        データセットの前処理の手順

    Returns
    ----------
    kinds: dict[str, list[str]]
        列の名前から, 番号の順の種類の名前. 番号に直した後に, 目盛りをそろえるなど
        で値を変えた列は, 渡す値が番号でなくなるので除く
    """
    kinds: dict[str, list[str]] = {}
    for step in steps:
        state = step.get("state") or {}
        if step.get("op") == ENCODED:
            kinds.update({
                name: [str(value) for value in values]
                for name, values in (state.get("categories") or {}).items()
            })
            continue
        changed = {*chosen_columns(step), *(
            name for part in state.values() if isinstance(part, (dict, list))
            for name in part if isinstance(name, str)
        )}
        kinds = {name: values for name, values in kinds.items()
                 if name not in changed}

    return kinds


def fits(item: Optional[Mapping], kinds: list[str]) -> bool:
    """
    渡す値が, 種類の番号を 1 つだけ受け取るものかを返す関数

    Parameters
    ----------
    item: Optional[Mapping]
        定義の入力 (無ければ None)
    kinds: list[str]
        番号の順の種類の名前

    Returns
    ----------
    fits: bool
        1 件が 1 つの数で, 学習で見た一番大きい値が番号の範囲にあれば True
    """
    fits = item is not None and np.prod(item["shape"][1:]) == 1 and (
        item["seen"]["high"] <= len(kinds) - 1
    )

    return bool(fits)


def kinds_of(spec: Mapping) -> dict[str, list[str]]:
    """
    名前でも渡せる値の, 種類の名前を返す関数

    Parameters
    ----------
    spec: Mapping
        式の定義

    Returns
    ----------
    kinds: dict[str, list[str]]
        渡す名前から, 番号の順の種類の名前 (無ければ空)
    """
    kinds = (spec.get("ui") or {}).get(KINDS) or {}

    return kinds


def takes_numbers(kinds: list[str]) -> bool:
    """
    名前の代わりに番号も受け取るかを返す関数

    Parameters
    ----------
    kinds: list[str]
        番号の順の種類の名前

    Returns
    ----------
    takes: bool
        どの名前も数と読めなければ True (名前が 1, 2, 3 の列では, 書いた数が名前か
        番号かを見分けられないので, 名前とだけみなす)
    """
    takes = bool(pd.to_numeric(pd.Series(kinds, dtype=object),
                               errors="coerce").isna().all())

    return takes


def kind_numbers(
    frame: pd.DataFrame, column: str, name: str, kinds: list[str],
    reasons: list[str]
) -> np.ndarray:
    """
    種類の名前か番号を書いた列を番号にし, できない行の理由を書き足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        渡した表
    column: str
        列の名前
    name: str
        渡す値の呼び名
    kinds: list[str]
        番号の順の種類の名前
    reasons: list[str]
        行ごとの, 計算しない理由 (空なら計算する. 書き足す)

    Returns
    ----------
    numbers: np.ndarray
        行ごとの番号 (番号にできない行は nan)
    """
    # このモジュールは推論パッケージの読み込みから使うので, 始めに読むと循環する
    from ml_inference.written import group_key

    known = {str(number): number for number in range(len(kinds))
             } if takes_numbers(kinds) else {}
    known.update({kind: number for number, kind in enumerate(kinds)})
    keys = [group_key(value) for value in frame.loc[:, column]]
    numbers = np.array([known.get(key, np.nan) for key in keys],
                       dtype=np.float64)
    for row in np.flatnonzero(np.isnan(numbers)):
        if not reasons[row]:
            reasons[row] = (
                f"{name} の列「{column}」が空です。" if keys[row] is None else
                f"{name} の列「{column}」の値「{keys[row]}」は、学習に使ったデー"
                f"タに無い種類です。{usable_text(kinds)}"
            )

    return numbers


def usable_text(kinds: list[str]) -> str:
    """
    渡せる種類の名前と番号を伝える文を作る関数

    Parameters
    ----------
    kinds: list[str]
        番号の順の種類の名前

    Returns
    ----------
    text: str
        文. 例: 渡せるのは、木、氷、鉄 のどれかか、番号の 0 から 2 です。
    """
    names = "、".join(kinds[:LISTED_KINDS]) + (
        f" など {len(kinds)} 種類" if len(kinds) > LISTED_KINDS else ""
    )
    numbers = f"か、番号の 0 から {len(kinds) - 1} " if (
        takes_numbers(kinds) and len(kinds) > 1
    ) else ""
    text = f"渡せるのは、{names} のどれか{numbers}です。"

    return text
