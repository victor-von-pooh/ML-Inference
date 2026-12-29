"""
渡した表の列を, 学習に使った行の値の範囲と比べ, 外れた行と列を伝える部分

範囲は, データセットの説明の written から読む. 前処理をかける前の値で, 学習用の分
割に残った行だけから取ったもの. 検証用とテスト用の行の値は入っていない
"""
from numbers import Real
from typing import TYPE_CHECKING, Iterable, Optional

import numpy as np
import pandas as pd
from ml_eda import read_written

from ml_inference.formula_columns import source_columns, used_columns
from ml_inference.formula_points import OUTSIDE
from ml_inference.formula_takes import number_text

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 範囲の幅の何倍を超えて外れたら伝えるか. 学習で 1 つの値しか無かった列は, 値の大
# きさの何倍か. 式のモデルの途中の値を比べるとき (ML-ModelControl) と同じ境目にし,
# 渡し方で答えが変わらないようにする
SPREAD_MARGIN = 0.25
END_MARGIN = 0.1

# 名前を書く列の数. 列が何十本もある表で文が長くなりすぎないように, 残りは数だけ
# を書く
SHOWN = 3

# 範囲を比べる列の型. 文字の型は, 前処理で数に直す列だけ範囲 (min と max) がある
NUMBERS = ("integer", "float", "text")

# 文字を数に直す, 型の変換の手順の行き先
NUMBER_CASTS = ("float", "int")


def number_range(
    entry: dict, spelled: bool = False
) -> Optional[tuple[float, float]]:
    """
    列の記録から, 学習に使った値の範囲を読む関数

    種類の番号や 0 と 1 の列は, 大きさを比べる値ではないので範囲とみなさない. 値の
    種類が少ない列は値が並べて書いてあるので, 整数だけなら番号とみなす

    Parameters
    ----------
    entry: dict
        列の記録 (written の columns の 1 つ)
    spelled: bool = False
        前処理で数に直して使う, 文字で読んだ列か. 写真などと一緒に置いた表の列は,
        数でも文字のまま読まれ, 値の種類が少なければ文字で並べてある

    Returns
    ----------
    ends: Optional[tuple[float, float]]
        一番小さい値と大きい値. 範囲を比べない列なら None
    """
    if entry.get("type") not in NUMBERS:
        return None
    values = [entry.get("min"), entry.get("max")]
    if entry.get("values") and (entry["type"] != "text" or spelled):
        values = pd.to_numeric(pd.Series(entry["values"]), errors="coerce")
        values = values[np.isfinite(values)].astype(float).tolist()
        if all(value.is_integer() for value in values):
            return None
    if not all(isinstance(value, Real) for value in values):
        # 日時に直した列の範囲は文字で書いてある
        return None

    return float(min(values)), float(max(values))


def column_ranges(bundle: "Bundle") -> dict[str, tuple[float, float]]:
    """
    推論に使う元の表の列ごとの, 学習に使った値の範囲を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    ranges: dict[str, tuple[float, float]]
        列の名前から, 一番小さい値と大きい値. 値の記録が無いデータセットと, 表の列
        を受け取らない推論パッケージでは空
    """
    if bundle.dataset is None:
        return {}
    used = bundle.from_columns if bundle.from_formula else (
        bundle.column_output or bundle.dataset.info.get("kind") == "table"
    )
    if not used:
        return {}
    written = read_written(bundle.dataset.info)
    if written is None:
        return {}
    names = [*written.columns]
    steps = bundle.dataset.recipe.get("steps") or []
    if bundle.from_columns:
        # 式では, 学習だけに使った列 (正解の列など) を渡さなくてよい
        names = source_columns(steps, used_columns(bundle))
    spelled = {
        name for step in steps
        if step["op"] == "cast" and step.get("to", "float") in NUMBER_CASTS
        for name in (step.get("state") or {}).get("columns") or []
    }
    ends = {name: number_range(written.columns[name], name in spelled)
            for name in names if name in written.columns}
    ranges = {name: item for name, item in ends.items() if item is not None}

    return ranges


def compare_columns(
    ranges: dict[str, tuple[float, float]], frame: pd.DataFrame,
    keep: np.ndarray
) -> tuple[list[list[str]], list[str]]:
    """
    渡した表の列を, 学習に使った値の範囲と比べる関数

    範囲の幅の SPREAD_MARGIN 倍を超えて外れた値だけを外とする. 学習に使っていない
    だけの普通の行でも, 端の値を少し超えることは多いため

    Parameters
    ----------
    ranges: dict[str, tuple[float, float]]
        列の名前から, 学習に使った一番小さい値と大きい値
    frame: pd.DataFrame
        前処理をかける前の, 渡した表
    keep: np.ndarray
        行ごとの, 計算したか

    Returns
    ----------
    outside: list[list[str]]
        行ごとの, 範囲の外の列. 外れ方の大きい順 (計算しなかった行は空)
    told: list[str]
        範囲の外の行があることを伝える文 (無ければ空)
    """
    names = [name for name in ranges if name in frame.columns]
    if not names or not keep.any():
        return [[] for _ in keep], []
    values = np.column_stack([
        pd.to_numeric(frame[name], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        ) for name in names
    ])
    low, high = np.array([ranges[name] for name in names]).T

    # 学習で 1 つの値しか無かった列は, 幅の代わりに値の大きさで比べる
    width = np.where(high > low, high - low,
                     np.abs(high) * END_MARGIN / SPREAD_MARGIN)
    beyond = np.maximum(low - values, values - high)
    out = keep[:, None] & (beyond > SPREAD_MARGIN * width)
    far = np.where(out, beyond / np.where(width > 0, width, 1.0), 0.0)
    outside = [
        [names[place] for place in np.argsort(-row, kind="stable")
         if row[place] > 0] for row in far
    ]
    order = [place for place in np.argsort(-far.max(axis=0), kind="stable")
             if far[:, place].any()]
    if not order:
        return outside, []

    # 外れ方の大きい列から, 学習の範囲と, 渡した外れた値を並べる
    parts = []
    for place in order[:SHOWN]:
        seen = values[out[:, place], place]
        parts.append(
            f"{names[place]} (学習では {span_text(low[place], high[place])}、"
            f"外れた値は {span_text(seen.min(), seen.max())})"
        )
    rest = len(order) - len(parts)
    count = int(out.any(axis=1).sum())
    told = (
        f"計算した行のうち {count:,} 行に、学習した値の範囲の外の列があります。"
        "範囲の外は学習していないので、答えが大きく外れることがあります。外れた"
        f"列は、{'、'.join(parts)} {f'と、ほかの {rest:,} 列' if rest else ''}"
        f"です。その行は、表の {OUTSIDE} の列に、外れた列の名前が入っています。"
    )

    return outside, [told]


def span_text(low: float, high: float) -> str:
    """
    値の範囲を, 文に入れる形で返す関数

    Parameters
    ----------
    low: float
        一番小さい値
    high: float
        一番大きい値

    Returns
    ----------
    text: str
        「1〜3」の形. 同じ値なら 1 つだけ
    """
    ends = dict.fromkeys(number_text(value) for value in (low, high))
    text = "〜".join(ends)

    return text


def joined_names(rows: Iterable[list[str]]) -> list[str]:
    """
    行ごとの外れた列の名前を, 表に入れる文字にする関数

    Parameters
    ----------
    rows: Iterable[list[str]]
        行ごとの, 範囲の外の列の名前

    Returns
    ----------
    texts: list[str]
        「横、奥、高さ、ほか 5 列」の形 (無ければ空)
    """
    texts = []
    for names in rows:
        rest = len(names) - SHOWN
        texts.append("、".join([
            *names[:SHOWN], *([f"ほか {rest:,} 列"] if rest > 0 else [])
        ]))

    return texts
