"""
表の列だけを使う推論パッケージ (風の速さと向きから場を求めるモデルなど) に渡した, 1 件
に 1 つの値の .npy と .npz を, 表にして読む部品

学習では, 場の配列と一緒に入れた条件の値を, 表の列にして読む. 新しいデータには求めたい
場が無いので, 値の配列だけが残る. 置き方は, 全ての値を 1 つの .npz に入れたもの, 全ての
件をまとめた値ごとのファイル (speed.npy), 値ごとのフォルダ (speed/000.npy), 計算ごとの
フォルダ (run_000/speed.npy), 計算ごとの .npz (run_000.npz)
"""
import re
import zipfile
from pathlib import Path
from typing import Iterator, Mapping, Optional

import numpy as np
import pandas as pd

from ml_inference.array_sets import NAME_BREAKS, pack_shapes

# 1 件ずつのファイルを読んだときに, どの件かを入れる列
ITEM_COLUMN = "件"

# 値として読む配列の型 (真偽, 整数, 小数, 文字)
VALUE_KINDS = "biufU"

# 名前の中の数字. 2 を 10 の前に並べる
DIGITS = re.compile(r"(\d+)")


def value_names(info: Mapping, columns: list[str]) -> dict[str, str]:
    """
    学習のときに表の列にした値の, フォルダかファイルでの名前を返す関数

    Parameters
    ----------
    info: Mapping
        推論パッケージのデータセットの dataset.yaml の中身
    columns: list[str]
        式が使う列

    Returns
    ----------
    names: dict[str, str]
        値の名前から, 列の名前 (名前を替えた記録の無い列は, 列の名前のまま)
    """
    kinds = (info.get("source") or {}).get("array_kinds") or {}
    places = {str(item["column"]): str(item["place"])
              for item in kinds.get("values") or []}
    names = {places.get(column, column): column for column in columns}

    return names


def held_values(path: Path) -> Iterator[tuple[tuple[str, ...], Path, str]]:
    """
    渡された場所にある配列を, 1 つずつ, 中身を読まずに並べる関数

    Parameters
    ----------
    path: Path
        .npz のファイルか, .npy か .npz を入れたフォルダ

    Yields
    ----------
    held: tuple[tuple[str, ...], Path, str]
        フォルダとファイルと配列の名前の並び, ファイル, .npz の中の名前 (.npy なら空)
    """
    single = path.is_file()
    for file in [path] if single else sorted(path.rglob("*.np[yz]")):
        inside = () if single else (
            *file.relative_to(path).parts[:-1], file.stem
        )
        if file.suffix.lower() == ".npy":
            yield inside, file, ""
            continue
        for name in pack_shapes(file):
            yield (*inside, *name.split("/")), file, name


def split_name(
    parts: tuple[str, ...], names: Mapping[str, str]
) -> Optional[tuple[str, tuple[str, ...]]]:
    """
    配列の場所を, 値の名前と, 件の名前に分ける関数

    Parameters
    ----------
    parts: tuple[str, ...]
        held_values の名前の並び
    names: Mapping[str, str]
        value_names の結果

    Returns
    ----------
    found: Optional[tuple[str, tuple[str, ...]]]
        値の名前と, 残りの名前の並び (値の名前が無ければ None. 000_speed のように, ファ
        イルの名前の一部でもよい)
    """
    for index, part in reversed([*enumerate(parts)]):
        if part in names:
            found = part, parts[:index] + parts[index + 1:]
            return found

    # speed と max_speed の両方があれば, 長い方
    stem = parts[-1]
    for name in sorted(names, key=len, reverse=True):
        for at in range(len(stem)):
            end = at + len(name)
            edges = stem[max(at - 1, 0):at], stem[end:end + 1]
            if stem[at:end] == name and all(
                not edge or NAME_BREAKS.fullmatch(edge) for edge in edges
            ):
                left = f"{stem[:max(at - 1, 0)]}{stem[end:]}"
                found = name, (*parts[:-1], *([left] if left else []))
                return found

    return None


def read_value(file: Path, name: str, label: str) -> np.ndarray:
    """
    1 つの配列を, 件ごとの値の並びとして読む関数

    Parameters
    ----------
    file: Path
        .npy か .npz のファイル
    name: str
        .npz の中の名前 (.npy なら空)
    label: str
        エラーの文に出す名前

    Returns
    ----------
    values: np.ndarray
        1 件に 1 つの値の並び

    Raises
    ----------
    ValueError
        読めないか, 数や文字でないか, 1 件が 2 つ以上の値を持つ場合
    """
    try:
        held = np.load(file, allow_pickle=False)
        values = np.asarray(held[name] if name else held)
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(
            f"{label} を読めません。数の配列にして、保存し直してください。"
        ) from error
    values = values.astype(str) if values.dtype.kind == "S" else values
    if values.dtype.kind not in VALUE_KINDS or (
        values.size != values.shape[0] if values.ndim else False
    ) and values.size != 1:
        raise ValueError(
            f"{label} は、形が {values.shape} の {values.dtype} の配列で、1 件に 1 "
            "つの値ではありません。この式には、1 件に 1 つの値を渡してください。"
        )
    values = values.reshape(-1)

    return values


def read_value_files(
    path: Path, info: Mapping, columns: list[str]
) -> Optional[pd.DataFrame]:
    """
    1 件に 1 つの値の .npy か .npz を, 1 行が 1 件の表にして返す関数

    Parameters
    ----------
    path: Path
        .npz のファイルか, フォルダ
    info: Mapping
        推論パッケージのデータセットの dataset.yaml の中身
    columns: list[str]
        式が使う列

    Returns
    ----------
    frame: Optional[pd.DataFrame]
        式が使う列と, 2 つ以上に分けたファイルなら ITEM_COLUMN の表 (件の名前の順. 値
        の無い件は欠損). 配列が無いか, 式が使う列が分からなければ None

    Raises
    ----------
    ValueError
        式が使う値が 1 つも無い列がある場合と, 値ごとに件の数が違う場合と, 値として読
        めない場合
    """
    if not columns:
        return None
    names, items, held = value_names(info, columns), {}, []
    for parts, file, name in held_values(path):
        held.append(parts)
        found = split_name(parts, names)
        if found is not None:
            place = file.relative_to(path).as_posix() if path.is_dir() else ""
            label = "/".join(part for part in (place, name) if part)
            items.setdefault(found[1], {})[names[found[0]]] = (
                label, read_value(file, name, label)
            )
    if not held:
        return None
    lost = [name for name, column in names.items()
            if not any(column in item for item in items.values())]
    if lost:
        raise ValueError(lost_text(path, lost, held))
    rows = [item_rows(key, items[key]) for key in sorted(items, key=order_of)]
    frame = pd.concat(rows, ignore_index=True)

    # 1 つのファイルに全ての件があれば, 名前では件を見分けられない
    named = all(items) and (len(items) > 1 or len(frame) == 1)
    frame = frame.reindex(columns=[
        *([ITEM_COLUMN] if named and ITEM_COLUMN not in columns else []),
        *columns
    ])

    return frame


def order_of(key: tuple[str, ...]) -> list[list]:
    """
    件の名前を, 数の順に並べるための値を返す関数

    Parameters
    ----------
    key: tuple[str, ...]
        件の名前の並び

    Returns
    ----------
    order: list[list]
        名前ごとの, 文字と数の並び
    """
    order = [[int(part) if index % 2 else part
              for index, part in enumerate(DIGITS.split(name))]
             for name in key]

    return order


def item_rows(
    key: tuple[str, ...], item: Mapping[str, tuple[str, np.ndarray]]
) -> pd.DataFrame:
    """
    同じ名前の件の値を, 表の行にする関数

    Parameters
    ----------
    key: tuple[str, ...]
        件の名前の並び
    item: Mapping[str, tuple[str, np.ndarray]]
        列の名前から, エラーの文に出す名前と, 値の並び

    Returns
    ----------
    rows: pd.DataFrame
        1 行が 1 件の表

    Raises
    ----------
    ValueError
        値ごとに件の数が違う場合
    """
    counts = {label: len(values) for label, values in item.values()}
    if len({*counts.values()}) > 1:
        told = "、".join(f"{label} は {count:,} 件"
                        for label, count in counts.items())
        raise ValueError(
            f"{told}で、件の数がそろっていません。同じ件を同じ順に並べて、保存し直"
            "してください。"
        )
    values = {column: values for column, (_, values) in item.items()}
    rows = pd.DataFrame({ITEM_COLUMN: "/".join(key), **values})

    return rows


def lost_text(
    path: Path, lost: list[str], held: list[tuple[str, ...]]
) -> str:
    """
    式が使う値が無いことと, 直し方を伝える文を返す関数

    Parameters
    ----------
    path: Path
        渡されたファイルかフォルダ
    lost: list[str]
        無い値の名前
    held: list[tuple[str, ...]]
        ある配列の名前の並び

    Returns
    ----------
    text: str
        画面の文
    """
    lowered = {part.lower(): part for parts in held for part in parts}
    close = {name: lowered[name.lower()] for name in lost
             if name.lower() in lowered}
    text = f"{path.name} に、この式が使う値 {'、'.join(lost)} がありません。"
    text += (
        f"{'、'.join(close.values())} ならあります。{'、'.join(close)} という名前"
        "にしてください。"
    ) if close else (
        "学習に使ったデータと同じ名前の .npy か .npz に、1 件に 1 つの値を入れてく"
        "ださい。表のファイル (CSV など) も使えます。"
    )

    return text
