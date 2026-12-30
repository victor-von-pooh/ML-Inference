"""
表の列だけを使う推論パッケージ (風の速さと向きから場を求めるモデルなど) に渡した, 1 件
に 1 つの値の .npy と .npz を, 表にして読む部品

学習では, 場の配列と一緒に入れた条件の値を, 表の列にして読む. 新しいデータには求めたい
場が無いので, 値の配列だけが残る. 置き方は, 全ての値を 1 つの .npz に入れたもの, 全ての
件をまとめた値ごとのファイル (speed.npy), 値ごとのフォルダ (speed/000.npy か
speed/speed_000.npy), 計算ごとのフォルダ (run_000/speed.npy), 計算ごとの .npz
(run_000.npz), 平らに並べたファイル (000_speed.npy)
"""
import re
import zipfile
from pathlib import Path
from typing import Iterator, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ml_inference.array_sets import NAME_BREAKS, pack_shapes

# 1 件ずつのファイルを読んだときに, どの件かを入れる列
ITEM_COLUMN = "件"

# 値として読む配列の型 (真偽, 整数, 小数, 文字)
VALUE_KINDS = "biufU"

# 名前の中の数字. 2 を 10 の前に並べる
DIGITS = re.compile(r"(\d+)")

# 文に並べる値の名前の数の上限
LISTED = 4

# .npy の行列を表として読んだときに, 名前の無い列に付く名前
ROW_COLUMN = re.compile(r"x\d+")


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
        .npz か .npy のファイルか, それらを入れたフォルダ

    Yields
    ----------
    held: tuple[tuple[str, ...], Path, str]
        フォルダとファイルと配列の名前の並び, ファイル, .npz の中の名前 (.npy なら空).
        名前が「.」で始まるファイルとフォルダは除く (OS が作るため)
    """
    single = path.is_file()
    files = [path] if single else [
        file for file in sorted(path.rglob("*"))
        if file.suffix.lower() in (".npy", ".npz") and not any(
            part.startswith(".") for part in file.relative_to(path).parts
        )
    ]
    for file in files:
        inside = (*file.relative_to(path).parts[:-1], file.stem) if (
            not single
        ) else ()
        if file.suffix.lower() == ".npy":
            yield inside or (file.stem,), file, ""
            continue
        for name in pack_shapes(file):
            yield (*inside, *name.split("/")), file, name


def without_name(part: str, name: str) -> Optional[str]:
    """
    フォルダかファイルの名前から, 値の名前を外す関数

    Parameters
    ----------
    part: str
        名前. 例: 000_speed
    name: str
        値の名前

    Returns
    ----------
    left: Optional[str]
        残り. 例: 000 (区切りで分かれた所に値の名前が無ければ None)
    """
    for at in range(len(part)):
        end = at + len(name)
        edges = part[max(at - 1, 0):at], part[end:end + 1]
        if part[at:end] == name and all(
            not edge or NAME_BREAKS.fullmatch(edge) for edge in edges
        ):
            left = part[:max(at - 1, 0)] + part[end if at else end + 1:]
            return left

    return None


def exact_places(
    held: list[tuple[str, ...]], name: str
) -> dict[int, tuple[str, ...]]:
    """
    値の名前がそのまま付いたフォルダかファイルの配列を探す関数

    Parameters
    ----------
    held: list[tuple[str, ...]]
        配列ごとの, フォルダとファイルと配列の名前の並び
    name: str
        値の名前

    Returns
    ----------
    places: dict[int, tuple[str, ...]]
        held の番号から, 値の名前を除いた, 件の名前の並び
    """
    places = {}
    for index, parts in enumerate(held):
        if name in parts:
            last = len(parts) - 1 - parts[::-1].index(name)
            places[index] = parts[:last] + parts[last + 1:]

    return places


def parted_places(
    held: list[tuple[str, ...]], name: str
) -> dict[int, tuple[str, ...]]:
    """
    000_speed のように, ファイルの名前の一部が値の名前の配列を探す関数

    Parameters
    ----------
    held: list[tuple[str, ...]]
        配列ごとの, フォルダとファイルと配列の名前の並び
    name: str
        値の名前

    Returns
    ----------
    places: dict[int, tuple[str, ...]]
        held の番号から, 値の名前を除いた, 件の名前の並び
    """
    places = {}
    for index, parts in enumerate(held):
        left = without_name(parts[-1], name)
        if left:
            places[index] = (*parts[:-1], left)

    return places


def bare_key(key: tuple[str, ...], name: str) -> tuple[str, ...]:
    """
    件の名前にも付いた値の名前を外す関数

    Parameters
    ----------
    key: tuple[str, ...]
        件の名前の並び. 例: ("speed_000",)
    name: str
        値の名前

    Returns
    ----------
    bare: tuple[str, ...]
        値の名前を外した並び. 例: ("000",)
    """
    lefts = [without_name(part, name) for part in key]
    bare = tuple(part if left is None else left
                 for part, left in zip(key, lefts) if left != "")

    return bare


def value_places(
    held: list[tuple[str, ...]], names: Sequence[str]
) -> dict[str, dict[int, tuple[str, ...]]]:
    """
    値ごとに, どの配列がどの件の値かを決める関数

    Parameters
    ----------
    held: list[tuple[str, ...]]
        配列ごとの, フォルダとファイルと配列の名前の並び
    names: Sequence[str]
        値の名前

    Returns
    ----------
    places: dict[str, dict[int, tuple[str, ...]]]
        値の名前から, held の番号と, 件の名前の並び. 名前がそのまま合うものがあれば,
        それだけを使う. 無ければ, 名前の一部が合うもののうち, 残りが件の名前とみなせ
        るものを使う
    """
    places = {name: exact_places(held, name) for name in names}
    parted = {name: {} if places[name] else parted_places(held, name)
              for name in names}

    # max_speed の max は件の名前とは限らないので, 数字があるか, 使う値の全てに同じ
    # 残りがあるときだけ, 件の名前とみなす
    shared = set.intersection(*({*found.values()} for found
                                in parted.values())) if len(names) > 1 else (
        set()
    )
    for name, found in parted.items():
        places[name] |= {index: key for index, key in found.items()
                         if key in shared or DIGITS.search(key[-1])}

    # speed/speed_000 のように, 件の名前にも値の名前が付くことがある. 外すと値どうし
    # で件がそろい, 別の件と同じ名前にならないときだけ外す
    bare = {name: {index: bare_key(key, name) for index, key in found.items()}
            for name, found in places.items()}
    counts = [len({key for found in way.values() for key in found.values()})
              for way in (places, bare)]
    apart = all(len({*found.values()}) == len(found)
                for found in bare.values())
    places = bare if apart and counts[1] < counts[0] else places

    return places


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
        .npz か .npy のファイルか, フォルダ
    info: Mapping
        推論パッケージのデータセットの dataset.yaml の中身
    columns: list[str]
        式が使う列

    Returns
    ----------
    frame: Optional[pd.DataFrame]
        式が使う列と, 2 つ以上に分けたファイルなら ITEM_COLUMN の表 (件の名前の順. 値
        の無い件は欠損). 配列が無いか, 式が使う列が分からないか, 名前の無い列を使う
        式に .npy の行列を渡したなら None

    Raises
    ----------
    ValueError
        式が使う値が 1 つも無い列がある場合と, 値ごとに件の数が違う場合と, 値として読
        めない場合
    """
    if not columns:
        return None
    names, held = value_names(info, columns), [*held_values(path)]
    if not held:
        return None
    parts = [item[0] for item in held]
    places = value_places(parts, [*names])
    lost = [name for name in names if not places[name]]
    if lost and path.suffix.lower() == ".npy" and path.is_file() and all(
        ROW_COLUMN.fullmatch(column) for column in columns
    ):
        return None
    if lost:
        raise ValueError(lost_text(path, lost, parts, [*names]))
    items: dict[tuple[str, ...], dict] = {}
    for name, found in places.items():
        for index, key in found.items():
            _, file, inner = held[index]
            place = file.relative_to(path).as_posix() if path.is_dir() else (
                "" if inner else path.name
            )
            label = "/".join(part for part in (place, inner) if part)
            items.setdefault(key, {})[names[name]] = (
                label, read_value(file, inner, label)
            )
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
    path: Path, lost: list[str], held: list[tuple[str, ...]],
    names: Sequence[str]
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
    names: Sequence[str]
        式が使う値の名前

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
    ) if close else saving_text(names)

    return text


def saving_text(names: Sequence[str]) -> str:
    """
    式が使う値を, どの名前のファイルに入れればよいかを伝える文を返す関数

    Parameters
    ----------
    names: Sequence[str]
        値の名前

    Returns
    ----------
    text: str
        画面の文
    """
    listed = "、".join(f"{name}.npy" for name in names[:LISTED]) + (
        " など" if len(names) > LISTED else ""
    )
    text = "1 件に 1 つの値を、" + (
        f"{listed} という名前で保存して渡してください。" if len(names) == 1 else
        f"{listed} という値ごとのファイルにしてフォルダに入れるか、その名前で 1 つ"
        "の .npz に入れてください。"
    ) + "表のファイル (CSV など) も使えます。"

    return text
