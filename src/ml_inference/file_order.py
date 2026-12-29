"""
続けて記録したファイルが, 記録した順に読まれているかを確かめる処理

前後の行の値を使う式では, 行の順がそのまま時刻の順になる. フォルダのファイルは名前の
順に読むので, 数字の桁がそろっていないと 2 の前に 10 が来て, 違う時刻の値を組にする.
計算はできてしまい, 答えを見ても気付けないので, 計算する前に止める
"""
import re
import unicodedata
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ml_eda import Data, load_data

from ml_inference.dropped import listed
from ml_inference.formula_beside import BESIDE_TABLE
from ml_inference.formula_columns import (
    FILE_COLUMN, NEIGHBOR_STEP, TABLE_KINDS, neighbor_columns,
    source_columns, used_columns
)

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# フォルダに置いた表の, ファイルの場所の列
NAME_COLUMN = "file_name"

# 名前の中の数 (0.25 と 0.5 を逆の順と言わないように, 小数は 1 つの数とみなす)
NUMBER = re.compile(r"\d+(?:\.\d+)?")

# 読んだ順を確かめきれないことを伝える文を書く, 予測の表の attrs の鍵
ORDER_TOLD = "file_order"


def name_parts(name: str) -> tuple[tuple[str, ...], tuple[Decimal, ...]]:
    """
    名前を, 数字のほかの部分と数に分ける関数

    Parameters
    ----------
    name: str
        ファイルの場所

    Returns
    ----------
    parts: tuple[tuple[str, ...], tuple[Decimal, ...]]
        数字のほかの部分と, 前からの数 (桁の多い時刻でも比べられるように Decimal)
    """
    parts = (tuple(NUMBER.split(name)),
             tuple(Decimal(number) for number in NUMBER.findall(name)))

    return parts


def number_jump(names: list[str]) -> Optional[tuple[str, str]]:
    """
    名前の数が, 前の件より小さくなる所を返す関数

    数字のほかの部分が同じ名前だけを比べる. 数が 2 つ以上ある名前は, 前から順に比べ
    る (回の番号のように変わらない数は, 結果に影響しない)

    Parameters
    ----------
    names: list[str]
        同じ回のファイルの場所 (読んだ順)

    Returns
    ----------
    jump: Optional[tuple[str, str]]
        1 つ前の行のファイルと, 数が小さくなった行のファイル (無ければ None)
    """
    last: dict[tuple[str, ...], tuple[Decimal, ...]] = {}
    for place, name in enumerate(names):
        texts, numbers = name_parts(name)
        if numbers < last.get(texts, numbers):
            return names[place - 1], name
        last[texts] = numbers

    return None


def is_numbered(names: list[str]) -> bool:
    """
    名前の 1 か所の整数だけで, ファイルの順が決まるかを返す関数

    Parameters
    ----------
    names: list[str]
        同じ回のファイルの場所

    Returns
    ----------
    numbered: bool
        違いが 1 か所の整数だけなら True (日時のように数が何か所も変わる名前, 数字の
        ほかの部分も違う名前, 回と番号を「.」でつないだのかもしれない小数は False)
    """
    parts = [name_parts(name) for name in names]
    if len({texts for texts, _ in parts}) > 1:
        return False
    changed = [values for values in zip(*(numbers for _, numbers in parts))
               if len(set(values)) > 1]
    numbered = len(changed) == 1 and all(
        value.as_tuple().exponent == 0 for value in changed[0]
    )

    return numbered


def file_runs(bundle: "Bundle", data: Data) -> list[list[str]]:
    """
    読んだ順で前後を決めるファイルを, 回ごとに分けて返す関数

    Parameters
    ----------
    bundle: Bundle
        表の列か, 前後の行の値を使う式の推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    runs: list[list[str]]
        回ごとの, 読んだ順のファイルの場所 (2 件以上の回だけ). フォルダを読んだデー
        タでない場合, 前後の行の値を使わない式の場合, 時刻の列でも回を区切る式の場
        合 (時刻が戻った所を続いた行とみなさない) は空
    """
    frame = data.frame
    if data.kind in TABLE_KINDS or FILE_COLUMN not in frame:
        return []
    steps = bundle.dataset.recipe.get("steps") or []
    names = {*source_columns(steps, used_columns(bundle))}
    runs: list[list[str]] = []
    for step in steps:
        if step["op"] != NEIGHBOR_STEP or step.get("time") or not (
            names & {*neighbor_columns(step), *listed(step.get("run"))}
        ):
            continue
        files, by = frame[FILE_COLUMN].map(str), listed(step.get("by"))
        if not {*by} <= {*frame.columns}:
            # 列が足りないことは, 前処理をかける所で伝える
            continue
        parts = [files] if not by else [part for _, part in files.groupby(
            [frame[name] for name in by], dropna=False, sort=False
        )]
        runs += [part.tolist() for part in parts if len(part) > 1]

    return runs


def check_file_order(bundle: "Bundle", data: Data) -> None:
    """
    続けて記録したファイルを, 名前の数字の大きさの順に読んでいるかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        表の列か, 前後の行の値を使う式の推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        同じ回の中に, 数字の大きさの順ではない所がある場合
    """
    for names in file_runs(bundle, data):
        jump = number_jump(names)
        if jump:
            raise ValueError(
                f"フォルダのファイルは名前の順に読むので、{jump[0]} の次の行は "
                f"{jump[1]} です。名前の数字の大きさの順ではありません。名前の数"
                "字の桁をそろえて (0002、0010) 渡し直してください。"
            )


def plain_place(name: str) -> str:
    """
    表に書いた場所と, 読んだ場所を比べられる形にする関数

    Parameters
    ----------
    name: str
        ファイルの場所

    Returns
    ----------
    place: str
        区切りと Unicode の形をそろえ, 前後の空白と先頭の ./ を除いた場所
    """
    place = unicodedata.normalize("NFC", name.strip().replace("\\", "/"))
    while place.startswith("./"):
        place = place[2:]

    return place


def listed_places(data: Data) -> dict[str, int]:
    """
    フォルダに置いた表に書いた順を返す関数

    Parameters
    ----------
    data: Data
        フォルダを読んだデータ

    Returns
    ----------
    places: dict[str, int]
        ファイルの場所から, 表の行の番号 (表が無ければ空)
    """
    table = Path(str(data.source.get("root") or "")) / BESIDE_TABLE
    if not data.source.get("metadata") or not table.is_file():
        return {}
    names = load_data(table).frame.get(NAME_COLUMN, [])
    places = {plain_place(str(name)): row for row, name in enumerate(names)}

    return places


def order_note(bundle: "Bundle", data: Data) -> str:
    """
    名前から順が決まらないファイルを, 表とは違う順に読んだことを伝える文を返す関数

    表の行は, 記録した順に書いてあるとは限らないので, 計算は止めない

    Parameters
    ----------
    bundle: Bundle
        表の列か, 前後の行の値を使う式の推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    note: str
        文 (名前の数で順が決まるか, 表と同じ順なら空)
    """
    runs = [names for names in file_runs(bundle, data)
            if not is_numbered(names)]
    places = listed_places(data) if runs else {}
    for names in runs:
        known = [name for name in names if plain_place(name) in places]
        for before, after in zip(known, known[1:]):
            if places[plain_place(before)] > places[plain_place(after)]:
                return (
                    f"フォルダのファイルは名前の順に読むので、{before} の次の行"
                    f"は {after} です。表 ({BESIDE_TABLE}) の順とは違います。名"
                    "前の順が、続けて記録した順でなければ、違う時刻の行を組にし"
                    "て計算しています。その場合は、記録した順に並ぶ名前に替えて"
                    "渡し直してください。"
                )

    return ""
