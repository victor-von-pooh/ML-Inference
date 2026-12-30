"""
1 件に何種類かの数値の配列を使う推論パッケージ (力, 形, 温度から動いた量を求める
モデルなど) に渡したデータを, 置き方が学習と違っても, 学習のときの配列の名前で読む
ための部品

置き方は, 全ての種類を 1 つの .npz に入れたもの, 全ての件をまとめた種類ごとの
ファイル (force.npy), 種類ごとのフォルダ (force/000.npy), 計算ごとのフォルダ
(run_000/force.npy), 計算ごとの .npz (run_000.npz)
"""
import re
import zipfile
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

# 種類ごとの配列を組にして読む ML-EDA の設定. フォルダと, 1 つのファイルで名前が
# 違う. フォルダは, 名前の違う所を決めずに探す値にする
FOLDER_SETS, FILE_SETS = {"folders": "pair"}, {"extra_arrays": True}

# 全ての件をまとめたファイルを, 種類ごとに置いたフォルダを読む設定
STACKED_SETS = {"folders": "stacked"}

# .npy の先頭の軸を時刻として, 時刻ごとの件に分ける設定の名前
FRAMES_OPTION = "split_frames"

# 名前の違う所を決めて組にする, folders の値
SPLIT_WAYS = ("pair_folder", "pair_file")

# 種類ごとの配列を 1 件に集めて読む設定の名前と, その値の全て
FOLDERS_OPTION = "folders"
GATHERED_WAYS = (FOLDER_SETS[FOLDERS_OPTION], STACKED_SETS[FOLDERS_OPTION],
                 *SPLIT_WAYS)

# 名前の一部に種類を書いたファイル (000_force.npy) の, 名前の区切り
NAME_BREAKS = re.compile(r"[\s_.\-]+")


def set_names(info: dict) -> dict[str, str]:
    """
    学習のときに入力と組にして読んだ配列の, 列の名前と元の名前を返す関数

    Parameters
    ----------
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身

    Returns
    ----------
    names: dict[str, str]
        読んだデータの列の名前から, .npz の中かフォルダの名前 (組にした配列が無け
        れば空)
    """
    records = (info.get("source") or {}).get("paired_arrays") or []
    names = {str(item["column"]): str(item["place"]) for item in records}

    return names


def main_name(info: dict, options: dict) -> Optional[str]:
    """
    推論パッケージの入力の配列の名前を返す関数

    Parameters
    ----------
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    options: dict
        推論に渡した読み込みの設定

    Returns
    ----------
    name: Optional[str]
        推論で選んだ名前か, 学習のときの名前 (学習で組の配列を読んでいなければ
        None)
    """
    source = info.get("source") or {}
    records = source.get("paired_arrays") or []
    if not records:
        return None
    name = options.get("input") or (source.get("options") or {}).get(
        "input"
    ) or records[0].get("main")

    return name


def set_options(info: dict, is_file: bool, options: dict) -> dict:
    """
    学習と違う置き方のデータを, 学習のときの名前で組にして読む設定を返す関数

    Parameters
    ----------
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    is_file: bool
        渡されたのが 1 つのファイルか
    options: dict
        推論に渡した読み込みの設定

    Returns
    ----------
    given: dict
        読み込みの設定 (学習で組の配列を読んでいないか, 組にするかをユーザーが選ん
        でいれば空)
    """
    way = FILE_SETS if is_file else FOLDER_SETS
    if not set_names(info) or any(key in options for key in way):
        return {}
    names = {"input": main_name(info, {}),
             "target": (info["source"].get("options") or {}).get("target")}
    given = {**way, **{key: name for key, name in names.items() if name}}

    return given


def placed_options(
    path: Path, info: dict, options: dict, framed: Optional[bool]
) -> dict:
    """
    渡されたフォルダのすぐ下に入力の配列のファイル (force.npy) があるときに, それを
    全ての件をまとめた配列と 1 件の配列のどちらで読むかの設定を返す関数

    Parameters
    ----------
    path: Path
        渡されたファイルかフォルダ
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    options: dict
        推論に渡した読み込みの設定
    framed: Optional[bool]
        入力の配列のファイルが, 学習の 1 件を先頭の軸に並べた形か (どちらとも言え
        なければ None)

    Returns
    ----------
    given: dict
        読み込みの設定 (すぐ下に無いか, 読み方をユーザーが選んでいるか, 時刻を並べ
        た配列で学習していれば空)
    """
    name = main_name(info, options)
    chosen = any(key in options for key in ("folders", FRAMES_OPTION))
    if name is None or framed is None or chosen or (
        info["source"].get("options") or {}
    ).get(FRAMES_OPTION) or not (path / f"{name}.npy").is_file():
        return {}
    given = STACKED_SETS if framed else FOLDER_SETS

    return given


def needed_names(
    info: dict, columns: Iterable[str], options: dict
) -> list[str]:
    """
    推論パッケージが 1 件に使う配列の名前を返す関数

    Parameters
    ----------
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    columns: Iterable[str]
        推論パッケージが使う, 組の配列の列の名前
    options: dict
        推論に渡した読み込みの設定

    Returns
    ----------
    names: list[str]
        入力の配列と, 使う組の配列の名前 (組の配列を使わなければ空)
    """
    known, main = set_names(info), main_name(info, options)
    used = [known[column] for column in columns if column in known]
    names = [str(main), *used] if used and main else []

    return names


def learned_names(info: dict) -> set[str]:
    """
    学習のときに読んだ, 入力, 正解, 組の配列の名前を返す関数

    Parameters
    ----------
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身

    Returns
    ----------
    names: set[str]
        .npz の中かフォルダの名前
    """
    kept = (info.get("source") or {}).get("options") or {}
    names = {*set_names(info).values(), *(
        str(kept[name]) for name in ("input", "target") if kept.get(name)
    )}

    return names


def absent_names(source: dict, needed: list[str]) -> list[str]:
    """
    読んだデータに無い, 推論パッケージが使う配列の名前を返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data の source)
    needed: list[str]
        推論パッケージが 1 件に使う配列の名前

    Returns
    ----------
    names: list[str]
        無い配列の名前 (needed の順)
    """
    main = (source.get("arrays") or {}).get("input") or {}
    held = {main.get("name"), *(
        item["place"] for item in source.get("paired_arrays") or []
    )}
    names = [name for name in needed if name not in held]

    return names


def name_parts(file: Path, root: Path) -> set[str]:
    """
    配列のファイルの場所から, 種類の名前になりうるものを返す関数

    Parameters
    ----------
    file: Path
        配列のファイル
    root: Path
        渡されたフォルダ

    Returns
    ----------
    names: set[str]
        中のフォルダの名前と, ファイルの名前とその一部 (000_heat_map なら heat_map
        も)
    """
    breaks = [*NAME_BREAKS.finditer(file.stem)]
    starts = [0, *(found.end() for found in breaks)]
    ends = [*(found.start() for found in breaks), len(file.stem)]
    names = {*file.relative_to(root).parts[:-1], *(
        file.stem[start:end] for start in starts for end in ends if start < end
    )}

    return names


def packed_shape(archive: zipfile.ZipFile, entry: str) -> Optional[tuple]:
    """
    開いた .npz の中の 1 つの配列の形を, 頭だけを読んで返す関数

    Parameters
    ----------
    archive: zipfile.ZipFile
        開いた .npz
    entry: str
        中のファイルの名前 (force.npy など)

    Returns
    ----------
    shape: Optional[tuple]
        形 (配列として読めなければ None)
    """
    try:
        with archive.open(entry) as file:
            first = np.lib.format.read_magic(file) == (1, 0)
            read = np.lib.format.read_array_header_1_0 if first else (
                np.lib.format.read_array_header_2_0
            )
            shape: Optional[tuple] = tuple(read(file)[0])
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        shape = None

    return shape


def pack_shapes(path: Path) -> dict[str, Optional[tuple]]:
    """
    .npz の中の配列の名前と形を, 中身を読まずに返す関数

    Parameters
    ----------
    path: Path
        .npz のファイル

    Returns
    ----------
    shapes: dict[str, Optional[tuple]]
        配列の名前から形 (読めない配列は None. ファイルが読めなければ空)
    """
    try:
        with zipfile.ZipFile(path) as archive:
            shapes = {entry.removesuffix(".npy"): packed_shape(archive, entry)
                      for entry in archive.namelist()}
    except (OSError, zipfile.BadZipFile):
        shapes = {}

    return shapes


def item_shape(path: Path, name: Optional[str]) -> Optional[tuple]:
    """
    .npz の中の, 入力の配列の形を返す関数

    Parameters
    ----------
    path: Path
        .npz のファイル
    name: Optional[str]
        入力の配列の名前

    Returns
    ----------
    shape: Optional[tuple]
        形 (その名前が無くても, 配列が 1 つだけならその形. 決まらなければ None)
    """
    shapes = pack_shapes(path)
    if name not in shapes and len(shapes) == 1:
        name = next(iter(shapes))
    shape = shapes.get(str(name))

    return shape


def held_names(path: Path) -> set[str]:
    """
    渡された場所にある配列の名前になりうるものを返す関数

    Parameters
    ----------
    path: Path
        .npz か .npy のファイルか, それらを入れたフォルダ

    Returns
    ----------
    names: set[str]
        .npz では中の配列の名前. 他は, 渡されたフォルダと中のフォルダの名前と, ファ
        イルの名前とその一部 (読めないファイルでは空. .npz を並べたフォルダでは,
        その中の配列の名前も)
    """
    if path.suffix.lower() == ".npz" and path.is_file():
        names = {*pack_shapes(path)}
        return names
    names = {path.stem if path.is_file() else path.name}
    for file in path.rglob("*.np[yz]") if path.is_dir() else []:
        names |= name_parts(file, path)
        names |= {*pack_shapes(file)} if file.suffix == ".npz" else set()

    return names


def held_form(
    path: Path, name: str
) -> Optional[tuple[str, Optional[tuple], str]]:
    """
    渡された場所にある配列の, 画面に出す名前と, 形と, 型を返す関数

    Parameters
    ----------
    path: Path
        .npz のファイルか, .npy か .npz を入れたフォルダ
    name: str
        配列の名前

    Returns
    ----------
    form: Optional[tuple[str, Optional[tuple], str]]
        名前 (まとめた配列なら heat.npy, .npz を並べたフォルダなら run_000.npz/heat
        の形), 形 (1 件ずつのファイルなら, 始めのファイルの形), 型. 無ければ None.
        数値の型でなければ形は None で, 読めなければ型も空
    """
    file, label = path, name
    pack = next((
        place for place in sorted(path.rglob("*.npz"))
        if name in pack_shapes(place)
    ), None) if path.is_dir() else None
    if pack is not None:
        file, label = pack, f"{pack.relative_to(path).as_posix()}/{name}"
    elif path.is_dir():
        files = sorted(path.rglob("*.npy"))
        file = next((
            place for place in files
            if place.parent == path and place.stem == name
        ), None) or next((
            place for place in files if name in name_parts(place, path)
        ), None)
        if file is not None and file.stem == name:
            label = file.relative_to(path).as_posix()
    elif path.suffix.lower() != ".npz" or name not in held_names(path):
        file = None
    if file is None:
        return None
    try:
        held = np.load(file, mmap_mode="r", allow_pickle=False)
        array = held[name] if file.suffix.lower() == ".npz" else held
        numeric = array.dtype.kind in "biufc"
        form = (label, array.shape if numeric else None, str(array.dtype))
    except (ValueError, OSError, EOFError, KeyError, zipfile.BadZipFile):
        form = (label, None, "")

    return form


def unfit_advice(
    path: Path, info: dict, main: str, lacking: list[str]
) -> dict[str, str]:
    """
    渡された場所にはあるのに使えない配列の, 理由と直し方の文を返す関数

    Parameters
    ----------
    path: Path
        渡されたファイルかフォルダ
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    main: str
        入力の配列の名前
    lacking: list[str]
        読んだデータに無い, 推論パッケージが使う配列の名前

    Returns
    ----------
    advice: dict[str, str]
        配列の名前から, 画面の文 (件の数の違うものは, 1 つの文にまとめて先頭の名前に
        入れ, 残りは空. 場所に無い配列は入れない)
    """
    shapes = {str(item["place"]): tuple(item["shape"]) for item
              in (info.get("source") or {}).get("paired_arrays") or []}
    forms = {name: form for name in (main, *lacking)
             if (form := held_form(path, name)) is not None}
    first = forms.get(main)

    # 先頭の軸が件なのは, .npz の中と, まとめた配列のファイル
    packed = not path.is_dir() or (path / f"{main}.npy").is_file()
    count = first[1][0] if packed and first and first[1] else None
    advice, uneven = {}, []
    for name in lacking:
        if name not in forms or name == main:
            continue
        label, shape, dtype = forms[name]
        if shape is None:
            kind = f" (型 {dtype})" if dtype else ""
            advice[name] = (f"{label} は数値の配列として読めません{kind}。数値の型"
                            "にして、保存し直してください。")
        elif count is not None and shape and shape[0] != count:
            uneven.append(name)
        else:
            item = shape[1:] if packed else shape
            held = "1 件に 1 つの値" if item in ((), (1,)) else (
                f"1 件の形が {item}"
            )
            held = held if shape or not packed else "1 つだけの値"
            advice[name] = (
                f"{label} は {held}で、学習のときの {shapes.get(name, ())} の配列"
                "と違います。同じ形の配列にして、保存し直してください。"
            )
    if uneven and first is not None:
        told = "、".join(f"{forms[name][0]} は {forms[name][1][0]:,} 件"
                        for name in uneven)
        advice |= dict.fromkeys(uneven, "")
        advice[uneven[0]] = (
            f"{told}で、{first[0]} の {count:,} 件とそろっていません。先頭の軸に同"
            "じ件を同じ順に並べて、保存し直してください。"
        )

    return advice


def lacking_advice(
    path: Path, info: dict, needed: list[str], lacking: list[str]
) -> str:
    """
    足りない配列の名前と, 置き方を伝える文を返す関数

    場所にあるのに使えない配列では, その理由を伝える. 大文字と小文字だけの違う名前の
    配列があれば, その名前も伝える

    Parameters
    ----------
    path: Path
        渡されたファイルかフォルダ
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    needed: list[str]
        推論パッケージが 1 件に使う配列の名前
    lacking: list[str]
        そのうち, 渡されたデータに無いもの

    Returns
    ----------
    advice: str
        画面の文
    """
    listed = "、".join(needed)
    named = {
        file.parent for file in path.rglob("*.npy")
        if file.stem in learned_names(info)
    } if path.is_dir() else set()
    packs = path.is_dir() and any(
        {*pack_shapes(file)} & learned_names(info)
        for file in path.rglob("*.npz")
    )
    if path.suffix.lower() == ".npz":
        way = f"{listed} の配列を、件の順をそろえて 1 つの .npz に入れてください。"
    elif packs:
        way = f"どの .npz にも、{listed} の配列を入れてください。"
    elif path in named:
        way = f"{listed} という名前の .npy を、全てこのフォルダに入れてください。"
    elif named:
        way = (f"計算ごとのフォルダに、{listed} という名前の .npy を入れて、それら"
               "のフォルダを入れたフォルダを渡してください。")
    else:
        way = (f"{listed} の {len(needed)} つのフォルダに、同じ件の .npy を同じ名"
               "前で入れて、それらのフォルダを入れたフォルダを渡してください。")
    unfit = unfit_advice(path, info, needed[0], lacking)
    absent = [name for name in lacking if name not in unfit]
    lowered = {name.lower(): name for name in held_names(path)}
    close = {name: lowered[name.lower()] for name in absent
             if name.lower() in lowered}
    advice = "".join(unfit.values())
    if absent:
        advice += (f"{path.name} に、この推論パッケージが使う配列 "
                   f"{'、'.join(absent)} がありません。")
    if close:
        advice += (f"{'、'.join(close.values())} ならあります。"
                   f"{'、'.join(close)} という名前にしてください。")
    if len(close) < len(absent):
        advice += way

    return advice


def set_advice(info: dict, source: dict, columns: Iterable[str]) -> str:
    """
    読んであるデータに, 使う配列の列が無いときの文を返す関数

    Parameters
    ----------
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    source: dict
        読み込みの記録 (Data の source)
    columns: Iterable[str]
        推論パッケージが使う, 組の配列の列の名前

    Returns
    ----------
    advice: str
        画面の文 (学習で組の配列を読んでいないか, 場所の記録が無ければ空)
    """
    needed = needed_names(info, columns, {})
    lacking = absent_names(source, needed)
    place = source.get("path")
    advice = lacking_advice(Path(str(place)), info, needed, lacking) if (
        lacking and place
    ) else ""

    return advice
