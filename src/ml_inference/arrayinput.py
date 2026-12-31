"""
数値の配列の推論で渡したファイルかフォルダを, 学習のときと同じ 1 件の並びで
読む

読むのは ML-EDA の読み込み. 置き方 (1 つのファイルか, 1 件 1 ファイルの
フォルダか) が学習と違っても読めるように, 読み込みを場所から選び, 学習の
ときの設定のうち使えないものを外し, チャンネルの軸を学習のときにそろえる.
1 件に何種類かの配列を使う推論パッケージでは, 学習のときの配列の名前で組にする
"""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from ml_eda import Data, detect, load_data

from ml_inference.array_sets import (
    FOLDER_SETS, FOLDERS_OPTION, FRAMES_OPTION, GATHERED_WAYS, SPLIT_WAYS,
    STACKED_SETS, absent_names, held_names, item_shape, lacking_advice,
    learned_names, main_name, name_parts, needed_names, placed_options,
    set_names, set_options
)
from ml_inference.arrays import (
    channel_first, raw_axes, raw_shape, taken_shape
)
from ml_inference.hdf5_place import opened_place
from ml_inference.sentences import inner
from ml_inference.uneven import LENGTH_OPTIONS, fitted_side, same_lengths

# ML-EDA の読み込みの名前 (1 つのファイルに全ての件, 1 件 1 ファイル)
FILE_LOADER, FOLDER_LOADER = "array_file", "array_folder"

# 配列のファイルの拡張子
ARRAY_SUFFIXES = (".npz", ".npy")

# 1 件を 1 つの .npz に入れたデータを読める ML-EDA か (前のバージョンでは, 1 つの
# .npz をいつも, 全ての件を並べたファイルとして読む)
READS_PACKS = find_spec("ml_eda.npzfiles") is not None

# 置き方ごとに意味が変わる読み込みの設定 (ファイルでは配列の名前, フォルダ
# では正解の場所の列)
PLACE_OPTIONS = ("input", "target")

# ML-EDA が, 名前から入力と正解の配列だと分かる名前
USUAL_NAMES = {"input": "x", "target": "y"}

# 入力にする配列をファイルから決められないときの, ML-EDA のエラーの文の一部
CHOOSE_INPUT = "「入力の配列」で、ある配列 ("


def evened(shape: tuple, side: dict) -> tuple:
    """
    長さをそろえて学習した軸の長さを, 学習の長さに替えた形を返す関数

    学習と長さの違う件を並べたファイルでも, 件の軸を見分けられるようにするため

    Parameters
    ----------
    shape: tuple
        ファイルの配列の形
    side: dict
        学習の配列の説明 (arrays の input)

    Returns
    ----------
    even: tuple
        替えた形 (長さをそろえていない学習では, 渡した形)
    """
    fitted = fitted_side(side)
    if not fitted:
        return shape

    # 足りない軸や多い軸は, 先頭の軸とみなす. 長さ 1 の軸は 1 件に足した軸のこと
    # もあるので, 替えない
    raw, axis = raw_shape(side), fitted["axis"]
    place = axis + len(shape) - len(raw)
    if place < 0 or shape[place] == 1:
        return shape
    even = (*shape[:place], raw[axis], *shape[place + 1:])

    return even


def is_single(shape: tuple, side: dict) -> bool:
    """
    .npy の配列の形が, 学習の 1 件だけのものかを返す関数

    Parameters
    ----------
    shape: tuple
        .npy の配列の形
    side: dict
        学習の入力の配列の説明 (arrays の input)

    Returns
    ----------
    single: bool
        学習の 1 件と同じ形か, 先頭の軸を除いても学習の 1 件と合わず, 軸が
        学習の 1 件より多くなければ True
    """
    # 1 チャンネルの件は, 長さ 1 の軸を足しても省いても同じ 1 件. 値が
    # 1 つの件は, 軸の無い 1 つの数にもなる
    space = raw_shape({**side, "channel_axis": None})
    raw, shape = raw_shape(side), evened(shape, side)
    items = {raw}
    if side["shape"][0] == 1:
        items |= {space, (1, *space), (*space, 1)}
        if space == (1,):
            items.add(())

    # 学習の 1 件が (16, 12) のときの (1, 16, 12) は, 1 件だけを並べた配列.
    # 軸を足した 1 件として読むと, チャンネルの軸を無しと選んで学習した
    # ときに, 空間の軸が 1 つ多くなって推論できない
    stacked = shape not in (raw, ()) and shape[1:] in items
    single = not stacked and (shape in items or len(shape) <= len(raw))

    return single


def holds_frames(
    path: Path, side: dict, name: Optional[str] = None
) -> Optional[bool]:
    """
    フォルダの配列が, 1 回の計算の全ての時刻を並べたものかを, 形から決める関数

    学習と違う置き方でも読めるように, 学習のときの設定より先に見る. 今の時刻だけ
    を 1 件ずつ渡すことも, 計算の全ての時刻をまとめて渡すこともできる

    Parameters
    ----------
    path: Path
        .npy か 1 件を入れた .npz か, それらを入れたフォルダ
    side: dict
        学習の入力の配列の説明 (arrays の input)
    name: Optional[str] = None
        入力の配列の名前 (何種類かの配列が混ざるフォルダか .npz で, 形を見るもの)

    Returns
    ----------
    framed: Optional[bool]
        始めのファイルが, 学習の 1 件を時刻の順に並べた形なら True, 1 件の形なら
        False (どちらでもないか, 読めなければ None)
    """
    files = [path] if path.is_file() else sorted(
        place for place in path.rglob("*.npy") if place.is_file()
    ) or sorted(path.rglob("*.npz"))
    files = [place for place in files if path.is_dir() and (
        name in name_parts(place, path)
    )] or files
    shape = file_shape(files[0], name or side.get("name")) if files else None
    if shape is None:
        return None

    # 長さ 1 の軸は, 1 件に足した軸のこともあるので, 時刻とはみなさない
    raw = raw_shape(side)
    framed = None
    if evened(shape, side)[1:] == raw and shape[0] > 1:
        framed = True
    elif len(shape) <= len(raw):
        framed = False

    return framed


def file_shape(path: Path, name: Optional[str]) -> Optional[tuple]:
    """
    ファイルの中の入力の配列の形を, 中身を読まずに返す関数

    Parameters
    ----------
    path: Path
        .npy か .npz のファイル
    name: Optional[str]
        入力の配列の名前 (.npz の中から選ぶ)

    Returns
    ----------
    shape: Optional[tuple]
        形 (読めないか, .npz のどの配列か決まらなければ None)
    """
    if path.suffix.lower() == ".npz":
        shape = item_shape(path, name)
        return shape
    try:
        shape = np.load(path, mmap_mode="r", allow_pickle=False).shape
    except (ValueError, OSError, EOFError):
        shape = None

    return shape


def array_loader(
    path: Path, side: dict, framed: bool = False, name: Optional[str] = None
) -> str:
    """
    渡した場所を読む, 数値の配列の読み込みの名前を返す関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ
    side: dict
        学習の入力の配列の説明 (arrays の input)
    framed: bool = False
        1 回の計算の時刻を並べた配列で学習したか
    name: Optional[str] = None
        入力の配列の名前 (None なら, 学習のときの入力の名前)

    Returns
    ----------
    loader: str
        フォルダと, 1 件だけの .npy か .npz と, 1 回の計算の .npy か .npz は
        array_folder, 他は array_file
    """
    # 頭の形だけで見分ける. 読めないファイルの理由は読み込みが出す
    if path.is_dir():
        return FOLDER_LOADER
    if path.suffix.lower() == ".npz" and not READS_PACKS:
        return FILE_LOADER
    shape = file_shape(path, name or side.get("name"))
    loader = FOLDER_LOADER if shape is not None and (
        framed or is_single(shape, side)
    ) else FILE_LOADER

    return loader


def same_axes(data: Data, side: dict) -> Data:
    """
    入力の 1 件を, 学習のときと同じチャンネルの軸で読むデータにする関数

    チャンネルの多い入力 (12 誘導の心電図など) の軸は, 組になる正解の形から
    決まる. 正解の無いデータでは決められず, 別の軸として読まれるため

    Parameters
    ----------
    data: Data
        読んだデータ (source の arrays に, 読んだときの軸)
    side: dict
        学習の入力の配列の説明 (arrays の input)

    Returns
    ----------
    aligned: Data
        元の形が学習と同じで軸だけが違えば, 学習の軸で読むデータ. 他は
        渡したデータのまま
    """
    found = (data.source.get("arrays") or {}).get("input")
    if found is None or found["channel_axis"] == side["channel_axis"] or (
        raw_shape(found) != raw_shape(side)
    ):
        return data

    # メモリーの並びもそろえる (並びが違うと, 同じ値でもモデルの計算の
    # 丸めが変わるため)
    aligned = replace(
        data,
        item_loader=lambda index: np.ascontiguousarray(channel_first(
            raw_axes(data.load_item(index), found["channel_axis"]),
            side["channel_axis"]
        )),
        source={**data.source, "arrays": {
            **data.source["arrays"],
            "input": {**found, "shape": list(taken_shape(side)),
                      "channel_axis": side["channel_axis"]},
        }}
    )

    return aligned


def name_advice(info: dict, options: dict, switched: bool) -> str:
    """
    読み込みの設定を選び直さなくても読める, .npz の配列の名前を返す関数

    Parameters
    ----------
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    options: dict
        推論に渡した読み込みの設定
    switched: bool
        学習と違う読み込みで読むか (学習のときの名前は使えない)

    Returns
    ----------
    advice: str
        「入力を x、正解を y という名前で」の形の文の一部 (正解が 1 件に 1 つ
        の値の推論パッケージでは「入力を x という名前で」)
    """
    # 推論の設定で選んだ名前, 学習のときの名前, 決まった名前の順. 正解が
    # 1 件に 1 つの値 (クラスか数) なら, 正解の配列は無い
    names = {}
    for key, usual in USUAL_NAMES.items():
        side = info["arrays"][key]
        if side is not None:
            names[key] = options.get(key) or (
                usual if switched else side["name"]
            )
    truth = f"、正解を {names['target']}" if "target" in names else ""
    advice = f"入力を {names['input']}{truth} という名前で"

    return advice


def read_problem(path: Path, error: Exception) -> str:
    """
    場所を読めない理由と直し方の文を返す関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ
    error: Exception
        数値の配列の読み込みのエラー

    Returns
    ----------
    problem: str
        読み込みのエラーの文. どの読み込みでも読めないフォルダ (.npz を
        並べたフォルダなど) と他の形式のファイル (.mat など) は, ML-EDA が
        その形に合わせて出す案内
    """
    if path.suffix.lower() not in ARRAY_SUFFIXES and not detect(path):
        try:
            load_data(path)
        except ValueError as found:
            error = found
    text = inner(error)
    problem = (f"{text}。" if text.startswith(path.name)
               else f"{path.name} を読めません。{text}。")

    return problem


def unsure_inputs(source: dict) -> list[str]:
    """
    入力の配列を決められないファイルの, 入力に選べる配列の名前を返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data の source)

    Returns
    ----------
    names: list[str]
        入力に選べる配列の名前. 入力が名前か設定で決まったときと, 正解が
        名前か設定で決まり, 残りの配列が 1 つだけのときは空
    """
    # フォルダの記録には, 並びの順で決めた配列 (guessed) の欄が無い
    choice = source.get("array_choice") or {}
    guessed = choice.get("guessed") or []
    target = source["arrays"]["target"]
    known = [target["name"]] if target and "target" not in guessed else []
    names = [name for name in choice.get("candidates") or []
             if name not in known]
    if "input" not in guessed or len(names) == 1:
        names = []

    return names


def load_problem(
    path: Path, error: Exception, info: dict, needed: list[str]
) -> str:
    """
    数値の配列を読めない理由と直し方の文を返す関数

    推論パッケージが使う配列が無いために読めないときは, その名前を伝える. ただし,
    入力の配列だけが無く, 学習のときに無かった名前の配列があるときは, 名前を変えて
    保存したことがあるので, 選べる配列を伝える読み込みの文のままにする

    Parameters
    ----------
    path: Path
        ファイルかフォルダ
    error: Exception
        数値の配列の読み込みのエラー
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    needed: list[str]
        推論パッケージが 1 件に使う配列の名前 (先頭は入力の配列)

    Returns
    ----------
    problem: str
        画面の文
    """
    held = held_names(path)
    lacking = [name for name in needed if name not in held]
    renamed = lacking == needed[:1] and path.is_file() and (
        held - learned_names(info)
    )
    problem = lacking_advice(path, info, needed, lacking) if (
        lacking and not renamed
    ) else read_problem(path, error)

    return problem


def load_arrays(path: Path, loader: str, options: dict, loose: bool) -> Data:
    """
    数値の配列を読む関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ
    loader: str
        読み込みの名前
    options: dict
        読み込みの設定
    loose: bool
        組にする所を決めた設定で読めなければ, 決めずに読み直すか. 種類ごとのフォル
        ダで学習した推論パッケージに, 計算ごとのフォルダを渡すことがある

    Returns
    ----------
    data: Data
        読んだデータ
    """
    try:
        data = load_data(path, loader=loader, **options)
    except ValueError:
        if not loose or options.get("folders") not in SPLIT_WAYS:
            raise
        data = load_data(path, loader=loader, **{**options, **FOLDER_SETS})

    return data


def read_arrays(
    path: Path, info: dict, options: dict, columns: Iterable[str] = ()
) -> Data:
    """
    数値の配列のファイルかフォルダを, 学習のときと同じ 1 件の並びで読む関数

    Parameters
    ----------
    path: Path
        .npz か .npy のファイルか, .npy を入れたフォルダか, HDF5
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    options: dict
        読み込みの設定 (学習のときの設定に上書きする)
    columns: Iterable[str] = ()
        推論パッケージが使う, 入力と組にした配列の列の名前

    Returns
    ----------
    data: Data
        読んだデータ

    Raises
    ----------
    ValueError
        読めない場合, 入力の配列を決められない場合, 使う配列が足りない場合
    """
    # HDF5 は広げた場所を読む. 読めない理由は .npz の名前で書いてあるので, 広げたこと
    # を先に伝える
    place = opened_place(path)
    if place != path:
        try:
            data = read_arrays(place, info, options, columns)
        except ValueError as error:
            raise ValueError(
                f"{path.name} は、中の配列を .npz に広げて読んでいます。"
                f"{inner(error)}。"
            ) from error
        return data

    # 表や画像など, 数値の配列でないファイル
    if path.is_file() and path.suffix.lower() not in ARRAY_SUFFIXES and (
        detect(path)
    ):
        raise ValueError(
            f"{path.name} は数値の配列のファイルではありません。.npz か .npy "
            "のファイルか、.npy を入れたフォルダを選んでください。"
        )

    # 学習と違う読み込みでは, 学習のときの配列の名前は使えない (フォルダで
    # 学習した名前 targets は .npz に無い). 何種類かの配列を組にして学習したと
    # きは, 名前がどの置き方でも同じなので使う
    side = info["arrays"]["input"]
    recorded = info.get("source") or {}
    kept = recorded.get("options") or {}
    loader = array_loader(path, side, bool(kept.get(FRAMES_OPTION)),
                          main_name(info, options))
    switched = loader != recorded.get("loader")
    given = {
        name: value for name, value in kept.items()
        if not (switched and name in (*PLACE_OPTIONS, FRAMES_OPTION))
    }
    framed = holds_frames(path, side, main_name(info, options)) if (
        loader == FOLDER_LOADER
    ) else None
    if framed or (framed is False and FRAMES_OPTION in given):
        given[FRAMES_OPTION] = framed
    sets = set_options(info, loader == FILE_LOADER, options) if (
        switched
    ) else {}
    given |= sets | placed_options(path, info, options, framed)
    if given.get("folders") == STACKED_SETS["folders"]:
        given.pop(FRAMES_OPTION, None)
        framed = True
    if framed or loader == FILE_LOADER:
        # 並べたファイルの件はどれも同じ長さなので, 読んだ後でそろえる
        for name in LENGTH_OPTIONS:
            given.pop(name, None)
    switched = switched and not sets
    needed = needed_names(info, columns, options)
    try:
        # 学習のときの名前があれば, 組にする所を決めなくても取り違えない
        data = load_arrays(
            path, loader, {**given, **options},
            "folders" not in options and bool(set_names(info))
        )
    except Exception as error:
        problem = load_problem(path, error, info, needed)
        if CHOOSE_INPUT in problem:
            names = name_advice(info, options, switched)
            problem += f"{names}保存し直しても読めます。"
        raise ValueError(problem) from error

    # 名前を渡さずに読んだファイルで, 並びの順だけで選んだ配列を入力に
    # しない (正解を入力にして推論しても, 形が同じだと気付けないため)
    unsure = unsure_inputs(data.source) if switched else []
    if unsure:
        raise ValueError(
            f"{path.name} のどの配列が入力かを決められません。"
            f"{name_advice(info, options, switched)}保存し直すか、読み込みの"
            "設定の「入力の配列」で選んでください (選べる配列: "
            f"{'、'.join(unsure)})。"
        )
    lacking = absent_names(data.source, needed)
    if lacking:
        raise ValueError(lacking_advice(path, info, needed, lacking))
    data = same_axes(same_lengths(data, info), side)

    return data


def shape_advice(data: Data, side: dict) -> str:
    """
    入力の形が学習と違うときの, 直し方の文を返す関数

    Parameters
    ----------
    data: Data
        読んだデータ
    side: dict
        学習の入力の配列の説明 (arrays の input)

    Returns
    ----------
    advice: str
        元の軸の並びの形で書いた直し方
    """
    # 1 件 1 ファイルなら, 件の軸は無い
    raw, fitted = raw_shape(side), fitted_side(side)
    single = data.source.get("loader") == FOLDER_LOADER
    free = "" if not fitted else (
        f"{fitted['axis'] + (1 if single else 2)} 番目の軸の長さは、学習と違ってい"
        "てもかまいません。"
    )
    if single:
        advice = (f"1 件の .npy を、学習と同じ {raw} の形で保存し直してくださ"
                  "い。1 回の計算の時刻をまとめて渡すなら、時刻を先頭の軸に並べ"
                  f"た (時刻の数, {', '.join(map(str, raw))}) の形です。{free}")
        return advice
    sizes = ", ".join(map(str, raw))
    advice = (f"学習と同じ形の件を先頭の軸に並べた (件数, {sizes}) の配列で"
              f"保存し直してください。1 件だけなら (1, {sizes}) です。{free}")

    return advice


def missing_target(source: Any, info: dict, options: dict) -> str:
    """
    渡したデータに正解の配列が無いことと, 比べるための直し方の文を返す関数

    Parameters
    ----------
    source: Any
        推論に渡したデータ (場所か ML-EDA で読んだデータ)
    info: dict
        推論パッケージのデータセットの dataset.yaml の中身
    options: dict
        推論に渡した読み込みの設定

    Returns
    ----------
    reason: str
        起きたことと直し方
    """
    # 渡した場所と読み方
    recorded = info.get("source") or {}
    if isinstance(source, Data):
        place = source.source.get("path")
        loader = source.source.get("loader")
    else:
        place = source if isinstance(source, (str, Path)) else None
        loader = None if place is None else array_loader(
            opened_place(Path(place).expanduser()), info["arrays"]["input"]
        )
    if place is not None and Path(place).suffix.lower() == ".npy":
        reason = ("渡した .npy には入力の配列しか無いので、正解と比べていません。"
                  "比べるときは、入力と正解の配列を 1 つの .npz に入れてください。")
        return reason

    # 学習のときの名前は, 学習と同じ読み方のときと, 何種類かの配列を組にして学習
    # したときだけ使っている
    switched = loader not in (None, recorded.get("loader")) and not (
        set_options(info, loader == FILE_LOADER, options)
    )
    name = options.get("target") or (
        None if switched else info["arrays"]["target"]["name"]
    )
    if loader == FOLDER_LOADER and name in (None, "targets"):
        reason = ("渡したフォルダに正解の配列が見つからないので、正解と比べて"
                  "いません。比べるときは、入力の .npy を inputs、正解の .npy "
                  "を targets のフォルダに、同じファイル名で置いてください。")
        return reason
    head = f"正解の配列「{name}」" if name else "正解の配列"
    if loader != FOLDER_LOADER:
        fix = f"{name_advice(info, options, switched)}保存し直す"
    elif set_names(info) or (
        (recorded.get("options") or {}).get(FOLDERS_OPTION) in GATHERED_WAYS
    ):
        fix = f"入力の配列と同じ置き方で、正解の配列を {name} という名前で置く"
    else:
        fix = ("metadata.csv の、正解の .npy の場所を書いた列の名前を "
               f"{name} にする")
    reason = (f"渡したデータに{head}が見つからないので、正解と比べていません。"
              f"比べるときは、{fix}か、読み込みの設定の「正解の配列」で選んで"
              "ください。")

    return reason
