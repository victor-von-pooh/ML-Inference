"""
画像と領域の組のフォルダから, 次のモデルとも比べられる評価の件を取り分ける

画像と正解の領域は, 必ず同じ側に組のまま置く. どちらの側も images と masks を
並べたフォルダになるので, 次の問題のデータとしても, 評価のデータとしても, 元の
フォルダと同じように読める. 件の選び方は表と同じ (side_rules.py)
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ml_inference.bundle import Bundle
from ml_inference.folder_sides import CHANGED, EDITED, place_file
from ml_inference.learned import item_digest
from ml_inference.mask_pairs import (
    GROUP, IMAGES, MASKS, MaskPairs, compared_mark, mask_names, pair_folders,
    pair_options, read_pair, read_pairs, recorded_suffix, stem_of, used_marks
)
from ml_inference.ready import IMAGE_LOADER
from ml_inference.row_links import distinct_codes, loose_codes
from ml_inference.side_rules import (
    NotSetAside, check_free, picked_places, side_names
)

# 取り分けない理由の文
NO_RECORD = (
    "この推論パッケージには学習に使った画像の記録が無く、どの画像を学習に"
    "使ったかを見分けられないので、評価に使う件を取り分けられません。同じ"
    "学習の結果から推論パッケージを作り直すと、記録が残ります。"
)
NO_GROUPS = (
    "同じ人や同じ場所などのまとまりごとに分けて学習した推論パッケージです。"
    "どの画像がどのまとまりかが分からないと、評価と残りの両方に同じまとまりが"
    "入りうるので、評価に使う件を取り分けられません。画像の名前からまとまり"
    "への対応 (options の groups) を渡してください。"
)
ONLY_BACKGROUND = (
    "評価に使える画像の正解が、どれも背景だけです。クラスの領域がある画像が"
    "無いとモデルを比べられないので、評価に使う件を取り分けられません。"
)
SUFFIX_NAMES = (
    "画像の名前 {name} の終わりが、領域の名前の終わりに付く「{suffix}」と同じ"
    "です。取り分けると画像と領域を組にできなくなるので、評価に使う件を取り"
    "分けられません。"
)


@dataclass
class PairStates:
    # 件ごとの, 前処理をかけた後の画素の指紋 (読めない画像は None)
    pixels: list[Optional[bytes]]
    # 件ごとの, 学習か検証に使ったか
    learned: np.ndarray
    # 件ごとの, 評価に入れたときに 1 件として測るか
    counted: np.ndarray
    # 件ごとの, 正解に背景のほかのクラスの画素があるか
    shown: np.ndarray
    # 件ごとの, 正解にある領域の値 (領域が無ければ空)
    values: list[list[int]]
    # 件ごとの, 正解の領域の指紋 (領域が無いか, 値が 1 種類だけなら None)
    masks: list[Optional[bytes]]
    # 学習か検証に使った画像の記録のうち, フォルダに見つからないものの数
    missing: int


def is_grouped(bundle: Bundle) -> bool:
    """
    まとまりごとに分けて学習した推論パッケージかを返す関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ

    Returns
    ----------
    grouped: bool
        分け方が group か
    """
    split = bundle.dataset.info.get("split") or {}
    grouped = split.get("method") == GROUP

    return grouped


def pair_roots(path: Path, options: dict) -> tuple[Path, list[Path]]:
    """
    取り分けた 2 つの側の名前の元になるフォルダと, 元のデータのフォルダを返す
    関数

    Parameters
    ----------
    path: Path
        問題の元のデータ (images と masks を並べたフォルダか, 画像のフォルダ)
    options: dict
        読み込みの設定

    Returns
    ----------
    roots: tuple[Path, list[Path]]
        名前の元になるフォルダ (images の場所を渡されたら, その親) と, 中に
        書き出してはいけないフォルダ

    Raises
    ----------
    ValueError
        画像と領域のフォルダが決まらない場合
    """
    images, masks = pair_folders(path, pair_options(options))
    named = images.parent if images.name == IMAGES else images
    roots = (named, [path, images, masks])

    return roots


def read_states(bundle: Bundle, pairs: MaskPairs) -> PairStates:
    """
    画像と領域を 1 件ずつ読み, 学習に使ったかと, 測れるかを調べる関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    pairs: MaskPairs
        画像と領域の組

    Returns
    ----------
    states: PairStates
        件ごとの状態

    Raises
    ----------
    NotSetAside
        学習に使った画像の記録が無い場合
    ValueError
        領域を読めないか, 画像と画素が合わない場合
    """
    used = used_marks(bundle)
    if used is None:
        raise NotSetAside(NO_RECORD)
    shown_values = list(mask_names(bundle))
    total = len(pairs.places)
    learned, counted, shown = np.zeros((3, total), dtype=bool)
    pixels, values, masks, marks = [], [], [], set()
    for index in range(total):
        item = read_pair(bundle, pairs, index)
        mark = compared_mark(bundle, pairs, item, index)
        pixels.append(item.pixels)
        marks.add(mark)
        learned[index] = mark in used
        counted[index] = not item.reason and item.truth is not None
        values.append([] if item.truth is None
                      else np.unique(item.truth).tolist())
        masks.append(item_digest(item.truth) if len(values[-1]) > 1 else None)
        shown[index] = bool(np.isin(values[-1], shown_values).any())
    states = PairStates(pixels, learned, counted, shown, values, masks,
                        len(used - marks))

    return states


def has_groups(pairs: MaskPairs) -> bool:
    """
    まとまりの分かる画像が 1 枚でもあるかを返す関数

    Parameters
    ----------
    pairs: MaskPairs
        画像と領域の組

    Returns
    ----------
    found: bool
        まとまりを渡されていて, どれかの画像に当たるか
    """
    frame = pairs.rows.frame
    found = GROUP in frame.columns and bool(frame[GROUP].notna().any())

    return found


def check_groups(pairs: MaskPairs, data: str = "") -> None:
    """
    領域のある全ての画像の, まとまりが分かるかを確かめる関数

    Parameters
    ----------
    pairs: MaskPairs
        まとまりを渡された, 画像と領域の組
    data: str = ""
        例外の文に書く, データの呼び方

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        まとまりの分からない画像がある場合
    """
    frame = pairs.rows.frame
    lost = frame["id"][frame["mask"].notna() & frame[GROUP].isna()]
    if len(lost):
        start = f"{data}に、" if data else ""
        raise ValueError(
            f"{start}まとまり (options の groups) の分からない画像が "
            f"{len(lost):,} 枚あります (例: {lost.iloc[0]})。領域のある画像の"
            "全てに、まとまりの名前を付けてください。"
        )


def pair_places(
    bundle: Bundle, pairs: MaskPairs, states: PairStates
) -> dict[str, np.ndarray]:
    """
    評価に使う件と, 次の問題に渡す残りの件を選ぶ関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    pairs: MaskPairs
        画像と領域の組
    states: PairStates
        件ごとの状態

    Returns
    ----------
    places: dict[str, np.ndarray]
        evaluation と rest の, 件の位置

    Raises
    ----------
    NotSetAside
        学習に使った画像が見つからない場合と, 評価に使う件が無い場合
    ValueError
        領域のある画像の, まとまりが分からない場合
    """
    if states.missing:
        raise NotSetAside(EDITED)
    check_free(states.learned, "件")

    # 名前や形式や大きさが違っても, 前処理をかけると同じ画素になる画像
    codes = [distinct_codes(states.pixels)]
    grouped = is_grouped(bundle)
    if grouped:
        if not has_groups(pairs):
            raise NotSetAside(NO_GROUPS)
        check_groups(pairs)
        codes.append(loose_codes(pairs.rows.frame, [GROUP]))
    places = picked_places(states.learned, states.counted, codes, [], [],
                           "件", grouped)
    if not (states.shown & states.counted)[places["evaluation"]].any():
        raise NotSetAside(ONLY_BACKGROUND)

    return places


def place_pair(
    pairs: MaskPairs, target: Path, index: int, suffix: str
) -> None:
    """
    1 件の画像と領域を, images と masks に置く関数

    Parameters
    ----------
    pairs: MaskPairs
        画像と領域の組 (元のファイルは変えない)
    target: Path
        images と masks を並べたフォルダ
    index: int
        件の位置
    suffix: str
        place_pairs の suffix

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        置いた後に組にできなくなる名前か, 同じ名前になるファイルがある場合
    OSError
        書けない場合
    """
    frame = pairs.rows.frame
    name, mask = frame["path"].iloc[index], pairs.mask_path(index)
    place_file(pairs.image_path(index), target / IMAGES / name)
    if mask is None:
        return
    stem = frame["id"].iloc[index]
    if stem_of(f"{stem}{mask.suffix}", suffix) != stem:
        raise NotSetAside(SUFFIX_NAMES.format(name=stem, suffix=suffix))
    place_file(mask, (target / MASKS / name).with_name(
        f"{stem}{mask.suffix}"
    ))


def place_pairs(
    pairs: MaskPairs, target: Path, picked: np.ndarray, suffix: str
) -> None:
    """
    選んだ件の画像と領域を, images と masks に置く関数

    領域の名前は画像にそろえる. 元の名前の終わりに付く文字を, 次の問題や別の
    推論パッケージに伝えなくても組にできる

    Parameters
    ----------
    pairs: MaskPairs
        画像と領域の組 (元のファイルは変えない)
    target: Path
        置くフォルダ (まだ無い)
    picked: np.ndarray
        件の位置
    suffix: str
        置いた後に設定を渡さずに読むと, 領域の名前の終わりから除かれる文字

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        置いた後に組にできなくなる名前か, 同じ名前になるファイルがある場合
    OSError
        書けない場合
    """
    for name in (IMAGES, MASKS):
        (target / name).mkdir(parents=True)
    for index in picked:
        place_pair(pairs, target, index, suffix)


def check_pairs(
    bundle: Bundle, pairs: MaskPairs, target: Path, picked: np.ndarray,
    options: dict
) -> None:
    """
    書いたフォルダを読み直すと, 選んだ画像と領域が同じ組になることを確かめる
    関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    pairs: MaskPairs
        元の組
    target: Path
        書いたフォルダ
    picked: np.ndarray
        選んだ件の位置
    options: dict
        書いたフォルダの読み込みの設定

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        件か中身が違う場合
    """
    try:
        again = read_pairs(bundle, target, options)
    except ValueError as error:
        raise NotSetAside(CHANGED) from error
    before = pairs.rows.frame.iloc[picked].reset_index(drop=True)
    after = again.rows.frame
    same = before.drop(columns="mask").equals(after.drop(columns="mask")) and (
        before["mask"].isna().equals(after["mask"].isna())
    ) and again.unused == 0
    if not same or again.contents != [pairs.contents[index]
                                      for index in picked]:
        raise NotSetAside(CHANGED)


def write_pairs(
    bundle: Bundle, path: Path, directory: Path, options: dict
) -> tuple[dict[str, dict], int]:
    """
    件を選び, 画像と領域の組を 2 つのフォルダに置いて確かめる関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    path: Path
        問題の元のデータ (images と masks を並べたフォルダか, 画像のフォルダ)
    directory: Path
        書くディレクトリ
    options: dict
        読み込みの設定 (mask_pairs.PAIR_OPTIONS)

    Returns
    ----------
    written: tuple[dict[str, dict], int]
        evaluation と rest の, path (フォルダの名前), rows, options, loader
        と, どちらにも入れなかった画像と領域の数

    Raises
    ----------
    NotSetAside
        取り分けられない場合
    ValueError
        画像と領域を組にできない場合と, まとまりが分からない場合
    OSError
        書けない場合
    """
    # 元のフォルダ
    pairs = read_pairs(bundle, path, options)
    places = pair_places(bundle, pairs, read_states(bundle, pairs))
    suffix = recorded_suffix(bundle, {})
    names = side_names(pair_roots(path, options)[0])
    groups = pairs.rows.frame.get(GROUP)

    # 2 つの側. まとまりは, それぞれの側にある画像の分だけを渡す
    sides = {}
    for side, picked in places.items():
        target = directory / names[side]
        place_pairs(pairs, target, picked, suffix)
        given = {} if groups is None else {"groups": {
            stem: group for stem, group in zip(
                pairs.rows.frame["id"].iloc[picked], groups.iloc[picked]
            ) if group is not None
        }}
        check_pairs(bundle, pairs, target, picked, given)
        sides[side] = {"path": names[side], "rows": len(picked),
                       "options": given, "loader": IMAGE_LOADER}

    return sides, pairs.unused
