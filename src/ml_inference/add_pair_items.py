"""
画像と領域の組の評価に, 後から集めた件を足す

images と masks を並べた新しいフォルダに, 今の評価の組と足す組を置く. 領域の名前は
画像にそろえる (pair_sides.py と同じ). 件の選び方は, 画像や音声のフォルダと同じ
(add_folder_items.py)
"""
import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ml_inference.add_folder_items import key_marks, name_codes, side_marks
from ml_inference.add_item_reasons import (
    ItemFindings, cause_notes, counted_causes, first_twins, kept_notes,
    key_example, known_places, refused_items, twin_example
)
from ml_inference.add_rules import (
    ADDED, EDITED, EVALUATION, ITEMS_END, Model, NotAdded, added_name,
    check_keys, chosen_rows, merged_options, named_list, reading
)
from ml_inference.mask_pairs import (
    GROUP, MaskPairs, read_pairs, recorded_suffix, stem_of
)
from ml_inference.pair_sides import (
    PairStates, check_groups, has_groups, is_grouped, pair_roots, place_pair,
    place_pairs, read_states
)
from ml_inference.ready import IMAGE_LOADER
from ml_inference.row_links import distinct_codes
from ml_inference.side_rules import NotSetAside

# 件を足せない理由の文
NO_GROUPS = (
    "{place}で学習した推論パッケージは、同じ人や同じ場所などのまとまりごとに"
    "分けて学習しています。{data}のどの画像がどのまとまりかが分からないと、学習に"
    f"使ったまとまりの画像が評価に入りうるので、{ITEMS_END}画像の名前からまと"
    "まりへの対応 (options の groups) を渡してください。"
)
SUFFIX_NAMES = (
    "画像の名前 {name} の終わりが、領域の名前の終わりに付く「{suffix}」と同じ"
    "です。画像と領域を組にできなくなるので、" + ITEMS_END
)
CHANGED = (
    "件を足すと、画像と領域が元と違う組として読まれるので、" + ITEMS_END
)

# 足した結果に添える知らせの文
UNPAIRED = (
    "足すデータに、組にならないので使わなかったファイルが {:,} 個あります (例: "
    "{})。画像の見つからない領域、フォルダの外を指すリンク、深い所のフォルダにある"
    "ファイルは使いません。使うなら、画像と同じ名前の領域を、images と masks の"
    "すぐ下に置いて、足し直してください。"
)


@contextlib.contextmanager
def reading_pairs(
    data: str, path: Path, position: Optional[int] = None
) -> Iterator[None]:
    """
    中で画像と領域を読めなかったときの文に, どのデータのことかを書く関数

    Parameters
    ----------
    data: str
        中で読むデータの, 理由の文での呼び方
    path: Path
        その場所
    position: Optional[int] = None
        1 つのモデルの学習に渡したデータなら, models の何番目か (0 から)

    Yields
    ----------
    None

    Raises
    ----------
    NotAdded
        中で止まった場合
    ModelDataError
        position があり, 中で読めない場合
    ValueError
        position が無く, 中で読めない場合
    """
    with reading(data, path.name, position):
        try:
            yield
        except ValueError as error:
            text = f"{data}の画像と領域を読めません。{error}"
            raise ValueError(text) from error


def check_grouped(
    model: Model, pairs: MaskPairs, keys: Sequence[str], data: str
) -> None:
    """
    まとまりが要るのに, まとまりの分かる画像が 1 枚も無いデータを断る関数

    Parameters
    ----------
    model: Model
        比べるモデル
    pairs: MaskPairs
        画像と領域の組
    keys: Sequence[str]
        同じ人や物を表す列の名前
    data: str
        読んだデータの, 理由の文での呼び方

    Returns
    ----------
    None

    Raises
    ----------
    NotAdded
        まとまりごとに分けて学習したモデルの場合
    ValueError
        まとまりで見分けるように渡された場合
    """
    if has_groups(pairs):
        return
    if is_grouped(model.bundle):
        raise NotAdded(NO_GROUPS.format(place=model.place, data=data),
                       model.position)
    check_keys(keys, [], data)


def mask_twins(
    masks: Sequence[Optional[bytes]], images: np.ndarray, start: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    足す件ごとに, 領域が全く同じ, 前からある件を探す関数

    画像を保存し直して名前を変えても, 領域は同じまま残る. 前からある 2 枚以上の
    画像が持つ領域は, 決まった場所だけを塗ったものか, 1 枚の画像の明るさだけを
    変えた写しで, 同じ画像の手がかりになるとは限らないので分けて返す. 足すデータ
    の中では, 同じ領域の件が何件あっても全て見つけたとみなす

    Parameters
    ----------
    masks: Sequence[Optional[bytes]]
        前からある件と足す件の, PairStates の masks
    images: np.ndarray
        同じ件の, 画像の中身の番号
    start: int
        足す件の始まりの位置

    Returns
    ----------
    twins: tuple[np.ndarray, np.ndarray]
        足す件ごとの, 前からある件の位置 (無ければ -1). 前からある 1 枚の画像だけ
        が持つ領域のものと, 2 枚以上の画像が持つ領域のもの
    """
    codes = distinct_codes(masks)
    counts = pd.Series(images[:start]).groupby(codes[:start]).transform(
        "nunique"
    )

    # 番号は 0 からなので, -1 はどの件とも同じにならない
    shared, found = counts.to_numpy() > 1, []
    for hidden in (shared, ~shared):
        known = codes.copy()
        known[:start][hidden] = -1
        found.append(first_twins(known, start))
    single, common = found
    twins = single, common

    return twins


def compare_pairs(
    model: Model, before: MaskPairs, pairs: MaskPairs, keys: Sequence[str]
) -> tuple[ItemFindings, list[PairStates]]:
    """
    足すデータの組を, 1 つのモデルの学習に渡したデータと今の評価に照らす関数

    Parameters
    ----------
    model: Model
        比べるモデル
    before: MaskPairs
        今の評価
    pairs: MaskPairs
        足すデータ
    keys: Sequence[str]
        同じ人や物を表す列の名前 (まとまりで分けて学習したモデルなら, 書かな
        くてもまとまりを見る)

    Returns
    ----------
    found: tuple[ItemFindings, list[PairStates]]
        件ごとの, 足さない理由と, 学習に渡したデータ, 今の評価, 足すデータの
        件ごとの状態

    Raises
    ----------
    NotAdded
        足す件が学習に使われていないと言い切れない場合
    ValueError
        領域を読めないか, 画像と画素が合わない場合と, まとまりの分からない画像
        が学習に渡したデータか今の評価にある場合 (学習に渡したデータなら
        ModelDataError)
    """
    with reading_pairs(model.place, model.path, model.position):
        trained = read_pairs(model.bundle, model.path, model.options)
    parts = (trained, before, pairs)
    columns = {}
    if keys or is_grouped(model.bundle):
        with reading(model.place, position=model.position):
            check_grouped(model, trained, keys, model.place)
            check_groups(trained, model.place)
        check_groups(before, EVALUATION)
        columns[GROUP] = pd.concat([one.rows.frame[GROUP] for one in parts],
                                   ignore_index=True)
    states = []
    for one, data, position in zip(parts, (
        model.place, EVALUATION, ADDED
    ), (model.position, None, None)):
        with reading_pairs(data, one.folders[0], position):
            states.append(read_states(model.bundle, one))
    if states[0].missing:
        raise NotAdded(EDITED.format(model.place), model.position)

    # 同じ中身の画像 (領域だけが違う組も) と, 同じ人や物の画像
    learned = np.concatenate([one.learned for one in states])
    sizes = [len(trained.places), len(before.places)]
    start = sum(sizes)
    contents = [
        distinct_codes([image for one in parts for image, _ in one.contents]),
        distinct_codes([digest for one in states for digest in one.pixels])
    ]
    columns = pd.DataFrame(columns, index=range(len(learned)))
    links, unsure = key_marks(columns, start)
    marks = side_marks(model, learned, sizes, contents, links)

    # 組は拡張子とフォルダを除いた名前で決まるので, 名前だけを比べる
    alike = first_twins(name_codes([
        name for one in parts for name in one.rows.frame["id"]
    ]), start)
    drawn, shared = mask_twins([mask for one in states for mask in one.masks],
                               contents[1], start)
    nothing = np.zeros(len(learned), dtype=bool)
    causes = {
        "stems": alike >= 0, "masks": drawn >= 0,
        "keys": np.any([*unsure.values(), nothing], axis=0)[start:]
    }
    marks = {name: items[start:] for name, items in marks.items()}
    marks["undecided"] = np.any(list(causes.values()), axis=0)
    marks["unlabeled"] = pairs.rows.frame["mask"].isna().to_numpy()
    marks["failed"] = ~states[2].counted

    # 文に書く例
    images = [[f"{one.folders[0].name}/{path}"
               for path in one.rows.frame["path"]] for one in parts]
    known = known_places(model, *images[:2])
    findings = ItemFindings(
        marks, [codes[start:] for codes in contents], places=images[2],
        causes=causes, suspects={"shared": shared >= 0}, examples={
            "stems": twin_example(images[2], known, alike),
            "masks": twin_example(images[2], known, drawn),
            "shared": twin_example(images[2], known, shared),
            "keys": key_example(images[2], columns, unsure, start,
                                "まとまり")
        }
    )

    return findings, states


def check_mask_values(
    models: Sequence[Model], states: Sequence[Sequence[PairStates]],
    kept: np.ndarray
) -> None:
    """
    足す領域に, モデルも前からあるデータも使っていない値が無いかを確かめる関数

    0 と 1 の代わりに 0 と 255 で書くなど, 書き方の違う領域を足すと, 全て外れ
    として数えられる

    Parameters
    ----------
    models: Sequence[Model]
        比べる全てのモデル
    states: Sequence[Sequence[PairStates]]
        モデルごとの, compare_pairs の状態
    kept: np.ndarray
        足す件の位置

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        知らない値がある場合
    """
    known = {int(value) for model in models
             for value in model.bundle.mask_values or []}
    for trained, before, _ in states:
        known.update(*trained.values, *before.values)
    values = states[0][2].values
    strange = sorted(set().union(*(values[index] for index in kept)) - known)
    if strange:
        raise ValueError(
            f"今の評価にもモデルにも無い領域の値 ({named_list(strange)}) が、足す"
            "データの領域にあります。クラスごとの値をそろえてください。"
        )


def check_longer_pairs(
    model: Model, target: Path, options: dict,
    parts: Sequence[tuple[MaskPairs, np.ndarray]]
) -> None:
    """
    書いたフォルダを読み直すと, 前からある件も足した件も, 同じ名前と中身の組に
    なることを確かめる関数

    Parameters
    ----------
    model: Model
        比べるモデル
    target: Path
        書いたフォルダ
    options: dict
        その読み込みの設定
    parts: Sequence[tuple[MaskPairs, np.ndarray]]
        今の評価と足すデータの, 組と置いた件の位置

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        件か中身が違う場合
    """
    try:
        again = read_pairs(model.bundle, target, options)
    except ValueError as error:
        raise NotSetAside(CHANGED) from error
    wanted, found = {}, {}
    for items, pairs, picked in (
        *((wanted, *part) for part in parts),
        (found, again, np.arange(len(again.places)))
    ):
        frame = pairs.rows.frame
        for index in picked:
            items[frame["id"].iloc[index]] = (
                frame["path"].iloc[index], pairs.contents[index],
                frame[GROUP].iloc[index] if "groups" in options else None
            )
    if again.unused or found != wanted:
        raise NotSetAside(CHANGED)


def add_pairs(
    evaluation: Path, path: Path, directory: Path, models: Sequence[Model],
    evaluation_options: dict, options: dict, keys: Sequence[str], result: dict
) -> dict:
    """
    足す組を選び, images と masks を並べた新しいフォルダに書いて確かめる関数

    Parameters
    ----------
    evaluation: Path
        今の評価のフォルダ
    path: Path
        足すデータのフォルダ
    directory: Path
        書くディレクトリ
    models: Sequence[Model]
        比べる全てのモデル
    evaluation_options: dict
        今の評価の読み込みの設定
    options: dict
        足すデータの読み込みの設定
    keys: Sequence[str]
        同じ人や物を表す列の名前 (組にあるのは group だけ)
    result: dict
        add_evaluation_items の値 (before, given, left_out, unused_columns,
        notes を書き込む)

    Returns
    ----------
    side: dict
        path (フォルダの名前), rows, options, loader

    Raises
    ----------
    NotSetAside
        件を足せない場合
    ValueError
        画像と領域を組にできない場合と, まとまりか領域の値が合わない場合 (学習に
        渡したデータのことなら ModelDataError)
    """
    others = [name for name in keys if name != GROUP]
    if others:
        raise ValueError(
            f"画像と領域の組には、同じ人や物を表す列 ({named_list(others)}) が"
            f"ありません。まとまり (options の groups) で見分けるなら、{GROUP} を"
            "渡してください。"
        )
    # 領域の名前の終わりに付く文字は, 初めのモデルの学習のときと同じとみなす
    suffix = recorded_suffix(models[0].bundle, options)
    options = {**options, "mask_suffix": suffix}
    found, states, reads = [], [], []
    for model in models:
        with reading_pairs(EVALUATION, evaluation):
            before = read_pairs(model.bundle, evaluation, merged_options(
                model.bundle, evaluation_options
            ))
        with reading_pairs(ADDED, path):
            pairs = read_pairs(model.bundle, path, options)
        result["before"], result["given"] = (len(before.places),
                                             len(pairs.places))
        for one, data in ((before, EVALUATION), (pairs, ADDED)):
            check_grouped(model, one, keys, data)
        findings, state = compare_pairs(model, before, pairs, keys)
        found.append(findings)
        states.append(state)
        reads.append((before, pairs))

    # 今の評価のまとまりは, 測るときに使えるように引き継ぐ
    named = GROUP in before.rows.frame.columns
    if named and not has_groups(pairs):
        raise ValueError(
            "今の評価にあるまとまり (options の groups) が、足すデータにありま"
            "せん。足すデータの画像の名前からまとまりへの対応も渡してください。"
        )
    result["unused_columns"] = [] if named or (
        GROUP not in pairs.rows.frame.columns
    ) else [GROUP]

    # 全てのモデルに照らして, 足す件を選ぶ
    chosen, left_out = chosen_rows(found, len(pairs.places))
    result["left_out"] = {name: int(items.sum())
                          for name, items in left_out.items()}
    counted = counted_causes(found, left_out)
    result["notes"] = cause_notes(found, counted)
    if pairs.spare:
        result["notes"].append(UNPAIRED.format(len(pairs.spare),
                                               pairs.spare[0]))
    reason = refused_items(chosen, left_out, counted)
    if reason is not None:
        raise NotSetAside(reason)
    result["notes"] = [*kept_notes(found, chosen), *result["notes"]]
    kept = np.flatnonzero(chosen)
    check_mask_values(models, states, kept)

    # 置いた後は, 設定を渡さずに読める名前にそろえる
    before, pairs = reads[0]
    parts = [(before, np.arange(len(before.places))), (pairs, kept)]
    names = [one.rows.frame["id"].iloc[index]
             for one, picked in parts for index in picked]
    for suffix in {recorded_suffix(model.bundle, {}) for model in models}:
        for name in names:
            if stem_of(f"{name}.png", suffix) != name:
                raise NotSetAside(SUFFIX_NAMES.format(name=name,
                                                      suffix=suffix))
    target = directory / added_name(
        pair_roots(evaluation, evaluation_options)[0]
    )
    place_pairs(before, target, parts[0][1], "")
    for index in kept:
        place_pair(pairs, target, index, "")

    # まとまりは, 分かる画像の分だけを渡す
    given = {} if not named else {"groups": {
        name: group for one, picked in parts for name, group in zip(
            one.rows.frame["id"].iloc[picked],
            one.rows.frame[GROUP].iloc[picked]
        ) if group is not None
    }}
    for model in models:
        check_longer_pairs(model, target, given, parts)
    side = {"path": target.name, "rows": len(names), "options": given,
            "loader": IMAGE_LOADER}

    return side
