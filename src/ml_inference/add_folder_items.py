"""
画像か音声のフォルダの評価に, 後から集めた件を足す

今の評価のファイルを同じ場所と名前で新しいフォルダに置き, 足す件のファイルを加え
る. ラベルの表と metadata.csv があれば, 足す件の行を後ろに書く. 学習に使った件は,
名前や形式が違っても中身で見分ける. 画質を落として保存し直したファイルは中身では
見分けられないので, 学習に渡したデータか今の評価に同じ場所と名前のファイルがあれば
足さず, 別の場所に同じ名前のファイルがあれば足して知らせる. 件の選び方は表と同じ
(add_rules.py). 足さない理由の文は add_item_reasons.py
"""
import os
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from ml_eda import LOADERS

from ml_inference.add_item_columns import (
    column_example, column_marks, dropped_example
)
from ml_inference.add_item_reasons import (
    ItemFindings, cause_notes, counted_causes, first_twins, kept_notes,
    key_example, known_places, refused_items, twin_example, value_text
)
from ml_inference.add_rules import (
    ADDED, EDITED, EVALUATION, ITEMS_END, Model, NotAdded, added_name,
    check_keys, check_lacking, chosen_rows, merged_options, named_list,
    reading
)
from ml_inference.bundle import Bundle
from ml_inference.class_labels import (
    class_names, label_names, matched_names, rewriting_steps
)
from ml_inference.evaluation import EvaluationRows, evaluation_rows
from ml_inference.folder_sides import (
    LABEL, NO_RECORD, UNSTEPPED, ReadFolder, check_values, file_keys,
    is_unread_link, place_file, place_files, place_key, read_folder,
    read_texts, same_file, used_tables
)
from ml_inference.learned import read_learned
from ml_inference.predict import load_source
from ml_inference.rewritten import key_column
from ml_inference.row_links import (
    deduplicated_codes, distinct_codes, key_codes, linked_rows, near_rows
)
from ml_inference.side_rules import (
    NotSetAside, group_name, labeled_rows, not_numbers, repeated_marks,
    written_labels
)

# 読み込みが残す, 直下の表の記録の名前 (used_tables の順)
TABLES = ("label_table", "metadata")

# 理由の文での, 書いた評価の呼び方
LONGER = "件を足した評価"

# 件を足せない理由の文 ({} は学習に渡したデータの呼び方)
HELD = (
    "今の評価に、{}で学習したモデルが学習に使った件があります。評価に使う件を"
    "取り分け直してください。"
)
NO_GROUPS = (
    "{place}で学習した推論パッケージは、同じ人や同じ場所などのまとまりごとに"
    "分けて学習しています。まとまりの列 {group} が{data}に無く、学習に使った"
    "まとまりの件が評価に入りうるので、" + ITEMS_END
)
CHANGED = "書いたファイルの中身が元のファイルと違うので、" + ITEMS_END
MOVED = (
    "件を足すと、フォルダの分け方か表の列が変わり、今の評価の件が元と違う値として"
    f"読まれるので、{ITEMS_END}足すファイルを、今の評価と同じ名前のフォルダに"
    "置いてください。"
)
LEARNED = (
    "件を足した評価に、{}で学習したモデルが学習に使った件が見つかりました。"
    "学習に使った件が評価に混ざりうるので、" + ITEMS_END
)

# 足した結果に添える知らせの文
UNLISTED = (
    "足すデータに、件にならないので使わなかったファイルが {:,} 個あります (例: "
    "{})。ラベルの表に行が無いか、ラベルが空か、深い所のフォルダにあるファイルは"
    "使いません。使うなら、ラベルを書くか、今の評価と同じ深さのフォルダに置いて、"
    "足し直してください。"
)

# 置き方が今の評価と違うときの文
OTHER_LAYOUT = (
    "足すデータの置き方が、今の評価と違います。クラスごとのフォルダか、ラベルの"
    "表か、今の評価と同じ置き方にそろえてください。"
)
STRAY = (
    "足すデータの {:,} 個のファイル (例: {}) が、クラスごとのフォルダの中にありま"
    f"せん。正解のクラスが分からないので、{ITEMS_END}正解のクラスのフォルダへ移す"
    "か、足さないファイルなら、消すか別の場所へ移してから、足し直してください。"
)


@dataclass
class FolderTable:
    # 表の場所
    path: Path
    # 書いてある文字の表と, 区切り文字
    texts: pd.DataFrame
    sep: str
    # 行ごとの件の位置 (無ければ -1)
    items: np.ndarray
    # ファイルの場所を書いた列の名前
    file: str
    # 読んだデータの列の名前から, 表の列の名前
    columns: dict[str, str]


@dataclass
class AddedFolder:
    # 足すデータの件ごとの, 今の評価の並びに置く場所
    paths: list[str]
    # 今の評価の列に合わせた表 (path と label は, 置いた後に読まれる値)
    rows: EvaluationRows
    # 今の評価と, 足すデータの, 直下の表 (TABLES の名前から)
    before: dict[str, FolderTable]
    after: dict[str, FolderTable]
    # 正解をクラスのフォルダの名前で決めるか
    foldered: bool
    # 今の評価に無いので使わない列の名前
    unused: list[str]


def folder_tables(folder: ReadFolder) -> dict[str, FolderTable]:
    """
    フォルダの読み込みが使った直下の表を, 書いてある文字のまま返す関数

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ

    Returns
    ----------
    tables: dict[str, FolderTable]
        TABLES の名前から表. metadata.csv がラベルの表でもあるなら, ラベルの
        表だけに入れる

    Raises
    ----------
    NotSetAside
        行と件の対応を決められない場合
    """
    source = folder.data.source
    tables: dict[str, FolderTable] = {}
    known = [name for name in TABLES if source.get(name)]
    for name, (path, items, columns) in zip(known, used_tables(folder)):
        texts, sep = read_texts(path)
        file = source[name].get("file_column", "file_name")
        tables[name] = FolderTable(path, texts, sep, items, file, columns)

    return tables


def class_level(folder: ReadFolder) -> Optional[int]:
    """
    クラスの名前にしたフォルダの段を返す関数

    Parameters
    ----------
    folder: ReadFolder
        今の評価

    Returns
    ----------
    level: Optional[int]
        0 からの段 (train と test などの, クラスでない段を飛ばした後の位置).
        フォルダの名前がクラスでなければ None
    """
    source, frame = folder.data.source, folder.rows.frame
    listed = (source.get("metadata") or {}).get("columns") or []
    if LABEL not in frame.columns or LABEL in listed or (
        source.get("label_table")
    ):
        return None
    folders = [PurePosixPath(path).parts[:-1] for path in folder.paths]
    level = next(
        level for level in range(min(map(len, folders)))
        if all(names[level] == label
               for names, label in zip(folders, frame[LABEL]))
    )

    return level


def placed_paths(before: Sequence[str], paths: Sequence[str]) -> list[str]:
    """
    足す件を, 今の評価の並びのどこに置くかを返す関数

    Parameters
    ----------
    before: Sequence[str]
        今の評価の件の場所
    paths: Sequence[str]
        足すデータの件の場所

    Returns
    ----------
    placed: list[str]
        件ごとの場所. フォルダの名前の濁点の書き方だけが今の評価と違えば,
        今の評価の書き方にする (別のクラスとして読まれないように)
    """
    known = {unicodedata.normalize("NFC", str(folder)): folder
             for path in before for folder in PurePosixPath(path).parents}
    placed = []
    for path in map(PurePosixPath, paths):
        folder = next(folder for folder in path.parents
                      if unicodedata.normalize("NFC", str(folder)) in known)
        start = known[unicodedata.normalize("NFC", str(folder))]
        placed.append(str(start / path.relative_to(folder)))

    return placed


def check_tables(
    before: dict[str, FolderTable], after: dict[str, FolderTable]
) -> list[str]:
    """
    足すデータの直下の表が, 今の評価と同じ列を持つかを確かめる関数

    Parameters
    ----------
    before: dict[str, FolderTable]
        今の評価の表
    after: dict[str, FolderTable]
        足すデータの表

    Returns
    ----------
    unused: list[str]
        今の評価に無いので使わない列の名前

    Raises
    ----------
    ValueError
        ラベルの表が片方だけにある場合と, 今の評価にある列が無い場合
    """
    if (TABLES[0] in before) != (TABLES[0] in after):
        raise ValueError(OTHER_LAYOUT)
    unused = []
    for name in TABLES:
        old, new = before.get(name), after.get(name)
        texts = pd.DataFrame() if new is None else new.texts
        if old is not None:
            check_lacking(plain_columns(old), EvaluationRows(texts, "件"))
        if new is not None:
            known = [] if old is None else old.texts.columns
            unused += [column for column in plain_columns(new)
                       if column not in known]

    return unused


def plain_columns(table: FolderTable) -> list[str]:
    """
    直下の表の, ファイルの場所と正解のラベルのほかの列を返す関数

    Parameters
    ----------
    table: FolderTable
        直下の表

    Returns
    ----------
    names: list[str]
        列の名前 (ファイルの場所とラベルの列は, 名前が違っても役割で合わせる)
    """
    names = [name for name in table.texts.columns
             if name not in (table.file, table.columns.get(LABEL))]

    return names


def fitted_folder(before: ReadFolder, folder: ReadFolder) -> AddedFolder:
    """
    足すデータの件を, 今の評価の置き方と列に合わせる関数

    Parameters
    ----------
    before: ReadFolder
        今の評価
    folder: ReadFolder
        足すデータ

    Returns
    ----------
    added: AddedFolder
        置く場所と, 列を合わせた表

    Raises
    ----------
    NotSetAside
        直下の表の行と件の対応を決められない場合
    ValueError
        置き方が違う場合, クラスのフォルダの外にファイルがある場合と, 今の評価に
        ある列が無い場合
    """
    tables = []
    for one, data in ((before, EVALUATION), (folder, ADDED)):
        with reading(data):
            tables.append(folder_tables(one))
    unused = check_tables(*tables)
    paths = placed_paths(before.paths, folder.paths)
    frame = folder.rows.frame.assign(path=paths)

    # 1 つのクラスだけを足すフォルダからは, 読み込みはクラスを読まない. 今の
    # 評価と同じ段のフォルダの名前をクラスにする
    level = class_level(before)
    if level is not None:
        folders = [PurePosixPath(path).parts[:-1] for path in paths]
        stray = [path for path, names in zip(folder.paths, folders)
                 if len(names) <= level]
        if stray:
            # 全てのファイルがクラスのフォルダの外なら, 置き方が違う
            raise ValueError(OTHER_LAYOUT if len(stray) == len(paths) else (
                STRAY.format(len(stray), stray[0])
            ))
        frame[LABEL] = [names[level] for names in folders]
    gone = [name for table in tables[1].values()
            for name, raw in table.columns.items() if raw in unused]
    if LABEL not in before.rows.frame.columns:
        gone.append(LABEL)
    frame = frame.drop(columns=gone, errors="ignore")
    added = AddedFolder(paths, EvaluationRows(frame, "件"), *tables,
                        level is not None, unused)

    return added


def name_codes(names: Iterable[str]) -> np.ndarray:
    """
    同じ場所と名前のファイルに, 同じ番号を付ける関数

    Parameters
    ----------
    names: Iterable[str]
        件の場所

    Returns
    ----------
    codes: np.ndarray
        件ごとの番号. 形式を変えて保存し直したファイルも見つけるために, 拡張子は
        比べない. 大文字と小文字だけが違う名前は, 同じファイルになる場所がある
        ので同じとみなす
    """
    codes = key_codes([
        str(PurePosixPath(place_key(name)).with_suffix("")).casefold()
        for name in names
    ])

    return codes


def unread_files(folder: ReadFolder) -> list[str]:
    """
    フォルダにあるのに, 件として読まなかった画像か音声の場所を返す関数

    読み込みが探す深さより深い所にあるファイルは, 読んだデータからは分からない

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ

    Returns
    ----------
    places: list[str]
        フォルダからの場所 (名前の順. 隠しファイルと, フォルダへのリンクの中は
        調べない)
    """
    root, read = folder.root, set(folder.paths)
    extensions = LOADERS[folder.data.source["loader"]].extensions
    left = []
    for place, folders, names in os.walk(root):
        folders[:] = [name for name in folders if not name.startswith(".")]
        paths = [Path(place, name).relative_to(root).as_posix()
                 for name in names if not name.startswith(".")
                 and Path(name).suffix.lower() in extensions]
        left += [path for path in paths if path not in read]

    # フォルダの中を指すリンクを通して読んだファイルは, 場所の名前が違う
    real = {os.path.realpath(root / path) for path in read} if left else set()
    places = sorted(path for path in left if (root / path).is_file()
                    and os.path.realpath(root / path) not in real)

    return places


def link_example(folder: ReadFolder, index: int) -> str:
    """
    フォルダの外を指すリンクの件を, 例の文にする関数

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ
    index: int
        件の位置

    Returns
    ----------
    text: str
        件の場所 (途中のフォルダがリンクなら, そのフォルダも)
    """
    text = folder.paths[index]
    parents = [parent for parent in PurePosixPath(text).parents
               if (folder.root / parent).is_symlink() and parent.name]
    if parents:
        text = f"フォルダ {parents[-1]} がリンクで、その中の {text}"

    return text


def key_marks(
    columns: pd.DataFrame, start: int
) -> tuple[list[np.ndarray], dict[str, np.ndarray]]:
    """
    同じ人や物の件に同じ番号を付け, 誰の件かを言い切れない件も返す関数

    Parameters
    ----------
    columns: pd.DataFrame
        学習に渡したデータ, 今の評価, 足すデータの順につないだ, 同じ人や物を表す
        列 (書いてある文字. 列は無くてもよい)
    start: int
        足す件の始まりの位置

    Returns
    ----------
    found: tuple[list[np.ndarray], dict[str, np.ndarray]]
        列ごとの件の番号 (値が空の件は, どの件とも違う番号) と, 列の名前から,
        足す件のうち, 値が空か, 前からある値と同じ番号かを言い切れない件
    """
    codes, unsure = [], {}
    for name in columns:
        plain, unsure[name] = key_column(columns[name], start)
        codes.append(distinct_codes(plain))

    return codes, unsure


def side_marks(
    model: Model, learned: np.ndarray, sizes: Sequence[int],
    contents: list[np.ndarray], links: list[np.ndarray],
    repeats: Sequence[np.ndarray] = (), wide: Sequence[np.ndarray] = ()
) -> dict[str, np.ndarray]:
    """
    学習の側か今の評価とつながる件を, 理由ごとに返す関数

    Parameters
    ----------
    model: Model
        比べるモデル
    learned: np.ndarray
        学習に渡したデータ, 今の評価, 足すデータの順の, 件ごとの学習か検証に
        使ったか
    sizes: Sequence[int]
        学習に渡したデータと今の評価の, 件の数
    contents: list[np.ndarray]
        中身が同じ件の番号 (決まりごと)
    links: list[np.ndarray]
        同じ人や物の件の番号
    repeats: Sequence[np.ndarray] = ()
        前処理が重複とみなす件の番号 (deduplicated_codes の 1 つ目)
    wide: Sequence[np.ndarray] = ()
        deduplicated_codes の 2 つ目 (repeats で同じ番号の件は, こちらでも
        同じ番号)

    Returns
    ----------
    marks: dict[str, np.ndarray]
        learned, rest, grouped, repeated の, 件ごとの真偽値

    Raises
    ----------
    NotAdded
        今の評価に, 学習に使った件がある場合
    """
    first, start = np.cumsum(sizes)
    place = np.arange(len(learned))
    held = (place >= first) & (place < start)
    used = near_rows(learned, contents)
    if used[held].any():
        raise NotAdded(HELD.format(model.place), model.position)
    sided = learned | (place < first)
    marks = {
        "learned": used, "rest": near_rows(sided, contents),
        "grouped": linked_rows(sided, [*contents, *links, *repeats])
        | near_rows(sided, list(wide)),
        "repeated": near_rows(held, [*contents, *wide])
    }

    return marks


def column_names(
    folder: ReadFolder, tables: dict[str, FolderTable]
) -> set[str]:
    """
    件ごとの値がある列の名前を返す関数

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ
    tables: dict[str, FolderTable]
        その直下の表

    Returns
    ----------
    names: set[str]
        読み込みが作った列と, 直下の表の列の名前
    """
    names = set(folder.rows.frame.columns).union(
        *(table.texts.columns for table in tables.values())
    )

    return names


def column_texts(
    folder: ReadFolder, tables: dict[str, FolderTable], name: str
) -> pd.Series:
    """
    件ごとの, 直下の表に書いてある列の値を返す関数

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ
    tables: dict[str, FolderTable]
        その直下の表
    name: str
        列の名前 (column_names の 1 つ)

    Returns
    ----------
    column: pd.Series
        件の順の, 書いてある文字 (読み込みは, ラベルの表のほかの列を読まない
        ので, 表から読む)
    """
    if name in folder.rows.frame.columns:
        return folder.rows.frame[name]
    table = next(table for table in tables.values()
                 if name in table.texts.columns)
    texts = pd.Series(table.texts[name].to_numpy(), table.items)
    texts = texts[~texts.index.duplicated()]
    column = texts.reindex(range(len(folder.paths)))

    return column


def item_answers(
    bundle: Bundle, before: EvaluationRows, added: AddedFolder
) -> tuple[dict[str, np.ndarray], dict[str, set]]:
    """
    足す件の正解を, 今の評価に書くクラスの名前にする関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    before: EvaluationRows
        今の評価
    added: AddedFolder
        足すデータ

    Returns
    ----------
    found: tuple[dict[str, np.ndarray], dict[str, set]]
        目的変数の名前から, 件ごとの正解の名前 (決められない件は None) と, 今の
        評価とモデルの答えにあるクラス (クラスを予測しなければ空の辞書)
    """
    labels: dict[str, np.ndarray] = {}
    classes: dict[str, set] = {}
    if bundle.form != "class":
        return labels, classes
    known = class_names(bundle)

    # 数と比べて分ける手順は, 「不明」が 1 つでもあると列の全てにかけられない
    frame = added.rows.frame.copy()
    for spec in rewriting_steps(bundle):
        if spec["op"] == "condition":
            for name in bundle.targets:
                frame[name] = frame[name].mask(not_numbers(frame[name], spec))
    written = written_labels(bundle, EvaluationRows(frame, "件"), {})
    for name in bundle.targets:
        if name == LABEL and added.foldered:
            # フォルダの名前は書き換えないので, 書き方が違えば別のクラス
            labels[name] = label_names(added.rows.frame[name])
            classes[name] = {*known, *label_names(before.frame[name])}
            continue
        values = pd.Series(written[name]) if name in written else (
            added.rows.frame[name]
        )
        labels[name] = matched_names(values, known)
        classes[name] = {*known, *matched_names(before.frame[name], known)
                         } - {None}

    return labels, classes


def step_codes(
    bundle: Bundle, frame: pd.DataFrame
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """
    前処理が重複とみなす件の番号と, 重複として落とす件を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    frame: pd.DataFrame
        件の表 (行の名前は問わない)

    Returns
    ----------
    found: tuple[list[np.ndarray], list[np.ndarray], np.ndarray]
        deduplicated_codes の 2 通りの番号と, repeated_marks の真偽値

    Raises
    ----------
    ValueError
        重複を落とす前の前処理をかけられない場合
    """
    steps, targets = bundle.dataset.recipe.get("steps", []), bundle.targets
    frame = frame.reset_index(drop=True)
    codes = deduplicated_codes(frame, steps, targets, targets)

    return *codes, repeated_marks(bundle, frame)


def is_stepped(bundle: Bundle, frame: pd.DataFrame) -> bool:
    """
    重複を落とす前の前処理をかけられる件かを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    frame: pd.DataFrame
        1 件の表

    Returns
    ----------
    ready: bool
        かけられるか
    """
    try:
        step_codes(bundle, frame)
    except ValueError:
        return False

    return True


def step_example(
    bundle: Bundle, frame: pd.DataFrame, place: str, index: int
) -> str:
    """
    重複を落とす前の前処理をかけられない件を, 原因の列と値も入れて例の文にする
    関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    frame: pd.DataFrame
        前からある件と足す件の表
    place: str
        件の場所
    index: int
        件の表の中の位置

    Returns
    ----------
    text: str
        場所と列と値 (1 つの列に決まらなければ, 場所だけ)
    """
    # 前からある件の値に替えるとかけられるようになる列が, 原因の列
    item = frame.iloc[[index]]
    for name in frame.columns:
        if is_stepped(bundle, item.assign(**{name: [frame[name].iloc[0]]})):
            return value_text(place, f"列 {name} ", item[name].iloc[0])

    return place


def step_marks(
    bundle: Bundle, frame: pd.DataFrame, start: int
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """
    前処理が重複とみなす件に同じ番号を付け, 重複として落とす件と, 重複かを決め
    られない件も返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    frame: pd.DataFrame
        学習に渡したデータ, 今の評価, 足すデータの順につないだ表
    start: int
        足す件の始まりの位置

    Returns
    ----------
    found: tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]
        deduplicated_codes の 2 通りの番号, repeated_marks の真偽値と, 重複を
        落とす前の前処理をかけられない足す件 (どの件とも重複しないとみなす)

    Raises
    ----------
    NotSetAside
        前からある件に, 前処理をかけられない場合
    """
    # 1 件でもかけられないと, 全ての件にかけられないので, その件を除いてかけ直す
    places, count = list(range(len(frame))), len(frame)
    try:
        try:
            found = step_codes(bundle, frame)
        except ValueError:
            places = [place for place in places
                      if place < start
                      or is_stepped(bundle, frame.iloc[[place]])]
            found = step_codes(bundle, frame.iloc[places])
    except ValueError as error:
        raise NotSetAside(UNSTEPPED) from error

    def spread(numbers: np.ndarray) -> np.ndarray:
        codes = numbers.max(initial=0) + 1 + np.arange(count)
        codes[places] = numbers
        return codes

    repeats, wide = (list(map(spread, codes)) for codes in found[:2])
    lost, repeated = np.ones(count, dtype=bool), np.zeros(count, dtype=bool)
    lost[places], repeated[places] = False, found[2]

    return repeats, wide, repeated, lost


def read_trained(model: Model, group: Optional[str]) -> ReadFolder:
    """
    モデルの学習に渡したフォルダを読み, 学習に使った件を全て見分ける関数

    Parameters
    ----------
    model: Model
        比べるモデル
    group: Optional[str]
        まとまりの列の名前

    Returns
    ----------
    folder: ReadFolder
        読んだフォルダ

    Raises
    ----------
    NotAdded
        学習に使った件を 1 つでも見分けられない場合と, まとまりの列が無い場合
    ModelDataError
        読めない場合
    """
    loader = model.bundle.dataset.info["source"]["loader"]
    with reading(model.place, model.path.name, model.position):
        folder = read_folder(model.bundle, loader, model.path, model.options)
        if folder.missing:
            raise NotSetAside(EDITED.format(model.place))
    check_group(model, folder, group, model.place)

    return folder


def check_group(
    model: Model, folder: ReadFolder, group: Optional[str], data: str
) -> None:
    """
    まとまりごとに分けて学習したモデルのまとまりの列が, データにあるかを確かめる
    関数

    Parameters
    ----------
    model: Model
        比べるモデル
    folder: ReadFolder
        読んだフォルダ
    group: Optional[str]
        まとまりの列の名前 (まとまりで分けていなければ None)
    data: str
        読んだデータの, 理由の文での呼び方

    Returns
    ----------
    None

    Raises
    ----------
    NotAdded
        無い場合
    """
    if group is not None and group not in folder.rows.frame.columns:
        raise NotAdded(NO_GROUPS.format(
            place=model.place, group=group, data=data
        ), model.position)


def compare_items(
    model: Model, before: ReadFolder, folder: ReadFolder, added: AddedFolder,
    keys: Sequence[str]
) -> ItemFindings:
    """
    足すデータの件を, 1 つのモデルの学習に渡したデータと今の評価に照らす関数

    Parameters
    ----------
    model: Model
        比べるモデル
    before: ReadFolder
        今の評価
    folder: ReadFolder
        足すデータ
    added: AddedFolder
        今の評価に合わせた, 足すデータ
    keys: Sequence[str]
        同じ人や物を表す列の名前

    Returns
    ----------
    findings: ItemFindings
        件ごとの, 足さない理由と正解

    Raises
    ----------
    NotAdded
        足す件が学習に使われていないと言い切れない場合
    ModelDataError
        学習に渡したデータを読めないか, 要る列が無い場合
    """
    bundle, group = model.bundle, group_name(model.bundle)
    trained = read_trained(model, group)
    names = list(dict.fromkeys([*keys, *([group] if group else [])]))
    with reading(model.place, model.path.name, model.position):
        tables = (folder_tables(trained), added.before, added.after)
        check_keys(names, column_names(trained, tables[0]), model.place)
    parts = (trained, before, folder)
    sizes = [len(trained.paths), len(before.paths)]
    start = sum(sizes)
    frame = pd.concat([trained.rows.frame, before.rows.frame,
                       added.rows.frame], ignore_index=True)

    # 同じ人や物の件
    columns = pd.DataFrame({name: pd.concat([
        column_texts(part, table, name) for part, table in zip(parts, tables)
    ], ignore_index=True) for name in names}, index=frame.index)
    links, unsure = key_marks(columns, start)
    learned = np.concatenate([part.learned for part in parts])

    # 前処理が重複とみなす件
    with reading(model.place, position=model.position):
        repeats, wide, repeated, lost = step_marks(bundle, frame, start)
    contents = [
        distinct_codes([key for part in parts for key in file_keys(part)]),
        distinct_codes([key for part in parts for key in part.digests])
    ]
    marks = side_marks(model, learned, sizes, contents, links, repeats, wide)
    marks["repeated"] = marks["repeated"] | repeated

    # 中身は違うのに, もうあるファイルと, 場所と名前か, 名前だけが同じ件. 月ごと
    # のフォルダの連番も同じ名前になるので, 名前だけなら足して知らせる
    paths = [*trained.paths, *before.paths, *added.paths]
    alike = first_twins(name_codes(paths), start)
    named = first_twins(name_codes(
        [PurePosixPath(path).name for path in paths]
    ), start)
    with reading(model.place, position=model.position):
        lost_columns, by_column = column_marks(bundle, trained, folder)
    causes = {
        "names": alike >= 0, "steps": lost[start:],
        "keys": np.any([*unsure.values(), np.zeros(len(frame), dtype=bool)],
                       axis=0)[start:],
        "links": np.array([
            unread and is_unread_link(folder, index)
            for index, unread in enumerate(folder.failed)
        ], dtype=bool), **lost_columns
    }
    marks = {name: items[start:] for name, items in marks.items()}
    marks["undecided"] = causes["names"] | causes["steps"] | causes["keys"]
    labels, classes = item_answers(bundle, before.rows, added)
    marks["unlabeled"] = ~labeled_rows(bundle, added.rows)
    for values in labels.values():
        marks["unlabeled"] |= np.array([value is None for value in values],
                                       dtype=bool)
    marks["failed"] = folder.failed
    for items in by_column.values():
        # 前処理が文字を平均で埋めるなど, 違う値のまま予測できる件もある
        marks["failed"] = marks["failed"] | items

    # 文に書く例
    places, known = folder.paths, known_places(model, trained.paths,
                                               before.paths)
    examples = {
        "names": twin_example(places, known, alike),
        "namesakes": twin_example(places, known, named),
        "keys": key_example(places, columns, unsure, start),
        "steps": lambda index: step_example(bundle, frame, places[index],
                                            start + index),
        "links": lambda index: link_example(folder, index),
        "columns": column_example(folder, by_column),
        "dropped": dropped_example(folder)
    }
    findings = ItemFindings(
        marks, [codes[start:] for codes in contents], labels, classes,
        places=places, causes=causes, suspects={"namesakes": named >= 0},
        examples=examples, columns=by_column
    )

    return findings


def place_longer_tables(
    added: AddedFolder, before: ReadFolder, target: Path, kept: np.ndarray,
    labels: dict[str, np.ndarray]
) -> None:
    """
    今の評価の直下の表の後ろに, 足す件の行を書く関数

    Parameters
    ----------
    added: AddedFolder
        今の評価に合わせた, 足すデータ
    before: ReadFolder
        今の評価
    target: Path
        書くフォルダ
    kept: np.ndarray
        足す件の位置
    labels: dict[str, np.ndarray]
        目的変数の名前から, 足すデータの件ごとの正解の名前

    Returns
    ----------
    None
    """
    for name, old in added.before.items():
        new = added.after[name]

        # ファイルの名前だけで指すと, 別のフォルダに同じ名前の件が増えたときに
        # 決まらなくなるので, フォルダからの場所で書く
        rows = old.items >= 0
        whole = old.texts[rows].assign(**{
            old.file: [before.paths[item] for item in old.items[rows]]
        })
        rows = np.isin(new.items, kept)
        items = new.items[rows]
        cells = {new.columns.get(LABEL): old.columns.get(LABEL)}
        more = new.texts[rows].rename(columns=cells)
        more[old.file] = [added.paths[item] for item in items]
        for column in old.columns.keys() & labels.keys():
            more[old.columns[column]] = labels[column][items]

        # 足した行で文字コードの判定が変わりうるので, UTF-8 で書く
        pd.concat([whole, more[list(whole.columns)]]).to_csv(
            target / old.path.name, sep=old.sep, index=False,
            encoding="utf-8", lineterminator="\n"
        )


def check_longer(
    model: Model, before: ReadFolder, folder: ReadFolder, added: AddedFolder,
    target: Path, options: dict, kept: np.ndarray,
    labels: dict[str, np.ndarray]
) -> None:
    """
    書いたフォルダを測ると, 学習に使った件が無く, 前からある件も足した件も同じ
    場所と中身と列の値と正解で読まれることを確かめる関数

    Parameters
    ----------
    model: Model
        比べるモデル
    before: ReadFolder
        今の評価を, このモデルで読んだもの
    folder: ReadFolder
        足すデータを, このモデルで読んだもの
    added: AddedFolder
        今の評価に合わせた, 足すデータ
    target: Path
        書いたフォルダ
    options: dict
        今の評価の読み込みの設定
    kept: np.ndarray
        足す件の位置
    labels: dict[str, np.ndarray]
        足すデータの件ごとの正解の名前

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        学習に使った件があるか, 場所か中身か値が変わる場合
    """
    bundle = model.bundle
    given = merged_options(bundle, options)
    try:
        with reading(LONGER):
            again = read_folder(
                bundle, bundle.dataset.info["source"]["loader"], target, given
            )
    except ValueError as error:
        # フォルダが増えてクラスと読まれ, 表の label の列と重なる場合など
        raise NotSetAside(MOVED) from error
    if again.learned.any():
        raise NotAdded(LEARNED.format(model.place), model.position)
    more = [added.paths[index] for index in kept]
    old, new, read = (list(zip(one.digests, one.given))
                      for one in (before, folder, again))
    wanted = {**dict(zip(before.paths, old)),
              **{path: new[index] for path, index in zip(more, kept)}}
    if dict(zip(again.paths, read)) != wanted:
        raise NotSetAside(MOVED)

    # 直下の表に書いてある値
    place = {path: index for index, path in enumerate(again.paths)}
    renewed = replace(folder, rows=added.rows)
    for one, picked, apart in (
        (before, np.arange(len(before.paths)), ()),
        (renewed, kept, list(labels))
    ):
        read = again.data.frame.iloc[[
            place[one.paths[index]] for index in picked
        ]]
        try:
            check_values(one, replace(again.data, frame=read), picked, apart)
        except NotSetAside as error:
            raise NotSetAside(MOVED) from error

    # 測るときの読み込みで読んだ正解
    measured = evaluation_rows(
        target, given, load_source(bundle, target, given)
    ).frame.set_index("path")
    for name in bundle.targets:
        answers = labels[name] if name in labels else (
            label_names(added.rows.frame[name])
        )
        if name not in measured.columns or label_names(
            measured[name][[*before.paths, *more]]
        ).tolist() != [*label_names(before.rows.frame[name]),
                       *answers[kept]]:
            raise NotSetAside(MOVED)


def add_folders(
    evaluation: Path, path: Path, directory: Path, models: Sequence[Model],
    evaluation_options: dict, options: dict, keys: Sequence[str], result: dict
) -> dict:
    """
    足す件を選び, 今の評価と同じ置き方の新しいフォルダに書いて確かめる関数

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
        同じ人や物を表す列の名前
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
    ModelDataError
        学習に渡したデータを読めないか, 要る列が無い場合と, 正解の列が今の評価
        に無い場合
    ValueError
        今の評価か足すデータを読めない場合と, 置き方か列かクラスの名前が今の
        評価と違う場合
    """
    # 前処理がモデルごとに違うので, 中身の指紋はモデルごとに求める
    reads, found = [], []
    for model in models:
        bundle, group = model.bundle, group_name(model.bundle)
        loader = bundle.dataset.info["source"]["loader"]
        if read_learned(bundle.dataset.path) is None:
            with reading(model.place, position=model.position):
                raise NotSetAside(NO_RECORD)
        with reading(EVALUATION):
            before = read_folder(bundle, loader, evaluation,
                                 merged_options(bundle, evaluation_options))
        with reading(ADDED):
            folder = read_folder(bundle, loader, path, options)
        result["before"], result["given"] = (len(before.paths),
                                             len(folder.paths))
        lacking = [name for name in bundle.targets
                   if name not in before.rows.frame.columns]
        if lacking:
            with reading(model.place, position=model.position):
                raise ValueError(
                    f"{model.place}にある正解の列 ({named_list(lacking)}) が、"
                    "今の評価にありません。"
                )
        for one, data in ((before, EVALUATION), (folder, ADDED)):
            check_group(model, one, group, data)
        added = fitted_folder(before, folder)
        for one, table, data in ((before, added.before, EVALUATION),
                                 (folder, added.after, ADDED)):
            check_keys(keys, column_names(one, table), data)
        result["unused_columns"] = added.unused
        found.append(compare_items(model, before, folder, added, keys))
        reads.append((before, folder))

    # 全てのモデルに照らして, 足す件を選ぶ
    chosen, left_out = chosen_rows(found, len(folder.paths))
    result["left_out"] = {name: int(items.sum())
                          for name, items in left_out.items()}
    counted, unread = counted_causes(found, left_out), unread_files(folder)
    result["notes"] = cause_notes(found, counted)
    if unread:
        result["notes"].append(UNLISTED.format(len(unread), unread[0]))
    reason = refused_items(chosen, left_out, counted, found)
    if reason is not None:
        raise NotSetAside(reason)
    result["notes"] = [*kept_notes(found, chosen), *result["notes"]]
    kept = np.flatnonzero(chosen)
    labels = {name: values for findings in found
              for name, values in findings.labels.items()}

    # 今の評価のファイルは同じ場所に, 足す件のファイルはその並びに置く
    target = directory / added_name(evaluation)
    whole = np.arange(len(before.paths))
    place_files(before, target, whole)
    for index in kept:
        place_file(folder.root / folder.paths[index],
                   target / added.paths[index])
    place_longer_tables(added, before, target, kept, labels)

    # 読み直して確かめる
    if not all(same_file(before.root / place, target / place)
               for place in before.paths) or not all(
        same_file(folder.root / folder.paths[index],
                  target / added.paths[index]) for index in kept
    ):
        raise NotSetAside(CHANGED)
    for model, (before, folder) in zip(models, reads):
        check_longer(model, before, folder, added, target,
                     evaluation_options, kept, labels)
    side = {"path": target.name, "rows": len(whole) + len(kept),
            "options": evaluation_options, "loader": loader}

    return side
