"""
画像か音声のフォルダから, 次のモデルとも比べられる評価の件を取り分ける

元のフォルダと同じ並びのまま, 1 件ごとのファイルを 2 つのフォルダのどちらかに
置く. 次の問題は, 利用者が自分で用意したフォルダと同じように読める. 件の選び方
は表と同じ (side_rules.py)

metadata.csv の列も入力データに使う推論パッケージでは, 学習に使った件を, ファイルの中身
と列の値の組で見つける (推論パッケージの記録がその組の指紋なので). 同じ件かは中身
だけで比べるので, 中身が同じで列の値だけが違う件も, 学習に使った件の側に入る
"""
import os
import shutil
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from ml_eda import Data, load_data

from ml_inference.bundle import Bundle
from ml_inference.class_labels import label_names
from ml_inference.evaluation import (
    EvaluationRows, evaluation_rows, exact_rows, named_frame
)
from ml_inference.formula_beside import BESIDE_TABLE
from ml_inference.learned import (
    file_digest, item_digest, material_rows, read_learned
)
from ml_inference.predict import (
    TABLE_KINDS, items_of, load_source, read_inputs
)
from ml_inference.ready import IMAGE_LOADER
from ml_inference.row_links import (
    deduplicated_codes, distinct_codes, loose_codes
)
from ml_inference.sentences import inner
from ml_inference.side_rules import (
    NOT_TABLE, TIME_SPLITS, NotSetAside, check_free, group_name,
    labeled_rows, picked_places, repeated_marks, side_names,
    uses_other_rows, written_labels
)
from ml_inference.truth import is_blank

# 取り分けられるフォルダの読み込みの名前 (ML-EDA の画像と音声)
FOLDER_LOADERS = (IMAGE_LOADER, "audio_folder")

# 1 度に読む件の数 (全ての画像を並べるとメモリに載らないので, 指紋だけを残す)
READ_ITEMS = 256

# 読み込みが作る, クラスの名前の列
LABEL = "label"

# 足した入力データのうち, 値が表の列に書いてあるもの (ほかの種類は, 列に書いた場所の
# 別のファイルから読む)
WRITTEN_KINDS = ("table", "text")

# 件ごとのファイルのほかに, 組にする配列やカメラの位置を読んだ記録の名前
PAIRED_KEYS = ("paired_arrays", "array_values", "cameras")

# 列の値を比べるときに, 空かどうかだけを見る列 (読めない理由の文)
REASON_COLUMNS = ("error",)

# 取り分けない理由の文
NOT_FOLDER = (
    "フォルダのデータで評価に使う件を取り分けられるのは、画像か音声の"
    "ファイルを集めたフォルダだけです。"
)
WITH_PARTNERS = (
    "この推論パッケージは、1 件に 2 つ以上のファイルを合わせて予測に使います。"
    "この形のデータでは、まだ評価に使う件を取り分けられません。"
)
MADE_COLUMNS = (
    f"この推論パッケージは、表 {BESIDE_TABLE} の列のほかに、画像の幅や音声の長さなど"
    "の、読み込みが作る列も予測に使います。この形のデータでは、まだ評価に使う件を"
    "取り分けられません。"
)
WITH_FILES = (
    "このフォルダには、区間を書いた表か、別のファイルを正解や入力に使う列が"
    "あります。この形のデータでは、まだ評価に使う件を取り分けられません。"
)
TIME_ORDER = (
    "時間の順で分けて学習した推論パッケージです。途中の件を抜き出すと時間の"
    "つながりが切れるので、評価に使う件を取り分けられません。"
)
OTHER_ROWS = (
    "この推論パッケージは、前後の件の値も使って予測します。件を抜き出すと"
    "予測が変わるので、評価に使う件を取り分けられません。"
)
NO_RECORD = (
    "この推論パッケージには学習に使った件の記録が無く、どの件を学習に使ったか"
    "を見分けられないので、評価に使う件を取り分けられません。"
)
EDITED = (
    "学習に使ったファイルの一部が、このフォルダに見つかりません。消したか、中身"
    "を書き換えた可能性があり、学習に使った件を見分けられません。評価に使う件"
    "を取り分けるには、学習に使ったときのファイルが全てそのまま残っている"
    "フォルダを選んでください。"
)
EDITED_COLUMNS = (
    "学習に使った件の一部が、このフォルダに見つかりません。ファイルを消したか書き"
    f"換えたか、表 {BESIDE_TABLE} の列 ({{}}) の値を書き換えた可能性があり、学習に"
    "使った件を見分けられません。評価に使う件を取り分けるには、学習に使ったときの"
    "ファイルと表が全てそのまま残っているフォルダを選んでください。"
)
UNSTEPPED = (
    "重複した件を落とす前の前処理をかけられない件があり、学習に使った件と重複"
    "する件を見分けられないので、評価に使う件を取り分けられません。"
)
RENAMED = (
    "前処理でクラスの名前を変えて学習していて、フォルダの名前がモデルの答えの"
    "名前と違います。取り分けても正解と比べられないので、評価に使う件を取り"
    "分けられません。"
)
NO_CLASSES = (
    "取り分けると、フォルダの名前からクラスを読めなくなるので、評価に使う件を"
    "取り分けられません。どちらかの側に 1 つのクラスだけが残るときに起きます。"
)
SAME_NAMES = (
    "大文字と小文字だけが違うなど、書き出す場所では同じ名前になるファイルが"
    "あるので、評価に使う件を取り分けられません。"
)
NOT_LISTED = (
    "このフォルダのラベルの表 {table} の行と、ファイルとの対応を決められない"
    "ので、評価に使う件を取り分けられません。"
)
CHANGED = (
    "件を抜き出すと、元のフォルダと違う値として読まれるので、評価に使う件を取り"
    "分けられません。"
)
MIXED = (
    "書き出した評価のフォルダに学習に使った件が混ざりうるので、評価に使う件を"
    "取り分けられません。"
)

# フォルダに, 予測に使う列が無いときの文 ({} は件の数, 列の名前, 表を読めない理由)
NO_COLUMNS = (
    "このフォルダの {:,} 件の全てに、モデルが予測に使う列 ({}) の値がありません。"
    f"{{}}フォルダの直下の表 {BESIDE_TABLE} に、学習のときと同じ名前の列で値を書い"
    "てください。"
)


@dataclass
class ReadFolder:
    # 学習のときと同じ読み込みで読んだデータ (直下のラベルの表も使う)
    data: Data
    # 同じデータの表 (列の名前は文字)
    rows: EvaluationRows
    # 件ごとの, 前処理をかけた後の画像か音声の指紋 (読めない件は None)
    digests: list[Optional[bytes]]
    # 件ごとの, 学習に使った件の記録と同じ形の, 中身と列の値の指紋 (中身を読めな
    # い件は None. 列を使わないモデルなら digests と同じ)
    given: list[Optional[bytes]]
    # 件ごとの, 予測できない理由 (予測できる件は空の文字)
    reasons: list[str]
    # 件ごとの, 学習か検証に使ったか
    learned: np.ndarray
    # 学習か検証に使った件の記録のうち, フォルダに見つからないものの数
    missing: int

    @property
    def root(self) -> Path:
        """
        読んだフォルダを返すメソッド

        Parameters
        ----------
        None

        Returns
        ----------
        root: Path
            件の場所 (path) の起点
        """
        root = Path(self.data.source["root"])

        return root

    @property
    def paths(self) -> list[str]:
        """
        件ごとの, フォルダからの場所を返すメソッド

        Parameters
        ----------
        None

        Returns
        ----------
        paths: list[str]
            区切りが / の場所
        """
        paths = self.rows.frame["path"].tolist()

        return paths

    @property
    def failed(self) -> np.ndarray:
        """
        件ごとに, 予測できないかを返すメソッド

        Parameters
        ----------
        None

        Returns
        ----------
        failed: np.ndarray
            件ごとの真偽値
        """
        failed = np.array([bool(reason) for reason in self.reasons],
                          dtype=bool)

        return failed


def material_columns(bundle: Bundle) -> list[str]:
    """
    モデルが予測に使う, 表の列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    names: list[str]
        入力データに選んだ元の列 (列を使わないモデルなら空)
    """
    added = (bundle.dataset.info.get("materials") or [])[1:]
    names = [str(name) for item in added
             for name in item.get("columns") or [item["column"]]]

    return names


def text_materials(bundle: Bundle) -> dict[str, str]:
    """
    モデルが予測に使う, 文の列を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    names: dict[str, str]
        入力データの名前から列の名前
    """
    names = {item["name"]: str(item["column"])
             for item in (bundle.dataset.info.get("materials") or [])[1:]
             if item["kind"] == "text"}

    return names


def check_folder(bundle: Bundle) -> None:
    """
    フォルダの件を取り分けてよい推論パッケージかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ (評価で測れる種類)

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        取り分けられない場合
    """
    info, recipe = bundle.dataset.info, bundle.dataset.recipe
    recorded = info.get("source") or {}
    if bundle.kind in TABLE_KINDS:
        raise NotSetAside(NOT_TABLE)
    if recorded.get("loader") not in FOLDER_LOADERS or recorded.get("parts"):
        raise NotSetAside(NOT_FOLDER)
    if any(item["kind"] not in WRITTEN_KINDS
           for item in (info.get("materials") or [])[1:]):
        raise NotSetAside(WITH_PARTNERS)
    if set(material_columns(bundle)) - set(
        (recorded.get("metadata") or {}).get("columns") or []
    ):
        # 場所や段のように, 件を別のフォルダに置くと変わる値がありうる
        raise NotSetAside(MADE_COLUMNS)
    if (recipe.get("split") or {}).get("method") in TIME_SPLITS:
        raise NotSetAside(TIME_ORDER)
    if uses_other_rows(bundle):
        raise NotSetAside(OTHER_ROWS)


def points_to_files(data: Data) -> bool:
    """
    読んだフォルダに, 件のほかのファイルを使う記録や列があるかを返す関数

    件ごとに分けると, 指す先のファイルが別の側に入るか, 置かれなくなる

    Parameters
    ----------
    data: Data
        フォルダのデータ

    Returns
    ----------
    found: bool
        区間の表, 正解の音声, 件と組の配列, フォルダの中のファイルの場所を
        書いた列のどれかがあるか
    """
    metadata = data.source.get("metadata") or {}
    if data.source.get("segments") or metadata.get("target_audio") or any(
        data.source.get(key) for key in PAIRED_KEYS
    ):
        return True
    root = data.source["root"]
    found = any(
        os.path.isfile(os.path.join(root, place_key(value)))
        for name in metadata.get("columns") or []
        for value in data.frame[name].dropna().unique()
        if place_key(value)
    )

    return found


def load_folder(loader: str, path: Path, options: dict) -> Data:
    """
    画像か音声のフォルダを, 学習のときと同じ読み方で読む関数

    推論の読み込みは, 直下のラベルの表を使わずに全ての画像を読む. ここでは,
    次の問題が読むときと同じ件と正解にするために, 表も使う

    Parameters
    ----------
    loader: str
        読み込みの名前
    path: Path
        フォルダ
    options: dict
        読み込みの設定

    Returns
    ----------
    data: Data
        1 行が 1 件のデータ

    Raises
    ----------
    NotSetAside
        ほかのファイルを正解や入力に使う場合
    ValueError
        読めない場合
    """
    try:
        data = load_data(path, loader=loader, **options)
    except Exception as error:
        raise ValueError(
            f"このフォルダ ({path.name}) を読めません ({inner(error)})。"
        ) from error
    if points_to_files(data):
        raise NotSetAside(WITH_FILES)

    return data


def part_of(data: Data, places: Sequence[int]) -> Data:
    """
    データの一部の件だけを持つデータを返す関数

    Parameters
    ----------
    data: Data
        フォルダのデータ
    places: Sequence[int]
        選ぶ件の位置

    Returns
    ----------
    part: Data
        選んだ件だけのデータ
    """
    frame = data.frame.iloc[list(places)].reset_index(drop=True)
    part = replace(data, frame=frame,
                   item_loader=lambda index: data.load_item(places[index]))

    return part


def check_columns(bundle: Bundle, data: Data) -> None:
    """
    モデルが予測に使う列が, フォルダの直下の表にあるかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        フォルダのデータ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        列が無い場合
    """
    written = (data.source.get("metadata") or {}).get("columns") or []
    lacking = [name for name in material_columns(bundle)
               if name not in written]
    if lacking:
        raise ValueError(NO_COLUMNS.format(
            len(data.frame), "、".join(lacking),
            data.source.get("unread_metadata") or ""
        ))


def part_digests(
    bundle: Bundle, part: Data, inputs: dict, reasons: list[str]
) -> tuple[list[Optional[bytes]], list[Optional[bytes]]]:
    """
    件ごとの, 画像か音声の指紋と, 列の値も合わせた指紋を返す関数

    書き出しは, 文が空の件や, 埋めない欠損のある件も学習に入れる. 推論はどちらも
    予測しないが, 学習に使ったかは分かるように, 書き出しと同じ手順で指紋を取る

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    part: Data
        読んだ件
    inputs: dict
        その件の read_inputs の値
    reasons: list[str]
        件ごとの予測できない理由

    Returns
    ----------
    found: tuple[list[Optional[bytes]], list[Optional[bytes]]]
        ReadFolder の digests と given

    Raises
    ----------
    ValueError
        文を番号にする学習済みのモデルの tokenizer を読めない場合
    """
    items, info = inputs.get("items"), bundle.dataset.info
    digests = [
        None if reason or items is None else item_digest(items[index])
        for index, reason in enumerate(reasons)
    ]
    if not info.get("materials"):
        return digests, digests

    # 学習に使った件の記録と同じ形の指紋
    rows = material_rows(info, inputs)
    given = [None if reason else item_digest(rows[index])
             for index, reason in enumerate(reasons)]

    # 予測できない件は, 中身と文を読み直す (空の文は番号になっていない)
    lost = [index for index, reason in enumerate(reasons) if reason]
    if lost:
        again, texts = part_of(part, lost), text_materials(bundle)
        items, unread = items_of(bundle, again)
        values = {name: found[lost] for name, found in inputs.items()
                  if name != "items" and name not in texts}
        for name, column in texts.items():
            values[name] = np.stack([
                bundle.dataset.transform_material(name, text)
                for text in again.frame[column]
            ])
        rows = [] if items is None else material_rows(
            info, {**values, "items": items}
        )
        for spot, row in enumerate(rows):
            if not unread[spot]:
                digests[lost[spot]] = item_digest(items[spot])
                given[lost[spot]] = item_digest(row)

    return digests, given


def read_folder(
    bundle: Bundle, loader: str, path: Path, options: dict
) -> ReadFolder:
    """
    フォルダを読み, 件ごとに学習に使ったかを照らす関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    loader: str
        読み込みの名前
    path: Path
        フォルダ
    options: dict
        読み込みの設定

    Returns
    ----------
    folder: ReadFolder
        読んだデータと, 件ごとの状態

    Raises
    ----------
    NotSetAside
        ほかのファイルを使うフォルダの場合と, 学習に使った件の記録が無い場合
    ValueError
        読めない場合と, モデルが使う列が無い場合
    """
    data = load_folder(loader, path, options)
    check_columns(bundle, data)
    digests: list[Optional[bytes]] = []
    given: list[Optional[bytes]] = []
    reasons: list[str] = []
    learned: list[bool] = []
    known = set().union(*(read_learned(bundle.dataset.path) or {}).values())
    places = range(len(data.frame))
    for start in places[::READ_ITEMS]:
        part = part_of(data, places[start:start + READ_ITEMS])
        inputs, found, splits = read_inputs(bundle, part)
        if splits is None:
            raise NotSetAside(NO_RECORD)
        contents, values = part_digests(bundle, part, inputs, found)
        digests += contents
        given += values
        reasons += found

        # 予測できない件は, 推論では記録と照らしていない
        learned += [bool(split) or digest in known
                    for split, digest in zip(splits, values)]
    folder = ReadFolder(
        data, EvaluationRows(named_frame(data.frame), "件"), digests, given,
        reasons, np.array(learned, dtype=bool),
        len(known - set(given))
    )

    return folder


def is_unread_link(folder: ReadFolder, index: int) -> bool:
    """
    フォルダの外を指すリンクで, 読み込みが読まない件かを返す関数

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ
    index: int
        件の位置

    Returns
    ----------
    unread: bool
        外を指し, 中身を読んでいなければ True (リンクの先も読む設定で読めた
        件は False)
    """
    if folder.digests[index] is not None:
        return False
    place = (folder.root / folder.paths[index]).resolve()
    unread = not place.is_relative_to(folder.root.resolve())

    return unread


def file_keys(folder: ReadFolder) -> list[Optional[str]]:
    """
    件ごとの, ファイルの中身が同じなら同じになる文字を返す関数

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ

    Returns
    ----------
    keys: list[Optional[str]]
        中身の指紋 (読まないファイルと読めないファイルは None)
    """
    # 画像の読み込みは, 中身の指紋の列を付ける (設定で外せる)
    frame = folder.rows.frame
    known = frame["digest"] if "digest" in frame.columns else (
        [None] * len(frame)
    )
    keys = []
    for index, (path, digest) in enumerate(zip(folder.paths, known)):
        if is_blank(digest) and not is_unread_link(folder, index):
            try:
                digest = file_digest(folder.root / path).hex()
            except OSError:
                digest = None
        keys.append(None if is_blank(digest) else str(digest))

    return keys


def same_items(bundle: Bundle, folder: ReadFolder) -> list[np.ndarray]:
    """
    中身かまとまりが同じ件の番号を, 決まりごとに返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    folder: ReadFolder
        読んだフォルダ

    Returns
    ----------
    codes: list[np.ndarray]
        決まりごとの, 件の番号
    """
    # 名前だけが違う同じファイルと, 形式や大きさが違っても, 前処理をかけると
    # 同じになる件 (予測できない件どうしは同じとみなさない)
    codes = [distinct_codes(file_keys(folder)),
             distinct_codes(folder.digests)]

    # 同じ人や同じ場所で撮った件. 空の値は 1 つのまとまり (学習のときの分割と
    # 同じ)
    column = group_name(bundle)
    if column is not None:
        codes.append(
            loose_codes(exact_rows(folder.rows, [column]), [column])
        )

    return codes


def item_places(
    bundle: Bundle, folder: ReadFolder, labels: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    評価に使う件と, 次の問題に渡す残りの件を選ぶ関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    folder: ReadFolder
        読んだフォルダ
    labels: dict[str, np.ndarray]
        written_labels の結果

    Returns
    ----------
    chosen: tuple[dict[str, np.ndarray], np.ndarray]
        picked_places の結果と, 件ごとの, 評価に入れたときに 1 件として測るか

    Raises
    ----------
    NotSetAside
        評価に使う件が無い場合と, 重複した件を落とす前の前処理をかけられない
        場合
    """
    check_free(folder.learned, "件")
    frame = folder.rows.frame
    try:
        repeated = repeated_marks(bundle, frame)
        repeats, wide = deduplicated_codes(
            frame, bundle.dataset.recipe.get("steps", []), bundle.targets,
            bundle.targets
        )
    except ValueError as error:
        raise NotSetAside(UNSTEPPED) from error

    # 正解があり, 予測でき, 重複として落とした件でないもの
    counted = labeled_rows(bundle, folder.rows) & ~repeated & ~folder.failed
    for values in labels.values():
        counted &= np.array([value is not None for value in values],
                            dtype=bool)
    places = picked_places(
        folder.learned, counted, same_items(bundle, folder), repeats, wide,
        "件", group_name(bundle) is not None
    )

    return places, counted


def place_file(source: Path, place: Path) -> None:
    """
    元のファイルと同じ中身を, まだ無い場所に置く関数

    Parameters
    ----------
    source: Path
        元のファイル (変えない). リンクなら, 指す先の中身を置く
    place: Path
        置く場所 (途中のフォルダは作る)

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        既に同じ名前のファイルがある場合
    OSError
        書けない場合
    """
    place.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(place):
        raise NotSetAside(SAME_NAMES)
    source = source.resolve()
    try:
        os.link(source, place)
    except OSError:
        # 別のディスクや, ハードリンクの無いファイルシステム
        shutil.copyfile(source, place)


def place_files(
    folder: ReadFolder, target: Path, picked: np.ndarray
) -> None:
    """
    選んだ件のファイルを, 元のフォルダと同じ並びで置く関数

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ (元のファイルは変えない)
    target: Path
        置くフォルダ (まだ無い)
    picked: np.ndarray
        件の位置

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        書き出す場所では同じ名前になるファイルがある場合
    OSError
        書けない場合
    """
    target.mkdir()
    for index in picked:
        source = folder.root / folder.paths[index]
        place = target / folder.paths[index]

        # 外を指すリンクは, 中身を置くと読める件に変わるので, リンクのまま
        # 置く. 中を指すリンクは, 指す先が別の側に入りうるので中身を置く
        if not is_unread_link(folder, index):
            place_file(source, place)
            continue
        place.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(place):
            raise NotSetAside(SAME_NAMES)
        place.symlink_to(source.resolve())


def place_key(value: Any) -> str:
    """
    表に書いたファイルの場所を, 比べる形にそろえる関数

    Parameters
    ----------
    value: Any
        表の値か, 件の場所

    Returns
    ----------
    key: str
        ML-EDA の読み込みと同じく, 区切りを / に, 日本語の濁点の書き方を 1 つ
        にそろえ, 前後の空白と先頭の ./ を除いた場所 (空の値は空の文字)
    """
    if is_blank(value):
        return ""
    key = unicodedata.normalize("NFC", str(value).strip().replace("\\", "/"))
    while key.startswith("./"):
        key = key[2:]

    return key


def listed_items(
    table: pd.DataFrame, record: dict, folder: ReadFolder
) -> np.ndarray:
    """
    ラベルの表の行ごとに, どの件の行かを返す関数

    Parameters
    ----------
    table: pd.DataFrame
        ラベルの表 (値は書いてある文字)
    record: dict
        読み込みが残した表の記録 (table, file_column, label_column)
    folder: ReadFolder
        読んだフォルダ

    Returns
    ----------
    items: np.ndarray
        行ごとの件の位置 (読み込みがその件の正解に使っていない行は -1)

    Raises
    ----------
    NotSetAside
        行の見つからない件がある場合
    """
    # 場所, ファイルの名前, 拡張子を除いた名前の順に引く (読み込みと同じ順)
    keys: list[dict[str, int]] = [{}, {}, {}]
    for index, path in enumerate(folder.paths):
        names = (path, Path(path).name, Path(path).stem)
        for known, name in zip(keys, names):
            name = place_key(name)
            known[name] = -1 if name in known else index
    labels = folder.rows.frame[LABEL].tolist()
    items = []
    for value, label in zip(table[record["file_column"]],
                            table[record["label_column"]]):
        name = place_key(value)
        index = next((known[name] for known in keys if name in known), -1)

        # 同じ件の行が 2 つあり, 違う正解が書いてあれば, 読み込みが使った行だけ
        used = index >= 0 and str(label).strip() == str(labels[index])
        items.append(index if used else -1)
    if set(range(len(labels))) - set(items):
        raise NotSetAside(NOT_LISTED.format(table=record["table"]))

    return np.array(items, dtype=np.int64)


def read_texts(path: Path) -> tuple[pd.DataFrame, str]:
    """
    フォルダの直下の表を, 書いてある文字のまま読む関数

    Parameters
    ----------
    path: Path
        CSV か TSV

    Returns
    ----------
    found: tuple[pd.DataFrame, str]
        全ての値が文字の表 (空の値は空の文字) と, 区切り文字

    Raises
    ----------
    NotSetAside
        読めない場合と, 同じ名前の列がある場合
    """
    # 区切り文字は, フォルダの読み込みと同じく拡張子で決まる
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        encoding = load_data(path, loader="csv").source["encoding"]
        table = pd.read_csv(path, sep=sep, encoding=encoding, dtype=str,
                            keep_default_na=False)
    except Exception as error:
        raise NotSetAside(NOT_LISTED.format(table=path.name)) from error
    table.columns = [str(name).strip().lstrip("\ufeff").strip()
                     for name in table.columns]
    if not table.columns.is_unique:
        raise NotSetAside(NOT_LISTED.format(table=path.name))

    return table, sep


def used_tables(folder: ReadFolder) -> list[tuple[Path, np.ndarray, dict]]:
    """
    フォルダの読み込みが使った直下の表と, 行ごとの件の位置を返す関数

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ

    Returns
    ----------
    tables: list[tuple[Path, np.ndarray, dict]]
        表の場所, 行ごとの件の位置 (無ければ -1), 読んだデータの列の名前から表の
        列の名前への辞書. 読み込みが使わない表は含まない. metadata.csv がラベル
        の表でもあるなら, 1 つにまとめる

    Raises
    ----------
    NotSetAside
        行と件の対応を決められない場合
    """
    tables = []
    record = folder.data.source.get("label_table")
    if record:
        path = folder.root / record["table"]
        items = listed_items(read_texts(path)[0], record, folder)
        tables.append((path, items, {LABEL: record["label_column"]}))
    record = folder.data.source.get("metadata")
    if record is not None:
        path = folder.root / BESIDE_TABLE

        # 読み込みが作る列と重なる名前は, 読むときに変わっている
        renamed = {new: old for old, new in (
            record.get("renamed") or {}
        ).items()}
        columns = {name: renamed.get(name, name) for name in record["columns"]}
        if tables and tables[0][0] == path:
            # ラベルの表は, ファイルの名前だけでも件を指せる
            tables[0][2].update(columns)
            return tables
        keys = {place_key(name): index
                for index, name in enumerate(folder.paths)}
        items = np.array([
            keys.get(place_key(value), -1)
            for value in read_texts(path)[0]["file_name"]
        ], dtype=np.int64)
        tables.append((path, items, columns))

    return tables


def place_tables(
    tables: list[tuple[Path, np.ndarray, dict]], target: Path,
    picked: np.ndarray, labels: dict[str, np.ndarray]
) -> None:
    """
    直下の表のうち, 選んだ件の行だけを書く関数

    Parameters
    ----------
    tables: list[tuple[Path, np.ndarray, dict]]
        used_tables の結果
    target: Path
        書くフォルダ
    picked: np.ndarray
        件の位置
    labels: dict[str, np.ndarray]
        元の値の代わりに書く正解 (written_labels の結果. 書き換えなければ空)

    Returns
    ----------
    None
    """
    for path, items, columns in tables:
        table, sep = read_texts(path)
        kept = np.isin(items, picked)
        table, places = table[kept], items[kept]
        for name in columns.keys() & labels.keys():
            table = table.assign(**{columns[name]: [
                value or "" for value in labels[name][places]
            ]})

        # 一部の行だけでは文字コードの判定が変わりうるので, UTF-8 で書く
        table.to_csv(target / path.name, sep=sep, index=False,
                     encoding="utf-8", lineterminator="\n")


def same_values(before: pd.Series, after: pd.Series) -> bool:
    """
    2 つの列の値が同じかを返す関数

    Parameters
    ----------
    before: pd.Series
        元の列
    after: pd.Series
        読み直した列 (件の数は同じ)

    Returns
    ----------
    same: bool
        空の値どうしも同じとみなす (整数の列に空の値が混ざって小数になっても,
        同じ数なら同じ値)
    """
    same = all(
        is_blank(one) and is_blank(other) or one == other
        for one, other in zip(before, after)
    )

    return same


def check_values(
    folder: ReadFolder, again: Data, picked: np.ndarray, apart: Sequence[str]
) -> None:
    """
    書いたフォルダを読み直すと, 選んだ件が同じ順と同じ値で並ぶことを確かめる
    関数

    Parameters
    ----------
    folder: ReadFolder
        元のフォルダ
    again: Data
        書いたフォルダを読んだデータ
    picked: np.ndarray
        選んだ件の位置
    apart: Sequence[str]
        書き換えた正解の列の名前

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        件か値が違う場合
    """
    before = folder.rows.frame.iloc[picked].reset_index(drop=True)
    after = named_frame(again.frame)
    if before["path"].tolist() != after["path"].tolist():
        raise NotSetAside(CHANGED)

    # 学習用とテスト用に分けたフォルダの名前の列は, 分割が 1 つだけになると無くな
    # る. 場所が同じなら, フォルダの名前も同じ
    divided = {(data.source.get("folder_split") or {}).get("column")
               for data in (folder.data, again)}
    lost = []
    for name in before.columns.union(after.columns, sort=False):
        if name in apart or name == "digest" or name in divided:
            continue

        # 空の値だけが残った列は, 読み込みが落とすことがある
        blank = pd.Series([None] * len(before), dtype=object)
        old = before.get(name, blank)
        new = after.get(name, blank)
        if name in REASON_COLUMNS:
            old, new = old.map(is_blank), new.map(is_blank)
        if not same_values(old, new):
            lost.append(name)

    # クラスのフォルダが 1 つだけになると, 読み込みはクラスと読まない
    if LABEL in lost and not folder.data.source.get("label_table"):
        raise NotSetAside(NO_CLASSES)
    if lost:
        raise NotSetAside(CHANGED)


def same_file(source: Path, place: Path) -> bool:
    """
    置いたファイルの中身が, 元のファイルと同じかを返す関数

    Parameters
    ----------
    source: Path
        元のファイル
    place: Path
        置いたファイル

    Returns
    ----------
    same: bool
        同じか (ハードリンクなら同じファイルなので, コピーしたものだけを読む)
    """
    same = os.path.samefile(source, place) or (
        file_digest(source) == file_digest(place)
    )

    return same


def check_files(
    folder: ReadFolder, target: Path, picked: np.ndarray
) -> None:
    """
    置いたファイルの中身が, 元のファイルと同じことを確かめる関数

    Parameters
    ----------
    folder: ReadFolder
        元のフォルダ
    target: Path
        置いたフォルダ
    picked: np.ndarray
        置いた件の位置

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        中身が違う場合
    """
    for index in picked:
        path = folder.paths[index]
        if not same_file(folder.root / path, target / path):
            raise NotSetAside(CHANGED)


def check_evaluation(
    bundle: Bundle, folder: ReadFolder, again: ReadFolder, target: Path,
    options: dict, picked: np.ndarray, counted: np.ndarray,
    labels: dict[str, np.ndarray]
) -> None:
    """
    書いた評価のフォルダを測ると, 学習に使った件が無く, 同じ中身と列の値と正解に
    なることを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    folder: ReadFolder
        元のフォルダ
    again: ReadFolder
        書いた評価のフォルダ
    target: Path
        書いた評価のフォルダの場所
    options: dict
        読み込みの設定
    picked: np.ndarray
        評価に使う件の位置
    counted: np.ndarray
        件ごとの, 1 件として測るか
    labels: dict[str, np.ndarray]
        written_labels の結果

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        学習に使った件があるか, 中身か正解が変わる場合
    """
    used = {folder.digests[index] for index in np.flatnonzero(folder.learned)}
    if again.learned.any() or used & set(again.digests):
        raise NotSetAside(MIXED)
    if any(after != [before[index] for index in picked] for before, after in (
        (folder.digests, again.digests), (folder.given, again.given)
    )):
        raise NotSetAside(CHANGED)

    # 測るときの読み込みで読んだ正解
    kept = counted[picked]
    measured = evaluation_rows(
        target, options, load_source(bundle, target, options)
    ).frame
    for name in bundle.targets:
        wanted = labels[name] if name in labels else (
            label_names(folder.rows.frame[name])
        )
        if name not in measured.columns or not np.array_equal(
            label_names(measured[name])[kept], wanted[picked][kept]
        ):
            raise NotSetAside(CHANGED)


def written_apart(
    folder: ReadFolder, tables: list[tuple[Path, np.ndarray, dict]],
    labels: dict[str, np.ndarray], picked: np.ndarray
) -> dict[str, np.ndarray]:
    """
    評価の表に, 元の値の代わりに書く正解だけを返す関数

    Parameters
    ----------
    folder: ReadFolder
        読んだフォルダ
    tables: list[tuple[Path, np.ndarray, dict]]
        used_tables の結果
    labels: dict[str, np.ndarray]
        written_labels の結果
    picked: np.ndarray
        評価に使う件の位置

    Returns
    ----------
    rewritten: dict[str, np.ndarray]
        目的変数の名前から, 件ごとの正解の文字

    Raises
    ----------
    NotSetAside
        フォルダの名前など, 表に書いていない正解を変える必要がある場合
    """
    listed = set().union(*(columns for _, _, columns in tables))
    rewritten = {}
    for name, values in labels.items():
        if name in listed:
            rewritten[name] = values
        elif values[picked].tolist() != label_names(
            folder.rows.frame[name]
        )[picked].tolist():
            raise NotSetAside(RENAMED)

    return rewritten


def write_folders(
    bundle: Bundle, path: Path, directory: Path, options: dict
) -> tuple[dict[str, dict], int]:
    """
    件を選び, 2 つのフォルダを書いて確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ (check_folder を通ったもの)
    path: Path
        問題の元のフォルダ
    directory: Path
        書くディレクトリ
    options: dict
        読み込みの設定 (学習のときの設定と合わせたもの)

    Returns
    ----------
    written: tuple[dict[str, dict], int]
        evaluation と rest の, path (フォルダの名前), rows, options, loader
        と, どちらにも入れなかった件の数

    Raises
    ----------
    NotSetAside
        取り分けられない場合
    ValueError
        フォルダを読めない場合と, 推論パッケージの使う列が無い場合
    OSError
        書けない場合
    """
    # 元のフォルダ
    loader = bundle.dataset.info["source"]["loader"]
    folder = read_folder(bundle, loader, path, options)
    missing = [name for name in (*bundle.targets, group_name(bundle))
               if name is not None and name not in folder.rows.frame.columns]
    if missing:
        raise ValueError(
            f"{path.name} に、学習のときにあった正解やまとまり "
            f"({'、'.join(missing)}) がありません。この推論パッケージの学習に"
            "使ったフォルダを選んでください。"
        )
    if folder.missing:
        names = material_columns(bundle)
        raise NotSetAside(
            EDITED_COLUMNS.format("、".join(names)) if names else EDITED
        )

    # 評価に使う件と, 評価の表に書く正解
    labels = written_labels(bundle, folder.rows, options)
    places, counted = item_places(bundle, folder, labels)
    tables = used_tables(folder)
    rewritten = {
        "evaluation": written_apart(folder, tables, labels,
                                    places["evaluation"]),
        "rest": {},
    }

    # 書いたフォルダを読み直して確かめる
    sides = {}
    names = side_names(path)
    for side, picked in places.items():
        target = directory / names[side]
        place_files(folder, target, picked)
        place_tables(tables, target, picked, rewritten[side])
        check_files(folder, target, picked)
        if side == "evaluation":
            again = read_folder(bundle, loader, target, options)
            check_values(folder, again.data, picked, list(rewritten[side]))
            check_evaluation(bundle, folder, again, target, options, picked,
                             counted, labels)
        else:
            # 中身は check_files で確かめたので, 画像の指紋は求めない
            check_values(folder, load_folder(
                loader, target, {**options, "digest": False}
            ), picked, ())
        sides[side] = {"path": names[side], "rows": len(picked),
                       "options": options, "loader": loader}
    excluded = len(folder.paths) - sum(map(len, places.values()))

    return sides, excluded
