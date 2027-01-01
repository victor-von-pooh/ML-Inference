"""
学習に使った件の指紋 (推論した件が学習に使った件かを見分ける)
"""
import hashlib
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from ml_eda import (
    LEARNED_FORMAT_VERSION, ItemDataset, ItemSplit, distinguishable,
    row_digests
)

# 推論パッケージの dataset の中に置く指紋のファイル
LEARNED_FILE = "learned.npz"

# 指紋を取る分割 (学習用と, 学習を止める時点と最良の重みを選んだ検証用)
LEARNED_SPLITS = ("train", "valid")

# 表の指紋の形のバージョン, 学習用と検証用の行の数, 重なりを除いた指紋の
# 数を入れる配列の名前 (この順)
COUNT_KEYS = ("format_version", "rows", "unique")

# 指紋の長さ (SHA-256 の先頭のバイト数)
DIGEST_BYTES = 16

# 表の指紋で比べる列の名前を入れる配列の名前
COLUMNS_KEY = "columns"

# ファイルを読む大きさ (大きなファイルも少しずつ指紋に足す)
READ_BYTES = 1 << 20


def item_digest(array: Any) -> bytes:
    """
    1 件ごとの前処理をかけた後の配列の指紋を返す関数

    Parameters
    ----------
    array: Any
        1 件の配列. 入力データが 2 つ以上なら, 入力データごとの配列の組 (全ての入力データが
        同じ件だけを, 学習に使った件とみなすため. 入力データの順には依らない)

    Returns
    ----------
    digest: bytes
        型, 形, バイト列の SHA-256 の先頭 16 バイト
    """
    if isinstance(array, tuple):
        parts = sorted(item_digest(part) for part in array)
        digest = hashlib.sha256(b"".join(parts)).digest()[:DIGEST_BYTES]
        return digest

    # 型と形も混ぜる (同じバイト列の別の形を取り違えないため)
    value = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(value.dtype.str.encode("ascii"))
    hasher.update(repr(value.shape).encode("ascii"))
    hasher.update(value.tobytes())
    digest = hasher.digest()[:DIGEST_BYTES]

    return digest


def material_rows(info: dict, sources: dict) -> Any:
    """
    指紋を取る 1 件ごとの配列の並びを返す関数

    Parameters
    ----------
    info: dict
        データセットの説明 (入力データが 2 つ以上なら materials を持つ)
    sources: dict
        features, items と足した入力データの配列 (入力データが 2 つ以上なら, items が無く
        ても表の列の配列と写真の配列の組にする)

    Returns
    ----------
    rows: Any
        1 件ごとの配列 (入力データが 2 つ以上なら, 1 件ごとの入力データの組)
    """
    if info.get("materials"):
        rows = list(zip(*sources.values()))
    else:
        rows = sources["items"]

    return rows


def photo_table(info: dict) -> bool:
    """
    表が先頭の入力データで, 写真を足したデータセットかを返す関数

    このデータセットは, 学習に使った件を列の値と写真の中身で比べる. 元の行の
    指紋 (ML-EDA が書く) は写真の場所の文字で比べるため使わない

    Parameters
    ----------
    info: dict
        データセットの説明 (入力データが 2 つ以上なら materials を持つ)

    Returns
    ----------
    found: bool
        先頭の入力データが表か時系列で, 足した入力データに写真があるか
    """
    materials = info.get("materials") or []
    found = bool(materials) and (
        materials[0]["kind"] in ("table", "timeseries")
    ) and any(item["kind"] == "image" for item in materials[1:])

    return found


def compared_by_rows(dataset_dir: Path) -> bool:
    """
    推論パッケージの指紋が, 元の行の列で比べる指紋かを返す関数

    Parameters
    ----------
    dataset_dir: Path
        推論パッケージの dataset のディレクトリ

    Returns
    ----------
    found: bool
        指紋のファイルが比べる列の名前を持つか
    """
    path = dataset_dir / LEARNED_FILE
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as stored:
        found = COLUMNS_KEY in stored.files

    return found


def write_learned(dataset: Any, directory: Path) -> bool:
    """
    学習用と検証用の分割の各件の指紋をファイルに書く関数

    Parameters
    ----------
    dataset: Any
        分割の表まで読んだ ML-EDA のバージョン 1 のデータセット
    directory: Path
        書くディレクトリ (推論パッケージの dataset)

    Returns
    ----------
    written: bool
        書いたか (中身の配列のある分割が無ければ書かない)
    """
    # 中身の配列 (items) を持つ分割だけ. 表が先頭で写真を足した分割は, 学習に
    # 使う列の配列と写真の配列の組で比べる
    splits = dataset.info.get("splits") or {}
    photos = photo_table(dataset.info)
    arrays = {}
    for name in LEARNED_SPLITS:
        described = splits.get(name) or {}
        if not (described.get("items") or photos and described.get("rows")):
            continue
        x, _ = dataset.arrays(name)
        rows = list(zip(*x)) if isinstance(x, tuple) else x
        digests = {item_digest(row) for row in rows}
        arrays[name] = np.array(
            sorted(digests), dtype=f"S{DIGEST_BYTES}"
        )
    if not arrays:
        return False
    np.savez(directory / LEARNED_FILE, **arrays)

    return True


def read_learned(dataset_dir: Path) -> Optional[dict[str, set]]:
    """
    推論パッケージの学習に使った件の指紋を読む関数

    Parameters
    ----------
    dataset_dir: Path
        推論パッケージの dataset のディレクトリ

    Returns
    ----------
    learned: Optional[dict[str, set]]
        分割の名前ごとの指紋の集合 (ファイルが無ければ None)
    """
    # 読むのは決まった名前の配列だけ (pickle は読まない)
    path = dataset_dir / LEARNED_FILE
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as stored:
        # numpy の固定長のバイト列は末尾の 0 のバイトを落として返すので,
        # 指紋の長さまで 0 で埋め戻す (末尾が 0 の指紋も同じ値で比べるため)
        learned = {
            name: {
                bytes(value).ljust(DIGEST_BYTES, b"\x00")
                for value in stored[name]
            }
            for name in LEARNED_SPLITS if name in stored.files
        }

    return learned


def learned_splits(
    learned: dict[str, set], items: np.ndarray, reasons: list[str]
) -> list[str]:
    """
    推論した件ごとに, 学習に使った分割の名前を返す関数

    Parameters
    ----------
    learned: dict[str, set]
        分割の名前ごとの指紋の集合
    items: np.ndarray
        前処理をかけた後の (件数, ...) の配列
    reasons: list[str]
        行ごとの予測できない理由 (理由のある行は比べない)

    Returns
    ----------
    splits: list[str]
        行ごとの分割の名前 (学習に使っていない件と比べない件は空の文字)
    """
    # 学習用を先に見る (両方にある件は学習用として示す)
    splits = []
    for index, reason in enumerate(reasons):
        if reason:
            splits.append("")
            continue
        digest = item_digest(items[index])
        splits.append(next(
            (name for name in LEARNED_SPLITS
             if digest in learned.get(name, set())), ""
        ))

    return splits


def original_inputs(info: dict) -> Optional[list[str]]:
    """
    バージョン 2 のデータセットで, 元のファイルの中身で比べられる入力の項目を
    返す関数

    Parameters
    ----------
    info: dict
        データセットの説明 (dataset.yaml の中身)

    Returns
    ----------
    names: Optional[list[str]]
        入力の項目の名前 (名前の順). 書き出しが元のファイルをそのまま
        写していない項目 (1 件ごとの前処理をかけた項目と, 正規化した撮影)
        があれば None
    """
    # 正解の項目は推論に無いので入力の項目だけ
    entries = info.get("entries") or {}
    names = sorted(
        name for name, spec in entries.items()
        if isinstance(spec, dict) and spec.get("role") == "input"
    )
    if not names:
        return None
    for name in names:
        spec = entries[name]
        if spec.get("steps") or spec.get("kind") == "capture" or (
            spec.get("placement") not in ("file", "directory")
        ):
            return None

    return names


def stepped_image(info: dict) -> Optional[str]:
    """
    バージョン 3 のデータセットで, 大きさをそろえるなどの手順をかけた後の画素で
    比べる入力の項目を返す関数

    書き出した画像は元のファイルと中身が違うので, 元のファイルの指紋では
    学習に使った件を見分けられない

    Parameters
    ----------
    info: dict
        データセットの説明 (dataset.yaml の中身)

    Returns
    ----------
    name: Optional[str]
        入力の項目の名前 (入力が手順をかけた画像 1 つでなければ None)
    """
    inputs = [
        (name, spec) for name, spec in (info.get("entries") or {}).items()
        if isinstance(spec, dict) and spec.get("role") == "input"
    ]
    if len(inputs) != 1:
        return None
    name, spec = inputs[0]
    stepped = spec.get("kind") == "image" and bool(spec.get("steps"))

    return name if stepped else None


def file_digest(path: Path) -> bytes:
    """
    1 つの入力の場所 (ファイルかディレクトリ) の元の中身の指紋を返す関数

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ

    Returns
    ----------
    digest: bytes
        中身の SHA-256 の先頭 16 バイト. ディレクトリは, 中のファイルを
        相対パスの部品ごとの順に, 相対パス, 大きさ, 中身の順で足したもの

    Raises
    ----------
    FileNotFoundError
        場所が無い場合
    ValueError
        中にファイルの無いディレクトリの場合 (空どうしが一致しないように)
    """
    # ファイルの名前と置き場所は混ぜない (場所を変えても同じ件と見分けるため)
    if not path.exists():
        raise FileNotFoundError(f"{path} がありません。")
    hasher = hashlib.sha256()
    files = [(None, path)] if path.is_file() else [
        (item.relative_to(path).as_posix(), item)
        for item in sorted(path.rglob("*")) if item.is_file()
    ]
    if not files:
        raise ValueError(f"{path} の中にファイルがありません。")
    for relative, file in files:
        if relative is not None:
            hasher.update(relative.encode("utf-8") + b"\x00")
            hasher.update(str(file.stat().st_size).encode("ascii") + b"\x00")
        with file.open("rb") as stream:
            while chunk := stream.read(READ_BYTES):
                hasher.update(chunk)
    digest = hasher.digest()[:DIGEST_BYTES]

    return digest


def files_digest(paths: list[Path]) -> bytes:
    """
    1 件の入力の場所 (入力の項目の名前の順) から, 1 件の指紋を返す関数

    Parameters
    ----------
    paths: list[Path]
        入力の項目ごとの場所 (original_inputs の順)

    Returns
    ----------
    digest: bytes
        項目ごとの指紋を順につないだものの SHA-256 の先頭 16 バイト.
        入力の項目が 1 つなら, その項目の指紋のまま
    """
    # 項目が 1 つなら元のファイルの指紋と同じ値 (読む側で確かめやすいように)
    parts = [file_digest(path) for path in paths]
    if len(parts) == 1:
        return parts[0]
    digest = hashlib.sha256(b"".join(parts)).digest()[:DIGEST_BYTES]

    return digest


def write_item_learned(dataset: ItemDataset, directory: Path) -> bool:
    """
    バージョン 2 と 3 のデータセットの学習用と検証用の件の指紋をファイルに書く
    関数

    指紋は入力の元のファイルの中身から取る. 1 件ごとの前処理の手順をかけて
    書き出した画像は, 手順の後の画素から取る (stepped_image)

    Parameters
    ----------
    dataset: ItemDataset
        ML-EDA の load_items で読んだデータセット
    directory: Path
        書くディレクトリ (推論パッケージの dataset)

    Returns
    ----------
    written: bool
        書いたか (元のファイルでも手順の後の画素でも比べられない項目がある
        か, 指紋を取れる学習用と検証用の件が無ければ書かない)
    """
    # 場所は ML-EDA の読み方で求める (データセットの外を指す場所を読まない)
    names = original_inputs(dataset.info)
    stepped = stepped_image(dataset.info)
    if names is None and stepped is None:
        return False
    names = names or [stepped]
    entries = {name: dataset.entries[name] for name in names}
    arrays = {}
    for split in LEARNED_SPLITS:
        rows = dataset.items[dataset.items["split"] == split]
        if rows.empty:
            continue
        part = ItemSplit(
            root=dataset.path, entries=entries,
            rows=rows.reset_index(drop=True), read=stepped is not None,
            follow_links=dataset.follow_links
        )
        digests = set()
        for index in range(len(part)):
            # 場所を求められない件, 無い場所, 空のディレクトリは書かない
            # (読む側の item_places と learned_files と同じ扱い)
            try:
                item = part[index]
                digests.add(
                    files_digest([Path(item[name]) for name in names])
                    if stepped is None else item_digest(item[stepped])
                )
            except (OSError, ValueError):
                continue
        if digests:
            arrays[split] = np.array(
                sorted(digests), dtype=f"S{DIGEST_BYTES}"
            )
    if not arrays:
        return False
    np.savez(directory / LEARNED_FILE, **arrays)

    return True


def learned_files(
    learned: dict[str, set], paths: list[Optional[list[Path]]],
    reasons: list[str]
) -> list[str]:
    """
    推論した件ごとに, 入力の元のファイルの中身で学習に使った分割の名前を
    返す関数

    Parameters
    ----------
    learned: dict[str, set]
        分割の名前ごとの指紋の集合
    paths: list[Optional[list[Path]]]
        件ごとの入力の場所 (入力の項目の名前の順. 分からない件は None)
    reasons: list[str]
        件ごとの予測できない理由 (理由のある件は比べない)

    Returns
    ----------
    splits: list[str]
        件ごとの分割の名前 (学習に使っていない件と比べない件は空の文字)
    """
    # 学習用を先に見る (両方にある件は学習用として示す)
    splits = []
    for place, reason in zip(paths, reasons):
        if reason or place is None:
            splits.append("")
            continue
        try:
            digest = files_digest(place)
        except (OSError, ValueError):
            splits.append("")
            continue
        splits.append(next(
            (name for name in LEARNED_SPLITS
             if digest in learned.get(name, set())), ""
        ))

    return splits


def copy_table_learned(dataset_dir: Path, directory: Path) -> bool:
    """
    表と時系列のデータセットが持つ元の行の指紋を, 推論パッケージに写す
    関数

    Parameters
    ----------
    dataset_dir: Path
        書き出したデータセットのディレクトリ
    directory: Path
        書くディレクトリ (推論パッケージの dataset)

    Returns
    ----------
    written: bool
        写したか (データセットに指紋が無いか, 形が違えば写さない)
    """
    # 決まった名前の配列だけを持つファイルか (pickle は読まない)
    path = dataset_dir / LEARNED_FILE
    if not path.is_file() or path.is_symlink():
        return False
    try:
        with np.load(path, allow_pickle=False) as stored:
            names = set(stored.files)
            columns = stored[COLUMNS_KEY] if COLUMNS_KEY in names else None
            digests = [stored[name] for name in LEARNED_SPLITS
                       if name in names]
            counts = [stored[name] for name in COUNT_KEYS if name in names]
    except (OSError, ValueError):
        return False
    if columns is None or columns.dtype.kind != "U" or not len(columns):
        return False
    # 知っている形のバージョンで, 行の数と指紋の数を整数で持つものだけ
    if len(counts) != len(COUNT_KEYS) or any(
        count.shape != () or count.dtype.kind not in "iu" for count in counts
    ) or int(counts[0]) != LEARNED_FORMAT_VERSION:
        return False
    if any(array.dtype != np.dtype(f"S{DIGEST_BYTES}") for array in digests):
        return False
    shutil.copy(path, directory / LEARNED_FILE)

    return True


def read_learned_columns(dataset_dir: Path) -> Optional[list[str]]:
    """
    表の指紋で比べる列の名前を読む関数

    Parameters
    ----------
    dataset_dir: Path
        推論パッケージの dataset のディレクトリ

    Returns
    ----------
    columns: Optional[list[str]]
        比べる列 (ファイルが無いか, 元の行で比べる指紋でないか, 知らない
        format_version か, 指紋で行を見分けられない表 (ML-EDA の
        distinguishable) なら None)
    """
    path = dataset_dir / LEARNED_FILE
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as stored:
        if COLUMNS_KEY not in stored.files or any(
            name not in stored.files for name in COUNT_KEYS
        ):
            return None
        # 推論パッケージを作った後に ML-EDA を新しくすると, 指紋の作り方が
        # 変わり, 全ての行が黙って一致しなくなるので比べない
        if int(stored["format_version"]) != LEARNED_FORMAT_VERSION:
            return None
        # ID の列が無く値の種類が少ない表は, 新しい行の多くが学習に使った
        # 行と同じ指紋になるので, 学習に使った行を示さない
        if not distinguishable(int(stored["rows"]), int(stored["unique"])):
            return None
        columns = [str(name) for name in stored[COLUMNS_KEY]]

    return columns


def learned_rows(
    learned: dict[str, set], frame: pd.DataFrame, columns: list[str]
) -> Optional[list[str]]:
    """
    推論した元の行ごとに, 学習に使った分割の名前を返す関数

    Parameters
    ----------
    learned: dict[str, set]
        分割の名前ごとの指紋の集合
    frame: pd.DataFrame
        推論するデータを学習のときの読み込みで読んだ表 (前処理の前)
    columns: list[str]
        比べる列

    Returns
    ----------
    splits: Optional[list[str]]
        行ごとの分割の名前 (学習に使っていない行は空の文字). 比べる列の
        どれかが無ければ None (比べられないため)
    """
    if any(name not in frame.columns for name in columns):
        return None
    # 学習用を先に見る (両方にある行は学習用として示す). 指紋の作り方は
    # 書き出し (ML-EDA) と同じ関数
    splits = [
        next((name for name in LEARNED_SPLITS
              if digest in learned.get(name, set())), "")
        for digest in row_digests(frame, columns)
    ]

    return splits
