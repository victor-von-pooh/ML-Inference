"""
学習に使った件の指紋 (推論した件が学習に使った件かを見分ける)
"""
import hashlib
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from ml_eda import LEARNED_FORMAT_VERSION, distinguishable, row_digests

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


def item_digest(array: np.ndarray) -> bytes:
    """
    1 件ごとの前処理をかけた後の配列の指紋を返す関数

    Parameters
    ----------
    array: np.ndarray
        1 件の配列

    Returns
    ----------
    digest: bytes
        型, 形, バイト列の SHA-256 の先頭 16 バイト
    """
    # 型と形も混ぜる (同じバイト列の別の形を取り違えないため)
    value = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(value.dtype.str.encode("ascii"))
    hasher.update(repr(value.shape).encode("ascii"))
    hasher.update(value.tobytes())
    digest = hasher.digest()[:DIGEST_BYTES]

    return digest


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
    # 中身の配列 (items) を持つ分割だけ
    splits = dataset.info.get("splits") or {}
    arrays = {}
    for name in LEARNED_SPLITS:
        if not (splits.get(name) or {}).get("items"):
            continue
        x, _ = dataset.arrays(name)
        digests = {item_digest(x[index]) for index in range(len(x))}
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
    # 学習用を先に見る (両方にある件は学習用として知らせる)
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
        # 行と同じ指紋になるので, 学習に使った行を知らせない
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
    # 学習用を先に見る (両方にある行は学習用として知らせる). 指紋の作り方は
    # 書き出し (ML-EDA) と同じ関数
    splits = [
        next((name for name in LEARNED_SPLITS
              if digest in learned.get(name, set())), "")
        for digest in row_digests(frame, columns)
    ]

    return splits
