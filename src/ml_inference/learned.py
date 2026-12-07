"""
学習に使った件の指紋 (推論した件が学習に使った件かを見分ける)
"""
import hashlib
from pathlib import Path
from typing import Any, Optional

import numpy as np

# 推論パッケージの dataset の中に置く指紋のファイル
LEARNED_FILE = "learned.npz"

# 指紋を取る分割 (学習用と, 学習を止める時点と最良の重みを選んだ検証用)
LEARNED_SPLITS = ("train", "valid")

# 指紋の長さ (SHA-256 の先頭のバイト数)
DIGEST_BYTES = 16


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
        learned = {
            name: {bytes(value) for value in stored[name]}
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
