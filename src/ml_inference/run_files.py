"""
時刻ごとに 1 つずつ書いた答えの .npy を, 計算ごとに 1 つの .npy に並べ直す
"""
from pathlib import Path
from typing import Union

import numpy as np

from ml_inference.result import ARTIFACT_COLUMN, artifact_path
from ml_inference.runs import RUN_COLUMN, RUNS_KEY, STEP_COLUMN


def write_run(result: dict, name: str, file: Union[str, Path]) -> Path:
    """
    1 回の計算の答えを, 時刻を先頭の軸に並べた 1 つの .npy に書く関数

    1 件ずつ写すので, 計算の全てをメモリに置かない

    Parameters
    ----------
    result: dict
        read_result の結果 (時刻ごとに分けたデータの, 配列の答え)
    name: str
        計算の名前 (result の output_runs の name)
    file: Union[str, Path]
        書くファイル (.npy)

    Returns
    ----------
    place: Path
        書いたファイル. 形は (時刻の数, 1 件の形...). 答えの無い時刻は NaN

    Raises
    ----------
    ValueError
        名前の計算が無い場合, 答えのある時刻が 1 つも無い場合
    """
    known = [item["name"] for item in result.get(RUNS_KEY) or []]
    if name not in known:
        raise ValueError(
            f"計算「{name}」が、この結果にありません (ある計算: "
            f"{'、'.join(known) or '無し'})。"
        )
    frame = result["frame"]
    rows = frame[frame[RUN_COLUMN].astype(str) == name].sort_values(
        STEP_COLUMN, kind="stable"
    )
    items = [artifact_path(result["directory"], value) if value else None
             for value in rows[ARTIFACT_COLUMN].fillna("")]
    first = next((item for item in items if item is not None), None)
    if first is None:
        raise ValueError(
            f"計算「{name}」には、答えのある時刻がありません。結果の表で、時刻ごと"
            "の理由を確認してください。"
        )

    # 整数の配列は NaN を持てないので, 答えの無い時刻があれば小数にする
    head = np.load(first, mmap_mode="r", allow_pickle=False)
    dtype = head.dtype if None not in items or head.dtype.kind in "fc" else (
        np.result_type(head.dtype, np.float32)
    )
    place = Path(file).expanduser()
    stacked = np.lib.format.open_memmap(
        place, mode="w+", dtype=dtype, shape=(len(items), *head.shape)
    )
    for index, item in enumerate(items):
        stacked[index] = np.nan if item is None else np.load(
            item, allow_pickle=False
        )
    stacked.flush()

    return place
