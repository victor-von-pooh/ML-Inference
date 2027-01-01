"""
時刻ごとの答えの .npy を計算ごとに 1 つの .npy へ並べ直し, 区間ごとの答えの WAV を
録音ごとに 1 本へつなぐ
"""
from pathlib import Path
from typing import Union

import numpy as np

from ml_inference.joined_sounds import write_sound
from ml_inference.result import ARTIFACT_COLUMN, artifact_path
from ml_inference.runs import RUN_COLUMN, RUNS_KEY, STEP_COLUMN


def write_run(result: dict, name: str, file: Union[str, Path]) -> Path:
    """
    1 回の計算の答えを, 時刻の順に並べた 1 つの .npy に書く関数

    録音を分けて求めた音は 1 本の WAV に書く. 1 件ずつ写すので, 計算や録音の
    全てをメモリに置かない

    Parameters
    ----------
    result: dict
        read_result の結果
    name: str
        計算か録音の名前 (result の output_runs の name)
    file: Union[str, Path]
        書くファイル (.npy. 音の答えなら .wav)

    Returns
    ----------
    place: Path
        書いたファイル. 配列は (時刻の数, 1 件の形...) で答えの無い時刻は NaN,
        音は録音と同じ長さで答えの無い区間は無音

    Raises
    ----------
    ValueError
        名前の計算か録音が無いか, 答えのある時刻か区間が 1 つも無い場合
    """
    known = [item["name"] for item in result.get(RUNS_KEY) or []]
    sounds = (result.get("artifacts") or {}).get("format") == "wav"
    label, each = ("録音", "区間") if sounds else ("計算", "時刻")
    if name not in known:
        raise ValueError(
            f"{label}「{name}」が、この結果にありません (ある{label}: "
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
            f"{label}「{name}」には、答えのある{each}がありません。結果の表で、"
            f"{each}ごとの理由を確認してください。"
        )
    place = Path(file).expanduser()
    if sounds:
        write_sound(rows, items, place)
        return place

    # 整数の配列は NaN を持てないので, 答えの無い時刻があれば小数にする
    head = np.load(first, mmap_mode="r", allow_pickle=False)
    dtype = head.dtype if None not in items or head.dtype.kind in "fc" else (
        np.result_type(head.dtype, np.float32)
    )
    stacked = np.lib.format.open_memmap(
        place, mode="w+", dtype=dtype, shape=(len(items), *head.shape)
    )
    for index, item in enumerate(items):
        stacked[index] = np.nan if item is None else np.load(
            item, allow_pickle=False
        )
    stacked.flush()

    return place
