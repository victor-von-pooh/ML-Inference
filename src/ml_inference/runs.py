"""
1 回の計算の全ての時刻を 1 つの .npy に並べたデータの推論で, 計算ごとの時刻の数を数
える

ML-EDA は, このデータを時刻ごとの件に分け, 計算の名前と時刻の番号の列を足す. 答えも
1 件ずつの .npy になるので, 渡した計算と同じ形に戻せるように (run_files), どの計算
があるかを結果に残す
"""
import pandas as pd

# ML-EDA が足す, 計算の名前と時刻の番号の列
RUN_COLUMN, STEP_COLUMN = "file", "frame"

# 結果に入れる, 計算ごとの記録の項目 (推論の表では attrs に印を付ける)
RUNS_KEY = "output_runs"


def split_runs(source: dict) -> bool:
    """
    1 つの .npy に並べた時刻ごとに分けて読んだデータかを返す関数

    Parameters
    ----------
    source: dict
        ML-EDA の Data の source

    Returns
    ----------
    framed: bool
        時刻ごとに分けて, 計算の名前と時刻の番号の列を足したデータか
    """
    framed = bool((source.get("array_choice") or {}).get("frames"))

    return framed


def runs_of(frame: pd.DataFrame) -> list[dict]:
    """
    推論の表から, 計算ごとの時刻の数を数える関数

    Parameters
    ----------
    frame: pd.DataFrame
        推論の表 (計算の名前の列と, 答えの列 output を持つ)

    Returns
    ----------
    runs: list[dict]
        渡した順の, name (計算の名前), steps (時刻の数), empty (答えの無い時刻
        の数)
    """
    blank = frame["output"].isna()
    runs = [
        {"name": str(name), "steps": int(len(rows)), "empty": int(rows.sum())}
        for name, rows in blank.groupby(frame[RUN_COLUMN], sort=False)
    ]

    return runs
