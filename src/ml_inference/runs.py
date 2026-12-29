"""
1 つのファイルを何件かに分けて読んだデータの推論で, ファイルごとの件の数を数える

ML-EDA は, 全ての時刻を並べた .npy を時刻ごとの件に, 長い録音を区間ごとの件に分け,
もとのファイルの名前と番号の列を足す. 答えも 1 件ずつのファイルになるので, 渡したファ
イルと同じ形に戻せるように (run_files), どのファイルがあるかを結果に残す
"""
import pandas as pd

# ML-EDA が足す, 計算 (録音) の名前と, 時刻 (区間) の番号の列
RUN_COLUMN, STEP_COLUMN = "file", "frame"

# 録音を分けたときに ML-EDA が足す, 区間の始まりの秒と, 録音の全体の秒の列
START_COLUMN, WHOLE_COLUMN = "start", "whole_seconds"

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


def runs_of(frame: pd.DataFrame, sounds: bool = False) -> list[dict]:
    """
    推論の表から, 計算ごとの時刻の数か, 録音ごとの区間の数を数える関数

    Parameters
    ----------
    frame: pd.DataFrame
        推論の表 (計算か録音の名前の列と, 答えの列 output を持つ)
    sounds: bool = False
        録音を区間に分けた表か

    Returns
    ----------
    runs: list[dict]
        渡した順の, name (計算か録音の名前), steps (時刻か区間の数), empty (答えの
        無い時刻か区間の数). 録音なら, seconds (録音の全体の秒) も
    """
    blank = frame["output"].isna()
    runs = [
        {"name": str(name), "steps": int(len(rows)), "empty": int(rows.sum()),
         **({"seconds": float(frame.loc[rows.index[0], WHOLE_COLUMN])}
            if sounds else {})}
        for name, rows in blank.groupby(frame[RUN_COLUMN], sort=False)
    ]

    return runs
