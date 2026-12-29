"""
音の長さをそろえる手順で切った音の推論で, 答えがどの部分のものかを伝える

学習で 1 件を 10 秒にそろえたモデルに 10 分の録音を渡すと, 前処理が録音の 10 秒だけ
を残すので, 答えもその部分だけになる. 答えの長さだけでは気付きにくいので, 件ごとの理
由と, 結果の文で伝える. 切る長さはデータセットのレシピにあるので, 前に作った推論パッ
ケージでも分かる
"""
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd
from ml_eda import Data, load_data

from ml_inference.bundle import Bundle
from ml_inference.joined_sounds import SPLIT_RECORD

# 推論の表の attrs に置く, 結果に添える文の並び
HEARD_TOLD = "heard_sentences"

# 伝えないで済ませる, 切った部分の長さ (秒). 同じ長さに録った音でも, 録音の機器やファ
# イルの形式によって, 端の長さが少し違う
SPARE = 0.05

# 残す位置の呼び方 (ML-EDA の fix_length の align)
PLACES = {"start": "先頭", "center": "真ん中"}


class Kept(NamedTuple):
    # 前処理で残す長さ (秒) と, 音のどこを残すか
    seconds: float
    place: str


def kept_part(steps: Optional[Sequence[dict]]) -> Optional[Kept]:
    """
    1 件ごとの前処理で残す, 音の部分を返す関数

    Parameters
    ----------
    steps: Optional[Sequence[dict]]
        音の 1 件ごとの前処理

    Returns
    ----------
    part: Optional[Kept]
        残す部分 (長さをそろえる手順が無ければ None. 2 つ以上あれば短い方)
    """
    parts = [
        Kept(float(step["seconds"]), PLACES[step.get("align", "start")])
        for step in steps or [] if step.get("op") == "fix_length"
    ]
    part = min(parts, default=None)

    return part


def sound_seconds(data: Data, column: Optional[str]) -> np.ndarray:
    """
    渡された音のファイルの長さを返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    column: Optional[str]
        足した音の場所の列 (件の音そのものなら None)

    Returns
    ----------
    seconds: np.ndarray
        行ごとの秒 (分からなければ NaN)
    """
    # 録音を区間に分けたデータでは, 足した音も同じ秒数の区間になっている
    if column is None or data.source.get(SPLIT_RECORD):
        lengths = data.frame.get("duration")
        seconds = np.full(len(data.frame), np.nan) if lengths is None else (
            pd.to_numeric(lengths, errors="coerce").to_numpy(np.float64)
        )
        return seconds
    root = Path(data.source.get("root") or "")
    found = []
    for place in data.frame[column]:
        try:
            # 音は読まずに, ヘッダーの長さだけを読む
            sound = load_data(root / str(place), loader="audio_folder")
            found.append(float(sound.frame["duration"].iloc[0]))
        except (ValueError, OSError, ImportError):
            # 読めない音は, 読む所で理由を付けて飛ばしてある
            found.append(np.nan)
    seconds = np.array(found, dtype=np.float64)

    return seconds


def tell_heard(
    bundle: Bundle, data: Data, keep: np.ndarray
) -> tuple[list[str], list[str]]:
    """
    音の一部だけに答えた件の理由と, 結果に添える文を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読み込んだデータ
    keep: np.ndarray
        行ごとの予測したか

    Returns
    ----------
    reasons: list[str]
        行ごとの理由 (音の全体に答えた件と, 予測しなかった件は空)
    sentences: list[str]
        結果に添える文 (モデルが使う音ごとに 1 つ. 切った音が無ければ空)
    """
    reasons, sentences = [""] * len(data.frame), []
    recipe, plan = bundle.dataset.recipe or {}, bundle.input_plan().values()
    used = {item.get("material") for item in plan
            if "material" in item or item["source"] == "items"}
    parts = [(None, recipe)] if (
        bundle.kind == "audio" and None in used
    ) else []
    parts += [
        (part["column"], part)
        for part in recipe.get("materials") or []
        if part["name"] in used and part.get("kind") == "audio"
    ]

    # 組の音は同じ長さにそろえてあるので, 同じ件で同じことを 2 度は言わない
    known: dict[Kept, np.ndarray] = {}
    for column, part in parts:
        kept = kept_part(part.get("item_steps"))
        if kept is None:
            continue
        seconds = sound_seconds(data, column)
        cut = keep & (seconds > kept.seconds + SPARE)
        cut &= ~known.get(kept, np.zeros(len(cut), dtype=bool))
        if not cut.any():
            continue
        known[kept] = known.get(kept, False) | cut
        length = second_text(kept.seconds)
        label = "この音" if column is None else f"「{column}」の音"
        for row in np.flatnonzero(cut):
            reasons[row] += (
                f"{label}は {second_text(seconds[row])}ありますが、"
                f"{kept.place}の {length}だけから答えを出しています。"
            )
        sentences.append(
            f"{int(cut.sum()):,} 件の{'' if column is None else label[:-1]}音は、"
            f"学習でそろえた長さの {length}より長いので、{kept.place}の "
            f"{length}だけから答えを出しています。残りの部分は使っていないので、"
            f"全体の答えが要るときは、音を {length}ごとのファイルに分けて渡して"
            "ください。"
        )

    return reasons, sentences


def second_text(seconds: float) -> str:
    """
    秒を, 画面に出す文字にする関数

    Parameters
    ----------
    seconds: float
        秒

    Returns
    ----------
    text: str
        小数第 2 位までの秒
    """
    text = f"{round(float(seconds), 2):,.10g} 秒"

    return text
