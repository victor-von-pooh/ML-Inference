from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from ml_inference.bundle import Bundle, load_bundle


def action_plan(bundle: Bundle) -> Optional[dict]:
    """
    実演をまねるモデルが 1 度に出す行動の名前と歩数を返す関数

    正解の列の名前だけからは推測せず, データセットに残った実演の記録と, 正解の
    列の並びの両方が合うときだけ返す (使う人が正解の列を減らすか並べ替えた
    データセットでは, 歩ごとの行動に戻せないため)

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    plan: Optional[dict]
        names (行動の名前) と steps (1 度に出す歩数). 正解の列は, 歩の順に,
        その中を行動の順に並ぶ. 実演の記録から作ったデータセットでないか,
        正解の列が全ての歩の行動でなければ None
    """
    info = bundle.dataset.info if bundle.dataset is not None else {}
    source = info.get("source") or {}
    action = (source.get("demonstrations") or {}).get("action") or {}
    names, steps = action.get("names") or [], int(action.get("steps") or 0)

    # ML-EDA が実演の記録に付ける正解の列の名前 (1 歩だけなら歩の番号が無い)
    expected = [f"action_{name}" for name in names] if steps == 1 else [
        f"action_{step}_{name}" for step in range(steps) for name in names
    ]
    plan = {"names": list(names), "steps": steps} if (
        expected and bundle.targets == expected
    ) else None

    return plan


def actions_of(
    bundle: Union[str, Path, Bundle], prediction: pd.DataFrame
) -> np.ndarray:
    """
    予測の表から, これからの行動を (件数, 歩数, 行動の数) の配列にして返す関数

    1 件目の行動は actions[0] で, その 1 行ずつが 1 歩の行動 (元の単位)

    Parameters
    ----------
    bundle: Union[str, Path, Bundle]
        推論の推論パッケージかそのディレクトリ
    prediction: pd.DataFrame
        predict が返した表 (行を選んだ後でもよい)

    Returns
    ----------
    actions: np.ndarray
        行動 (行動の順は describe_bundle の actions の names. 予測しなかった
        行は NaN)

    Raises
    ----------
    ValueError
        行動を出す推論パッケージでない場合と, 予測の列が無い表の場合
    """
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    plan = action_plan(bundle)
    if plan is None:
        raise ValueError(
            "この推論パッケージの予測は、行動の並びにできません。ロボットの"
            "実演の記録 (LeRobot の形のフォルダ) から、全ての歩の行動を正解"
            "にして学習したモデルだけで使えます。"
        )
    names = bundle.targets
    columns = [f"prediction:{name}" for name in names] if len(names) > 1 else [
        "prediction"
    ]
    missing = [name for name in columns if name not in prediction.columns]
    if missing:
        raise ValueError(
            f"予測の列 {missing[0]} がありません。predict が返した表を渡して"
            "ください。"
        )
    values = prediction[columns].to_numpy(dtype=float)
    actions = values.reshape(-1, plan["steps"], len(plan["names"]))

    return actions
