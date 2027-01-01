"""
式で求めた 1 件に 1 つの数を, 渡したデータの同じ列の値と比べる部分

抵抗係数や家賃のような 1 つの数は, 正解の配列でなく表の列に入っている. 列の値を前処理
で別の大きさに変えて学習していれば, 求めた値も元の単位でないので比べない
"""
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from ml_eda import Dataset

from ml_inference.formula_columns import (
    TABLE_KINDS, is_filed, known_columns, made_columns
)
from ml_inference.target_unit import SAME_UNIT_STEPS, target_steps

# 1 件に 1 つの数の, 出力の形. 表だけを渡す式の値は, 表の列になる
VALUE_FORMS = ("vector", "table")

# ファイルのデータセットの中の, 正解の名前
TARGET_NAMES = ("y", "target")

# 正解を先の期の値にずらす手順. 渡した表の同じ行の値は, 求めた値の正解ではない
AHEAD_STEP = "lead"


def value_column(dataset: Dataset, source: Any) -> Optional[str]:
    """
    学習で比べた 1 件に 1 つの数が, 渡すデータのどの列かを返す関数

    Parameters
    ----------
    dataset: Dataset
        学習に使ったデータセット
    source: Any
        ML-Found が残した, 比べた数のデータの中の名前. 表では列の名前, ファイルのデー
        タでは, 一緒に置いた表の入力データの名前と「.」と列の名前か, 正解の y

    Returns
    ----------
    column: Optional[str]
        列の名前. 前処理で作ったか値の大きさを変えた列と, 先の期の値にずらした正解
        は, 渡した値とそのまま比べられないので None. データセットに無い列も None
    """
    if not isinstance(source, str):
        return None
    info, steps = dataset.info, dataset.recipe.get("steps") or []
    column: Optional[str] = source
    materials = info.get("materials") or []
    if is_filed(info) or not materials and (
        info.get("kind", "table") not in TABLE_KINDS
    ):
        heads = [f"{item['name']}." for item in materials
                 if item["kind"] in TABLE_KINDS]
        column = dataset.target if source in TARGET_NAMES else next((
            source.removeprefix(head) for head in heads
            if source.startswith(head)
        ), None)
        made = {name for step in steps for name in made_columns(step)}
        written = column not in made
    else:
        written = column in known_columns(dataset)
    if column is None or not written or (
        column not in (*dataset.features, *dataset.targets)
        or any(step["op"] == AHEAD_STEP for step in steps)
        or any(step["op"] not in SAME_UNIT_STEPS
               for step, _ in target_steps(dataset.recipe, column))
    ):
        return None

    return column


def value_errors(
    output: dict, picked: pd.DataFrame, column: str
) -> Union[np.ndarray, str]:
    """
    比べる件の求めた値と列の値から, 1 件ごとの差の 2 乗を返す関数

    Parameters
    ----------
    output: dict
        出力の形の説明
    picked: pd.DataFrame
        比べる件の予測の表 (求めた値は, output の列か, 値の名前の列)
    column: str
        正解の値の列

    Returns
    ----------
    errors: Union[np.ndarray, str]
        差の 2 乗. 比べられなければその理由の文
    """
    name = output["columns"][0]["name"] if (
        output["form"] == "table"
    ) else "output"
    if name not in picked.columns:
        return (
            f"予測の表に求めた値 ({name} の列) が無いので、正解と比べていません "
            "(infer か predict の表を渡してください)。"
        )
    truth = pd.to_numeric(picked[column], errors="coerce").to_numpy(float)
    if np.isnan(truth).any():
        wrong = picked[column].iloc[int(np.isnan(truth).argmax())]
        return (
            f"正解の列 {column} の「{wrong}」は数ではないので、正解と比べていま"
            "せん。"
        )
    values = np.array([np.ravel(value)[0] for value in picked[name]])
    errors = (values.astype(float) - truth) ** 2

    return errors


def absent_value(column: str) -> str:
    """
    渡したデータに正解の値の列が無いときの, 比べない理由の文を返す関数

    Parameters
    ----------
    column: str
        正解の値の列の名前

    Returns
    ----------
    reason: str
        文
    """
    reason = (
        f"渡したデータに正解の値「{column}」が無いので、正解と比べていません。比"
        f"べるときは、学習のときと同じ置き方で {column} も入れてください。"
    )

    return reason
