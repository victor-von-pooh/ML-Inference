"""
表を整える手順 (行の集計, 記録の無い日の 0 埋め) のあるレシピの推論で,
整えた後の表をそろえる関数
"""
from typing import Any, Optional

import pandas as pd
from ml_eda import STEP_NAMES

# 表を整える手順 (ML-EDA のレシピの先頭にだけ置ける. 推論でも行の数が
# 変わる)
SHAPE_OPS = ("aggregate_rows", "fill_dates")

# 整えた表の記録の鍵 (Data.source と予測の表の attrs. 手順の名前, 入力の
# 行の数, 整えた後の行の数)
SHAPED = "shaped"


def shape_steps(dataset: Any) -> list[str]:
    """
    レシピの先頭から続く, 表を整える手順の名前を返す関数

    Parameters
    ----------
    dataset: Any
        ML-EDA の Dataset (レシピを持たなければ空)

    Returns
    ----------
    ops: list[str]
        表を整える手順の名前の並び (無ければ空)
    """
    # 先頭から続く表を整える手順だけ
    recipe = getattr(dataset, "recipe", None) or {}
    ops: list[str] = []
    for spec in recipe.get("steps") or []:
        if not isinstance(spec, dict) or spec.get("op") not in SHAPE_OPS:
            break
        ops.append(str(spec["op"]))

    return ops


def shape_table(
    dataset: Any, frame: pd.DataFrame
) -> tuple[pd.DataFrame, Optional[dict]]:
    """
    レシピの表を整える手順を, 推論する表にかける関数

    Parameters
    ----------
    dataset: Any
        ML-EDA の Dataset
    frame: pd.DataFrame
        推論する表

    Returns
    ----------
    shaped: tuple[pd.DataFrame, Optional[dict]]
        整えた表 (行の名前は 0 からの位置. 手順が無ければ入力の表のまま)
        と, 整えた記録 (steps, input, rows. 手順が無ければ None)

    Raises
    ----------
    ValueError
        表を整える手順が失敗した場合 (ML-EDA のエラー)
    """
    # 手順の無いレシピは表に触らない (ML-EDA の shape が無い古いものでも
    # 動くように)
    ops = shape_steps(dataset)
    if not ops:
        shaped: tuple[pd.DataFrame, Optional[dict]] = (frame, None)
        return shaped
    result = dataset.shape(frame)
    record = {"steps": ops, "input": int(len(frame)),
              "rows": int(len(result))}
    shaped = (result, record)

    return shaped


def transform_shaped(
    dataset: Any, frame: pd.DataFrame, shaped: bool
) -> pd.DataFrame:
    """
    表に前処理をかける関数 (整えた表は表を整える手順をかけ直さない)

    Parameters
    ----------
    dataset: Any
        ML-EDA の Dataset
    frame: pd.DataFrame
        推論する表
    shaped: bool
        shape_table で整えた後の表か

    Returns
    ----------
    result: pd.DataFrame
        ML-EDA の transform の結果 (行は frame の行と合う)
    """
    # 整えた表を 2 度整えると, 個数の集計が数え直しになる
    if shaped:
        result = dataset.transform(frame, shaped=True)
        return result
    result = dataset.transform(frame)

    return result


def check_row_marks(
    record: Optional[dict], values: Any, rows: int, what: str
) -> None:
    """
    行ごとに渡した並びが, 整えた後の表の行の数と合うかを確かめる関数

    Parameters
    ----------
    record: Optional[dict]
        予測の表の整えた記録 (整えていなければ確かめない)
    values: Any
        行ごとに渡した並び (None なら確かめない)
    rows: int
        予測の表の行の数
    what: str
        エラーの文に出す並びの名前

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        整えた表で, 並びの数が整えた後の行の数と違う場合
    """
    # 渡した表の行の数で作った並びは, 整えた後の行と合わない
    if not record or values is None or isinstance(values, str):
        return
    size = len(values) if hasattr(values, "__len__") else 1
    if size != rows:
        raise ValueError(
            f"{what}の数 ({size:,}) が、表を整えた後の行の数 ({rows:,}) と"
            f"違います。前処理で渡した {int(record['input']):,} 行を "
            f"{rows:,} 行に整えたので、{what}は整えた後の行に合わせて"
            "渡してください (整えた後の表は read_source で読めます)。"
        )


def shaped_sentence(record: Optional[dict]) -> Optional[str]:
    """
    推論する表を整えてから予測したことを述べる文を返す関数

    Parameters
    ----------
    record: Optional[dict]
        shape_table の整えた記録

    Returns
    ----------
    sentence: Optional[str]
        文 (整えていなければ None)
    """
    # 手順の日本語の名前と, 行の数の変わり方
    sentence: Optional[str] = None
    if not record:
        return sentence
    names = "と".join(
        f"「{STEP_NAMES.get(op, op)}」" for op in record.get("steps") or []
    )
    values = (
        "元の列の値も集計した値です。"
        if "aggregate_rows" in (record.get("steps") or [])
        else "記録の無い日の行も入っています。"
    )
    sentence = (
        f"前処理の{names}で、渡した {int(record['input']):,} 行を "
        f"{int(record['rows']):,} 行に整えてから予測しました。結果の表の"
        f"行は整えた後の行で、{values}"
    )

    return sentence
