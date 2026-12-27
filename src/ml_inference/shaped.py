"""
表を整える手順 (行の集計, 記録の無い日の 0 埋め) のあるレシピの推論で,
整えた後の表をそろえる関数と, 前処理をかける関数
"""
from typing import Any, Optional

import numpy as np
import pandas as pd
from ml_eda import STEP_NAMES

# 表を整える手順 (ML-EDA のレシピの先頭にだけ置ける. 推論でも行の数が
# 変わる)
SHAPE_OPS = ("aggregate_rows", "fill_dates")

# 整えた記録を入れるキーの名前 (Data.source と予測の表の attrs. 中身は
# 手順の名前, 入力の行の数, 整えた後の行の数)
SHAPED = "shaped"

# 重複とみなした行のうち, 自分と違う行の値で予測した行の数を入れるキーの
# 名前 (予測の表の attrs と infer の結果. 無いか, ML-EDA が古くて数えられ
# なければ入れない)
COPIED = "copied_rows"

# 重複を除く手順のあるレシピで, ML-EDA が古いときに止める文
OLD_ML_EDA = (
    "この推論パッケージには、重複した行を除く前処理があります。前処理に使う "
    "ML-EDA が古いので、重複とみなした行が、その行の値ではなく別の行の値で"
    "予測されてしまいます。ML-EDA を新しくしてから、もう一度試してください。"
)


# ML-EDA が古く, 正しい予測にならない場合のエラー. 行の値のせいで起きた前処理
# の失敗と分けて, 行ごとの理由に替えずに止める
class OldMlEda(ValueError):
    pass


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


def separate_rows(dataset: Any) -> bool:
    """
    重複を除く手順があっても, 推論では行ごとに自分の値で予測するレシピかを
    返す関数

    Parameters
    ----------
    dataset: Any
        ML-EDA の Dataset

    Returns
    ----------
    separate: bool
        後ろに過去の値の列 (lag) を作る手順の無い, 重複を除く手順があれば
        True. 全て lag の前なら, 学習のときと過去の値をそろえるために, 重複
        とみなした行は残した行の値で予測する (ML-EDA が古くても同じ)
    """
    ops = [spec["op"] for spec in dataset.recipe.get("steps") or []]
    last = max((place for place, op in enumerate(ops) if op == "lag"),
               default=-1)
    separate = "drop_duplicates" in ops[last + 1:]

    return separate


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

    Raises
    ----------
    OldMlEda
        行ごとに自分の値で予測するレシピ (separate_rows) で, ML-EDA が古い
        場合
    ValueError
        前処理をかけられない場合 (ML-EDA のエラー)
    """
    # 整えた表を 2 度整えると, 個数の集計が数え直しになる
    if shaped:
        result = dataset.transform(frame, shaped=True)
    else:
        result = dataset.transform(frame)

    # 重複とみなした行を自分の値で返す ML-EDA は, copied を必ず付ける (番号
    # が 0.1.0 のものには両方あるので, 番号では見分けない)
    if "copied" not in result.attrs and separate_rows(dataset):
        raise OldMlEda(OLD_ML_EDA)

    return result


def copied_marks(
    dataset: Any, frame: pd.DataFrame, shaped: bool
) -> np.ndarray:
    """
    前処理が重複とみなし, 自分と違う行の値で予測する行を返す関数

    重複を除いてから過去の値の列 (lag) を作るレシピでは, 過去の値を学習の
    ときとそろえるために推論でも重複を除き, 除いた行は残した行の値で予測
    する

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
    marks: np.ndarray
        行ごとの真偽値 (使う値が残した行と同じ行は偽)
    """
    # 当てはまるレシピは少ないので, その場合だけ前処理をかけ直して調べる
    marks = np.zeros(len(frame), dtype=bool)
    ops = [spec["op"] for spec in dataset.recipe.get("steps") or []]
    if "drop_duplicates" not in ops or (
        "lag" not in ops[ops.index("drop_duplicates"):]
    ):
        return marks
    result = transform_shaped(dataset, frame, shaped)
    marks[list(result.attrs.get("copied") or {})] = True

    return marks


def note_copied(result: pd.DataFrame, marks: np.ndarray) -> None:
    """
    自分と違う行の値で予測した行の数を, 予測の表の attrs に入れる関数

    Parameters
    ----------
    result: pd.DataFrame
        予測の表 (status の列を持つ. attrs を書き換える)
    marks: np.ndarray
        copied_marks の結果 (予測の表の行ごと)

    Returns
    ----------
    None
    """
    # 予測しなかった行は数えない
    count = int((marks & (result["status"] == "ok").to_numpy()).sum())
    result.attrs.pop(COPIED, None)
    if count:
        result.attrs[COPIED] = count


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
        # 英数字で終わる名前は, 後ろの助詞との間を空ける
        last = what[-1:]
        name = f"{what} " if last.isascii() and last.isalnum() else what
        raise ValueError(
            f"{name}の数 ({size:,}) が、整えた後の行の数 ({rows:,}) と"
            f"違います。渡した {int(record['input']):,} 行は前処理で "
            f"{rows:,} 行に整えられます。{name}を、整えた後の {rows:,} 行"
            "に合わせて渡してください。整えた後の表は read_source で"
            "読めます。"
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
    steps = record.get("steps") or []
    names = "と".join(f"「{STEP_NAMES.get(op, op)}」" for op in steps)
    count, rows = int(record["input"]), int(record["rows"])
    summed = "aggregate_rows" in steps

    # 行の数が変わらなければ, 行の数が同じことと集計した値かだけ
    if count == rows:
        sentence = (
            f"前処理の{names}で表を整えてから予測しました。行の数は "
            f"{rows:,} 行のままです。"
            + ("元の列の値は集計した値です。" if summed else "")
        )
        return sentence
    values = (
        "元の列の値も集計した値です。" if summed
        else "記録の無い日の行も入っています。"
    )
    sentence = (
        f"前処理の{names}で、渡した {count:,} 行を {rows:,} 行に整えてから"
        f"予測しました。結果の表の行は整えた後の行で、{values}"
    )

    return sentence
