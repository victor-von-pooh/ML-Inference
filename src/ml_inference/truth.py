"""
文と時間の区間の予測を, 推論に渡したデータの正解と比べる

渡したデータ (正解の表を置いた音声のフォルダなど) に正解があれば, 学習の
スクリプト (ML-Quest の出力の部品) と同じ比べ方で 1 件ごとの数を求め,
分子の和を分母の和で割る. 正解は ML-EDA の読み込みが作る列から読み,
学習に使った件 (予測の表の learned の列) は比べない
"""
import json
import math
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from ml_eda import SEGMENTS_COLUMN

from ml_inference.bundle import Bundle, load_bundle
from ml_inference.predict import OK
from ml_inference.scores import text_errors
from ml_inference.segments import segment_error
from ml_inference.texts import target_tokenizer_step, truth_texts

# 正解と比べる出力の形と, 形ごとの指標の名前 (ML-Quest の出力の部品の
# 指標の名前と同じ)
TRUTH_METRICS = {"text": "cer", "segments": "segment_error"}

# 区間の正解の手順の名前 (ML-EDA のレシピの target_steps の op)
SEGMENT_STEP = "segment_frames"

# 予測の列と同じ名前の元の列に付く印 (predict と同じ)
INPUT_MARK = " (入力)"

# 比べる数の分母の和が 0 のときの理由 (出力の形ごと)
NO_DENOMINATOR = {
    "text": "正解の文が全て空なので、誤った文字の割合を決められません。",
    "segments": "正解の区間が 1 つも無いので、誤った秒の比を決められません。",
}


def segment_step(recipe: Optional[dict]) -> Optional[dict]:
    """
    レシピの区間の正解の手順 (target_steps の segment_frames) を返す関数

    Parameters
    ----------
    recipe: Optional[dict]
        当てはめたレシピ

    Returns
    ----------
    step: Optional[dict]
        そろえた秒 (state の seconds) を持つ最後の手順 (無ければ None)
    """
    # 当てはめた状態に, そろえた秒のある手順だけ
    steps = [
        step for step in (recipe or {}).get("target_steps") or []
        if isinstance(step, dict) and step.get("op") == SEGMENT_STEP
        and isinstance(step.get("state"), dict)
        and step["state"].get("seconds") is not None
    ]
    step = steps[-1] if steps else None

    return step


def truth_step(bundle: Bundle) -> Optional[dict]:
    """
    学習のときと同じ比べ方に使う, レシピの正解の手順を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text か segments の推論パッケージ

    Returns
    ----------
    step: Optional[dict]
        文は正解の文の手順, 区間は区間の正解の手順 (無ければ None. 渡した
        番号の並びの続きを書く推論パッケージの文も None)
    """
    # 続きを書く推論パッケージの文は正解の文の tokenizer で戻さないので
    # (decode_text と同じ), 学習のときの正解と比べられない
    recipe = bundle.dataset.recipe or {}
    if bundle.form == "segments":
        step = segment_step(recipe)
        return step
    step = target_tokenizer_step(recipe) if (
        bundle.state_start != "items"
    ) else None

    return step


def truth_column(bundle: Bundle, prediction: pd.DataFrame) -> Optional[str]:
    """
    予測の表から, 正解を読む列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text か segments の推論パッケージ
    prediction: pd.DataFrame
        predict の表 (read_result で読んだ表も)

    Returns
    ----------
    column: Optional[str]
        文は目的変数の列, 区間は区間の表から読み込みが作る列 (予測の列と
        同じ名前で「(入力)」が付いた列を先に探す. 無ければ None)
    """
    # 区間の列は予測の segments と重なるので, 予測の表では「(入力)」付き
    name = SEGMENTS_COLUMN if bundle.form == "segments" else (
        bundle.dataset.target
    )
    if name is None:
        return None
    for column in (f"{name}{INPUT_MARK}", str(name)):
        if column in prediction.columns:
            return column

    return None


def is_blank(value: Any) -> bool:
    """
    正解の欄が空 (None か欠損) かを返す関数

    Parameters
    ----------
    value: Any
        正解の欄の値

    Returns
    ----------
    blank: bool
        None, pandas の欠損, NaN なら True
    """
    # 並び (区間の辞書の並びなど) は空でない値
    blank = value is None or value is pd.NA or (
        isinstance(value, float) and math.isnan(value)
    )

    return blank


def item_rows(bundle: Bundle, prediction: pd.DataFrame) -> pd.DataFrame:
    """
    予測の表を, 1 件が 1 行の表にする関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text か segments の推論パッケージ
    prediction: pd.DataFrame
        predict の表

    Returns
    ----------
    items: pd.DataFrame
        文はそのまま, 区間は件ごとの最初の行 (元の列, status, learned は
        件の中で同じ)
    """
    # 区間は 1 行が 1 つの区間なので, 件の番号の最初の行
    if bundle.form != "segments":
        items = prediction.reset_index(drop=True)
        return items
    items = prediction[~prediction["item"].duplicated()].reset_index(
        drop=True
    )

    return items


def predicted_segments(
    prediction: pd.DataFrame, numbers: pd.Series
) -> list[list[dict]]:
    """
    区間の予測の表から, 件ごとの予測の区間の並びを返す関数

    Parameters
    ----------
    prediction: pd.DataFrame
        predict の表 (1 行が 1 つの区間)
    numbers: pd.Series
        区間を返す件の番号

    Returns
    ----------
    segments: list[list[dict]]
        件ごとの start, end, label の辞書の並び (区間の無い件は空)
    """
    # 予測した件の, 区間の列が空でない行
    found = prediction[(prediction["status"] == OK)
                       & prediction["label"].notna()]
    spans = {
        int(number): group[["start", "end", "label"]].to_dict("records")
        for number, group in found.groupby("item", sort=True)
    }
    segments = [spans.get(int(number), []) for number in numbers]

    return segments


def truth_segments(
    values: list[Any], seconds: float, column: str
) -> list[list[dict]]:
    """
    正解の区間の列の値を, 学習のスクリプトと同じく, そろえた秒で切った
    区間の並びにする関数

    Parameters
    ----------
    values: list[Any]
        件ごとの区間の並びの JSON (読んだ並びも)
    seconds: float
        そろえた秒 (区間の正解の手順の state の seconds)
    column: str
        エラーの文に出す列の名前

    Returns
    ----------
    segments: list[list[dict]]
        件ごとの区間の並び. 0 秒からそろえた秒までに切り, 切った後に長さの
        無い区間は除く (ML-Quest の区間の出力の部品と同じ. モデルはそろえた
        秒より後ろの音声を見ないため)

    Raises
    ----------
    ValueError
        区間の並びとして読めない値がある場合
    """
    # 1 件ずつ読み, 0 秒とそろえた秒の間に切る
    segments = []
    for position, value in enumerate(values):
        try:
            found = json.loads(value) if isinstance(value, str) else value
            segments.append([
                {"start": max(float(item["start"]), 0.0),
                 "end": min(float(item["end"]), seconds),
                 "label": str(item["label"])}
                for item in found
                if min(float(item["end"]), seconds) > max(
                    float(item["start"]), 0.0
                )
            ])
        except (TypeError, KeyError, ValueError) as error:
            raise ValueError(
                f"{column} の {position + 1} 件目を区間の並びとして読めません"
                f" ({type(error).__name__})。区間の表 segments.csv を置いた"
                "フォルダを、そのまま推論に渡してください。"
            ) from error

    return segments


def missing_reason(bundle: Bundle, has_step: bool) -> str:
    """
    比べる正解の列か手順が無いときの理由を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text か segments の推論パッケージ
    has_step: bool
        レシピに学習のときの比べ方の手順があるか

    Returns
    ----------
    reason: str
        手順が無ければその理由, 手順があれば正解の列が無い理由
    """
    # 手順が無ければ, 正解があっても学習のときと同じ比べ方ができない
    segments = bundle.form == "segments"
    if not has_step:
        reason = (
            "学習のデータセットに"
            + ("区間の正解の手順" if segments else "正解の文の手順")
            + "が無いので、学習のときと同じ比べ方ができません。"
        )
        return reason
    reason = (
        "渡したデータに区間の表 segments.csv が無いので、正解と比べて"
        "いません。" if segments else
        f"渡したデータに正解の文の列 {bundle.dataset.target} が無いので、"
        "正解と比べていません。"
    )

    return reason


def truth_metric(
    bundle: Union[str, Path, Bundle], prediction: pd.DataFrame
) -> dict:
    """
    文か時間の区間の予測を, 渡したデータの正解と比べる関数

    Parameters
    ----------
    bundle: Union[str, Path, Bundle]
        出力の形が text か segments の推論パッケージかそのディレクトリ
    prediction: pd.DataFrame
        predict の表 (read_result で読んだ表も)

    Returns
    ----------
    metric: dict
        metric (指標の名前. cer か segment_error), column (正解を読んだ
        列. 無ければ None), rows (比べた件の数), skipped (予測できずに
        外した件の数), missing (正解が空で外した件の数), learned (学習に
        使った件として外した件の数. 予測の表に learned の列が無ければ
        None), numerator (分子の和), denominator (分母の和), value (分子
        の和 ÷ 分母の和), reason (値を出さない理由. 出せば None). 比べた件
        が無ければ numerator と denominator も None

    Raises
    ----------
    ValueError
        出力の形が text か segments でない推論パッケージか, データセットの
        無い推論パッケージの場合と, 正解の区間を読めない場合
    """
    # データセットから作った, 文か区間の推論パッケージだけ
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    if bundle.form not in TRUTH_METRICS or bundle.dataset is None:
        raise ValueError(
            "truth_metric は、データセットから作った、出力の形が text か "
            "segments の推論パッケージだけに使えます。"
        )

    # 件ごとに, 予測したか, 正解があるか, 学習に使った件か
    items = item_rows(bundle, prediction)
    step = truth_step(bundle)
    column = truth_column(bundle, prediction)
    ok = (items["status"] == OK).to_numpy()
    has = np.zeros(len(items), dtype=bool) if column is None else np.array(
        [not is_blank(value) for value in items[column]], dtype=bool
    )
    learned = None if "learned" not in items.columns else (
        items["learned"].fillna("").astype(str).str.len() > 0
    ).to_numpy()
    used = ok & has & (False if learned is None else learned)
    chosen = ok & has & ~used
    metric = {
        "metric": TRUTH_METRICS[bundle.form], "column": column, "rows": 0,
        "skipped": int((~ok).sum()), "missing": int((ok & ~has).sum()),
        "learned": None if learned is None else int(used.sum()),
        "numerator": None, "denominator": None, "value": None,
        "reason": None,
    }

    # 比べられなければ理由だけ (手順か正解の列が無い, 予測した件が無い,
    # 正解のある件が無い, 全て学習に使った件)
    if step is None or column is None:
        metric["reason"] = missing_reason(bundle, step is not None)
        return metric
    if not ok.any():
        metric["reason"] = "予測できた件が無いので、正解と比べていません。"
        return metric
    if not (ok & has).any():
        metric["reason"] = "予測できた件に正解が無いので、正解と比べていません。"
        return metric
    if not chosen.any():
        metric["reason"] = "正解と比べられる件は、全て学習に使った件です。"
        return metric

    # 学習のスクリプトと同じ比べ方の 1 件ごとの分子と分母
    picked = items[chosen]
    if bundle.form == "segments":
        errors, totals = segment_error(
            predicted_segments(prediction, picked["item"]),
            truth_segments(list(picked[column]),
                           float(step["state"]["seconds"]), column)
        )
    else:
        guesses = ["" if is_blank(v) else str(v)
                   for v in picked["prediction"]]
        errors, totals = text_errors(
            guesses, truth_texts(list(picked[column]), step)
        )

    # 和の比 (分母の和が 0 なら決めない)
    numerator, denominator = float(errors.sum()), float(totals.sum())
    metric.update({"rows": int(chosen.sum()), "numerator": numerator,
                   "denominator": denominator})
    if denominator > 0:
        metric["value"] = numerator / denominator
    else:
        metric["reason"] = NO_DENOMINATOR[bundle.form]

    return metric
