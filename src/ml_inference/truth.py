"""
文, 時間の区間, 音声, 数値の配列の予測を, 推論に渡したデータの正解と比べる

渡したデータ (正解の表を置いた音声のフォルダなど) に正解があれば, 学習の
スクリプト (ML-Quest の出力の部品) と同じ比べ方で 1 件ごとの数を求め,
分子の和を分母の和で割る. 正解は ML-EDA の読み込みが作る列から読み (音声と
数値の配列は列が指す正解を読み直して学習のときと同じ形にそろえ), 学習に
使った件 (予測の表の learned の列) は比べない
"""
import json
import math
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd
from ml_eda import (
    SEGMENTS_COLUMN, Data, align_target_array, align_target_audio
)

from ml_inference.arrayinput import missing_target, raw_shape
from ml_inference.arrays import (
    array_errors, by_channels, error_means, output_first, relative_l2_note,
    shape_gap, spread_note, taken_shape, zero_target_note
)
from ml_inference.audio import si_sdr
from ml_inference.bundle import Bundle, load_bundle
from ml_inference.formulas import compared_truth, paired_truth
from ml_inference.paired_scores import paired_scores
from ml_inference.point_answers import EVERY_POINT
from ml_inference.predict import OK, is_split, read_source
from ml_inference.scores import text_errors
from ml_inference.segments import segment_error
from ml_inference.sentences import inner
from ml_inference.texts import target_tokenizer_step, truth_texts
from ml_inference.uneven import same_part
from ml_inference.value_truth import (
    VALUE_FORMS, absent_value, value_errors
)

# 格子を粗くして学習したときに, 比べ方に添える文
COARSE_TRUTH = "正解も、学習と同じ割合で格子を粗くしてから比べています。"

# 正解と比べる出力の形と, 形ごとの指標の名前 (学習のスクリプトの指標と
# 同じ名前). VALUE_FORMS は, 式で求めた 1 件に 1 つの数だけ
TRUTH_METRICS = {"text": "cer", "segments": "segment_error",
                 "audio": "si_sdr", "array": "rmse",
                 **{form: "rmse" for form in VALUE_FORMS}}

# 区間の正解の手順の名前 (レシピの target_steps に書く op)
SEGMENT_STEP = "segment_frames"

# 正解の音声を入力にそろえる正解の手順の名前 (レシピの target_steps に書く
# op)
ALIGN_STEP = "align_audio"

# 正解の配列を学習のときの並びと形にそろえる正解の手順の名前 (同じく
# target_steps の op)
ALIGN_ARRAY_STEP = "align_array"

# 数値の配列を比べた数のうち, 1 件ごとの誤差の並びの項目
ITEMS_KEY = "items"

# 列が指す正解を読み直す出力の形ごとの, 正解と渡すデータの呼び方
LOADED_TRUTHS = {
    "audio": ("正解の音声", "音声のフォルダ"),
    "array": ("正解の配列", "配列のファイルかフォルダ"),
}

# 件と組にした配列と比べる値の, 正解と渡すデータの呼び方
PAIRED_TRUTH = ("正解の値", "正解の値も入れたフォルダ")

# 正解と比べる手順の無いときの, 手順の呼び方 (出力の形ごと)
STEP_NAMES = {
    "text": "正解の文の手順",
    "segments": "区間の正解の手順",
    "audio": "正解の音声を入力にそろえる手順",
    "array": "正解の配列をそろえる手順",
}

# 列の値を書き換える表の手順 (目的変数の列を名前で選ぶと, 学習の正解が
# 読み込みの列と違う値になる. 列の選び方 auto は目的変数を選ばない)
REWRITING_STEPS = (
    "normalize_text", "cast", "impute", "clip", "log", "standardize",
    "minmax", "one_hot", "label_encode", "datetime_parts"
)

# 予測の列と同じ名前の元の列に付く印 (predict と同じ)
INPUT_MARK = " (入力)"

# 比べる数の分母の和が 0 のときの理由 (出力の形ごと)
NO_DENOMINATOR = {
    "text": "正解の文を番号にして戻すと全て空になるので (モデルの語彙に無い"
            "文字だけの文など)、文字の誤り率 (CER) を出せません。",
    "segments": "正解の区間が 1 つも無いので、区間の誤り率を出せません。",
    # 音声と数値の配列の分母は比べた件の数で, 比べた件があれば 1 以上なので,
    # 表をそろえるためだけの文
    "audio": "比べた件が無いので、SI-SDR の平均を出せません。",
    "array": "比べた件が無いので、RMSE を出せません。",
    **{form: "比べた件が無いので、RMSE を出せません。"
       for form in VALUE_FORMS},
}


def segment_frames_step(recipe: Optional[dict]) -> Optional[dict]:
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


def align_step(recipe: Optional[dict], op: str) -> Optional[dict]:
    """
    レシピの正解をそろえる手順 (target_steps の align_audio か align_array)
    を返す関数

    Parameters
    ----------
    recipe: Optional[dict]
        当てはめたレシピ
    op: str
        手順の名前

    Returns
    ----------
    step: Optional[dict]
        名前の合う最後の手順 (無ければ None)
    """
    # そろえる値は 1 件ごとの前処理か出力の欄から読むので, 手順があるかだけ
    steps = [
        step for step in (recipe or {}).get("target_steps") or []
        if isinstance(step, dict) and step.get("op") == op
    ]
    step = steps[-1] if steps else None

    return step


def rewritten_target(recipe: dict, target: Optional[str]) -> bool:
    """
    レシピの表の手順が, 目的変数の列の値を書き換えるかを返す関数

    Parameters
    ----------
    recipe: dict
        当てはめたレシピ
    target: Optional[str]
        目的変数の列の名前

    Returns
    ----------
    rewritten: bool
        値を書き換える手順の columns に目的変数の列の名前があれば True
    """
    # 値を書き換える手順の列の名前 (1 つの文字か名前の並び)
    rewritten = False
    for step in recipe.get("steps") or []:
        if not isinstance(step, dict) or step.get("op") not in (
            REWRITING_STEPS
        ):
            continue
        columns = step.get("columns")
        names = [columns] if isinstance(columns, str) else (
            list(columns) if isinstance(columns, (list, tuple)) else []
        )
        rewritten = rewritten or target in names

    return rewritten


def truth_step(bundle: Bundle) -> tuple[Optional[dict], Optional[str]]:
    """
    学習のときと同じ比べ方に使う, レシピの正解の手順を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text, segments, audio, array のどれかの推論パッケージ

    Returns
    ----------
    found: tuple[Optional[dict], Optional[str]]
        文は正解の文の手順, 区間は区間の正解の手順, 音声と数値の配列は
        正解をそろえる手順と, 学習のときと同じ比べ方ができない理由 (できれば
        None. できなければ手順は None)
    """
    # 列の値とそのまま比べる数 (値を変える手順の有無は compared_truth が見る)
    form = bundle.form
    if form in VALUE_FORMS:
        return None, None

    # 手順の無いレシピ
    recipe = bundle.dataset.recipe or {}
    step = segment_frames_step(recipe) if form == "segments" else (
        align_step(recipe, ALIGN_STEP) if form == "audio"
        else align_step(recipe, ALIGN_ARRAY_STEP) if form == "array"
        else target_tokenizer_step(recipe)
    )
    if step is None:
        found = (None, f"学習のデータセットに{STEP_NAMES[form]}が無いので、"
                 "学習のときと同じ比べ方ができません。")
        return found

    # 正解の文の tokenizer で戻さない, 続きを書く推論パッケージの文
    # (decode_text と同じ)
    if form == "text" and bundle.state_start == "items":
        found = (None, "渡した番号の並びの続きを書く推論パッケージは、正解の"
                 "文の tokenizer で文に戻さないので、学習のときと同じ比べ方が"
                 "できません。")
        return found

    # 表の手順で書き換えた正解 (読み込みの列と値が違う)
    target = bundle.dataset.target
    if rewritten_target(recipe, target):
        found = (None, f"学習のデータセットで正解の列 {target} を前処理の"
                 "手順で書き換えているので、学習のときと同じ比べ方が"
                 "できません。")
        return found
    found = (step, None)

    return found


def paired_of(bundle: Bundle) -> Optional[dict]:
    """
    件と組にした配列と比べる推論パッケージなら, 比べた配列の記録を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    truth: Optional[dict]
        paired_truth の記録 (式の推論パッケージでないか, データセットの正解とも比べて
        いれば None)
    """
    truth = paired_truth(bundle) if bundle.from_formula and (
        compared_truth(bundle) is None
    ) else None

    return truth


def truth_column(bundle: Bundle, prediction: pd.DataFrame) -> Optional[str]:
    """
    予測の表から, 正解を読む列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text, segments, audio, array のどれかの推論パッケージ
    prediction: pd.DataFrame
        predict の表 (read_result で読んだ表も)

    Returns
    ----------
    column: Optional[str]
        文, 音声, 数値の配列は目的変数の列 (音声と数値の配列は正解の場所),
        区間は区間の表から読み込みが作る列, 式で求めた 1 件に 1 つの数と, 件と組
        にした配列と比べる値は学習で比べた列 (予測の列と同じ名前で「(入力)」が付い
        た列を先に探す. 無ければ None)
    """
    # 区間の列は予測の segments と重なるので, 予測の表では「(入力)」付き
    paired = paired_of(bundle)
    name = SEGMENTS_COLUMN if bundle.form == "segments" else (
        paired["column"] if paired is not None
        else compared_truth(bundle)["column"] if bundle.form in VALUE_FORMS
        else bundle.dataset.target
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
        None, pandas の欠損 (空の日時も), NaN, 空か空白だけの文字なら True
    """
    # 空か空白だけの文字も空の値 (ML-EDA の読み込みと, 書き出した表の
    # 読み直しで欠損になるため). 並び (区間の辞書の並びなど) は空でない値
    blank = value is None or value is pd.NA or value is pd.NaT or (
        isinstance(value, float) and math.isnan(value)
    ) or (isinstance(value, str) and not value.strip())

    return blank


def item_frame(bundle: Bundle, prediction: pd.DataFrame) -> pd.DataFrame:
    """
    予測の表を, 1 件が 1 行の表にする関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text, segments, audio, array のどれかの推論パッケージ
    prediction: pd.DataFrame
        predict の表

    Returns
    ----------
    items: pd.DataFrame
        区間は件ごとの最初の行 (元の列, status, learned は件の中で同じ).
        他はそのまま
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
        区間の並びとして読めない値がある場合 (理由の文は truth_metric が
        作る)
    """
    # 1 件ずつ読み, 0 秒とそろえた秒の間に切った区間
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
                "。"
            ) from error

    return segments


def truth_data(
    bundle: Bundle, source: Any, options: Optional[dict], what: str,
    place: str
) -> Data:
    """
    推論に渡したデータを, 正解を読むために読み直す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    source: Any
        推論に渡したデータ (ファイルかフォルダの場所か ML-EDA で読んだ
        データ)
    options: Optional[dict]
        読み込みの設定 (推論に渡したもの)
    what: str
        理由の文に出す, 正解の呼び方
    place: str
        理由の文に出す, 渡すデータの呼び方

    Returns
    ----------
    data: Data
        読み込んだデータ

    Raises
    ----------
    ValueError
        渡したデータから正解を読めない場合 (理由の文をそのまま truth_metric
        の理由にする)
    """
    # 正解は, 推論に渡したデータの場所から読み込みと同じ読み方で (書き出した
    # データセットの分割と表には場所が無い)
    if source is None:
        raise ValueError(
            f"{what}を読むには推論に渡したデータが要るので、正解と比べて"
            "いません (truth_metric に source を渡してください)。"
        )
    if is_split(source) or isinstance(source, (dict, pd.DataFrame)):
        raise ValueError(
            f"{place}ではないデータを推論したので、{what}を読めず、正解と"
            "比べていません。"
        )
    data = read_source(bundle, source, options)

    return data


def truth_loader(
    bundle: Bundle, source: Any, options: Optional[dict]
) -> Callable[[str], Any]:
    """
    推論に渡したデータから, 正解の音声か配列を場所で読む関数を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が audio か array の推論パッケージ
    source: Any
        推論に渡したデータ (ファイルかフォルダの場所か ML-EDA で読んだ
        データ)
    options: Optional[dict]
        読み込みの設定 (推論に渡したもの)

    Returns
    ----------
    loader: Callable[[str], Any]
        読み込みが返す Data の file_loader (渡したデータからの正解の場所で,
        正解の 1 件を読む)

    Raises
    ----------
    ValueError
        渡したデータから正解を読めない場合 (理由の文をそのまま truth_metric
        の理由にする)
    """
    what, place = LOADED_TRUTHS[bundle.form]
    loader = truth_data(bundle, source, options, what, place).file_loader
    if loader is None:
        raise ValueError(
            f"渡したデータから{what}を読めないので、正解と比べていません "
            f"({place}の場所を渡してください)。"
        )

    return loader


def aligned_target(
    loader: Callable[[str], Any], align: Callable[[Any], np.ndarray],
    place: Any, what: str
) -> np.ndarray:
    """
    正解の音声か配列を 1 件読み, 学習のときの正解と同じ形にそろえる関数

    Parameters
    ----------
    loader: Callable[[str], Any]
        正解を場所で読む関数 (truth_loader が返すもの)
    align: Callable[[Any], np.ndarray]
        読んだ 1 件を, 学習のときの正解と同じ形にそろえる関数
    place: Any
        正解の場所 (渡したデータからの相対パスなど)
    what: str
        理由の文に出す正解の呼び方

    Returns
    ----------
    target: np.ndarray
        (チャンネル, ...) の正解

    Raises
    ----------
    ValueError
        正解を読めない場合 (理由の文をそのまま truth_metric の理由にする)
    """
    # 読む処理とそろえる処理のどちらの失敗も, 場所を添えた理由に
    try:
        target = align(loader(str(place)))
    except Exception as error:
        raise ValueError(
            f"{what} {place} を読めないので、正解と比べていません "
            f"({inner(error)})。"
        ) from error

    return target


def no_column_reason(
    bundle: Bundle, source: Any, options: Optional[dict]
) -> str:
    """
    渡したデータに正解の列が無いときの理由を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text, segments, audio, array のどれかの推論パッケージ
    source: Any
        推論に渡したデータ (数値の配列だけで使う)
    options: Optional[dict]
        推論に渡した読み込みの設定 (数値の配列だけで使う)

    Returns
    ----------
    reason: str
        区間は区間の表が無いこと, 数値の配列は正解の配列が無いことと直し方,
        他は目的変数の列が無いことを述べた文
    """
    paired = paired_of(bundle)
    if paired is not None or bundle.form in VALUE_FORMS:
        reason = absent_value((paired or compared_truth(bundle))["column"])
        return reason

    # 数値の配列の列 target は読み込みが作る名前で, ユーザーは知らない
    if bundle.form == "array":
        reason = missing_target(source, bundle.dataset.info, options or {})
        return reason

    # 区間の列は, 区間の表から読み込みが作る列
    target = bundle.dataset.target
    reason = (
        "渡したデータに区間の表 segments.csv が無いので、正解と比べて"
        "いません。" if bundle.form == "segments" else
        f"渡したデータに{LOADED_TRUTHS[bundle.form][0]}の列 {target} が"
        "無いので、正解と比べていません。"
        if bundle.form in LOADED_TRUTHS else
        f"渡したデータに正解の文の列 {target} が無いので、"
        "正解と比べていません。"
    )

    return reason


def audio_scores(
    bundle: Bundle, picked: pd.DataFrame, column: str, source: Any,
    options: Optional[dict]
) -> Union[tuple[np.ndarray, np.ndarray], str]:
    """
    比べる件の出力の波形と正解の音声から, 1 件ごとの SI-SDR と件の数を返す
    関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が audio の推論パッケージ
    picked: pd.DataFrame
        比べる件の予測の表 (output の列に波形)
    column: str
        正解の音声の場所の列
    source: Any
        推論に渡したデータ
    options: Optional[dict]
        推論に渡した読み込みの設定

    Returns
    ----------
    found: Union[tuple[np.ndarray, np.ndarray], str]
        1 件ごとの SI-SDR (dB) と 1 の並び. 比べられなければその理由の文
    """
    # 波形は推論したばかりの表だけ (書き出した結果は wav の場所)
    if "output" not in picked.columns:
        found: Union[tuple[np.ndarray, np.ndarray], str] = (
            "予測の表に出力の波形 (output の列) が無いので、正解と比べて"
            "いません (infer か predict の表を渡してください)。"
        )
        return found
    # 1 件ずつ読んで比べた値だけ (全ての件の波形を一度に持たない). 読めない
    # 正解と, 形の違う出力が 1 件でもあれば理由だけ
    values = np.zeros(len(picked))
    steps = list((bundle.dataset.recipe or {}).get("item_steps") or [])
    align = partial(align_target_audio, item_steps=steps)
    try:
        loader = truth_loader(bundle, source, options)
        for position, (place, output) in enumerate(
            zip(picked[column], picked["output"])
        ):
            target = aligned_target(loader, align, place, "正解の音声")
            estimate = np.asarray(output, dtype=np.float32)
            if estimate.shape != target.shape:
                found = (
                    f"出力の波形の形 {estimate.shape} が、そろえた正解の音声の"
                    f"形 {target.shape} と違うので、正解と比べていません。"
                )
                return found
            values[position] = si_sdr(estimate[None], target[None])[0]
    except ValueError as error:
        found = str(error)
        return found
    found = (values, np.ones(len(values)))

    return found


def numeric_target(raw: Any) -> np.ndarray:
    """
    読んだ正解の配列を, 学習の正解と同じ型にして返す関数

    Parameters
    ----------
    raw: Any
        読み込みが返した正解の 1 件 ((チャンネル, 空間...) の並びで, 元の
        単位. ML-EDA の読み込みが軸の並びをそろえて返す)

    Returns
    ----------
    target: np.ndarray
        float32 の配列 (複素数の正解は complex64)

    Raises
    ----------
    ValueError
        数でない値がある場合
    """
    target = np.asarray(
        raw, dtype=np.complex64 if np.iscomplexobj(raw) else np.float32
    )
    if not np.isfinite(target).all():
        raise ValueError("数でない値 (無限大や欠損) があります。")

    return target


def array_scores(
    bundle: Bundle, picked: pd.DataFrame, column: str, source: Any,
    options: Optional[dict]
) -> Union[list[dict], str]:
    """
    比べる件の出力の配列と正解の配列から, 1 件ごとの誤差を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が array の推論パッケージ
    picked: pd.DataFrame
        比べる件の予測の表 (output の列に元の単位の配列)
    column: str
        正解の配列の場所の列
    source: Any
        推論に渡したデータ
    options: Optional[dict]
        推論に渡した読み込みの設定

    Returns
    ----------
    found: Union[list[dict], str]
        件ごとの array_errors の結果の 2 つ (全体と, チャンネルごと.
        チャンネルが 1 つか多すぎれば全体だけ) の並び. 比べられなければ
        その理由の文
    """
    # 配列は推論したばかりの表だけ (書き出した結果は npy の場所)
    if "output" not in picked.columns:
        found: Union[list[dict], str] = (
            "予測の表に出力の配列 (output の列) が無いので、正解と比べて"
            "いません (infer か predict の表を渡してください)。"
        )
        return found

    # 1 件ずつ読んで比べた値だけ (全ての件の正解を一度に持たない). 読めない
    # 正解と, 形の違う正解が 1 件でもあれば理由だけ
    output = bundle.output_info
    side = coarse_target(bundle)
    expected = tuple(output["target_shape"]) if side is None else (
        taken_shape(side)
    )
    kinds = (False, True) if by_channels(output["channels"]) else (False,)
    parts: list[list[dict]] = [[] for _ in kinds]
    try:
        loader = truth_loader(bundle, source, options)
        for place, array in zip(picked[column], picked["output"]):
            target = aligned_target(
                loader, numeric_target, place, "正解の配列"
            )
            if target.shape != expected:
                raw = raw_shape({**output, "shape": expected})
                found = (
                    f"正解の配列 {place} は、学習のときと形が違うので、正解と"
                    "比べていません。"
                    f"{shape_gap(target.shape, expected, '学習')}です。比べる"
                    f"ときは、1 件の正解を学習と同じ {raw} の形で保存し直して"
                    "ください。"
                )
                return found
            estimate = output_first(array, output)
            target = same_part(on_learned_grid(bundle, target), estimate)
            for by_channel, part in zip(kinds, parts):
                part.append(array_errors(estimate[None], target[None],
                                         by_channel))
    except ValueError as error:
        found = str(error)
        return found
    found = [
        {name: np.concatenate([errors[name] for errors in part])
         for name in part[0]}
        for part in parts
    ]

    return found


def coarse_target(bundle: Bundle) -> Optional[dict]:
    """
    学習で正解の格子を粗くした推論パッケージの, 正解の配列の説明を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が array の推論パッケージ

    Returns
    ----------
    side: Optional[dict]
        dataset.yaml の arrays の target (粗くしていなければ None)
    """
    side = (bundle.dataset.info.get("arrays") or {}).get("target") or {}
    found = side if side.get("coarsened") else None

    return found


def on_learned_grid(bundle: Bundle, target: np.ndarray) -> np.ndarray:
    """
    元の格子の正解の配列を, 学習と同じ割合で粗くして, 予測と同じ格子にする関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が array の推論パッケージ
    target: np.ndarray
        (チャンネル, 空間...) の並びの, 元の単位の正解

    Returns
    ----------
    aligned: np.ndarray
        粗くした正解 (学習で正解を粗くしていない推論パッケージと, 元の格子でない
        配列では, 渡したもの)
    """
    side = coarse_target(bundle)
    if side is None or target.shape != taken_shape(side):
        return target
    aligned = align_target_array(target, side)

    return aligned


def array_summary(
    bundle: Bundle, found: list[dict], rows: np.ndarray,
    names: Optional[list[str]] = None
) -> dict:
    """
    1 件ごとの誤差から, truth_metric の数値の配列の項目を作る関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が array の推論パッケージ
    found: list[dict]
        array_scores の結果 (全体と, あればチャンネルごと)
    rows: np.ndarray
        比べた件の, 予測の表での行の位置
    names: Optional[list[str]] = None
        チャンネルの名前 (省くと, 出力の欄のもの)

    Returns
    ----------
    summary: dict
        values, channels, note, items (truth_metric の説明のとおり)
    """
    # 全ての件の値 (求められない値は None) と, 値の読み方の注意
    channels = names or bundle.output_info["channels"]
    scale = bundle.info["model"].get("target_scale")
    notes = (
        spread_note(scale, channels), relative_l2_note(scale, channels),
        zero_target_note(
            found[0]["relative_l2"],
            found[1]["relative_l2"] if len(found) > 1 else None, channels
        ),
        "" if coarse_target(bundle) is None else COARSE_TRUTH,
    )
    summary: dict[str, Any] = {
        "values": known_values(error_means(found[0])), "channels": None,
        "note": "".join(note for note in notes if note) or None,
    }

    # 1 件ごとの誤差は, 誤差の名前を鍵にした辞書 (チャンネルごとの値は
    # 「誤差の名前:チャンネル」)
    columns = dict(found[0])
    if len(found) > 1:
        means = error_means(found[1])
        summary["channels"] = [
            {"name": name, **known_values(
                {metric: values[place] for metric, values in means.items()}
            )} for place, name in enumerate(channels)
        ]
        columns.update({
            f"{metric}:{name}": values[:, place]
            for metric, values in found[1].items()
            for place, name in enumerate(channels)
        })
    summary[ITEMS_KEY] = [
        {"row": int(row), **known_values(
            {name: values[place] for name, values in columns.items()}
        )} for place, row in enumerate(rows)
    ]

    return summary


def known_values(values: dict) -> dict:
    """
    誤差の値を Python の数にし, 求められない値 (NaN) を None にする関数

    Parameters
    ----------
    values: dict
        名前から数

    Returns
    ----------
    known: dict
        名前から数か None
    """
    known = {name: None if math.isnan(value) else float(value)
             for name, value in values.items()}

    return known


def error_columns(frame: pd.DataFrame, items: list[dict]) -> pd.DataFrame:
    """
    予測の表に, 1 件ごとの誤差の列を足す関数 (画面が誤差の大きい順に並べる)

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表
    items: list[dict]
        truth_metric の items

    Returns
    ----------
    result: pd.DataFrame
        誤差の列を足した表 (比べなかった件は空. 同じ名前の元の列は
        「(入力)」を付けて残す)
    """
    errors = pd.DataFrame(items).set_index("row").astype(float)
    result = frame.rename(columns={
        name: f"{name}{INPUT_MARK}" for name in errors.columns
        if name in frame.columns
    })
    result = pd.concat(
        [result, errors.reindex(range(len(frame))).set_axis(frame.index)],
        axis=1
    )

    return result


def has_truth(bundle: Bundle) -> bool:
    """
    予測を, 渡したデータの正解と比べる推論パッケージかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    compared: bool
        出力の形が TRUTH_METRICS にある, データセットから作った推論パッケージな
        ら True. 言葉を作るモデルは, 良い返事が 1 つとは限らないので False. 式
        でつないだモデルは, 学習で正解か, 件と組にした配列とそのまま比べた値だけ
        True (compared_truth と paired_truth)
    """
    if bundle.from_formula:
        fits = compared_truth(bundle) is not None or (
            paired_truth(bundle) is not None
        )
    else:
        fits = not bundle.from_language and bundle.form not in VALUE_FORMS
    compared = fits and bundle.dataset is not None and (
        bundle.form in TRUTH_METRICS
    )

    return compared


def truth_metric(
    bundle: Union[str, Path, Bundle], prediction: pd.DataFrame,
    source: Any = None, options: Optional[dict] = None
) -> dict:
    """
    文, 時間の区間, 音声, 数値の配列の予測を, 渡したデータの正解と比べる
    関数

    Parameters
    ----------
    bundle: Union[str, Path, Bundle]
        出力の形が text, segments, audio, array のどれかの推論パッケージか
        そのディレクトリ
    prediction: pd.DataFrame
        predict の表 (文と区間は read_result で読んだ表も. 音声と数値の
        配列は output の列を持つ predict の表)
    source: Any = None
        推論に渡したデータ (音声と数値の配列だけで使う. 列が指す正解を読む)
    options: Optional[dict] = None
        推論に渡した読み込みの設定 (音声と数値の配列だけで使う)

    Returns
    ----------
    metric: dict
        metric (指標の名前. cer, segment_error, si_sdr, rmse のどれか.
        si_sdr は分子が 1 件ごとの SI-SDR (dB) の和, 分母が件数なので,
        value は SI-SDR の平均で大きいほど正解に近い. rmse は分子が 1 件
        ごとの 2 乗誤差の平均の和, 分母が件数で, value は比の平方根),
        column (正解を読んだ列. 無ければ None), rows (比べた件の数),
        skipped (予測できずに外した件の数), missing (正解が空で外した件の
        数), learned (学習に使った件として外した件の数. 予測の表に learned
        の列が無ければ None), numerator (分子の和), denominator (分母の和),
        value (分子の和 ÷ 分母の和), reason (値を出さない理由. 出せば
        None). 比べた件が無ければ numerator と denominator も None. 数値の
        配列で値を出せば,
        values (元の単位の rmse, mae, relative_l2), channels (チャンネルが
        2 つから 8 つなら, チャンネルごとの name, rmse, mae, relative_l2.
        他は None), note (全体の RMSE と相対 L2 誤差の読み方の注意と, 平均
        から除いた件の数. 無ければ None), items
        (比べた件ごとの row (表の行の位置), rmse, mae, relative_l2 と,
        チャンネルごとの rmse:<チャンネル> など) も. 正解が全て 0 で求め
        られない relative_l2 は None

    Raises
    ----------
    ValueError
        出力の形が text, segments, audio, array のどれでもない推論パッケージ
        か, データセットの無い推論パッケージか, 式でつないだモデルで, 学習で
        正解とそのまま比べた値でない推論パッケージの場合
    """
    # データセットから作った, 文, 区間, 音声, 数値の配列の推論パッケージだけ
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    if bundle.form not in TRUTH_METRICS or bundle.dataset is None or (
        bundle.form in VALUE_FORMS and not bundle.from_formula
    ):
        raise ValueError(
            "truth_metric は、データセットから作った、出力の形が text、"
            "segments、audio、array のどれかの推論パッケージだけに使えます。"
        )
    if bundle.from_formula and not has_truth(bundle):
        raise ValueError(
            "この式で求めた値は、学習で正解とそのまま比べた記録が無いので、正解"
            "と比べられません。"
        )

    # 件ごとに, 予測したか, 正解があるか, 学習に使った件か
    items = item_frame(bundle, prediction)
    # 件と組にした配列には, 正解の手順が無い
    paired = paired_of(bundle)
    step, problem = truth_step(bundle) if paired is None else (None, None)
    column = truth_column(bundle, prediction)
    ok = (items["status"] == OK).to_numpy()
    has = np.zeros(len(items), dtype=bool) if column is None else np.array(
        [not is_blank(value) for value in items[column]], dtype=bool
    )
    learned = None if "learned" not in items.columns else np.array(
        [not is_blank(value) for value in items["learned"]], dtype=bool
    )
    used = ok & has & (False if learned is None else learned)
    chosen = ok & has & ~used
    metric = {
        "metric": TRUTH_METRICS[bundle.form], "column": column, "rows": 0,
        "skipped": int((~ok).sum()), "missing": int((ok & ~has).sum()),
        "learned": None if learned is None else int(used.sum()),
        "numerator": None, "denominator": None, "value": None,
        "reason": None,
    }

    # 比べられなければ理由だけ (学習のときの比べ方ができない, 正解の列が
    # 無い, 予測した件が無い, 正解のある件が無い, 全て学習に使った件)
    if problem is not None:
        metric["reason"] = problem
        return metric
    if column is None:
        metric["reason"] = no_column_reason(bundle, source, options)
        return metric
    if not ok.any():
        metric["reason"] = "予測できた件が無いので、正解と比べていません。"
        return metric
    if not (ok & has).any():
        metric["reason"] = "予測できた件に正解が無いので、正解と比べていません。"
        return metric
    if not chosen.any():
        metric["reason"] = (
            "正解のある件は全て学習に使った件なので、正解と比べていません。"
        )
        return metric

    # 学習のスクリプトと同じ比べ方の 1 件ごとの分子と分母 (読めない正解の
    # 区間と音声と配列は, 推論を止めずに理由だけ)
    picked = items[chosen]
    if paired is not None:
        rows = np.flatnonzero(chosen)
        try:
            data = truth_data(bundle, source, options, *PAIRED_TRUTH)
            scores, names = paired_scores(
                bundle, picked, column, rows, paired, data,
                bool(prediction.attrs.get(EVERY_POINT))
            )
        except ValueError as error:
            metric["reason"] = str(error)
            return metric
        errors = scores[0]["rmse"] ** 2
        totals = np.ones(len(errors))
        metric.update(array_summary(bundle, scores, rows, names))
    elif bundle.form == "array":
        scores = array_scores(bundle, picked, column, source, options)
        if isinstance(scores, str):
            metric["reason"] = scores
            return metric
        errors = scores[0]["rmse"] ** 2
        totals = np.ones(len(errors))
        metric.update(array_summary(bundle, scores, np.flatnonzero(chosen)))
    elif bundle.form in VALUE_FORMS:
        found = value_errors(bundle.output_info, picked, column)
        if isinstance(found, str):
            metric["reason"] = found
            return metric
        errors, totals = found, np.ones(len(found))
    elif bundle.form == "audio":
        found = audio_scores(bundle, picked, column, source, options)
        if isinstance(found, str):
            metric["reason"] = found
            return metric
        errors, totals = found
    elif bundle.form == "segments":
        try:
            truth = truth_segments(list(picked[column]),
                                   float(step["state"]["seconds"]), column)
        except ValueError:
            metric["reason"] = (
                f"列 {column} を区間の並びとして読めないので、正解と比べて"
                "いません。"
            )
            return metric
        errors, totals = segment_error(
            predicted_segments(prediction, picked["item"]), truth
        )
    else:
        # 予測の文は欠損だけを空の文にし, 空白は残す
        guesses = ["" if not isinstance(v, str) and pd.isna(v) else str(v)
                   for v in picked["prediction"]]
        errors, totals = text_errors(
            guesses, truth_texts(list(picked[column]), step)
        )

    # 和の比 (分母の和が 0 なら値は空)
    numerator, denominator = float(errors.sum()), float(totals.sum())
    metric.update({"rows": int(chosen.sum()), "numerator": numerator,
                   "denominator": denominator})
    if denominator > 0:
        value = numerator / denominator
        metric["value"] = math.sqrt(value) if (
            metric["metric"] == "rmse"
        ) else value
    else:
        metric["reason"] = NO_DENOMINATOR[bundle.form]

    return metric
