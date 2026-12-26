"""
文, 時間の区間, 音声の予測を, 推論に渡したデータの正解と比べる

渡したデータ (正解の表を置いた音声のフォルダなど) に正解があれば, 学習の
スクリプト (ML-Quest の出力の部品) と同じ比べ方で 1 件ごとの数を求め,
分子の和を分母の和で割る. 正解は ML-EDA の読み込みが作る列から読み (音声
は列が指す正解の音声を読み直して入力と同じ形にそろえ), 学習に使った件
(予測の表の learned の列) は比べない
"""
import json
import math
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd
from ml_eda import SEGMENTS_COLUMN, align_target_audio

from ml_inference.audio import si_sdr
from ml_inference.bundle import Bundle, load_bundle
from ml_inference.predict import OK, is_split, read_source
from ml_inference.scores import text_errors
from ml_inference.segments import segment_error
from ml_inference.sentences import inner
from ml_inference.texts import target_tokenizer_step, truth_texts

# 正解と比べる出力の形と, 形ごとの指標の名前 (学習のスクリプトの指標と
# 同じ名前)
TRUTH_METRICS = {"text": "cer", "segments": "segment_error",
                 "audio": "si_sdr"}

# 区間の正解の手順の名前 (レシピの target_steps に書く op)
SEGMENT_STEP = "segment_frames"

# 正解の音声を入力にそろえる正解の手順の名前 (レシピの target_steps に書く
# op)
ALIGN_STEP = "align_audio"

# 正解と比べる手順の無いときの, 手順の呼び方 (出力の形ごと)
STEP_NAMES = {
    "text": "正解の文の手順",
    "segments": "区間の正解の手順",
    "audio": "正解の音声を入力にそろえる手順",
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
    # 音声の分母は比べた件の数で, 比べた件があれば 1 以上なので, 表を
    # そろえるためだけの文
    "audio": "比べた件が無いので、SI-SDR の平均を出せません。",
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


def align_audio_step(recipe: Optional[dict]) -> Optional[dict]:
    """
    レシピの正解の音声をそろえる手順 (target_steps の align_audio) を返す
    関数

    Parameters
    ----------
    recipe: Optional[dict]
        当てはめたレシピ

    Returns
    ----------
    step: Optional[dict]
        最後の align_audio の手順 (無ければ None)
    """
    # そろえる値は 1 件ごとの前処理から読むので, 手順があるかだけ
    steps = [
        step for step in (recipe or {}).get("target_steps") or []
        if isinstance(step, dict) and step.get("op") == ALIGN_STEP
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
        出力の形が text, segments, audio のどれかの推論パッケージ

    Returns
    ----------
    found: tuple[Optional[dict], Optional[str]]
        文は正解の文の手順, 区間は区間の正解の手順, 音声は正解の音声を
        そろえる手順と, 学習のときと同じ比べ方ができない理由 (できれば
        None. できなければ手順は None)
    """
    # 手順の無いレシピ
    recipe = bundle.dataset.recipe or {}
    form = bundle.form
    step = segment_frames_step(recipe) if form == "segments" else (
        align_audio_step(recipe) if form == "audio"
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


def truth_column(bundle: Bundle, prediction: pd.DataFrame) -> Optional[str]:
    """
    予測の表から, 正解を読む列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text, segments, audio のどれかの推論パッケージ
    prediction: pd.DataFrame
        predict の表 (read_result で読んだ表も)

    Returns
    ----------
    column: Optional[str]
        文と音声は目的変数の列 (音声は正解の音声の場所), 区間は区間の表
        から読み込みが作る列 (予測の列と同じ名前で「(入力)」が付いた列を
        先に探す. 無ければ None)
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
        None, pandas の欠損, NaN, 空か空白だけの文字なら True
    """
    # 空か空白だけの文字も空の値 (ML-EDA の読み込みと, 書き出した表の
    # 読み直しで欠損になるため). 並び (区間の辞書の並びなど) は空でない値
    blank = value is None or value is pd.NA or (
        isinstance(value, float) and math.isnan(value)
    ) or (isinstance(value, str) and not value.strip())

    return blank


def item_frame(bundle: Bundle, prediction: pd.DataFrame) -> pd.DataFrame:
    """
    予測の表を, 1 件が 1 行の表にする関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text, segments, audio のどれかの推論パッケージ
    prediction: pd.DataFrame
        predict の表

    Returns
    ----------
    items: pd.DataFrame
        文と音声はそのまま, 区間は件ごとの最初の行 (元の列, status,
        learned は件の中で同じ)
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


def audio_loader(
    bundle: Bundle, source: Any, options: Optional[dict]
) -> Callable[[str], Any]:
    """
    推論に渡したデータから, 正解の音声を場所で読む関数を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が audio の推論パッケージ
    source: Any
        推論に渡したデータ (音声のフォルダの場所か ML-EDA で読んだデータ)
    options: Optional[dict]
        読み込みの設定 (推論に渡したもの)

    Returns
    ----------
    loader: Callable[[str], Any]
        読み込みが返す Data の file_loader (音声のフォルダからの相対パス
        で, フォルダの中の音声を読む)

    Raises
    ----------
    ValueError
        渡したデータから正解の音声を読めない場合 (理由の文をそのまま
        truth_metric の理由にする)
    """
    # 正解の音声は, 推論に渡したデータの場所から読み込みと同じ読み方で
    # (書き出したデータセットの分割と表には場所が無い)
    if source is None:
        raise ValueError(
            "正解の音声を読むには推論に渡したデータが要るので、正解と比べて"
            "いません (truth_metric に source を渡してください)。"
        )
    if is_split(source) or isinstance(source, (dict, pd.DataFrame)):
        raise ValueError(
            "音声のフォルダではないデータを推論したので、正解の音声を読めず、"
            "正解と比べていません。"
        )
    loader = read_source(bundle, source, options).file_loader
    if loader is None:
        raise ValueError(
            "渡したデータから正解の音声を読めないので、正解と比べていません "
            "(音声のフォルダの場所を渡してください)。"
        )

    return loader


def aligned_target(
    loader: Callable[[str], Any], steps: list, place: Any
) -> np.ndarray:
    """
    正解の音声を 1 件読み, 入力と同じ形にそろえる関数

    Parameters
    ----------
    loader: Callable[[str], Any]
        正解の音声を場所で読む関数 (audio_loader が返すもの)
    steps: list
        レシピの 1 件ごとの前処理 (item_steps)
    place: Any
        正解の音声の場所 (音声のフォルダからの相対パス)

    Returns
    ----------
    target: np.ndarray
        (チャンネル数, サンプル数) の正解の波形 (ML-EDA の
        align_target_audio で, 1 件ごとの前処理と同じ値でそろえる)

    Raises
    ----------
    ValueError
        正解の音声を読めない場合 (理由の文をそのまま truth_metric の理由に
        する)
    """
    # 読む処理とそろえる処理のどちらの失敗も, 場所を添えた理由に
    try:
        target = align_target_audio(loader(str(place)), steps)
    except Exception as error:
        raise ValueError(
            f"正解の音声 {place} を読めないので、正解と比べていません "
            f"({inner(error)})。"
        ) from error

    return target


def no_column_reason(bundle: Bundle) -> str:
    """
    渡したデータに正解の列が無いときの理由を返す関数

    Parameters
    ----------
    bundle: Bundle
        出力の形が text, segments, audio のどれかの推論パッケージ

    Returns
    ----------
    reason: str
        区間は区間の表が無いこと, 文と音声は目的変数の列が無いことを述べた
        文
    """
    # 区間の列は, 区間の表から読み込みが作る列
    target = bundle.dataset.target
    reason = (
        "渡したデータに区間の表 segments.csv が無いので、正解と比べて"
        "いません。" if bundle.form == "segments" else
        f"渡したデータに正解の音声の列 {target} が無いので、正解と比べて"
        "いません。" if bundle.form == "audio" else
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
    try:
        loader = audio_loader(bundle, source, options)
        for position, (place, output) in enumerate(
            zip(picked[column], picked["output"])
        ):
            target = aligned_target(loader, steps, place)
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


def truth_items(
    bundle: Bundle, prediction: pd.DataFrame, source: Any = None,
    options: Optional[dict] = None
) -> dict:
    """
    文, 時間の区間, 音声の予測を渡したデータの正解と比べ, 1 件ごとの分子と
    分母を返す関数

    truth_metric (全体の値) と, 評価のデータでの測定 (measure_bundle) が,
    同じ計算を使うため

    Parameters
    ----------
    bundle: Bundle
        出力の形が text, segments, audio のどれかの推論パッケージ
    prediction: pd.DataFrame
        truth_metric の prediction
    source: Any = None
        truth_metric の source
    options: Optional[dict] = None
        truth_metric の options

    Returns
    ----------
    found: dict
        column (正解を読んだ列. 無ければ None), 件ごとの真偽値の ok (予測
        したか), has (正解があるか), learned (学習に使った件か. 予測の表に
        learned の列が無ければ None), chosen (比べる件か), 比べる件だけの
        errors (分子) と totals (分母), reason (学習のときと同じ比べ方が
        できないか, 正解を読めない理由. 比べられれば None. 理由があれば
        errors と totals は空)
    """
    # 件ごとに, 予測したか, 正解があるか, 学習に使った件か
    items = item_frame(bundle, prediction)
    step, problem = truth_step(bundle)
    column = truth_column(bundle, prediction)
    ok = (items["status"] == OK).to_numpy()
    has = np.zeros(len(items), dtype=bool) if column is None else np.array(
        [not is_blank(value) for value in items[column]], dtype=bool
    )
    learned = None if "learned" not in items.columns else np.array(
        [not is_blank(value) for value in items["learned"]], dtype=bool
    )
    chosen = ok & has if learned is None else ok & has & ~learned
    found = {
        "column": column, "ok": ok, "has": has, "learned": learned,
        "chosen": chosen, "errors": np.zeros(0), "totals": np.zeros(0),
        "reason": problem,
    }

    # 学習のときの比べ方ができないか, 正解の列が無ければ理由だけ. 比べる
    # 件が無ければ空のまま
    if problem is None and column is None:
        found["reason"] = no_column_reason(bundle)
    if found["reason"] is not None or not chosen.any():
        return found

    # 学習のスクリプトと同じ比べ方の 1 件ごとの分子と分母 (読めない正解の
    # 区間と音声は, 推論を止めずに理由だけ)
    picked = items[chosen]
    if bundle.form == "audio":
        scores = audio_scores(bundle, picked, column, source, options)
        if isinstance(scores, str):
            found["reason"] = scores
            return found
        errors, totals = scores
    elif bundle.form == "segments":
        try:
            truth = truth_segments(list(picked[column]),
                                   float(step["state"]["seconds"]), column)
        except ValueError:
            found["reason"] = (
                f"列 {column} を区間の並びとして読めないので、正解と比べて"
                "いません。"
            )
            return found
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
    found.update({"errors": errors, "totals": totals})

    return found


def truth_metric(
    bundle: Union[str, Path, Bundle], prediction: pd.DataFrame,
    source: Any = None, options: Optional[dict] = None
) -> dict:
    """
    文, 時間の区間, 音声の予測を, 渡したデータの正解と比べる関数

    Parameters
    ----------
    bundle: Union[str, Path, Bundle]
        出力の形が text, segments, audio のどれかの推論パッケージかその
        ディレクトリ
    prediction: pd.DataFrame
        predict の表 (文と区間は read_result で読んだ表も. 音声は波形の
        output の列を持つ predict の表)
    source: Any = None
        推論に渡したデータ (音声だけで使う. 列が指す正解の音声を読む)
    options: Optional[dict] = None
        推論に渡した読み込みの設定 (音声だけで使う)

    Returns
    ----------
    metric: dict
        metric (指標の名前. cer, segment_error, si_sdr のどれか. si_sdr
        は分子が 1 件ごとの SI-SDR (dB) の和, 分母が件数なので, value は
        SI-SDR の平均で大きいほど正解に近い), column (正解を読んだ
        列. 無ければ None), rows (比べた件の数), skipped (予測できずに
        外した件の数), missing (正解が空で外した件の数), learned (学習に
        使った件として外した件の数. 予測の表に learned の列が無ければ
        None), numerator (分子の和), denominator (分母の和), value (分子
        の和 ÷ 分母の和), reason (値を出さない理由. 出せば None). 比べた件
        が無ければ numerator と denominator も None

    Raises
    ----------
    ValueError
        出力の形が text, segments, audio のどれでもない推論パッケージか,
        データセットの無い推論パッケージの場合
    """
    # データセットから作った, 文, 区間, 音声の推論パッケージだけ
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    if bundle.form not in TRUTH_METRICS or bundle.dataset is None:
        raise ValueError(
            "truth_metric は、データセットから作った、出力の形が text、"
            "segments、audio のどれかの推論パッケージだけに使えます。"
        )

    # 1 件ごとの数と, 外した件の数
    found = truth_items(bundle, prediction, source, options)
    ok, has, learned = found["ok"], found["has"], found["learned"]
    metric = {
        "metric": TRUTH_METRICS[bundle.form], "column": found["column"],
        "rows": 0, "skipped": int((~ok).sum()),
        "missing": int((ok & ~has).sum()),
        "learned": None if learned is None else int(
            (ok & has & learned).sum()
        ),
        "numerator": None, "denominator": None, "value": None,
        "reason": found["reason"],
    }

    # 比べられなければ理由だけ (比べ方か正解に問題がある, 予測した件が
    # 無い, 正解のある件が無い, 全て学習に使った件)
    if metric["reason"] is not None:
        return metric
    if not ok.any():
        metric["reason"] = "予測できた件が無いので、正解と比べていません。"
        return metric
    if not (ok & has).any():
        metric["reason"] = "予測できた件に正解が無いので、正解と比べていません。"
        return metric
    if not found["chosen"].any():
        metric["reason"] = (
            "正解のある件は全て学習に使った件なので、正解と比べていません。"
        )
        return metric

    # 和の比 (分母の和が 0 なら値は空)
    numerator = float(found["errors"].sum())
    denominator = float(found["totals"].sum())
    metric.update({"rows": int(found["chosen"].sum()), "numerator": numerator,
                   "denominator": denominator})
    if denominator > 0:
        metric["value"] = numerator / denominator
    else:
        metric["reason"] = NO_DENOMINATOR[bundle.form]

    return metric
