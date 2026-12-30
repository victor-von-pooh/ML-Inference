import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml_inference.arrays import by_channels, is_complex, output_first
from ml_inference.joined_sounds import SPLIT_RECORD, fits_parts
from ml_inference.runs import RUN_COLUMN, WHOLE_COLUMN
from ml_inference.segments import segment_seconds

# 判断の名前
UNDECIDED, NO_PREDICTION = "保留", "予測なし"

# 予測した行の status (predict の OK と同じ値)
OK_STATUS = "ok"

# 結論の決め方の項目
RULE_KEYS = ("min_confidence", "positive", "threshold", "bands", "group_by")


def is_number(value: Any) -> bool:
    """
    真偽値でない数かを確かめる関数

    Parameters
    ----------
    value: Any
        確かめる値

    Returns
    ----------
    result: bool
        int か float (bool を除く) なら True
    """
    # bool は int の子なので除く (numpy の数も数)
    result = isinstance(value, (int, float, np.integer, np.floating)) and (
        not isinstance(value, (bool, np.bool_))
    )

    return result


def plain(value: Any) -> Any:
    """
    numpy の値を Python の値にする関数 (辞書と並びの中も)

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    result: Any
        Python の値
    """
    # 辞書と並びは中身ごと
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    result = value.item() if isinstance(value, np.generic) else value

    return result


def check_rules(
    rules: Optional[dict], task: str, classes: list[str],
    columns: Optional[list[str]] = None
) -> list[str]:
    """
    結論の決め方のエラーを一覧で返す関数

    Parameters
    ----------
    rules: Optional[dict]
        結論の決め方
    task: str
        タスクの種類
    classes: list[str]
        分類のクラスの名前
    columns: Optional[list[str]] = None
        予測の表の列 (渡すと group_by の列があるかも確かめる)

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # 形と知らない項目
    if not rules:
        return []
    if not isinstance(rules, dict):
        return ["結論の決め方は辞書にしてください。"]
    errors = [
        f"知らない項目です: {key}。" for key in rules if key not in RULE_KEYS
    ]
    classify = task == "classification"

    # 分類だけの決め方
    floor = rules.get("min_confidence")
    if floor is not None and (not is_number(floor) or not 0 <= floor <= 1):
        errors.append("min_confidence は 0 から 1 の数にしてください。")
    positive, threshold = rules.get("positive"), rules.get("threshold")
    if (floor is not None or positive is not None) and not classify:
        errors.append("min_confidence と positive は分類にだけ使えます。")
    if positive is not None and classify:
        if len(classes) != 2:
            errors.append("positive は 2 クラスの分類にだけ使えます。")
        elif str(positive) not in classes:
            errors.append(
                f"positive のクラス {positive} がありません "
                f"(クラス: {'、'.join(classes)})。"
            )
        if not is_number(threshold) or not 0 <= threshold <= 1:
            errors.append("threshold は 0 から 1 の数にしてください。")
    elif threshold is not None:
        errors.append("threshold は positive と一緒に書いてください。")
    if positive is not None and floor is not None:
        errors.append(
            "positive と min_confidence は一緒に使えません (しきい値で決めた"
            "陽性を、信頼度の下限で保留にしてしまうため)。"
        )

    # 回帰と予測だけの値の区分 (上限の小さい順, 最後は上限無し)
    bands = rules.get("bands")
    if bands is not None:
        if classify:
            errors.append("bands は回帰と予測にだけ使えます。")
        errors.extend(check_bands(bands))

    # まとめる列
    group = rules.get("group_by")
    if group is not None:
        if not isinstance(group, str) or not group:
            errors.append("group_by は列の名前にしてください。")
        elif columns is not None and group not in columns:
            errors.append(f"group_by の列 {group} が予測の表にありません。")

    return errors


def check_bands(bands: Any) -> list[str]:
    """
    値の区分の並びのエラーを一覧で返す関数

    Parameters
    ----------
    bands: Any
        区分の並び ({label, upper} の辞書の並び)

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # 名前と上限, 上限の順
    if not isinstance(bands, list) or not bands:
        return ["bands は {label, upper} の並びにしてください。"]
    errors = []
    previous = None
    labels = []
    for index, band in enumerate(bands):
        last = index == len(bands) - 1
        if not isinstance(band, dict) or not str(band.get("label", "")):
            errors.append(f"bands の {index + 1} つ目に label がありません。")
            continue
        labels.append(str(band["label"]))
        upper = band.get("upper")
        if last:
            if upper is not None:
                errors.append("bands の最後は上限 (upper) 無しにしてください。")
            continue
        if not is_number(upper):
            errors.append(f"bands の {band['label']} の upper が数ではありません。")
        elif previous is not None and upper <= previous:
            errors.append("bands は upper の小さい順に並べてください。")
        else:
            previous = upper
    if len(set(labels)) != len(labels):
        errors.append("bands の label が重なっています。")

    return errors


def decide(
    prediction: pd.DataFrame, task: str, classes: list[str], rules: dict
) -> pd.Series:
    """
    行ごとの判断を決める関数

    Parameters
    ----------
    prediction: pd.DataFrame
        predict の表
    task: str
        タスクの種類
    classes: list[str]
        分類のクラスの名前
    rules: dict
        結論の決め方

    Returns
    ----------
    decision: pd.Series
        判断の列
    """
    # 予測しなかった行
    ok = prediction["status"] == "ok"
    decision = pd.Series(NO_PREDICTION, index=prediction.index, dtype=object)

    # 分類は陽性のしきい値か確率の最大のクラス. 確信の低いものは保留
    if task == "classification":
        chosen = prediction["prediction"].astype(object)
        positive = rules.get("positive")
        if positive is not None:
            other = next(c for c in classes if c != str(positive))
            hit = prediction[f"p:{positive}"].astype(float) >= float(
                rules["threshold"]
            )
            chosen = pd.Series(
                np.where(hit, str(positive), other), index=prediction.index
            )
        floor = rules.get("min_confidence")
        if floor is not None:
            confidence = prediction["confidence"].astype(float)
            chosen = chosen.where(confidence >= float(floor), UNDECIDED)
        decision[ok] = chosen[ok]
        return decision

    # 回帰と予測は値の区分 (区分が無ければ空)
    bands = rules.get("bands")
    decision[ok] = ""
    if bands:
        values = prediction["prediction"].astype(float)
        labels = pd.Series(str(bands[-1]["label"]), index=prediction.index)
        for band in reversed(bands[:-1]):
            labels = labels.where(values >= band["upper"], str(band["label"]))
        decision[ok] = labels[ok]

    return decision


def summarize(
    frame: pd.DataFrame, task: str, rules: dict
) -> dict:
    """
    予測と判断のまとめを求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        decision を足した予測の表
    task: str
        タスクの種類
    rules: dict
        結論の決め方

    Returns
    ----------
    summary: dict
        件数, 判断ごとの件数と割合, 値の合計など (グループごとも)
    """
    # 全体と, まとめる列の値ごと
    summary = count_up(frame, task)
    group = rules.get("group_by")
    if group:
        summary["groups"] = [
            {"group": str(key), **count_up(part, task)}
            for key, part in frame.groupby(group, sort=True, dropna=False)
        ]

    return summary


def count_up(frame: pd.DataFrame, task: str) -> dict:
    """
    件数, 判断ごとの件数と割合, 値の要約を求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        decision を足した予測の表
    task: str
        タスクの種類

    Returns
    ----------
    counts: dict
        rows, predicted, skipped, decisions, (回帰と予測は values)
    """
    # 予測した行での判断の内訳 (多い順)
    ok = frame[frame["status"] == "ok"]
    counts: dict = {
        "rows": int(len(frame)),
        "predicted": int(len(ok)),
        "skipped": int(len(frame) - len(ok)),
    }
    decided = ok["decision"][ok["decision"] != ""]
    counts["decisions"] = [
        {"decision": str(name), "count": int(number),
         "share": float(number / len(ok)) if len(ok) else 0.0}
        for name, number in decided.value_counts(sort=True).items()
    ]
    if task != "classification":
        values = ok["prediction"].astype(float)
        counts["values"] = {
            "sum": float(values.sum()),
            "mean": float(values.mean()) if len(values) else None,
            "min": float(values.min()) if len(values) else None,
            "max": float(values.max()) if len(values) else None,
        }

    return counts


def number_text(value: float) -> str:
    """
    値を桁に合わせた短い文字にする関数

    Parameters
    ----------
    value: float
        値

    Returns
    ----------
    text: str
        3 桁ごとのカンマ付き (大きな値) か有効数字 4 桁の文字
    """
    # 大きな値は整数, 小さな値は有効数字
    text = f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"

    return text


def range_text(low: float, high: float) -> str:
    """
    値の範囲を, 両端の違いが見える桁の文字にする関数

    Parameters
    ----------
    low: float
        一番小さい値
    high: float
        一番大きい値

    Returns
    ----------
    text: str
        「1.5 から 3」の形の文字. 幅が値の大きさの 1% より狭ければ, 幅の
        有効数字 2 桁まで見える桁で書く
    """
    # 大気圧のように 0 から離れた値の狭い範囲は, 短い桁では両端が同じに
    # 見える
    largest, width = max(abs(low), abs(high)), high - low
    texts = [number_text(low), number_text(high)]
    if 0 < width < 0.01 * largest:
        place = 1 - math.floor(math.log10(width))
        digits = place + math.floor(math.log10(largest)) + 1
        texts = [
            f"{value:,.{max(place, 0)}f}" if largest >= 1000
            else f"{value:.{digits}g}" for value in (low, high)
        ]
    text = " から ".join(texts)

    return text


def summary_sentences(summary: dict, task: str) -> list[str]:
    """
    まとめを日本語の文にする関数

    Parameters
    ----------
    summary: dict
        summarize のまとめ
    task: str
        タスクの種類

    Returns
    ----------
    sentences: list[str]
        結論の文
    """
    # 件数と, 判断の内訳
    head = f"{summary['rows']:,} 件のうち {summary['predicted']:,} 件を予測"
    if summary["skipped"]:
        head += f" ({summary['skipped']:,} 件は予測できず)"
    sentences = [f"{head}。"]
    if summary["decisions"]:
        sentences.append("、".join(
            f"{item['decision']} {item['count']:,} 件 "
            f"({item['share'] * 100:.1f} %)"
            for item in summary["decisions"]
        ) + "。")
    values = summary.get("values")
    if task != "classification" and values and values["mean"] is not None:
        sentences.append(
            f"予測の合計 {number_text(values['sum'])}、平均 "
            f"{number_text(values['mean'])} (最小 "
            f"{number_text(values['min'])}、最大 "
            f"{number_text(values['max'])})。"
        )

    # グループごと (多い場合は先頭の 10 個)
    for item in summary.get("groups", [])[:10]:
        if task == "classification":
            detail = "、".join(
                f"{d['decision']} {d['count']:,} 件"
                for d in item["decisions"]
            )
        else:
            detail = (
                f"合計 {number_text(item['values']['sum'])}"
                if item["values"]["mean"] is not None else "予測なし"
            )
        sentences.append(f"{item['group']}: {detail or '予測なし'}。")

    return sentences


def conclude(
    prediction: pd.DataFrame, task: str, classes: list[str],
    rules: Optional[dict] = None
) -> dict:
    """
    予測から行ごとの判断と全体の結論を出す関数

    Parameters
    ----------
    prediction: pd.DataFrame
        predict の表
    task: str
        タスクの種類
    classes: list[str]
        分類のクラスの名前
    rules: Optional[dict] = None
        結論の決め方. min_confidence は, 予測したクラスの確率がこれより
        低い行を保留にする (分類だけ). positive と threshold は, positive
        のクラスの確率が threshold 以上の行を positive に, 他の行をもう
        一方のクラスにする (2 クラスの分類だけ. min_confidence とは一緒に
        使えない). bands は {label, upper} の並びで, 値を upper より小さい
        最初の区分の label にする (回帰と予測だけ. upper の小さい順に並べ,
        最後の区分は upper を書かない). group_by は, 値ごとにも件数と判断
        の内訳をまとめる列の名前

    Returns
    ----------
    conclusion: dict
        frame (decision を足した表), summary (まとめ), sentences (文),
        rules (使った決め方)

    Raises
    ----------
    ValueError
        決め方にエラーがある場合
    """
    # 列の出力でない予測 (prediction の無い表) は結論の決め方を使えない
    if "prediction" not in prediction.columns:
        raise ValueError(
            "予測の表に prediction の列がありません。出力の形が列 (class、"
            "value、distribution) でない推論パッケージの予測には conclude を使えず、"
            "結論は件数だけ (conclude_outputs) です。"
        )

    # 決め方の確認 (numpy の数は Python の数に. 書き出せるように)
    rules = plain(dict(rules or {}))
    errors = check_rules(rules, task, classes, list(prediction.columns))
    if errors:
        raise ValueError("結論の決め方のエラー: " + "".join(errors))

    # 判断, まとめ, 文
    frame = prediction.copy()
    frame["decision"] = decide(frame, task, classes, rules)
    summary = summarize(frame, task, rules)
    conclusion = {
        "frame": frame,
        "summary": summary,
        "sentences": summary_sentences(summary, task),
        "rules": rules,
    }

    return conclusion


def conclude_outputs(prediction: pd.DataFrame) -> dict:
    """
    列の出力でない推論パッケージの予測から件数だけの結論を出す関数

    領域, 点群, ベクトルなどの出力の推論パッケージで使う

    Parameters
    ----------
    prediction: pd.DataFrame
        predict の表

    Returns
    ----------
    conclusion: dict
        frame (decision を足した表. 推論した行は空, しなかった行は
        予測なし), summary (rows, predicted, skipped), sentences, rules
        (空)
    """
    # 判断は無く, 推論したかだけ
    frame = prediction.copy()
    ok = frame["status"] == OK_STATUS
    frame["decision"] = np.where(ok, "", NO_PREDICTION)
    summary = {
        "rows": int(len(frame)),
        "predicted": int(ok.sum()),
        "skipped": int(len(frame) - ok.sum()),
    }
    head = f"{summary['rows']:,} 件のうち {summary['predicted']:,} 件を推論"
    if summary["skipped"]:
        head += f" ({summary['skipped']:,} 件は推論できず)"
    conclusion = {
        "frame": frame,
        "summary": summary,
        "sentences": [f"{head}。"],
        "rules": {},
    }

    return conclusion


def conclude_segments(prediction: pd.DataFrame, classes: list[str]) -> dict:
    """
    時間の区間の予測から, 件数, 区間の数, クラスごとの秒の合計の結論を出す
    関数

    Parameters
    ----------
    prediction: pd.DataFrame
        predict の表 (1 行が 1 つの区間. 区間の無い件と予測しなかった件は
        区間の列が空の 1 行)
    classes: list[str]
        推論パッケージのクラスの名前の並び

    Returns
    ----------
    conclusion: dict
        frame (decision を足した表. 推論した行は空, しなかった行は予測
        なし), summary (rows (渡した件の数), predicted, skipped, segments
        (区間の数), empty (推論した件のうち区間の無い件の数), seconds
        (クラスごとの秒の合計)), sentences, rules (空)
    """
    # 件ごとに 1 度だけ数える (区間ごとの行を件の番号でまとめる). 区間の
    # 無い件は, 推論した件の区間の列が空の 1 行
    frame = prediction.copy()
    ok = frame["status"] == OK_STATUS
    frame["decision"] = np.where(ok, "", NO_PREDICTION)
    first = ~frame["item"].duplicated()
    rows = int(first.sum())
    predicted = int((first & ok).sum())
    empty = int((first & ok & frame["label"].isna()).sum())

    # 推論した件の区間から, クラスごとの秒の合計
    found = frame[ok & frame["label"].notna()]
    items = [
        group[["start", "end", "label"]].to_dict("records")
        for _, group in found.groupby("item", sort=True)
    ]
    seconds = segment_seconds(items, classes)
    summary = {
        "rows": rows,
        "predicted": predicted,
        "skipped": rows - predicted,
        "segments": int(len(found)),
        "empty": empty,
        "seconds": seconds,
    }
    head = f"{rows:,} 件のうち {predicted:,} 件を推論"
    if summary["skipped"]:
        head += f" ({summary['skipped']:,} 件は推論できず)"
    sentences = [f"{head}。"]
    if len(found):
        parts = "、".join(
            f"{name} {value:,.2f} 秒" for name, value in seconds.items()
        )
        sentences.append(
            f"区間は {len(found):,} 個で、クラスごとの秒の合計は {parts}。"
        )
        if empty:
            sentences.append(f"区間が 1 つも無かった件は {empty:,} 件。")
    elif predicted:
        sentences.append("推論した件に区間は 1 つも無かった。")
    conclusion = {
        "frame": frame,
        "summary": summary,
        "sentences": sentences,
        "rules": {},
    }

    return conclusion


def conclude_audio(prediction: pd.DataFrame) -> dict:
    """
    音声の予測から, 件数と, 出力の音声の秒の合計を結論にする関数

    Parameters
    ----------
    prediction: pd.DataFrame
        predict の表 (1 行が 1 件. 推論した行の seconds が出力の秒. 録音を分けて計
        算したなら, 重なる所を 2 度数えないように, 録音ごとの長さで数える)

    Returns
    ----------
    conclusion: dict
        frame (decision を足した表. 推論した行は空, しなかった行は予測
        なし), summary (rows, predicted, skipped, seconds (推論した件の
        出力の秒の合計)), sentences, rules (空)
    """
    # conclude_outputs と同じ数え方の件数と, 推論した件の秒の合計
    conclusion = conclude_outputs(prediction)
    ok = conclusion["frame"]["status"] == OK_STATUS
    seconds = 0.0
    if "seconds" in prediction.columns:
        apart = prediction.attrs.get(SPLIT_RECORD) and fits_parts(prediction)
        values = pd.to_numeric(prediction[ok].drop_duplicates(
            RUN_COLUMN
        )[WHOLE_COLUMN] if apart else prediction.loc[ok, "seconds"])
        seconds = float(values.fillna(0.0).sum())
    conclusion["summary"]["seconds"] = seconds
    if conclusion["summary"]["predicted"]:
        conclusion["sentences"].append(
            f"出力の音声は合計 {seconds:,.2f} 秒。"
        )

    return conclusion


def number_range(arrays: list[np.ndarray]) -> Optional[tuple[float, float]]:
    """
    配列の並びの, 数である値だけの最小と最大を求める関数

    点群の全ての点に答える推論では, 位置が数でない点の答えだけが空 (NaN) になる

    Parameters
    ----------
    arrays: list[np.ndarray]
        1 件ごとの配列 (形は件ごとに違ってよい)

    Returns
    ----------
    ends: Optional[tuple[float, float]]
        最小と最大 (数である値が 1 つも無ければ None)
    """
    held = [array[np.isfinite(array)] for array in arrays]
    known = [(float(values.min()), float(values.max()))
             for values in held if values.size]
    if not known:
        return None
    ends = min(low for low, _ in known), max(high for _, high in known)

    return ends


def conclude_array(prediction: pd.DataFrame, output: dict) -> dict:
    """
    数値の配列の予測から, 件数と値の範囲を結論にする関数

    Parameters
    ----------
    prediction: pd.DataFrame
        predict の表 (1 行が 1 件. output が元の単位と元の軸の並びの配列)
    output: dict
        推論パッケージの出力の欄 (channel_axis, channels, target_shape.
        複素数の配列なら dtype)

    Returns
    ----------
    conclusion: dict
        frame (decision を足した表. 推論した行は空, しなかった行は予測
        なし), summary (rows, predicted, skipped, ranges (チャンネルごとの
        name, min, max. チャンネルが多いか 1 つなら, 全体の 1 つで name は
        None. 数でない値は数えず, 数である値が無いチャンネルは除く. 推論した件
        が無ければ空. 複素数の配列は大きさ (絶対値) の範囲)),
        sentences, rules (空)
    """
    # conclude_outputs と同じ数え方の件数と, 推論した件の値の範囲
    conclusion = conclude_outputs(prediction)
    ok = conclusion["frame"]["status"] == OK_STATUS
    arrays = [output_first(array, output)
              for array in prediction.loc[ok, "output"]]
    what = "予測の値"
    if is_complex(output):
        # 複素数には大小が無いので, 大きさの範囲
        arrays = [np.abs(array) for array in arrays]
        what = "予測の値の大きさ (絶対値) "
    names = output["channels"]
    apart = by_channels(names)
    found = {
        name: number_range([array[place] for array in arrays])
        for place, name in (enumerate(names) if apart else [(..., None)])
    }
    ranges: list[dict[str, Any]] = [
        {"name": name, "min": ends[0], "max": ends[1]}
        for name, ends in found.items() if ends is not None
    ]
    conclusion["summary"]["ranges"] = ranges
    if ranges:
        parts = "、".join(
            (f"{item['name']} が " if item["name"] is not None else "")
            + range_text(item["min"], item["max"]) for item in ranges
        )
        conclusion["sentences"].append(f"{what}の範囲は、{parts}。" if apart
                                       else f"{what}の範囲は {parts}。")

    return conclusion


def origin_sentence(target: Optional[dict]) -> Optional[str]:
    """
    正解が今の処理の出力の場合に, 超えられないことを述べる文を返す関数

    Parameters
    ----------
    target: Optional[dict]
        推論パッケージの正解の種類と出どころ

    Returns
    ----------
    sentence: Optional[str]
        文 (今の処理の出力でなければ None)
    """
    # 正解を作った処理との一致という限り
    origin = (target or {}).get("origin") or {}
    sentence: Optional[str] = None
    if origin.get("type") != "process":
        return sentence
    name = origin.get("name") or "今の処理"
    sentence = (
        f"正解は {name} の出力なので、予測はその処理との一致までしか分からず、"
        "その処理を超えられません。"
    )

    return sentence
