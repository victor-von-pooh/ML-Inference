"""
問題のデータから, 次のモデルとも比べられる評価の行を取り分ける

次の問題にデータを丸ごと渡すと, 前のモデルのテスト用だった行を次のモデルが
学習に使ってしまい, 2 つのモデルを同じ行で比べられなくなる. 前のモデルが
学習にも検証にも使わなかった行を評価に取っておき, 残りの行だけを次の問題に
渡せるように, 2 つの CSV に分ける
"""
import csv
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from ml_eda import Data, row_digests

from ml_inference.bundle import Bundle, load_bundle
from ml_inference.class_labels import (
    class_names, compared_values, label_names, learned_labels, matched_names,
    number_name, rewriting_steps, value_kind
)
from ml_inference.csv_rows import (
    CsvRows, added_options, joined, read_rows, with_cell
)
from ml_inference.decision import group_key
from ml_inference.evaluation import (
    EvaluationRows, derived_names, derived_specs, plain_rows, table_rows
)
from ml_inference.learned import item_digest
from ml_inference.learned_types import is_narrow, learned_marks, shortest
from ml_inference.measure import file_places, measurable_metrics
from ml_inference.predict import TABLE_KINDS, load_source, read_inputs
from ml_inference.shaped import SHAPE_OPS
from ml_inference.truth import INPUT_MARK, is_blank

# 表の 1 つのファイルを読む読み込みの名前
TABLE_FILES = ("csv", "json", "parquet", "excel", "npy")

# 時刻の順で行を分ける分割
TIME_SPLITS = ("time", "group_time")

# 同じまとまりの行を同じ側に入れる分割 (他の分割に書いてある列は使わない)
GROUP_SPLITS = ("group", "stratified_group")

# 他の行の値を使う前処理の手順. 行を抜き出すと, 前の行が別の行になる
ROW_ORDER_OPS = ("lag", "lead", *SHAPE_OPS)

# CSV に書き直した表でも使う読み込みの設定 (列の役割と, 条件から作る列)
KEPT_OPTIONS = ("time_column", "text_column", "kind", "derive")

# 取り分けない理由の文
NOT_TABLE = (
    "データが 1 つの表のファイルではないので、評価に使う行を取り分けられま"
    "せん。"
)
TIME_ORDER = (
    "時間の順で分けて学習した推論パッケージです。途中の行を抜き出すと時間の"
    "つながりが切れるので、評価に使う行を取り分けられません。"
)
OTHER_ROWS = (
    "この推論パッケージは、前後の行の値も使って予測します。行を抜き出すと"
    "予測が変わるので、評価に使う行を取り分けられません。"
)
NO_RECORD = (
    "この推論パッケージでは、どの行を学習に使ったかを見分けられません。学習に"
    "使った行の記録が無いか、同じ中身の行が多い表で学習しています。評価に使う"
    "行は取り分けられません。"
)
UNSURE = (
    "日付の書き方や番号の先頭の 0 が学習のときと違う可能性があり、どの行を"
    "学習に使ったかを見分けられません。学習に使った行が評価に混ざりうるので、"
    "取り分けられません。"
)
ALL_USED = (
    "全ての行を学習か検証に使っているので、評価に使う行を取り分けられま"
    "せん。"
)
NO_REST = (
    "全ての行が評価に使う行になり、次の問題に渡す行が残らないので、取り分け"
    "られません。"
)
NOT_PLAIN = (
    "この表のファイルからは、書いてある文字のまま行を取り出せないので、評価に"
    "使う行を取り分けられません。"
)
CHANGED = (
    "行を抜き出すと、元の表と違う値として読まれる列があるので、評価に使う行を"
    "取り分けられません。"
)


class NotSetAside(Exception):
    """行を取り分けられない理由"""


@dataclass
class ReadTable:
    # ファイルに書かれた順の表
    rows: EvaluationRows
    # 推論パッケージの読み込みで読んだデータ
    data: Data
    # 出どころごとの, 前処理をかけた後の配列 (行はファイルの順)
    inputs: dict
    # 行ごとの, 予測できるか
    ready: np.ndarray
    # 行ごとの, 学習か検証に使ったか
    learned: np.ndarray


def plain_options(options: dict) -> dict:
    """
    読み込みの設定の, 空の値と列の位置の書き方をそろえる関数

    Parameters
    ----------
    options: dict
        読み込みの設定

    Returns
    ----------
    result: dict
        空の文字と空の並びを None に, 「0,1,4」の文字を数の並びにした設定
    """
    result = {key: None if value in ("", []) else value
              for key, value in options.items()}
    places = str(result.get("columns")).split(",")
    if isinstance(result.get("columns"), str) and all(
        place.strip().isdecimal() for place in places
    ):
        result["columns"] = [int(place) for place in places]

    return result


def read_table(bundle: Bundle, path: Path, options: dict) -> ReadTable:
    """
    表のファイルを読み, 行ごとに学習に使ったかを照らす関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    path: Path
        表のファイル
    options: dict
        読み込みの設定

    Returns
    ----------
    table: ReadTable
        読んだ表と, 行ごとの状態

    Raises
    ----------
    NotSetAside
        1 つの表ではない場合と, 学習に使ったかを見分けられない場合
    ValueError
        読めない場合
    """
    data = load_source(bundle, path, options)
    if data.source.get("loader") not in TABLE_FILES or (
        data.kind not in (*TABLE_KINDS, "text")
    ):
        raise NotSetAside(NOT_TABLE)
    rows = table_rows(path, options, data)
    try:
        places = file_places(data, rows.frame)
    except ValueError as error:
        raise NotSetAside(NOT_PLAIN) from error

    # 学習に使った行 (照らす関数は, 予測の表の学習に使った分割の列を見る)
    inputs, reasons, splits = read_inputs(bundle, data)
    if splits is None:
        raise NotSetAside(NO_RECORD)
    seen = {f"learned{INPUT_MARK}": "", "learned": splits}
    recorded = bundle.dataset.info.get("source") or {}
    marks, sure = learned_marks(
        bundle, data, pd.DataFrame(seen),
        rows.texts.reindex(places).reset_index(drop=True),
        data.source["loader"] == recorded.get("loader")
    )
    if not sure:
        raise NotSetAside(UNSURE)

    # 時刻の順に読んだ行を, ファイルの順に戻す
    order = np.argsort(places)
    table = ReadTable(
        rows, data, {name: array[order] for name, array in inputs.items()},
        np.array([not reason for reason in reasons], dtype=bool)[order],
        marks[order]
    )

    return table


def check_bundle(bundle: Bundle, path: Path) -> None:
    """
    行を取り分けてよい推論パッケージとデータかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    path: Path
        データの場所

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        取り分けられない場合
    """
    # 評価で測れない種類は, 取り分けても比べられない
    try:
        measurable_metrics(bundle)
    except ValueError as error:
        raise NotSetAside(str(error)) from error
    recorded = bundle.dataset.info.get("source") or {}
    if path.is_dir() or recorded.get("parts"):
        raise NotSetAside(NOT_TABLE)
    recipe = bundle.dataset.recipe
    if (recipe.get("split") or {}).get("method") in TIME_SPLITS:
        raise NotSetAside(TIME_ORDER)
    if any(spec["op"] in ROW_ORDER_OPS for spec in recipe.get("steps", [])):
        raise NotSetAside(OTHER_ROWS)


def group_name(bundle: Bundle) -> Optional[str]:
    """
    まとまりごとに分けた推論パッケージの, まとまりの列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    name: Optional[str]
        列の名前 (まとまりで分けていなければ None)
    """
    split = bundle.dataset.recipe.get("split") or {}
    name = str(split["column"]) if (
        split.get("method") in GROUP_SPLITS and split.get("column")
    ) else None

    return name


def labeled_rows(bundle: Bundle, rows: EvaluationRows) -> np.ndarray:
    """
    行ごとに, 目的変数の値が全てあるかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    rows: EvaluationRows
        ファイルに書かれた順の表

    Returns
    ----------
    labeled: np.ndarray
        行ごとの真偽値 (値を予測するなら, 数として読めない値は無いとみなす)
    """
    labeled = np.ones(len(rows.frame), dtype=bool)
    for name in bundle.targets:
        if bundle.form in ("class", "text"):
            labeled &= ~np.array(
                [is_blank(value) for value in rows.frame[name]], dtype=bool
            )
            continue
        numbers = pd.to_numeric(rows.frame[name], errors="coerce")
        labeled &= np.isfinite(numbers.to_numpy(dtype=np.float64,
                                                na_value=np.nan))

    return labeled


def not_numbers(values: pd.Series, spec: dict) -> np.ndarray:
    """
    数と比べる条件にかける値のうち, 数にできないものを返す関数

    「不明」のような値は, 条件に合わない値として 2 つのどちらかに入るが,
    本当の答えは分からない

    Parameters
    ----------
    values: pd.Series
        条件にかける前の値
    spec: dict
        条件の設定 (condition の手順か derive)

    Returns
    ----------
    unknown: np.ndarray
        行ごとの真偽値 (数と比べる条件でなければ全て False)
    """
    compared = compared_values(spec)
    if not compared or value_kind(compared) != "number":
        return np.zeros(len(values), dtype=bool)
    unknown = pd.to_numeric(values, errors="coerce").isna().to_numpy()

    return unknown


def written_labels(
    bundle: Bundle, rows: EvaluationRows, options: dict
) -> dict[str, np.ndarray]:
    """
    評価の行に, 元の値の代わりに書く正解を返す関数

    正解の列は書いてある値のまま予測と比べるので, 目的変数を条件で 2 つに
    分けたのなら, 分けた後の値を書いておく. 表記をそろえるなど, 他の手順で
    クラスの名前が変わった場合も同じ

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    rows: EvaluationRows
        ファイルに書かれた順の表
    options: dict
        読み込みの設定

    Returns
    ----------
    labels: dict[str, np.ndarray]
        目的変数の名前から, 行ごとの正解の文字 (決められない行は None).
        元の値のままでよい目的変数は含まない
    """
    steps = rewriting_steps(bundle) if bundle.form == "class" else []
    made = {str(spec.get("name")): spec for spec in derived_specs(options)}
    labels = {}
    for name in bundle.targets:
        values = rows.frame[name]
        if steps:
            labels[name] = learned_labels(bundle, values, steps)
        elif name in made:
            labels[name] = label_names(values)
        else:
            continue
        for spec in steps:
            if spec["op"] == "condition":
                labels[name][not_numbers(values, spec)] = None
        if name in made:
            source = rows.frame[str(made[name].get("column"))]
            labels[name][not_numbers(source, made[name])] = None

    return labels


def content_columns(
    bundle: Bundle, rows: EvaluationRows, options: dict
) -> list[str]:
    """
    中身が同じ行かを比べる列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    rows: EvaluationRows
        ファイルに書かれた順の表
    options: dict
        読み込みの設定

    Returns
    ----------
    names: list[str]
        目的変数と, 目的変数を作る元の列と, 条件から作った列を除いた列.
        次の問題で目的変数の作り方が変わっても, 学習に使った行の記録は
        目的変数を除いて比べるため
    """
    specs = derived_specs(options)
    apart = {*bundle.targets, *(str(spec.get("name")) for spec in specs)}
    apart |= {str(spec.get("column")) for spec in specs
              if str(spec.get("name")) in bundle.targets}
    names = [name for name in rows.frame.columns if name not in apart]

    return names


def loose_key(value: Any) -> Optional[str]:
    """
    書き方だけが違う値を, 同じ名前にする関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    key: Optional[str]
        全角と半角, 大文字と小文字, 空白の数, 数の書き方 (001 と 1.0) を
        そろえた文字 (空の値は None)
    """
    if is_blank(value):
        return None
    text = unicodedata.normalize("NFKC", group_key(value)).casefold()
    text = " ".join(text.split())
    key = number_name(text) or text

    return key


def same_rows(
    bundle: Bundle, table: ReadTable, options: dict
) -> list[np.ndarray]:
    """
    必ず同じ側に入れる行の番号を, 決まりごとに返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    table: ReadTable
        読んだ表
    options: dict
        読み込みの設定

    Returns
    ----------
    codes: list[np.ndarray]
        決まりごとの, 行の番号 (同じ番号の行は同じ側に入れる). 分割の
        まとまりがあれば, その番号が先頭
    """
    # 読んだ値で同じ行と, 日付や数の書き方をそろえると同じ行
    rows = table.rows
    names = content_columns(bundle, rows, options)
    plain = plain_rows(rows, names)
    keys = [row_digests(rows.frame, names), row_digests(plain, names)]

    # 文は, 書き方の違いと, 前処理をかけると同じになる文も同じとみなす
    if table.data.kind == "text":
        words = rows.words(table.data.roles["text"])
        keys.append([loose_key(value) for value in words])
    if "items" in table.inputs:
        keys.append([item_digest(item) for item in table.inputs["items"]])

    # 同じ人や同じ店. 前処理で表記をそろえてから分けた場合があるので, 書き方
    # の違いは同じまとまりとみなす. 空の値は 1 つのまとまり
    column = group_name(bundle)
    if column is not None:
        keys.insert(0, [loose_key(value)
                        for value in plain_rows(rows, [column])[column]])
    codes = [
        pd.factorize(np.array([*key, None], dtype=object)[:-1],
                     use_na_sentinel=False)[0]
        for key in keys
    ]

    return codes


def kept_whole(held: np.ndarray, codes: list[np.ndarray]) -> np.ndarray:
    """
    同じ側に入れる行の一部だけが選ばれていれば, その行を全て外す関数

    Parameters
    ----------
    held: np.ndarray
        行ごとの, 評価に選んだか
    codes: list[np.ndarray]
        same_rows の結果

    Returns
    ----------
    kept: np.ndarray
        行ごとの, 評価に残るか
    """
    # 同じ中身の行を外すとまとまりが欠けることがあるので, 変わらなくなる
    # まで繰り返す
    kept = held.copy()
    while True:
        before = int(kept.sum())
        for numbers in codes:
            lost = np.bincount(numbers, weights=~kept) > 0
            kept &= ~lost[numbers]
        if int(kept.sum()) == before:
            return kept


def held_rows(
    bundle: Bundle, table: ReadTable, options: dict,
    labels: dict[str, np.ndarray]
) -> np.ndarray:
    """
    評価に使う行を選ぶ関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    table: ReadTable
        読んだ表
    options: dict
        読み込みの設定
    labels: dict[str, np.ndarray]
        written_labels の結果

    Returns
    ----------
    held: np.ndarray
        行ごとの, 評価に使うか

    Raises
    ----------
    NotSetAside
        評価に使う行か, 残りの行が無い場合
    """
    # 学習にも検証にも使わず, 正解のある行
    free = ~table.learned
    if not free.any():
        raise NotSetAside(ALL_USED)
    labeled = labeled_rows(bundle, table.rows)
    for values in labels.values():
        labeled &= np.array([value is not None for value in values],
                            dtype=bool)

    # 前処理で除かれるなどして予測できない行は, 比べる件に数えられないので
    # 残りの行に入れる. まとまりの中にあれば, まとまりごと評価に入れる
    codes = same_rows(bundle, table, options)
    usable = free & labeled & table.ready
    grouped = group_name(bundle) is not None
    useful = np.bincount(codes[0], weights=usable)[codes[0]] > 0 if (
        grouped
    ) else usable
    held = kept_whole(free & labeled & useful, codes)
    if not held.any():
        why = "正解が無い、予測できない、残りの行と同じ中身" + (
            "や同じまとまりがある" if grouped else "がある"
        )
        raise NotSetAside(
            f"学習にも検証にも使っていない行は {int(free.sum()):,} 行あり"
            f"ますが、どれも{why}のどれかに当たるので、評価に使えません。"
        )
    if held.all():
        raise NotSetAside(NO_REST)

    return held


def as_csv(
    table: ReadTable, options: dict, path: Path
) -> tuple[ReadTable, dict]:
    """
    CSV でない表を CSV に書き, 値が変わらないことを確かめる関数

    Parameters
    ----------
    table: ReadTable
        読んだ表
    options: dict
        読み込みの設定
    path: Path
        CSV を書く場所

    Returns
    ----------
    written: tuple[ReadTable, dict]
        CSV を読んだ表 (行ごとの状態は元の表のまま) と, その読み込みの設定

    Raises
    ----------
    NotSetAside
        CSV に書くと値が変わる列がある場合
    """
    # 元の形式だけの設定 (シートなど) は外す
    names = [name for name in table.rows.frame.columns
             if name not in derived_names(options)]
    table.rows.frame[names].to_csv(path, index=False, encoding="utf-8")
    changed = {
        **{key: None for key in options}, "header": "infer",
        **{key: options[key] for key in KEPT_OPTIONS if key in options},
        "encoding": "utf-8", "sep": ","
    }
    rows = table_rows(path, changed)

    # 「NA」のような文字は空の値として読まれる. 001 のような文字は, 書いて
    # ある文字が残るので変わらない
    before = EvaluationRows(pd.DataFrame({
        name: shortest(column) if is_narrow(column) else column
        for name, column in table.rows.frame[names].items()
    }), "行")
    lost = [
        name for name in names
        if name not in rows.frame.columns
        or row_digests(plain_rows(before, [name]), [name])
        != row_digests(plain_rows(rows, [name]), [name])
    ]
    if lost:
        raise NotSetAside(
            f"この表には、CSV に書くと値が変わる列 ({'、'.join(lost[:3])}) が"
            "あるので、評価に使う行を取り分けられません。"
        )
    data = Data(kind=table.data.kind, frame=rows.frame, source={
        "loader": "csv", "encoding": "utf-8", "sep": ","
    })
    written = ReadTable(rows, data, table.inputs, table.ready, table.learned)

    return written, changed


def side_files(
    path: Path, table: ReadTable, options: dict, held: np.ndarray,
    labels: dict[str, np.ndarray]
) -> dict[str, tuple[bytes, dict]]:
    """
    2 つに分けた CSV の中身と, それぞれの読み込みの設定を作る関数

    Parameters
    ----------
    path: Path
        元の CSV
    table: ReadTable
        読んだ表
    options: dict
        読み込みの設定
    held: np.ndarray
        行ごとの, 評価に使うか
    labels: dict[str, np.ndarray]
        written_labels の結果

    Returns
    ----------
    files: dict[str, tuple[bytes, dict]]
        evaluation と rest の, ファイルの中身と読み込みの設定

    Raises
    ----------
    NotSetAside
        行を書いてある文字のまま取り出せない場合
    """
    # 一部の行だけでは文字コードと区切り文字の判定が変わりうるので, 元の
    # ファイルで決まったものを設定に書く
    source = table.data.source
    fixed = {**options, "encoding": source["encoding"], "sep": source["sep"]}
    made = derived_names(options)
    names = [name for name in table.rows.frame.columns if name not in made]
    try:
        rows = read_rows(path.read_bytes(), source["encoding"],
                         source["sep"], options)
        if table.rows.texts.empty or len(rows.rows) != len(held) or (
            options.get("columns") is None and rows.width != len(names)
        ):
            raise ValueError("読んだ表と行か列の数が違います。")
        evaluation, changed = labeled_file(
            rows, held, labels, names, made, fixed
        )
    except (csv.Error, TypeError, ValueError) as error:
        raise NotSetAside(NOT_PLAIN) from error
    rest = joined(
        rows, [row for row, chosen in zip(rows.rows, held) if not chosen],
        rows.header
    )
    files = {"evaluation": (evaluation, changed), "rest": (rest, fixed)}

    return files


def labeled_file(
    rows: CsvRows, held: np.ndarray, labels: dict[str, np.ndarray],
    names: list[str], made: list[str], options: dict
) -> tuple[bytes, dict]:
    """
    評価の行の CSV の中身と, 読み込みの設定を作る関数

    Parameters
    ----------
    rows: CsvRows
        元の CSV の行
    held: np.ndarray
        行ごとの, 評価に使うか
    labels: dict[str, np.ndarray]
        written_labels の結果
    names: list[str]
        ファイルにある列の名前 (使う列の順)
    made: list[str]
        読み込みの設定で作る列の名前
    options: dict
        読み込みの設定

    Returns
    ----------
    file: tuple[bytes, dict]
        中身と読み込みの設定. 条件から作る目的変数は, 分けた後の値の列を
        後ろに足し, 設定から作り方を外す

    Raises
    ----------
    ValueError
        正解を元の文字コードや区切り文字で書けない場合
    """
    # 正解の列の位置 (ファイルに無い列は後ろに足す)
    added = [name for name in labels if name in made]
    positions = options.get("columns") or range(rows.width)
    places = {
        name: rows.width + added.index(name) if name in added
        else int(positions[names.index(name)]) for name in labels
    }
    header = rows.header
    for name in added:
        if header is not None:
            header = with_cell(rows, header, places[name], name)
    chosen = []
    for row in np.flatnonzero(held):
        record = rows.rows[row]
        for name, values in labels.items():
            record = with_cell(rows, record, places[name], values[row])
        chosen.append(record)
    raw = joined(rows, chosen, header)
    if not added:
        return raw, options

    # 作り方が残っていると, もうある列と同じ名前になって読めない
    changed = added_options(rows, options, names, added)
    changed["derive"] = [
        spec for spec in derived_specs(options)
        if str(spec.get("name")) not in added
    ] or None

    return raw, changed


def check_file(
    path: Path, options: dict, table: ReadTable, picked: np.ndarray,
    apart: Sequence[str]
) -> None:
    """
    書いた CSV を読み直し, 元の表と同じ文字が並んでいるかを確かめる関数

    Parameters
    ----------
    path: Path
        書いた CSV
    options: dict
        その読み込みの設定
    table: ReadTable
        元の表
    picked: np.ndarray
        書いた行の, 元の表での位置
    apart: Sequence[str]
        書き換えたか足した列の名前

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        書かれている文字が違う場合
    """
    rows = table_rows(path, options)
    names = [name for name in table.rows.texts.columns if name not in apart]
    before = table.rows.texts[names].iloc[picked].reset_index(drop=True)
    if not set(names) <= set(rows.texts.columns) or (
        len(rows.texts) != len(before)
    ):
        raise NotSetAside(NOT_PLAIN)
    after = rows.texts[names]
    same = (before == after) | (before.isna() & after.isna())
    if not bool(same.to_numpy().all()):
        raise NotSetAside(NOT_PLAIN)


def check_evaluation(
    bundle: Bundle, path: Path, options: dict, table: ReadTable,
    picked: np.ndarray, labels: dict[str, np.ndarray]
) -> None:
    """
    評価の行の CSV を推論パッケージで測ると, 元の表と同じ予測になり, 学習に
    使った行が混ざらないことを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    path: Path
        評価の行の CSV
    options: dict
        その読み込みの設定
    table: ReadTable
        元の表
    picked: np.ndarray
        評価の行の, 元の表での位置
    labels: dict[str, np.ndarray]
        written_labels の結果

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        予測に使う値か正解が変わる場合と, 学習に使った行がある場合
    """
    # 一部の行だけを読むと, 文字の列が数の列として読まれることがある
    again = read_table(bundle, path, options)
    if again.learned.any():
        raise NotSetAside(UNSURE)
    if not np.array_equal(again.ready, table.ready[picked]) or any(
        not np.array_equal(again.inputs[name], array[picked],
                           equal_nan=array.dtype.kind == "f")
        for name, array in table.inputs.items()
    ):
        raise NotSetAside(CHANGED)
    for name, values in labels.items():
        written = again.rows.written(name)
        classes = class_names(bundle) if bundle.form == "class" else (
            list(dict.fromkeys(values[picked]))
        )
        if matched_names(written, classes).tolist() != (
            values[picked].tolist()
        ):
            raise NotSetAside(CHANGED)


def set_aside_rows(
    bundle: Union[str, Path, Bundle], path: Union[str, Path],
    directory: Union[str, Path], options: Optional[dict] = None
) -> dict:
    """
    問題のデータを, 評価に使う行と, 次の問題に渡す残りの行に分けて, 2 つの
    CSV に書く関数

    次の問題のモデルを残りの行だけで学習すれば, 前のモデルと次のモデルを,
    どちらも学習に使っていない同じ行で比べられる

    Parameters
    ----------
    bundle: Union[str, Path, Bundle]
        前の問題の推論パッケージかそのディレクトリ
    path: Union[str, Path]
        問題の元のデータ (表のファイル)
    directory: Union[str, Path]
        2 つの CSV を書くディレクトリ (新しく作る)
    options: Optional[dict] = None
        問題のデータの読み込みの設定 (推論パッケージの設定に上書きする)

    Returns
    ----------
    result: dict
        取り分けられなければ, evaluation と rest は None
        - evaluation: 評価に使う行の path (CSV の場所), rows (行の数),
          options (measure_bundle や measure_answers に渡す読み込みの設定).
          推論パッケージが学習にも検証にも使わなかった行のうち, 正解があり,
          予測できる行. 残りの行と同じ中身の行は含まない. まとまりで分けた
          推論パッケージなら, まとまりごと入る
        - rest: 残りの行の path, rows, options. 元の値のまま
        - reason: 取り分けられない理由の文 (取り分けたら None)

        行は, 書いてある文字のまま元の順に並ぶ. ただし評価に使う行の正解の
        列は, 目的変数を条件で分けるなどしてクラスの名前を変えて学習した
        なら, 変えた後の名前で書く. CSV でない表は, CSV に書いても値が変わら
        ない場合だけ取り分ける

    Raises
    ----------
    FileExistsError
        ディレクトリが既にある場合
    ValueError
        データが無いか読めない場合と, 推論パッケージの使う列が無い場合
    """
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    path = Path(path).expanduser()
    if not path.exists():
        raise ValueError(f"{path} がありません。")
    final = Path(directory).expanduser().resolve()
    if final.exists():
        raise FileExistsError(f"{final} は既にあります。")

    # 途中の失敗で書きかけを残さないように, 別の名前で書いてから移す
    writing = final.with_name(f".{final.name}.writing")
    if writing.exists():
        shutil.rmtree(writing)
    result: dict = {"evaluation": None, "rest": None, "reason": None}
    try:
        check_bundle(bundle, path)
        writing.mkdir(parents=True)
        found = write_sides(bundle, path, writing, options or {})
        writing.rename(final)
    except NotSetAside as error:
        result["reason"] = str(error)
        return result
    finally:
        shutil.rmtree(writing, ignore_errors=True)
    for name, side in found.items():
        result[name] = {"path": str(final / f"{name}.csv"), **side}

    return result


def write_sides(
    bundle: Bundle, path: Path, directory: Path, options: dict
) -> dict[str, dict]:
    """
    行を選び, 2 つの CSV を書いて確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    path: Path
        問題の元のデータ
    directory: Path
        書くディレクトリ
    options: dict
        問題のデータの読み込みの設定

    Returns
    ----------
    sides: dict[str, dict]
        evaluation と rest の, rows と options

    Raises
    ----------
    NotSetAside
        取り分けられない場合
    ValueError
        データを読めない場合と, 推論パッケージの使う列が無い場合
    """
    # 元の表と, 評価に使う行
    recorded = bundle.dataset.info.get("source") or {}
    merged = plain_options({**(recorded.get("options") or {}), **options})
    table = read_table(bundle, path, merged)
    missing = [name for name in (*bundle.targets, group_name(bundle))
               if name is not None and name not in table.rows.frame.columns]
    if missing:
        raise ValueError(
            f"{path.name} に、学習のときにあった列 ({'、'.join(missing)}) が"
            "ありません。この推論パッケージの学習に使ったデータを選んで"
            "ください。"
        )
    labels = written_labels(bundle, table.rows, merged)
    held = held_rows(bundle, table, merged, labels)

    # CSV でない表は, 先に全体を CSV にする
    plain = directory / "table.csv"
    if table.data.source["loader"] != "csv":
        table, merged = as_csv(table, merged, plain)
        path = plain
    files = side_files(path, table, merged, held, labels)
    plain.unlink(missing_ok=True)

    # 書いた CSV を読み直して確かめる
    sides = {}
    for name, (raw, changed) in files.items():
        target = directory / f"{name}.csv"
        target.write_bytes(raw)
        picked = np.flatnonzero(held if name == "evaluation" else ~held)
        apart = list(labels) if name == "evaluation" else []
        check_file(target, changed, table, picked, apart)
        sides[name] = {"rows": len(picked), "options": changed}
    check_evaluation(
        bundle, directory / "evaluation.csv", files["evaluation"][1], table,
        np.flatnonzero(held), labels
    )

    return sides
