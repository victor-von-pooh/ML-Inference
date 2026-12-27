"""
問題のデータから, 次のモデルとも比べられる評価の行を取り分ける

次の問題にデータを丸ごと渡すと, 前のモデルのテスト用だった行を次のモデルが
学習に使ってしまい, 2 つのモデルを同じ行で比べられなくなる. 前のモデルが
学習にも検証にも使わなかった行を評価に取っておき, 残りの行だけを次の問題に
渡せるように, 2 つの CSV に分ける
"""
import csv
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from ml_eda import Data, row_digests

from ml_inference.bundle import Bundle, load_bundle
from ml_inference.class_labels import (
    class_names, compared_values, label_names, learned_labels, matched_names,
    rewriting_steps, value_kind
)
from ml_inference.csv_rows import (
    CsvRows, added_options, joined, read_rows, with_cell
)
from ml_inference.evaluation import (
    EvaluationRows, exact_rows, named_frame, plain_rows, table_rows
)
from ml_inference.learned import (
    item_digest, material_rows, read_learned, read_learned_columns
)
from ml_inference.learned_types import is_narrow, learned_marks, shortest
from ml_inference.measure import (
    file_places, measurable_metrics, timed_source
)
from ml_inference.predict import TABLE_KINDS, load_source, read_inputs
from ml_inference.row_links import (
    DEDUPLICATE, deduplicated_codes, key_codes, linked_rows, loose_codes,
    loose_key, near_rows, repeated_rows
)
from ml_inference.shaped import SHAPE_OPS
from ml_inference.truth import INPUT_MARK, is_blank
from ml_inference.written import (
    as_words, derived_names, derived_specs, is_number
)

# 表の 1 つのファイルを読む読み込みの名前
TABLE_FILES = ("csv", "json", "parquet", "excel", "npy")

# 時刻の順で行を分ける分割
TIME_SPLITS = ("time", "group_time")

# 同じまとまりの行を同じ側に入れる分割 (他の分割に書いてある列は使わない)
GROUP_SPLITS = ("group", "stratified_group")

# 他の行の値を使う前処理の手順. 行を抜き出すと, 前の行が別の行になる
ROW_ORDER_OPS = ("lag", "lead", *SHAPE_OPS)

# CSV に書き直した表でも使う読み込みの設定 (列の役割と, 文字のまま読む列と, 条
# 件から作る列)
KEPT_OPTIONS = ("time_column", "text_column", "kind", "as_written", "derive")

# 取り分けた 2 つの側 (結果の辞書の鍵と, ファイルの名前の終わり)
SIDES = ("evaluation", "rest")

# ファイルの名前の長さの上限 (多くのファイルシステムに共通のバイト数)
MAX_NAME_BYTES = 255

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
WITH_PHOTOS = (
    "この推論パッケージは、表の列に書いた場所の写真も使います。取り分けた行は"
    "別のフォルダに書くので、書いてある場所では写真を読めなくなります。そのため、"
    "評価に使う行は取り分けられません。"
)
NO_ROWS = (
    "このデータには行が 1 つも無いので、評価に使う行を取り分けられません。"
)
EDITED = (
    "学習に使ったときからデータの中身が変わっているので、学習に使った行を"
    "見分けられません。評価に使う行を取り分けるには、学習に使ったときのままの"
    "データを選んでください。"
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
NOT_PLAIN = (
    "この表のファイルからは、書いてある文字のまま行を取り出せないので、評価に"
    "使う行を取り分けられません。"
)
UNSTEPPED = (
    "重複した行を落とす前の前処理をかけられない行があり、学習に使った行と重複"
    "する行を見分けられないので、評価に使う行を取り分けられません。"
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
    # 同じデータの表 (行はファイルの順. 列の名前は文字)
    values: pd.DataFrame
    # 出どころごとの, 前処理をかけた後の配列 (行はファイルの順)
    inputs: dict
    # ファイルの順に並べたときの, data の行の位置
    order: np.ndarray
    # 行ごとの, 予測できるか
    ready: np.ndarray
    # 行ごとの, 学習か検証に使ったか
    learned: np.ndarray
    # 学習か検証に使った件を, 全て見分けられたか
    sure: bool
    # 学習か検証に使った件の記録のうち, 表に見つからないものの数
    missing: int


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


def dropped_rows(bundle: Bundle, table: ReadTable) -> np.ndarray:
    """
    学習のときに前処理が重複として落とした行を返す関数

    会員ごとに最初の 1 行だけを残す前処理では, 2 行目からは学習のときの
    テスト用に入らない. 評価に入れると, 1 人を何件にも数えてしまう

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    table: ReadTable
        読んだ表

    Returns
    ----------
    dropped: np.ndarray
        行ごとの真偽値

    Raises
    ----------
    NotSetAside
        重複した行を落とす前の前処理をかけられない場合
    """
    # 目的変数の値の無い行は, 重複を落とす前に除かれているので, 会員の最初の
    # 行に正解が無ければ 2 行目が残る (行を残すかは読んだ順で決まるので,
    # ファイルの順には最後に戻す)
    dropped = np.zeros(len(table.order), dtype=bool)
    steps = bundle.dataset.recipe.get("steps", [])
    if all(spec["op"] != DEDUPLICATE for spec in steps):
        return dropped
    frame = named_frame(table.data.frame)
    known = np.all([
        [not is_blank(value) for value in frame[name]]
        for name in bundle.targets
    ], axis=0)
    try:
        dropped[repeated_rows(frame[known], steps)] = True
    except ValueError as error:
        raise NotSetAside(UNSTEPPED) from error

    dropped = dropped[table.order]

    return dropped


def row_places(data: Data, rows: EvaluationRows) -> np.ndarray:
    """
    読んだデータの行ごとに, ファイルの何行目かを返す関数

    Parameters
    ----------
    data: Data
        推論パッケージの読み込みで読んだデータ
    rows: EvaluationRows
        ファイルに書かれた順の表

    Returns
    ----------
    places: np.ndarray
        行の位置 (0 から)

    Raises
    ----------
    NotSetAside
        行の対応が分からない場合
    """
    try:
        places = file_places(data, rows.frame)
    except ValueError as error:
        raise NotSetAside(NOT_PLAIN) from error

    return places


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
        1 つの表ではない場合, 表の列に書いた場所から写真も読む場合と,
        学習に使った行の記録と比べられない場合
    ValueError
        読めない場合
    """
    if any(item["kind"] == "image"
           for item in bundle.added_materials.values()):
        raise NotSetAside(WITH_PHOTOS)
    data = load_source(bundle, path, options)
    if data.source.get("loader") not in TABLE_FILES or (
        data.kind not in (*TABLE_KINDS, "text")
    ):
        raise NotSetAside(NOT_TABLE)
    if data.frame.empty:
        raise NotSetAside(NO_ROWS)
    rows = table_rows(path, options, data)

    # 学習の後に行を足した表は, 同じ日が増えて時系列と読まれなくなることが
    # ある. 測るときと同じ関数で, 学習のときと同じ時刻の順にする
    data, places = timed_source(
        bundle, data, row_places(data, rows), options
    )
    texts = rows.texts.reindex(places).reset_index(drop=True)

    # 学習に使った行 (照らす関数は, 予測の表の学習に使った分割の列を見る)
    inputs, reasons, splits = read_inputs(
        bundle, as_words(bundle, data, texts)
    )
    if splits is None:
        absent = [name for name in (
            read_learned_columns(bundle.dataset.path) or []
        ) if name not in data.frame.columns]
        raise NotSetAside(
            f"このデータには、学習のときにあった列 ({'、'.join(absent[:3])}) "
            "が無いので、学習に使った行を見分けられません。評価に使う行を取り"
            "分けるには、学習に使ったときのままのデータを選んでください。"
            if absent else NO_RECORD
        )
    seen = {f"learned{INPUT_MARK}": "", "learned": splits}
    recorded = bundle.dataset.info.get("source") or {}
    marks, sure, unseen = learned_marks(
        bundle, data, pd.DataFrame(seen), texts,
        data.source["loader"] == recorded.get("loader")
    )
    missing = len(unseen)
    if "items" in inputs:
        known = read_learned(bundle.dataset.path) or {}
        missing = len(set().union(*known.values()) - {
            item_digest(item)
            for item in material_rows(bundle.dataset.info, inputs)
        })

    # 時刻の順に読んだ行を, ファイルの順に戻す
    order = np.argsort(places)
    table = ReadTable(
        rows, data, named_frame(data.frame.iloc[order]),
        {name: array[order] for name, array in inputs.items()},
        order,
        np.array([not reason for reason in reasons], dtype=bool)[order],
        marks[order], sure, missing
    )

    return table


def uses_other_rows(bundle: Bundle) -> bool:
    """
    前後の行の値も使って予測する推論パッケージかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    found: bool
        行を抜き出すと予測が変わりうるか
    """
    found = any(spec["op"] in ROW_ORDER_OPS
                for spec in bundle.dataset.recipe.get("steps", []))

    return found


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
    if uses_other_rows(bundle):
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


def target_columns(bundle: Bundle, options: dict) -> list[str]:
    """
    目的変数と, 目的変数を作る元の列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    options: dict
        読み込みの設定

    Returns
    ----------
    names: list[str]
        列の名前. 次の問題で目的変数の作り方が変わっても, 学習に使った行の
        記録は目的変数を除いて比べるので, 同じ行かを比べるときは除く
    """
    names = [*bundle.targets, *(
        str(spec.get("column")) for spec in derived_specs(options)
        if str(spec.get("name")) in bundle.targets
    )]

    return names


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
        target_columns と, 条件から作った列を除いた列
    """
    apart = {*target_columns(bundle, options), *derived_names(options)}
    names = [name for name in rows.frame.columns if name not in apart]

    return names


def repeated_codes(
    bundle: Bundle, table: ReadTable, options: dict
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    前処理が重複とみなす行に同じ番号を付け, 重複を落とす手順ごとに返す関数

    番号の列を外してから比べる前処理などで落とした行は, 学習に使った記録が
    無いので, 元の行の比べ方だけでは評価に入ってしまう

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
    codes: tuple[list[np.ndarray], list[np.ndarray]]
        deduplicated_codes の結果 (欠損や条件の手順で先に落ちた行を, どの
        行とも違う番号にしたものと, 同じ会員の行などと同じ番号にしたもの)

    Raises
    ----------
    NotSetAside
        重複した行を落とす前の前処理をかけられない場合
    """
    try:
        codes = deduplicated_codes(
            table.values, bundle.dataset.recipe.get("steps", []),
            bundle.targets, target_columns(bundle, options)
        )
    except ValueError as error:
        raise NotSetAside(UNSTEPPED) from error

    return codes


def same_rows(
    bundle: Bundle, table: ReadTable, options: dict
) -> list[np.ndarray]:
    """
    中身かまとまりが同じ行の番号を, 決まりごとに返す関数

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
        決まりごとの, 行の番号
    """
    # 日付, 数, 文字の書き方をそろえると同じ行
    rows = table.rows
    names = content_columns(bundle, rows, options)
    codes = [loose_codes(exact_rows(rows, names), names)]

    # 文は, 書き方の違いと, 前処理をかけると同じになる文も同じとみなす
    if table.data.kind == "text":
        words = rows.words(table.data.roles["text"])
        codes.append(key_codes([loose_key(value) for value in words]))
    if "items" in table.inputs:
        codes.append(key_codes([
            item_digest(item)
            for item in material_rows(bundle.dataset.info, table.inputs)
        ]))

    # 同じ人や同じ店. 前処理で表記をそろえてから分けた場合があるので, 書き方
    # の違いは同じまとまりとみなす. 空の値は 1 つのまとまり
    column = group_name(bundle)
    if column is not None:
        codes.append(loose_codes(exact_rows(rows, [column]), [column]))

    return codes


def counted_rows(
    bundle: Bundle, table: ReadTable, labels: dict[str, np.ndarray],
    dropped: np.ndarray
) -> np.ndarray:
    """
    評価に入れたときに, 1 件として測る行を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    table: ReadTable
        読んだ表
    labels: dict[str, np.ndarray]
        written_labels の結果
    dropped: np.ndarray
        dropped_rows の結果

    Returns
    ----------
    counted: np.ndarray
        行ごとの, 正解があり, 予測でき, 重複として落とした行でないか
    """
    counted = labeled_rows(bundle, table.rows) & table.ready & ~dropped
    for values in labels.values():
        counted &= np.array([value is not None for value in values],
                            dtype=bool)

    return counted


def side_places(
    bundle: Bundle, table: ReadTable, options: dict, counted: np.ndarray
) -> dict[str, np.ndarray]:
    """
    評価に使う行と, 次の問題に渡す残りの行を選ぶ関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    table: ReadTable
        読んだ表
    options: dict
        読み込みの設定
    counted: np.ndarray
        counted_rows の結果

    Returns
    ----------
    places: dict[str, np.ndarray]
        evaluation と rest の, 行の位置 (元の順. どちらにも入れない行もある)

    Raises
    ----------
    NotSetAside
        評価に使う行が無い場合と, 重複した行を落とす前の前処理をかけられない
        場合
    """
    free = ~table.learned
    if not free.any():
        raise NotSetAside(ALL_USED)

    # 学習にも検証にも使わず, 測れる行を, つながる行ごと評価に入れる. つな
    # がる行に測れない行があっても, 測るときに外れるだけなので一緒に入れる
    # (最新の月の正解がまだ無いまとまりを残りに入れると, 評価の行が無くなっ
    # てしまう. 前の行の値を使う次のモデルのためにも, まとまりの行は揃えて
    # おく). 学習に使った行とつながる行と, 測れる行とつながらない行は残りに
    # 入れる
    repeats, wide = repeated_codes(bundle, table, options)
    codes = [*same_rows(bundle, table, options), *repeats]
    held = linked_rows(free & counted, codes) & ~linked_rows(~free, codes)
    if not held.any():
        same = "同じ中身" if group_name(bundle) is None else (
            "同じ中身や同じまとまり"
        )
        raise NotSetAside(
            f"学習にも検証にも使っていない行は {int(free.sum()):,} 行あり"
            "ますが、評価に使える行がありません。正解が無いか、予測できない"
            f"か、{same}の行が残りの側にあるためです。"
        )

    # 重複の中では, 測る行だけを評価に入れる. 落とした行も入れると, 学習の
    # ときは 1 件だった会員を何件にも数えてしまう (重複を落としてから lag を
    # 作る次のモデルでは, 予測に使う行も読む順で変わる). 外した行を残りに
    # 入れると, 評価の会員の行で次のモデルが学習してしまうので, どちらにも
    # 入れない
    spare = np.zeros(len(held), dtype=bool)
    for numbers in repeats:
        spare |= ~counted & (np.bincount(numbers) > 1)[numbers]

    # 欠損や条件の手順で先に落ちた行も, 評価で測る会員の行なら残りに入れ
    # ない. 次のモデルがその手順を外すと, 評価の会員の行で学習してしまう.
    # 評価の行を選んだ後に外すのは, 選ぶときにつなぐと, 落ちた行のまとまりが
    # 学習に使われているだけで, 測れる行まで評価から外れるため
    near = near_rows(held & counted, wide)
    places = {"evaluation": np.flatnonzero(held & ~spare),
              "rest": np.flatnonzero(~held & ~near)}

    return places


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
        CSV を読んだ表 (values と行ごとの状態は元の表のまま) と, その
        読み込みの設定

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
    written = replace(table, rows=rows, data=data)

    return written, changed


def written_rows(path: Path, table: ReadTable, options: dict) -> CsvRows:
    """
    読んだ表と同じ CSV の行を, 書いてある文字のまま読む関数

    Parameters
    ----------
    path: Path
        CSV
    table: ReadTable
        読んだ表
    options: dict
        読み込みの設定

    Returns
    ----------
    rows: CsvRows
        表と同じ数で, 同じ順の行

    Raises
    ----------
    NotSetAside
        行を書いてある文字のまま取り出せない場合
    """
    source = table.data.source
    count = len(table.rows.frame.columns) - len(derived_names(options))
    try:
        rows = read_rows(path.read_bytes(), source["encoding"],
                         source["sep"], options)
        if table.rows.texts.empty or len(rows.rows) != len(table.order) or (
            options.get("columns") is None and rows.width != count
        ):
            raise ValueError("読んだ表と行か列の数が違います。")
    except (csv.Error, TypeError, ValueError) as error:
        raise NotSetAside(NOT_PLAIN) from error

    return rows


def side_files(
    path: Path, table: ReadTable, options: dict,
    places: dict[str, np.ndarray], labels: dict[str, np.ndarray]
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
    places: dict[str, np.ndarray]
        side_places の結果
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
    rows = written_rows(path, table, options)
    try:
        evaluation, changed = labeled_file(
            rows, places["evaluation"], labels, names, made, fixed
        )
    except (csv.Error, TypeError, ValueError) as error:
        raise NotSetAside(NOT_PLAIN) from error
    rest = joined(rows, [rows.rows[place] for place in places["rest"]],
                  rows.header)
    files = {"evaluation": (evaluation, changed), "rest": (rest, fixed)}

    return files


def labeled_file(
    rows: CsvRows, picked: np.ndarray, labels: dict[str, np.ndarray],
    names: list[str], made: list[str], options: dict
) -> tuple[bytes, dict]:
    """
    評価の行の CSV の中身と, 読み込みの設定を作る関数

    Parameters
    ----------
    rows: CsvRows
        元の CSV の行
    picked: np.ndarray
        評価の行の位置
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
    for row in picked:
        record = rows.rows[row]
        for name, values in labels.items():
            record = with_cell(rows, record, places[name], values[row] or "")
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
) -> EvaluationRows:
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
    rows: EvaluationRows
        読み直した表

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

    return rows


def word_columns(frame: pd.DataFrame) -> list[str]:
    """
    文字として読まれた列の名前を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表

    Returns
    ----------
    names: list[str]
        数, 真偽値, 日時の型でなく, 値のある列の名前
    """
    names = [
        name for name in frame.columns if frame[name].notna().any()
        and not is_number(frame[name])
        and not pd.api.types.is_bool_dtype(frame[name])
        and not pd.api.types.is_datetime64_any_dtype(frame[name])
    ]

    return names


def changed_words(
    table: ReadTable, places: dict[str, np.ndarray], rest: pd.DataFrame,
    evaluation: pd.DataFrame, labels: dict[str, np.ndarray]
) -> list[str]:
    """
    文字の列のうち, 取り分けた CSV を読むと値か種類が変わるものを返す関数

    CSV には列の型が無いので, 文字の 001 は数の 1 になる. 前のモデルが使わ
    ない列も, 次のモデルは使うかもしれない. 10001 のように, 数として読んでも
    文字に直せば元と同じ値は, 両方の側で数になるなら変わらないとみなす

    Parameters
    ----------
    table: ReadTable
        元の表
    places: dict[str, np.ndarray]
        side_places の結果
    rest: pd.DataFrame
        読み直した残りの行
    evaluation: pd.DataFrame
        読み直した評価の行
    labels: dict[str, np.ndarray]
        written_labels の結果

    Returns
    ----------
    changed: list[str]
        列の名前
    """
    words = {"rest": word_columns(rest),
             "evaluation": word_columns(evaluation)}
    changed = []
    for name in word_columns(table.values):
        before = table.values[name]
        if name not in labels and not np.array_equal(
            label_names(before.iloc[places["evaluation"]]),
            label_names(evaluation[name])
        ):
            changed.append(name)
            continue

        # 「不明」の行だけが評価に入ると, 残りは数の列になり, 次のモデルが
        # その列を数として学習すると評価の行を予測できない. 値の残っていない
        # 列は, 学習に使えないので見ない
        if name in words["rest"] or rest[name].isna().all():
            continue
        if name in words["evaluation"] or not np.array_equal(
            label_names(before.iloc[places["rest"]]), label_names(rest[name])
        ):
            changed.append(name)

    return changed


def check_sides(
    bundle: Bundle, table: ReadTable, places: dict[str, np.ndarray],
    counted: np.ndarray, rest: pd.DataFrame, again: ReadTable,
    labels: dict[str, np.ndarray]
) -> None:
    """
    書いた 2 つの CSV を読み直すと, 元の表と同じ値, 同じ予測, 同じ正解に
    なり, 評価に学習の行が混ざらないことを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    table: ReadTable
        元の表
    places: dict[str, np.ndarray]
        side_places の結果
    counted: np.ndarray
        counted_rows の結果
    rest: pd.DataFrame
        読み直した残りの行
    again: ReadTable
        読み直した評価の行
    labels: dict[str, np.ndarray]
        written_labels の結果

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        値, 予測に使う値, 正解のどれかが変わる場合と, 評価に学習に使った行が
        ある場合
    """
    if again.learned.any():
        raise NotSetAside(UNSURE)
    lost = changed_words(table, places, rest, again.values, labels)
    if lost:
        raise NotSetAside(
            f"文字として読まれていた列 ({'、'.join(lost[:3])}) が、取り分けた "
            "CSV では数や日付として読まれるので、評価に使う行を取り分けられ"
            "ません。"
        )

    # 一部の行だけを読むと, 文字の列が数の列として読まれることがある (測らな
    # い行の値は, 結果に関わらないので見ない)
    picked = places["evaluation"]
    kept = counted[picked]
    same = bool(again.ready[kept].all()) and all(
        np.array_equal(again.inputs[name][kept], array[picked][kept],
                       equal_nan=array.dtype.kind == "f")
        for name, array in table.inputs.items()
    )
    for name, values in labels.items():
        written = again.rows.written(name)
        classes = class_names(bundle) if bundle.form == "class" else [
            value for value in dict.fromkeys(values[picked])
            if value is not None
        ]
        same &= matched_names(written, classes).tolist() == (
            values[picked].tolist()
        )
    if not same:
        raise NotSetAside(CHANGED)


def side_names(path: Path) -> dict[str, str]:
    """
    取り分けた 2 つの CSV の名前を, 元のファイルの名前から決める関数

    Parameters
    ----------
    path: Path
        問題の元のデータ (churn.csv や churn.xlsx)

    Returns
    ----------
    names: dict[str, str]
        evaluation と rest の, ファイルの名前 (churn_evaluation.csv と
        churn_rest.csv). 長すぎて書けなければ, 元の名前の終わりを縮める.
        churn_rest.csv からもう一度取り分けても, _rest は重ねない
    """
    # 2 つを見比べられるように, 縮めた元の名前は同じにする
    ends = {side: f"_{side}.csv" for side in SIDES}
    room = MAX_NAME_BYTES - max(map(len, ends.values()))
    stem = path.stem.removesuffix("_rest") or path.stem
    start = os.fsencode(stem)[:room].decode("utf-8", errors="ignore")
    names = {side: f"{start}{end}" for side, end in ends.items()}

    return names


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
        2 つの CSV を書くディレクトリ (新しく作る). CSV の名前は, 元の
        ファイルの名前の後ろに _evaluation と _rest を付けたもの
    options: Optional[dict] = None
        問題のデータの読み込みの設定 (推論パッケージの設定に上書きする)

    Returns
    ----------
    result: dict
        取り分けられなければ, evaluation と rest は None
        - evaluation: 評価に使う行の path (CSV の場所), rows (行の数),
          options (measure_bundle や measure_answers に渡す読み込みの設定).
          推論パッケージが学習にも検証にも使わなかった行のうち, 正解があり,
          予測できる行. 残りの行と同じ中身の行 (書き方だけが違う行と, 前処理
          が重複とみなす行も) は含まない. まとまりで分けた推論パッケージ
          ならまとまりごと入るので, 正解の無い行や予測できない行も rows に
          数える (測ると left_out の unlabeled と failed になる)
        - rest: 残りの行の path, rows, options. 元の値のまま
        - excluded: どちらにも入れなかった行の数. 評価に使う会員の 2 行目
          など, 前処理が重複として落とす行と, 評価に使う会員の行のうち, 欠損
          や条件の手順で先に落ちた行 (会員の番号が空の行は, 同じ会員か分から
          ないので残りに入れる). 評価に入れると, 1 人を何件にも数えることに
          なり, 残りに入れると, 評価の会員の行で次のモデルが学習してしまう.
          evaluation と rest の rows に足すと, 元のデータの行の数になる
          (取り分けられなければ 0)
        - reason: 取り分けられない理由の文 (取り分けたら None)

        行は, 書いてある文字のまま元の順に並ぶ. ただし目的変数を条件で分ける
        などしてクラスの名前を変えて学習したなら, 評価に使う行の正解の列だけ
        は, 変えた後の名前で書く (数と比べる条件に「不明」など, クラスを
        決められない値は空)

        CSV でない表は, CSV に書いても値が変わらない場合だけ取り分ける.
        文字の列が数として読まれるようになるのは, 10001 のように文字に戻す
        と元と同じ値で, 2 つの CSV のどちらでも数になる場合だけ認める

    Raises
    ----------
    FileExistsError
        ディレクトリが既にある場合
    ValueError
        データが無いか読めない場合, 推論パッケージの使う列が無い場合, 重複を
        除く手順があり, ML-EDA が古くて別の行の値で予測する場合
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
    result: dict = {"evaluation": None, "rest": None, "excluded": 0,
                    "reason": None}
    try:
        check_bundle(bundle, path)
        writing.mkdir(parents=True)
        sides, excluded = write_sides(bundle, path, writing, options or {})
        writing.rename(final)
    except NotSetAside as error:
        result["reason"] = str(error)
        return result
    finally:
        shutil.rmtree(writing, ignore_errors=True)
    for name, side in sides.items():
        result[name] = {**side, "path": str(final / side["path"])}
    result["excluded"] = excluded

    return result


def write_sides(
    bundle: Bundle, path: Path, directory: Path, options: dict
) -> tuple[dict[str, dict], int]:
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
    written: tuple[dict[str, dict], int]
        evaluation と rest の, path (ファイルの名前), rows, options と, どちら
        にも入れなかった行の数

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
    if not table.sure:
        raise NotSetAside(UNSURE)
    if table.missing:
        raise NotSetAside(EDITED)
    labels = written_labels(bundle, table.rows, merged)
    counted = counted_rows(bundle, table, labels, dropped_rows(bundle, table))
    places = side_places(bundle, table, merged, counted)

    # CSV でない表は, 先に全体を CSV にする
    names = side_names(path)
    plain = directory / "table.csv"
    if table.data.source["loader"] != "csv":
        table, merged = as_csv(table, merged, plain)
        path = plain
    files = side_files(path, table, merged, places, labels)
    plain.unlink(missing_ok=True)

    # 書いた CSV を読み直して確かめる
    sides = {}
    for name, (raw, changed) in files.items():
        target = directory / names[name]
        target.write_bytes(raw)
        rows = check_file(target, changed, table, places[name],
                          labels if name == "evaluation" else ())
        sides[name] = {"path": names[name], "rows": len(places[name]),
                       "options": changed}
    again = read_table(bundle, directory / names["evaluation"],
                       files["evaluation"][1])

    # (rows は残りの側. 時刻の順に読む設定でも, 行をファイルの順に戻す)
    rest = load_source(bundle, directory / names["rest"], files["rest"][1])
    order = np.argsort(row_places(rest, rows))
    rest_frame = named_frame(rest.frame.iloc[order])
    check_sides(bundle, table, places, counted, rest_frame, again, labels)
    excluded = len(table.order) - sum(map(len, places.values()))

    return sides, excluded
