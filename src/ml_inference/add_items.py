"""
取り分けた評価の表に, 後から集めた行を足す

評価の行が少ないと, 2 つのモデルの差がはっきりしない. 新しく集めた行を足すとき
は, 比べるモデルのどれか 1 つでも学習に使った行を入れてはいけない. 元の行の指紋
だけで見分けると, 日付の書き方だけが違う行や, 同じ人の別の行を見落とす. そこで,
モデルの学習に渡したデータ (取り分けた残り), 今の評価, 足すデータを 1 つの表に
つないで読み, 書き方をそろえてから照らす. 今の評価のファイルは変えず, 今の行の
後ろに足した行を並べた新しいファイルを書く (行の位置が件の識別子なので, 今の行
の識別子は変わらない)
"""
import contextlib
import csv
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ml_inference.bundle import Bundle, load_bundle
from ml_inference.class_labels import (
    class_names, label_names, matched_names, number_name, rewriting_steps
)
from ml_inference.csv_rows import CsvRows, quoted
from ml_inference.evaluation import (
    YEAR_FIRST, EvaluationRows, exact_rows, is_dated, rounded, table_data,
    table_rows, time_name
)
from ml_inference.learned import read_learned_columns
from ml_inference.row_links import linked_rows, loose_codes, near_rows
from ml_inference.set_aside import (
    KEPT_OPTIONS, NO_ROWS, NOT_PLAIN, NOT_TABLE, TABLE_FILES, UNSURE,
    WITH_PHOTOS, NotSetAside, ReadTable, as_csv, check_bundle, csv_options,
    dropped_rows, group_name, item_codes, labeled_rows, plain_options,
    read_table, repeated_codes, target_columns, written_labels, written_rows
)
from ml_inference.side_rules import MAX_NAME_BYTES, not_numbers
from ml_inference.truth import is_blank
from ml_inference.widen import (
    file_columns, own_options, read_evaluation, unmarked_table
)
from ml_inference.written import (
    derived_names, derived_specs, is_number, read_times
)

# 足さなかった理由 (結果の辞書の鍵. 1 つの行に 2 つ以上当てはまれば, 先のもの
# に数える)
LEFT_OUT = ("learned", "rest", "grouped", "repeated", "undecided",
            "unlabeled", "failed")

# もう評価にあるか, 学習の側にあるので, 足す候補にならない理由
KNOWN = ("learned", "rest", "grouped", "repeated")

# 書いた CSV の名前の終わり
ENDING = "_added"

# 真偽値の文字 (小文字にしたもの)
BOOLEANS = ("true", "false")

# 理由の文に例として出す値の長さの上限
SHOWN = 20

# 行を足せない理由の文の終わり (取り分けの理由の終わりと置き換える)
SET_ASIDE_END = re.compile(r"(評価に使う行[をは])?取り分けられません。$")
END = "評価に行を足せません。"

# 行を足せない理由の文
NO_FOLDERS = (
    "評価に後から足せるのは、まだ表の行だけです。画像や音声のフォルダと、画像と"
    "領域の組には足せません。"
)
NO_RECORD = (
    "学習に使った行の記録が無い推論パッケージがあり、足す行が学習に使われていない"
    f"と確かめられないので、{END}"
)
EDITED = (
    "学習に渡したデータが、学習のときから変わっています。学習のときのままのデータ"
    "を選んでください。"
)
HELD = (
    "今の評価に、比べるモデルが学習に使った行があります。評価に使う行を取り分け"
    "直してください。"
)
NO_ADDED = f"足すデータに行が 1 つも無いので、{END}"
NOTHING = (
    "足せる行がありません。どの行も、学習に渡したデータか今の評価にもうあるか、"
    "学習に渡したデータに同じ人や物の行があります。"
)
UNUSABLE = (
    "足せる行がありません。学習に渡したデータにも今の評価にも無い行は {:,} 行"
    "ありますが、正解か、予測に使う値か、人や物の番号が無いので足せません。"
)
BIASED = (
    "足す行の半分より多くを外したので、残りが偏っているおそれがあります。正解の"
    "列と、予測に使う列の値を確かめてください。"
)
UNWRITTEN = (
    "今の評価のファイルの区切り文字では書けない値が足すデータにあるので、"
    f"{END}"
)
CHANGED = "行を足すと、今の評価の行が違う値として読まれる{}ので、" + END


@dataclass
class Model:
    # 比べるモデルの推論パッケージ
    bundle: Bundle
    # その学習に渡したデータ
    path: Path
    # その読み込みの設定
    options: dict


@dataclass
class AddedRows:
    # 今の評価のファイルにある列の順の, 足すデータに書いてある文字
    cells: pd.DataFrame
    # 小数で読まれて, 番号の下の桁が落ちたかもしれない列の名前
    blurred: list[str]
    # 今の評価に無いので使わない列の名前
    unused: list[str]


@dataclass
class JoinedTable:
    # 学習に渡したデータ, 今の評価, 足すデータの順につないだ表
    table: ReadTable
    # その読み込みの設定
    options: dict
    # 学習に渡したデータの行ごとの, 学習か検証に使ったか
    learned: np.ndarray
    # 学習に渡したデータにもある列の名前
    shared: list[str]
    # 桁が落ちたかもしれない列の名前
    blurred: list[str]
    # 日付の列の名前から, 書き方をそろえた値
    dates: dict[str, pd.Series]


@dataclass
class Findings:
    # 足さない理由から, 足すデータの行ごとの真偽値
    marks: dict[str, np.ndarray]
    # クラスを予測するモデルの, 目的変数の名前から行ごとの正解の名前
    labels: dict[str, np.ndarray]
    # 目的変数の名前から, 今の評価とモデルの答えにあるクラス
    classes: dict[str, set]
    # 足すデータの中で中身が同じ行の番号 (決まりごと)
    codes: list[np.ndarray]
    # 足す前の評価を, モデルで読んだ表
    before: ReadTable
    # 足すデータの行の, モデルに渡す値
    inputs: dict[str, np.ndarray]


def named_list(names: Sequence[str]) -> str:
    """
    文に出す名前の並びを, 初めの 3 つまでつなぐ関数

    Parameters
    ----------
    names: Sequence[str]
        名前の並び

    Returns
    ----------
    text: str
        「、」でつないだ名前
    """
    text = "、".join(map(str, names[:3]))

    return text


def as_texts(
    table: ReadTable, options: dict, path: Path
) -> tuple[ReadTable, dict, list[str]]:
    """
    読んだ表を, 書いてある文字の分かる表にする関数

    Parameters
    ----------
    table: ReadTable
        読んだ表
    options: dict
        読み込みの設定
    path: Path
        CSV でない表を CSV に書き直す場所

    Returns
    ----------
    found: tuple[ReadTable, dict, list[str]]
        CSV を読んだ表, その読み込みの設定, 番号の下の桁が落ちたかもしれない
        列の名前

    Raises
    ----------
    NotSetAside
        書いてある文字のまま行を取り出せない場合
    """
    # 書いてある文字の分からない表では, 桁の落ちた番号を元に戻せない
    blurred: list[str] = []
    if table.data.source["loader"] != "csv":
        frame = table.rows.frame
        blurred = [name for name in frame.columns
                   if rounded(frame[name]).any()]
        table, options = as_csv(table, options, path)
    if table.rows.texts.empty:
        raise NotSetAside(NOT_PLAIN)

    return table, options, blurred


def check_lacking(names: Sequence[str], rows: EvaluationRows) -> None:
    """
    今の評価にある列が, 足すデータに全てあるかを確かめる関数

    Parameters
    ----------
    names: Sequence[str]
        今の評価のファイルにある列の名前
    rows: EvaluationRows
        足すデータ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        無い列がある場合
    """
    lacking = [name for name in names if name not in rows.frame.columns]
    if lacking:
        raise ValueError(
            f"足すデータに、今の評価にある列 ({named_list(lacking)}) がありま"
            "せん。列の名前をそろえてください。"
        )


def read_added(
    path: Path, options: dict, names: Sequence[str], work: Path
) -> AddedRows:
    """
    足すデータを読み, 今の評価の列に合わせる関数

    Parameters
    ----------
    path: Path
        足すデータ
    options: dict
        読み込みの設定
    names: Sequence[str]
        今の評価のファイルにある列の名前
    work: Path
        途中の表を書くディレクトリ

    Returns
    ----------
    added: AddedRows
        列を名前で合わせた, 書いてある文字

    Raises
    ----------
    NotSetAside
        1 つの表でない場合, 行が無い場合と, 書いてある文字のまま取り出せない
        場合
    ValueError
        読めない場合と, 今の評価にある列が無い場合
    """
    try:
        data = table_data(path, options)
        rows = table_rows(path, options, data)
    except ValueError:
        # 列が無いために設定のとおりに読めないなら, その列を先に知らせる
        plain = {key: value for key, value in options.items()
                 if key not in KEPT_OPTIONS}
        made = derived_names(options)
        with contextlib.suppress(NotSetAside):
            check_lacking([name for name in names if name not in made],
                          table_rows(path, plain))
        raise
    if data.source.get("loader") not in TABLE_FILES:
        raise NotSetAside(NOT_TABLE)
    if data.frame.empty:
        raise NotSetAside(NO_ADDED)
    check_lacking(names, rows)
    table, options, blurred = as_texts(
        unmarked_table(rows, data), options, work / "added.csv"
    )

    # 条件から作った目的変数は, 今の評価では後ろに足した列になっている
    frame, texts = table.rows.frame, table.rows.texts
    made = {str(spec.get("name")): spec for spec in derived_specs(options)}
    cells = {}
    for name in names:
        if name in texts.columns:
            cells[name] = texts[name]
            continue
        values = label_names(frame[name])
        source = frame[str(made[name].get("column"))]
        values[not_numbers(source, made[name])] = None
        cells[name] = pd.Series(values, dtype=object)
    unused = [name for name in texts.columns if name not in names]
    added = AddedRows(pd.DataFrame(cells), blurred, unused)

    return added


def read_trained(
    model: Model, work: Path
) -> tuple[ReadTable, list[str]]:
    """
    モデルの学習に渡したデータを読み, 学習に使った行を全て見分ける関数

    Parameters
    ----------
    model: Model
        比べるモデル
    work: Path
        途中の表を書くディレクトリ

    Returns
    ----------
    found: tuple[ReadTable, list[str]]
        書いてある文字の分かる表と, 桁が落ちたかもしれない列の名前

    Raises
    ----------
    NotSetAside
        学習に使った行を 1 つでも見分けられない場合
    ValueError
        読めない場合
    """
    try:
        table = read_table(model.bundle, model.path, model.options)
    except NotSetAside as error:
        if str(error) in (NOT_TABLE, NO_ROWS, NOT_PLAIN, WITH_PHOTOS):
            raise
        # 記録があるのに照らせないのは, 学習のときの列が無い場合
        known = read_learned_columns(model.bundle.dataset.path)
        raise NotSetAside(NO_RECORD if known is None else EDITED) from error
    if table.missing:
        raise NotSetAside(EDITED)
    if not table.sure:
        raise NotSetAside(UNSURE)
    trained, _, blurred = as_texts(table, model.options, work / "trained.csv")

    return trained, blurred


def check_needed(
    model: Model, evaluation: EvaluationRows, trained: EvaluationRows,
    keys: Sequence[str]
) -> None:
    """
    モデルの学習に使った列と, まとまりの列が, 今の評価にあるかを確かめる関数

    Parameters
    ----------
    model: Model
        比べるモデル
    evaluation: EvaluationRows
        今の評価
    trained: EvaluationRows
        モデルの学習に渡したデータ
    keys: Sequence[str]
        同じ人や物を表す列の名前

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        無い列がある場合
    """
    bundle = model.bundle
    needed = [
        *(read_learned_columns(bundle.dataset.path) or []), *bundle.targets,
        group_name(bundle), bundle.dataset.info.get("text_column")
    ]
    lacking = [name for name in dict.fromkeys(needed)
               if name and name not in evaluation.frame.columns]
    if lacking:
        raise ValueError(
            f"モデルの学習に使ったデータにある列 ({named_list(lacking)}) が、"
            "今の評価にありません。列を足す前の評価に行を足してから、列の値を"
            "入れてください。"
        )
    lacking = [name for name in keys if name not in evaluation.frame.columns
               or name not in trained.frame.columns]
    if lacking:
        raise ValueError(
            f"同じ人や物を表す列 ({named_list(lacking)}) が、学習に渡したデータ"
            "か今の評価にありません。"
        )


def write_joined(
    model: Model, tables: Sequence[pd.DataFrame], path: Path
) -> dict:
    """
    学習に渡したデータ, 今の評価, 足すデータを 1 つの CSV につないで書く関数

    Parameters
    ----------
    model: Model
        比べるモデル
    tables: Sequence[pd.DataFrame]
        つなぐ順の, 書いてある文字の表 (2 つ目が今の評価. 列は最後の表に
        合わせる)
    path: Path
        書く場所

    Returns
    ----------
    options: dict
        読み込みの設定
    """
    bundle, options = model.bundle, csv_options(model.options)
    names = [name for name in tables[-1].columns
             if name not in derived_names(options)]
    parts = [table.reindex(columns=names) for table in tables]

    # 前処理で名前を変えたクラスは, 今の評価では変えた後の名前になっている.
    # 元の値と混ぜると列の型が変わるので, 学習に渡したデータの値で埋める
    # (今の評価の正解は, 行を照らすときには使わない)
    if bundle.form == "class" and rewriting_steps(bundle):
        for name in set(bundle.targets) & set(names):
            known = parts[0][name].dropna()
            parts[1][name] = known.iloc[0] if len(known) else None
    joined = pd.concat(parts, ignore_index=True)

    # 改行や引用符を含む値も, 1 行のまま読めるように全て囲む
    joined.to_csv(path, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)

    # 列の名前の行を書いたので, 位置で選んだ列も名前で選ぶ
    if derived_specs(options):
        options["derive"] = [{**spec, "column": str(spec.get("column"))}
                             for spec in derived_specs(options)]

    return options


def date_shape(text: str) -> str:
    """
    日付の書き方の形を返す関数

    Parameters
    ----------
    text: str
        日付の文字

    Returns
    ----------
    shape: str
        年から書いた日付は全て同じ形. ほかは, 4 桁の数を Y, 他の数を 9, 月の
        名前などを a にした文字 (月と日の順は, 形だけでは決まらない)
    """
    if YEAR_FIRST.match(text):
        return "Y"
    shape = re.sub(r"[^\W\d_]+", "a", text.strip())
    shape = re.sub(r"\d+", lambda found: (
        "Y" if len(found.group()) == 4 else "9"
    ), shape)

    return shape


def unreadable(name: str, value: Any, what: str) -> ValueError:
    """
    列に読めない値があることを知らせる例外を作る関数

    Parameters
    ----------
    name: str
        列の名前
    value: Any
        読めない値
    what: str
        読もうとした種類の名前

    Returns
    ----------
    error: ValueError
        例外
    """
    error = ValueError(
        f"列「{name}」に、{what}として読めない値 (例: {str(value)[:SHOWN]}) が"
        "あります。直してから足してください。"
    )

    return error


def read_dates(
    name: str, column: pd.Series, known: pd.Series, fresh: pd.Series
) -> pd.Series:
    """
    日付の列の書き方をそろえ, 足す行の日付を取り違えずに読めるかを確かめる
    関数

    Parameters
    ----------
    name: str
        列の名前
    column: pd.Series
        つないだ表の列
    known: pd.Series
        学習に渡したデータと今の評価に書いてある文字 (空の値は除く)
    fresh: pd.Series
        足す行だけに書いてある文字 (空の値は除く)

    Returns
    ----------
    dates: pd.Series
        書き方をそろえた列

    Raises
    ----------
    ValueError
        日付として読めない値がある場合と, 日付の書き方が違う場合
    """
    times = read_times(column)
    lost = fresh[times[fresh.index].isna()]
    if len(lost):
        raise unreadable(name, lost.iloc[0], "日付")

    # 1/5/2025 は 1 月 5 日とも 5 月 1 日とも読めるので, 書き方の違う日付から
    # は同じ日かを決められない
    shapes = {date_shape(text) for text in known.unique()}
    odd = [text for text in fresh.unique() if date_shape(text) not in shapes]
    if odd:
        raise ValueError(
            f"列「{name}」の日付の書き方 (例: {odd[0][:SHOWN]}) が、学習に渡した"
            "データや今の評価と違うので、同じ日付かを決められません。書き方を"
            "そろえてから足してください。"
        )
    dates = pd.Series([
        value if pd.isna(time) else time_name(time)
        for value, time in zip(column, times)
    ], dtype=object)

    return dates


def check_cells(
    rows: EvaluationRows, tables: Sequence[EvaluationRows],
    names: Sequence[str]
) -> dict[str, pd.Series]:
    """
    足す行の数, 真偽値, 日付が, つないだ表でも同じ種類の値として読めるかを
    確かめる関数

    読めない値を黙って空の値にすると, 学習に使った行と同じ行を見落とす

    Parameters
    ----------
    rows: EvaluationRows
        つないだ表
    tables: Sequence[EvaluationRows]
        学習に渡したデータと今の評価
    names: Sequence[str]
        確かめる列の名前

    Returns
    ----------
    dates: dict[str, pd.Series]
        日付の列の名前から, 書き方をそろえた列

    Raises
    ----------
    ValueError
        読めない値がある場合
    """
    count = sum(len(table.frame) for table in tables)
    dates = {}
    for name in names:
        texts, column = rows.texts[name], rows.frame[name]
        known, more = texts[:count].dropna(), texts[count:].dropna()
        if known.empty or more.empty:
            continue
        fresh = more[~more.isin(set(known))]

        # 数の列 (「不明」があると, 列の全てが文字になる. ¥1,200 のように単位
        # の付いた数が混ざると, どちらかの書き方の値が空の値として読まれる)
        before = pd.concat([
            table.frame[name] if name in table.frame.columns
            else pd.Series(np.nan, index=table.frame.index)
            for table in tables
        ], ignore_index=True)
        if is_number(before):
            numbers = column if is_number(column) else (
                pd.to_numeric(texts, errors="coerce")
            )
            lost = fresh[numbers[fresh.index].isna()]
            if len(lost) or not is_number(column) or (
                numbers[:count].isna() & before.notna()
            ).any():
                raise unreadable(name, [*lost, *more][0], "数")
            continue
        if set(known.str.lower()) <= set(BOOLEANS):
            lost = fresh[~fresh.str.lower().isin(BOOLEANS)]
            if len(lost):
                raise unreadable(name, lost.iloc[0], "真偽値")
            continue
        if is_dated(column[:count]):
            dates[name] = read_dates(name, column, known, fresh)

    return dates


def join_tables(
    model: Model, evaluation: EvaluationRows, added: AddedRows,
    keys: Sequence[str], work: Path
) -> JoinedTable:
    """
    学習に渡したデータ, 今の評価, 足すデータを 1 つの表につないで読む関数

    別々に読むと, 同じ値が片方では文字, 片方では数になることがあり, 同じ行かを
    比べられない

    Parameters
    ----------
    model: Model
        比べるモデル
    evaluation: EvaluationRows
        今の評価
    added: AddedRows
        足すデータ
    keys: Sequence[str]
        同じ人や物を表す列の名前
    work: Path
        途中の表を書くディレクトリ

    Returns
    ----------
    joined: JoinedTable
        つないだ表

    Raises
    ----------
    NotSetAside
        学習に使った行を見分けられない場合
    ValueError
        読めない値がある場合と, 要る列が無い場合
    """
    trained, blurred = read_trained(model, work)
    check_needed(model, evaluation, trained.rows, keys)
    path = work / "joined.csv"
    options = write_joined(
        model, [trained.rows.texts, evaluation.texts, added.cells], path
    )

    # モデルで読む前に, 足すデータの値を列の名前を付けて確かめる (正解の列は,
    # 読めない値を正解の無い行として数える)
    rows = table_rows(path, {**options, "derive": None})
    if rows.texts.empty or len(rows.frame) != (
        len(trained.order) + len(evaluation.frame) + len(added.cells)
    ):
        raise NotSetAside(NOT_PLAIN)
    dates = check_cells(rows, [trained.rows, evaluation], [
        name for name in rows.frame.columns
        if name not in model.bundle.targets
    ])
    joined = JoinedTable(
        read_table(model.bundle, path, options), options, trained.learned,
        [name for name in rows.frame.columns
         if name in trained.rows.frame.columns],
        [*blurred, *added.blurred], dates
    )

    return joined


def row_codes(joined: JoinedTable, names: Sequence[str]) -> np.ndarray:
    """
    選んだ列の値が, 書き方の違いを除いて同じ行に, 同じ番号を付ける関数

    Parameters
    ----------
    joined: JoinedTable
        つないだ表
    names: Sequence[str]
        比べる列の名前

    Returns
    ----------
    codes: np.ndarray
        行ごとの番号
    """
    frame = exact_rows(joined.table.rows, names)
    for name in names:
        if name in joined.dates:
            frame[name] = joined.dates[name]
    codes = loose_codes(frame, names)

    return codes


def key_marks(
    joined: JoinedTable, names: Sequence[str]
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    同じ人や物の行に同じ番号を付け, 誰の行かが分からない行も返す関数

    Parameters
    ----------
    joined: JoinedTable
        つないだ表
    names: Sequence[str]
        同じ人や物を表す列の名前

    Returns
    ----------
    found: tuple[list[np.ndarray], np.ndarray]
        列ごとの行の番号 (値が空の行は, どの行とも違う番号) と, どれかの列の
        値が空の行
    """
    count = len(joined.table.order)
    codes, unknown = [], np.zeros(count, dtype=bool)
    for name in names:
        blank = np.array([
            is_blank(value) for value in joined.table.rows.frame[name]
        ], dtype=bool)
        numbers = row_codes(joined, [name])
        numbers[blank] = count + np.flatnonzero(blank)
        codes.append(numbers)
        unknown |= blank

    return codes, unknown


def answer_names(
    model: Model, joined: JoinedTable, evaluation: EvaluationRows, start: int
) -> tuple[dict[str, np.ndarray], dict[str, set]]:
    """
    足す行の正解を, 今の評価に書くクラスの名前にする関数

    Parameters
    ----------
    model: Model
        比べるモデル
    joined: JoinedTable
        つないだ表
    evaluation: EvaluationRows
        今の評価
    start: int
        つないだ表の, 足す行の始まりの位置

    Returns
    ----------
    found: tuple[dict[str, np.ndarray], dict[str, set]]
        目的変数の名前から, 足す行ごとの正解の名前 (決められない行は None) と,
        今の評価とモデルの答えにあるクラス (クラスを予測しなければ空の辞書)

    Raises
    ----------
    ValueError
        正解のクラスを見分けられない場合
    """
    bundle, rows = model.bundle, joined.table.rows
    labels: dict[str, np.ndarray] = {}
    classes: dict[str, set] = {}
    if bundle.form != "class":
        return labels, classes
    known = class_names(bundle)
    written = written_labels(bundle, rows, joined.options)
    for name in bundle.targets:
        values = pd.Series(written[name]) if name in written else (
            rows.written(name)
        )
        labels[name] = matched_names(values[start:], known)
        classes[name] = {*known, *matched_names(
            evaluation.written(name), known
        )} - {None}

    return labels, classes


def compare_rows(
    model: Model, evaluation: ReadTable, joined: JoinedTable,
    before: ReadTable, apart: set[str], keys: Sequence[str]
) -> Findings:
    """
    足すデータの行を, 1 つのモデルの学習に渡したデータと今の評価に照らす関数

    Parameters
    ----------
    model: Model
        比べるモデル
    evaluation: ReadTable
        今の評価
    joined: JoinedTable
        つないだ表
    before: ReadTable
        今の評価を, モデルで読んだ表
    apart: set[str]
        同じ行かを比べない列の名前 (比べる全てのモデルの, 目的変数とその元の
        列)
    keys: Sequence[str]
        同じ人や物を表す列の名前

    Returns
    ----------
    findings: Findings
        足すデータの行ごとの結果

    Raises
    ----------
    NotSetAside
        今の評価に学習に使った行がある場合と, 重複した行を落とす前の前処理を
        かけられない場合
    ValueError
        正解のクラスを見分けられない場合
    """
    bundle, table, options = model.bundle, joined.table, joined.options
    first = len(joined.learned)
    start = first + len(evaluation.order)
    place = np.arange(len(table.order))
    trained, held = place < first, (place >= first) & (place < start)
    learned = table.learned.copy()
    learned[:first] |= joined.learned

    # 中身が同じ行. 学習に渡したデータとは, 両方にある列だけで比べる
    names = [name for name in table.rows.frame.columns
             if name not in {*apart, *derived_names(options)}]
    whole = row_codes(joined, names)
    shared = [name for name in names if name in joined.shared]
    others = item_codes(bundle, table)
    contents = [whole if shared == names else row_codes(joined, shared),
                *others]
    used = near_rows(learned, contents)
    if before.learned.any() or used[held].any():
        raise NotSetAside(HELD)

    # 同じ人や物の行と, 前処理が重複とみなす行. 同じ中身の行からまとまりへと
    # つながる行も, 学習に使った行と分けて置けない
    group = group_name(bundle)
    links, unknown = key_marks(joined, [
        *keys, *([group] if group is not None and group not in keys else [])
    ])
    repeats, wide = repeated_codes(bundle, table, options)
    sided = trained | learned
    marks = {
        "learned": used, "rest": near_rows(sided, contents),
        "grouped": linked_rows(sided, [*contents, *links, *repeats])
        | near_rows(sided, wide),
        "repeated": near_rows(held, [whole, *others, *repeats, *wide])
        | dropped_rows(bundle, table),
        "undecided": unknown, "failed": ~table.ready
    }

    # 桁の落ちた番号は, 別の番号と同じ値になっているかもしれない
    for name in set(joined.blurred) & set(names):
        marks["undecided"] = marks["undecided"] | rounded(
            table.rows.frame[name]
        )
    labels, classes = answer_names(model, joined, evaluation.rows, start)
    marks = {name: rows[start:] for name, rows in marks.items()}
    marks["unlabeled"] = ~labeled_rows(bundle, table.rows)[start:]
    for values in labels.values():
        marks["unlabeled"] |= np.array([value is None for value in values],
                                       dtype=bool)
    findings = Findings(
        marks, labels, classes, [codes[start:] for codes in (whole, *others)],
        before, {name: array[start:] for name, array in table.inputs.items()}
    )

    return findings


def compare_model(
    model: Model, evaluation: ReadTable, path: Path, options: dict,
    added: AddedRows, apart: set[str], keys: Sequence[str]
) -> Findings:
    """
    1 つのモデルについて表をつなぎ, 足すデータの行を照らす関数

    Parameters
    ----------
    model: Model
        比べるモデル
    evaluation: ReadTable
        今の評価
    path: Path
        今の評価の CSV
    options: dict
        その読み込みの設定
    added: AddedRows
        足すデータ
    apart: set[str]
        同じ行かを比べない列の名前
    keys: Sequence[str]
        同じ人や物を表す列の名前

    Returns
    ----------
    findings: Findings
        compare_rows の結果

    Raises
    ----------
    NotSetAside
        足す行が学習に使われていないと言い切れない場合
    ValueError
        読めない値がある場合と, 要る列が無い場合
    """
    check_bundle(model.bundle, model.path)
    with tempfile.TemporaryDirectory() as work:
        joined = join_tables(model, evaluation.rows, added, keys, Path(work))
    before = read_table(model.bundle, path,
                        merged_options(model.bundle, options))
    findings = compare_rows(model, evaluation, joined, before, apart, keys)

    return findings


def merged_options(bundle: Bundle, options: dict) -> dict:
    """
    渡された読み込みの設定を, 学習のときの設定に上書きする関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    options: dict
        渡された読み込みの設定

    Returns
    ----------
    merged: dict
        モデルで読むときの設定 (measure_bundle と同じ)
    """
    recorded = bundle.dataset.info.get("source") or {}
    merged = plain_options({**(recorded.get("options") or {}), **options})

    return merged


def differing_labels(found: Sequence[Findings], count: int) -> np.ndarray:
    """
    正解のクラスの名前が, モデルによって違う行を返す関数

    Parameters
    ----------
    found: Sequence[Findings]
        モデルごとの結果
    count: int
        足すデータの行の数

    Returns
    ----------
    differing: np.ndarray
        行ごとの真偽値 (どれかのモデルで決められない行は含まない)
    """
    seen: dict[str, np.ndarray] = {}
    differing = np.zeros(count, dtype=bool)
    for findings in found:
        for name, values in findings.labels.items():
            keys = np.empty(count, dtype=object)
            keys[:] = [None if value is None else number_name(value) or value
                       for value in values]
            first = seen.setdefault(name, keys)
            differing |= np.array([
                None not in pair and pair[0] != pair[1]
                for pair in zip(first, keys)
            ], dtype=bool)

    return differing


def check_classes(found: Sequence[Findings], rows: np.ndarray) -> None:
    """
    足す行の正解に, 今の評価にもモデルにも無いクラスが無いかを確かめる関数

    書き方の違うクラスを黙って外すと, 1 つのクラスがまるごと抜けて評価が偏る.
    足すと, 全て外れとして数えられる

    Parameters
    ----------
    found: Sequence[Findings]
        モデルごとの結果
    rows: np.ndarray
        行ごとの, 足す候補か

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        知らないクラスがある場合
    """
    known: dict[str, set] = {}
    for findings in found:
        for name, classes in findings.classes.items():
            known.setdefault(name, set()).update(classes)
    for findings in found:
        for name, values in findings.labels.items():
            strange = [value for value in dict.fromkeys(values[rows])
                       if value is not None and value not in known[name]]
            if strange:
                raise ValueError(
                    f"今の評価にもモデルにも無いクラス ({named_list(strange)})"
                    " が、足すデータの正解にあります。書き方をそろえてください。"
                )


def chosen_rows(
    found: Sequence[Findings], count: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    足す行を選び, 足さない行を理由ごとに返す関数

    Parameters
    ----------
    found: Sequence[Findings]
        モデルごとの結果
    count: int
        足すデータの行の数

    Returns
    ----------
    chosen: tuple[np.ndarray, dict[str, np.ndarray]]
        行ごとの足すかと, LEFT_OUT の理由から行ごとの真偽値 (1 つの行は 1 つ
        の理由だけに数える)

    Raises
    ----------
    ValueError
        正解に知らないクラスがある場合
    """
    # どれか 1 つのモデルに当てはまれば外す
    marks = {name: np.any([findings.marks[name] for findings in found],
                          axis=0) for name in LEFT_OUT}
    marks["undecided"] |= differing_labels(found, count)
    known = np.any([marks[name] for name in KNOWN], axis=0)
    check_classes(found, ~known)

    # 足すデータの中で中身が同じ行は, 足せる行のうち初めの 1 つだけを足す
    kept = ~np.any(list(marks.values()), axis=0)
    codes = [numbers for findings in found for numbers in findings.codes]
    for numbers in codes:
        places = np.flatnonzero(kept)
        kept[places[pd.Series(numbers[places]).duplicated()]] = False
    marks["repeated"] |= near_rows(kept, codes) & ~kept

    counted = kept.copy()
    left_out = {}
    for name in LEFT_OUT:
        left_out[name] = marks[name] & ~counted
        counted |= left_out[name]

    return kept, left_out


def refused_reason(
    kept: np.ndarray, left_out: dict[str, np.ndarray]
) -> Optional[str]:
    """
    選んだ行を足さない理由の文を返す関数

    Parameters
    ----------
    kept: np.ndarray
        行ごとの, 足すか
    left_out: dict[str, np.ndarray]
        chosen_rows の結果

    Returns
    ----------
    reason: Optional[str]
        文 (足してよければ None)
    """
    # もう評価にある行と学習の側の行を除いた候補のうち, 外した行の割合を見る
    lost = sum(int(rows.sum()) for name, rows in left_out.items()
               if name not in KNOWN)
    count = int(kept.sum())
    reason = None
    if not count:
        reason = UNUSABLE.format(lost) if lost else NOTHING
    elif lost > count:
        reason = BIASED

    return reason


def line_end(rows: CsvRows) -> str:
    """
    CSV の行の終わりの文字を返す関数

    Parameters
    ----------
    rows: CsvRows
        CSV の行

    Returns
    ----------
    end: str
        初めの行の終わりの文字 (1 行だけで終わりの文字が無ければ改行)
    """
    first = rows.header or rows.rows[0]
    found = re.search(r"(\r\n|\r|\n)\Z", first.raw.decode(rows.encoding))
    end = "\n" if found is None else found.group()

    return end


def longer_file(
    path: Path, evaluation: ReadTable, options: dict, cells: pd.DataFrame
) -> tuple[bytes, dict]:
    """
    今の評価の CSV の後ろに, 足す行を書いた中身を作る関数

    Parameters
    ----------
    path: Path
        今の評価の CSV
    evaluation: ReadTable
        今の評価
    options: dict
        その読み込みの設定
    cells: pd.DataFrame
        足す行の文字 (列は今の評価のファイルにある列)

    Returns
    ----------
    file: tuple[bytes, dict]
        中身と読み込みの設定. 今の評価の行はバイト列のまま. 足す行に, 今の
        評価の文字コードで書けない文字があれば, 文字を変えずに全体を UTF-8
        にする

    Raises
    ----------
    NotSetAside
        今の評価の区切り文字で書けない場合
    """
    rows = written_rows(path, evaluation, options)
    source = evaluation.data.source
    fixed = {**options, "encoding": source["encoding"], "sep": source["sep"]}

    # 使う列を選ぶ設定なら, 使わない列は空にする
    places = options.get("columns") or range(len(cells.columns))
    lines = []
    for values in cells.astype(object).where(cells.notna(), "").to_numpy():
        line = [""] * rows.width
        for at, value in zip(places, values):
            line[int(at)] = value
        lines.append(line)
    try:
        text = "".join(
            rows.sep.join(quoted(value, rows.sep) for value in line)
            + line_end(rows) for line in lines
        )
    except ValueError as error:
        raise NotSetAside(UNWRITTEN) from error

    raw = path.read_bytes()
    if not raw.endswith((b"\n", b"\r")):
        text = line_end(rows) + text
    try:
        raw += text.encode(rows.encoding)
    except UnicodeEncodeError:
        raw = (raw.decode(rows.encoding) + text).encode("utf-8")
        fixed["encoding"] = "utf-8"

    return raw, fixed


def check_longer(
    path: Path, options: dict, evaluation: EvaluationRows,
    cells: pd.DataFrame
) -> None:
    """
    書いた CSV を読み直し, 今の評価の行が値も並びも変わらずに全て残り, その
    後ろに選んだ行だけがあることを確かめる関数

    Parameters
    ----------
    path: Path
        書いた CSV
    options: dict
        その読み込みの設定
    evaluation: EvaluationRows
        今の評価
    cells: pd.DataFrame
        足した行の文字

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        行か値が違う場合
    """
    rows = table_rows(path, options)
    names = list(cells.columns)
    count = len(evaluation.frame)
    if list(rows.texts.columns) != names or (
        len(rows.texts) != count + len(cells)
    ):
        raise NotSetAside(NOT_PLAIN)

    # 書いてある文字
    before = pd.concat([evaluation.texts[names], cells], ignore_index=True)
    before = before.astype(object).where(before.notna(), "")
    after = rows.texts.astype(object).where(rows.texts.notna(), "")
    if not before.equals(after):
        raise NotSetAside(NOT_PLAIN)

    # 読んだ値 (足した行の値で列の型が変わると, 桁の多い番号などが変わる)
    lost = [
        name for name in evaluation.frame.columns if not np.array_equal(
            label_names(evaluation.written(name)),
            label_names(rows.written(name)[:count])
        )
    ]
    if lost:
        raise NotSetAside(CHANGED.format(f"列 ({named_list(lost)}) がある"))


def check_model(
    bundle: Bundle, path: Path, options: dict, findings: Findings,
    kept: np.ndarray
) -> None:
    """
    書いた評価に, モデルが学習に使った行が無く, 今の行も足した行も書く前と同じ
    値でモデルに渡ることを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    path: Path
        書いた CSV
    options: dict
        その読み込みの設定
    findings: Findings
        compare_rows の結果
    kept: np.ndarray
        足すデータの行ごとの, 足したか

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        学習に使った行がある場合と, モデルに渡す値が変わる場合
    """
    after = read_table(bundle, path, merged_options(bundle, options))
    if after.learned.any():
        raise NotSetAside(UNSURE)
    before = findings.before
    ready = np.concatenate([
        before.ready, np.ones(int(kept.sum()), dtype=bool)
    ])
    same = np.array_equal(after.ready, ready) and all(
        np.array_equal(
            after.inputs[name][ready],
            np.concatenate([array, findings.inputs[name][kept]])[ready],
            equal_nan=array.dtype.kind == "f"
        ) for name, array in before.inputs.items()
    )
    if not same:
        raise NotSetAside(CHANGED.format(""))


def added_name(path: Path) -> str:
    """
    書く CSV の名前を, 今の評価の名前から決める関数

    Parameters
    ----------
    path: Path
        今の評価の CSV

    Returns
    ----------
    name: str
        今の評価の名前の後ろに _added を付けた名前. 2 回目からも _added は
        重ねない. 長すぎて書けなければ, 元の名前の終わりを縮める
    """
    end = f"{ENDING}.csv"
    stem = path.stem.removesuffix(ENDING) or path.stem
    start = os.fsencode(stem)[:MAX_NAME_BYTES - len(end)]
    name = start.decode("utf-8", errors="ignore") + end

    return name


def add_rows(
    evaluation: Path, path: Path, directory: Path, models: Sequence[Model],
    evaluation_options: dict, options: dict, keys: Sequence[str], result: dict
) -> dict:
    """
    足す行を選び, 今の評価の行の後ろに足した CSV を書いて確かめる関数

    Parameters
    ----------
    evaluation: Path
        今の評価の CSV
    path: Path
        足すデータ
    directory: Path
        書くディレクトリ
    models: Sequence[Model]
        比べる全てのモデル
    evaluation_options: dict
        今の評価の読み込みの設定
    options: dict
        足すデータの読み込みの設定
    keys: Sequence[str]
        同じ人や物を表す列の名前
    result: dict
        add_evaluation_items の値 (before, given, left_out, unused_columns を
        書き込む)

    Returns
    ----------
    side: dict
        path (ファイルの名前), rows, options, loader

    Raises
    ----------
    NotSetAside
        行を足せない場合
    ValueError
        読めない場合と, 列か値かクラスの書き方が今の評価と違う場合
    """
    # 今の評価と足すデータ
    table = read_evaluation(evaluation, evaluation_options)
    result["before"] = len(table.order)
    if table.rows.texts.empty:
        raise NotSetAside(NOT_PLAIN)
    names = file_columns(table.rows, evaluation_options)
    with tempfile.TemporaryDirectory() as work:
        added = read_added(path, options, names, Path(work))
    count = len(added.cells)
    result["given"], result["unused_columns"] = count, added.unused

    # 全てのモデルに照らして, 足す行を選ぶ
    apart = {name for model in models
             for name in target_columns(model.bundle, model.options)}
    found = [
        compare_model(model, table, evaluation, evaluation_options, added,
                      apart, keys) for model in models
    ]
    kept, left_out = chosen_rows(found, count)
    result["left_out"] = {name: int(rows.sum())
                          for name, rows in left_out.items()}
    reason = refused_reason(kept, left_out)
    if reason is not None:
        raise NotSetAside(reason)

    # 正解のクラスは, 今の評価と同じ名前で書く
    cells = added.cells.astype(object)
    for findings in found:
        for name in set(findings.labels) & set(names):
            cells[name] = findings.labels[name]
    cells = cells[kept].reset_index(drop=True)

    # 今の評価の後ろに書き, 読み直して確かめる
    raw, changed = longer_file(evaluation, table, evaluation_options,
                               cells)
    target = directory / added_name(evaluation)
    target.write_bytes(raw)
    check_longer(target, changed, table.rows, cells)
    for model, findings in zip(models, found):
        check_model(model.bundle, target, changed, findings, kept)
    side = {"path": target.name, "rows": len(table.order) + len(cells),
            "options": changed, "loader": "csv"}

    return side


def read_models(models: Sequence[dict]) -> list[Model]:
    """
    比べるモデルの推論パッケージを読み, 学習に渡したデータがあるかを確かめる
    関数

    Parameters
    ----------
    models: Sequence[dict]
        add_evaluation_items の models

    Returns
    ----------
    found: list[Model]
        渡した順のモデル

    Raises
    ----------
    ValueError
        モデルが 1 つも無い場合と, データが無い場合
    """
    if not models:
        raise ValueError("比べるモデルを 1 つ以上選んでください。")
    found = []
    for model in models:
        bundle = model["bundle"]
        if not isinstance(bundle, Bundle):
            bundle = load_bundle(bundle)
        path = Path(model["path"]).expanduser()
        if not path.exists():
            raise ValueError(f"{path} がありません。")
        options = merged_options(bundle, model.get("options") or {})
        found.append(Model(bundle, path, options))

    return found


def check_kinds(
    evaluation: Path, path: Path, models: Sequence[Model]
) -> None:
    """
    今の評価, 足すデータ, 学習に渡したデータが, どれも 1 つの表かを確かめる
    関数

    Parameters
    ----------
    evaluation: Path
        今の評価
    path: Path
        足すデータ
    models: Sequence[Model]
        比べるモデル

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        フォルダか, 画像と領域の組の場合
    ValueError
        片方だけがフォルダの場合
    """
    folder = evaluation.is_dir()
    if folder != path.is_dir() or any(
        folder != model.path.is_dir() for model in models
    ):
        raise ValueError(
            "足すデータか学習に渡したデータの種類が、今の評価と違います。同じ"
            "置き方のデータを選んでください。"
        )
    if folder or any(model.bundle.from_items for model in models):
        raise NotSetAside(NO_FOLDERS)


def add_evaluation_items(
    evaluation: Union[str, Path], path: Union[str, Path],
    directory: Union[str, Path], models: Sequence[dict],
    evaluation_options: Optional[dict] = None, options: Optional[dict] = None,
    key_columns: Sequence[str] = ()
) -> dict:
    """
    取り分けた評価に, 比べるどのモデルも学習に使っていない件を後から足し, 1 つ
    の新しい評価として書く関数

    今の評価の件は, 識別子 (評価のデータの中の位置) も値も変えずに全て残す.
    今の評価のファイルは変えない. 足した後は, 比べる全てのモデルを新しい評価で
    測り直す. 足せるのは表の行だけで, フォルダは理由を返す

    Parameters
    ----------
    evaluation: Union[str, Path]
        今の評価 (set_aside_rows, widen_evaluation か, この関数が書いた CSV)
    path: Union[str, Path]
        足すデータ (表のファイル). 新しい行だけでも, 前の行も入った全体を
        書き出し直したものでもよい. 列は名前で合わせるので, 並びが違っても,
        今の評価に無い列があってもよい. 目的変数を条件で分けるなどして学習
        したなら, 正解は元のデータと同じ, 分ける前の値で書く
    directory: Union[str, Path]
        書くディレクトリ (新しく作る). CSV の名前は, 今の評価の名前の後ろに
        _added を付けたもの
    models: Sequence[dict]
        比べる全てのモデル. bundle (推論パッケージかそのディレクトリ), path
        (学習に渡したデータ. 評価を取り分けたモデルでは, 残りの側), options
        (その読み込みの設定. 省ける) の辞書の並び. 渡さなかったモデルが学習に
        使った行は見分けられない
    evaluation_options: Optional[dict] = None
        今の評価の読み込みの設定 (set_aside_rows の返した options)
    options: Optional[dict] = None
        足すデータの読み込みの設定. 列の役割と作り方は, 省くと初めのモデルの
        学習のときと同じ
    key_columns: Sequence[str] = ()
        会員番号のように, 同じ人や物を表す列の名前. どれか 1 つの列でも, 学習
        に渡したデータと同じ値の行は足さない. まとまりで分けて学習したモデル
        のまとまりの列は, 書かなくても見る

    Returns
    ----------
    result: dict
        - evaluation: 新しい評価の path, rows (今の評価の行も含む数), options
          (measure_bundle に渡す読み込みの設定), loader. 書けなければ None
        - before: 今の評価の行の数
        - given: 足すデータの行の数
        - added: 足した行の数. 書けたなら, added と left_out の合計が given に
          なる. 書けなければ 0
        - left_out: 足さなかった行の数. 理由が重なる行は, 次の順で初めの 1 つ
          に数える. learned (どれかのモデルが学習か検証に使った行と, 書き方だけ
          が違う行), rest (学習に渡したデータにあり, 学習にも検証にも使って
          いない行), grouped (同じ人や物の行か, 前処理が重複とみなす行が, 学習
          に渡したデータにある行), repeated (もう評価にあるか, 足すデータの中で
          重なる行. 前処理が重複とみなす行も), undecided (人や物の番号が空か,
          桁が落ちていて, 学習に使っていないと言い切れない行. 正解の名前が
          モデルによって違う行も), unlabeled (正解の無い行), failed (どれかの
          モデルが予測できない行)
        - unused_columns: 今の評価に無いので使わなかった列の名前
        - unit: 数えた単位の名前 (表は行, フォルダは件)
        - reason: 書けない理由の文 (書けたら None). 学習に使った行を 1 つでも
          見分けられないとき, 今の評価に学習に使った行があるとき, 足せる行が
          無いとき, undecided, unlabeled, failed が候補の半分を超えて残りが
          偏りうるときは書かない

        数の桁を丸めた行や, モデルが使わない番号の列まで書き換えた行は, 学習に
        使った行と同じ行とは見分けられない. 同じ人や物を表す列があれば,
        key_columns で外せる

    Raises
    ----------
    FileExistsError
        ディレクトリが既にある場合
    ValueError
        データが無いか読めない場合, モデルが 1 つも無い場合, データの種類が
        今の評価と違う場合, 今の評価にある列が足すデータに無い場合, モデルの
        学習に使った列が今の評価に無い場合, 数や日付として読めない値がある
        場合, 日付の書き方が違う場合, 正解に知らないクラスがある場合
    OSError
        書けない場合
    """
    evaluation, path = (Path(place).expanduser()
                        for place in (evaluation, path))
    for place in (evaluation, path):
        if not place.exists():
            raise ValueError(f"{place} がありません。")
    final = Path(directory).expanduser().resolve()
    if final.exists():
        raise FileExistsError(f"{final} は既にあります。")
    compared = read_models(models)
    keys = [key_columns] if isinstance(key_columns, str) else (
        list(key_columns)
    )
    result: dict[str, Any] = {
        "evaluation": None, "before": 0, "given": 0, "added": 0,
        "left_out": dict.fromkeys(LEFT_OUT, 0), "unused_columns": [],
        "unit": "件" if evaluation.is_dir() else "行", "reason": None
    }

    # 途中の失敗で書きかけを残さないように, 別の名前で書いてから移す
    writing = final.with_name(f".{final.name}.writing")
    if writing.exists():
        shutil.rmtree(writing)
    try:
        # フォルダと, 画像と領域の組の書き方は, ここで種類ごとに分ける
        check_kinds(evaluation, path, compared)
        writing.mkdir(parents=True)
        side = add_rows(
            evaluation, path, writing, compared,
            plain_options(evaluation_options or {}),
            own_options(compared[0].bundle, options or {}), keys, result
        )
        writing.rename(final)
    except NotSetAside as error:
        result["reason"] = SET_ASIDE_END.sub(END, str(error))
        return result
    finally:
        shutil.rmtree(writing, ignore_errors=True)
    result["evaluation"] = {**side, "path": str(final / side["path"])}
    result["added"] = side["rows"] - result["before"]

    return result
