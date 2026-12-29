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
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ml_inference.bundle import Bundle, load_bundle
from ml_inference.cell_forms import (
    BOOLEANS, Cell, alike_cells, dated_cell, lost_part, read_cell,
    rough_values, turned_days, unsure_digits
)
from ml_inference.class_labels import (
    class_names, label_names, matched_names, number_name, rewriting_steps
)
from ml_inference.csv_rows import CsvRows, quoted
from ml_inference.evaluation import (
    YEAR_FIRST, EvaluationRows, exact_rows, is_dated, table_data, table_rows,
    time_name
)
from ml_inference.learned import read_learned_columns
from ml_inference.row_links import linked_rows, loose_codes, near_rows
from ml_inference.set_aside import (
    KEPT_OPTIONS, NO_ROWS, NOT_PLAIN, NOT_TABLE, OTHER_ROWS, TABLE_FILES,
    TIME_ORDER, UNSTEPPED, UNSURE, WITH_PHOTOS, NotSetAside, ReadTable,
    as_csv, check_bundle, csv_options, dropped_rows, group_name, item_codes,
    labeled_rows, plain_options, read_table, repeated_codes, target_columns,
    written_labels, written_rows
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

# 理由の文に例として出す値の長さの上限 (秒より細かい時刻と時差まで入る長さ)
SHOWN = 32

# 理由の文での, 渡されたデータの呼び方. 学習に渡したデータはモデルごとにあるので,
# ファイルの名前を添える (何番目のモデルかは書かない. 1 つのモデルだけを渡し
# ても, 同じ文になるようにするため)
EVALUATION = "今の評価"
ADDED = "足すデータ"
TRAINED = "学習に渡したデータ ({}) "
JOINED = "{}、今の評価、足すデータをつないだ表"
LONGER = "行を足した評価"

# 取り分けの理由の文のうち, どのデータのことかを書いていない所と, 文の終わり
UNNAMED = re.compile(r"こ(?:の表|のデータ)")
SET_ASIDE_END = re.compile(r"(評価に使う行[をは])?取り分けられません。$")
END = "評価に行を足せません。"

# 取り分けの理由の文から, 行を足せない理由の文 ({} はデータの呼び方)
REASONS = {
    NOT_TABLE: "{}が 1 つの表のファイルではないので、" + END,
    NO_ROWS: "{}に行が 1 つも無いので、" + END,
    NOT_PLAIN: (
        "{}のファイルからは、書いてある文字のまま行を取り出せないので、" + END
    ),
    UNSURE: (
        "{}では、日付の書き方や番号の先頭の 0 が学習のときと違う可能性があり、"
        "どの行を学習に使ったかを見分けられません。学習に使った行が評価に混ざり"
        "うるので、" + END
    ),
    TIME_ORDER: (
        "{}で学習した推論パッケージは、データを時間の順で分けて学習しています。"
        "後から集めた行を足すと時間のつながりが切れるので、" + END
    ),
    OTHER_ROWS: (
        "{}で学習した推論パッケージは、前後の行の値も使って予測します。行を足すと"
        "前後の行が変わり、予測が変わるので、" + END
    ),
    WITH_PHOTOS: (
        "{}で学習した推論パッケージは、表の列に書いた場所の写真も使います。行を"
        "足した評価は別のフォルダに書くので、書いてある場所では写真を読めなく"
        "なります。そのため、" + END
    ),
    UNSTEPPED: (
        "{}で学習した推論パッケージには、重複した行を落とす前の前処理をかけられ"
        "ない行があります。学習に使った行と重複する行を見分けられないので、" + END
    )
}
UNMEASURED = "この種類の推論パッケージは"

# 行を足せない理由の文
NO_FOLDERS = (
    "評価に後から足せるのは、まだ表の行だけです。画像や音声のフォルダと、画像と"
    "領域の組には足せません。"
)
NO_RECORD = (
    "{}で学習した推論パッケージに、学習に使った行の記録がありません。足す行が"
    "学習に使われていないと確かめられないので、" + END
)
EDITED = (
    "{}が、学習のときから変わっています。学習のときのままのデータを選んで"
    "ください。"
)
HELD = (
    "今の評価に、{}で学習したモデルが学習に使った行があります。評価に使う行を"
    "取り分け直してください。"
)
NOTHING = (
    "足せる行がありません。足すデータのどの行も、学習に渡したデータか今の評価に"
    "もうあるか、学習に渡したデータに同じ人や物の行があります。"
)
UNUSABLE = (
    "足せる行がありません。足すデータのうち、学習に渡したデータにも今の評価にも"
    "見つからない行は {:,} 行ありますが、どれも次のどれかに当てはまるので足せま"
    "せん。正解が無い、予測に使う値が無い、人や物の番号が無い、番号の桁が落ちて"
    "いる、値の書き方が違って同じ行かもしれない、正解の名前がモデルによって違う。"
)
BIASED = (
    "足すデータのうち、学習に渡したデータにも今の評価にも見つからない行の、半分"
    "より多くを外すことになります。残りの行だけを足すと評価が偏るおそれがあるの"
    f"で、{END}正解の列、予測に使う列、番号の列の値を確かめてください。"
)
UNWRITTEN = (
    "今の評価のファイルの区切り文字では書けない値が足すデータにあるので、"
    f"{END}"
)
CHANGED = "行を足すと、今の評価の行が違う値として読まれる{}ので、" + END
LEARNED = (
    "行を足した評価に、{}で学習したモデルが学習に使った行が見つかりました。"
    "学習に使った行が評価に混ざりうるので、" + END
)


class ModelDataError(ValueError):
    def __init__(self, reason: str, position: int) -> None:
        # 親クラスのコンストラクタを呼び出す (別のプロセスへ渡せるように
        # 引数をそのまま保存)
        super(ModelDataError, self).__init__(reason, position)

        # 理由の文と, models の何番目 (0 から) のモデルのデータかを保存
        self.reason = reason
        self.position = position

    def __str__(self) -> str:
        """
        エラーメッセージを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        message: str
            理由の文 (何番目のモデルかは書かない)
        """
        message = self.reason

        return message


class NotAdded(NotSetAside):
    """行を足せない理由 (position は, どのモデルのことか. 無ければ None)"""

    def __init__(self, reason: str, position: Optional[int]) -> None:
        # 親クラスのコンストラクタを呼び出す
        super(NotAdded, self).__init__(reason)

        # models の何番目 (0 から) のモデルのことかを保存
        self.position = position


@dataclass
class Model:
    # 比べるモデルの推論パッケージ
    bundle: Bundle
    # その学習に渡したデータ
    path: Path
    # その読み込みの設定
    options: dict
    # models の何番目か (0 から)
    position: int

    @property
    def place(self) -> str:
        """
        学習に渡したデータの, 理由の文での呼び方を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        place: str
            ファイルの名前を添えた呼び方
        """
        place = TRAINED.format(self.path.name)

        return place


@dataclass
class AddedRows:
    # 今の評価のファイルにある列の順の, 足すデータに書いてある文字
    cells: pd.DataFrame
    # 今の評価に無いので使わない列の名前
    unused: list[str]


@dataclass
class Compared:
    # 列の名前から, 書き方をそろえた値 (日付の列と, 数や日付に言葉が混ざった列)
    plain: dict[str, pd.Series] = field(default_factory=dict)
    # 書き方の種類が違うだけの同じ値かもしれない組のある列の名前から, 種類を除い
    # た値 value と種類 form
    rough: dict[str, pd.DataFrame] = field(default_factory=dict)
    # 列の名前から, 桁が落ちていて同じ番号かを言い切れない行
    unsure: dict[str, np.ndarray] = field(default_factory=dict)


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
    # 同じ行かを比べる値
    compared: Compared


@dataclass
class Findings:
    # 足さない理由から, 足すデータの行ごとの真偽値
    marks: dict[str, np.ndarray]
    # 足すデータの中で中身が同じ行の番号 (決まりごと)
    codes: list[np.ndarray]
    # 足す前の評価を, モデルで読んだ表
    before: ReadTable
    # 足すデータの行の, モデルに渡す値
    inputs: dict[str, np.ndarray]
    # クラスを予測するモデルの, 目的変数の名前から行ごとの正解の名前
    labels: dict[str, np.ndarray] = field(default_factory=dict)
    # 目的変数の名前から, 今の評価とモデルの答えにあるクラス
    classes: dict[str, set] = field(default_factory=dict)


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


def added_reason(text: str, data: str) -> str:
    """
    取り分けられない理由の文を, 行を足せない理由の文に直す関数

    Parameters
    ----------
    text: str
        NotSetAside の文
    data: str
        読んでいたデータの呼び方

    Returns
    ----------
    reason: str
        どのデータのことかが分かる文 (もう行を足せない理由の文なら, そのまま)
    """
    if text in REASONS:
        return REASONS[text].format(data)
    text = text.replace(UNMEASURED, f"{data}で学習した推論パッケージは")
    reason = SET_ASIDE_END.sub(END, UNNAMED.sub(data, text))

    return reason


@contextlib.contextmanager
def reading(
    data: str, name: Optional[str] = None, position: Optional[int] = None
) -> Iterator[None]:
    """
    中で止まった理由を, どのデータのことかが分かるように直す関数

    Parameters
    ----------
    data: str
        中で読むデータの呼び方
    name: Optional[str] = None
        呼び方に入れたファイルの名前 (元の文にもあれば除く)
    position: Optional[int] = None
        1 つのモデルの学習に渡したデータなら, models の何番目か (0 から)

    Yields
    ----------
    None

    Raises
    ----------
    NotAdded
        中で止まった場合 (理由は added_reason の文)
    ModelDataError
        position があり, 中でデータを読めない場合. 元の例外を __cause__ に持つ
    ValueError
        position が無く, 中でデータを読めない場合. どちらの文も, 評価のデータ
        と書いてあれば呼び方を直し, ほかの文は変えない (画面のアプリが, 文から
        足りない列の名前を読むため)
    """
    place = "" if name is None else f"(?: {re.escape(name)} )?"
    try:
        yield
    except NotSetAside as error:
        raise NotAdded(added_reason(str(error), data), position) from error
    except ValueError as error:
        text = re.sub(f"評価のデータ{place}", lambda _: data, str(error))
        if position is not None:
            raise ModelDataError(text, position) from error
        if text == str(error):
            raise
        raise ValueError(text) from error.__cause__


def as_texts(
    table: ReadTable, options: dict, path: Path
) -> tuple[ReadTable, dict]:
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
    found: tuple[ReadTable, dict]
        CSV を読んだ表と, その読み込みの設定

    Raises
    ----------
    NotSetAside
        書いてある文字のまま行を取り出せない場合
    """
    if table.data.source["loader"] != "csv":
        table, options = as_csv(table, options, path)
    if table.rows.texts.empty:
        raise NotSetAside(NOT_PLAIN)

    return table, options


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
        raise NotSetAside(NO_ROWS)
    check_lacking(names, rows)
    table, options = as_texts(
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
    added = AddedRows(pd.DataFrame(cells), unused)

    return added


def read_trained(model: Model, work: Path) -> ReadTable:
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
    trained: ReadTable
        書いてある文字の分かる表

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
        if str(error) in REASONS:
            raise
        # 記録があるのに照らせないのは, 学習のときの列が無い場合
        known = read_learned_columns(model.bundle.dataset.path)
        reason = NO_RECORD if known is None else EDITED
        raise NotSetAside(reason.format(model.place)) from error
    if table.missing:
        raise NotSetAside(EDITED.format(model.place))
    if not table.sure:
        raise NotSetAside(UNSURE)
    trained, _ = as_texts(table, model.options, work / "trained.csv")

    return trained


def check_keys(
    keys: Sequence[str], rows: EvaluationRows, place: str
) -> None:
    """
    同じ人や物を表す列が, データに全てあるかを確かめる関数

    Parameters
    ----------
    keys: Sequence[str]
        同じ人や物を表す列の名前
    rows: EvaluationRows
        データ
    place: str
        データの, 理由の文での呼び方

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        無い列がある場合
    """
    lacking = [name for name in keys if name not in rows.frame.columns]
    if lacking:
        raise ValueError(
            f"同じ人や物を表す列 ({named_list(lacking)}) が、{place}にありま"
            "せん。"
        )


def check_needed(
    model: Model, evaluation: EvaluationRows, trained: EvaluationRows,
    keys: Sequence[str]
) -> None:
    """
    モデルの学習に使った列が今の評価にあり, まとまりの列が学習に渡したデータに
    あるかを確かめる関数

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
            f"{model.place}にある列 ({named_list(lacking)}) が、今の評価に"
            "ありません。列を足す前の評価に行を足してから、列の値を入れて"
            "ください。"
        )
    check_keys(keys, trained, model.place)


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
    name: str, column: pd.Series, known: pd.Series, fresh: pd.Series,
    place: str = "学習に渡したデータ"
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
    place: str = "学習に渡したデータ"
        学習に渡したデータの, 理由の文での呼び方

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
            f"列「{name}」の日付の書き方 (例: {odd[0][:SHOWN]}) が、{place}や"
            "今の評価と違うので、同じ日付かを決められません。書き方をそろえて"
            "から足してください。"
        )
    dates = pd.Series([
        value if pd.isna(time) else time_name(time)
        for value, time in zip(column, times)
    ], dtype=object)

    return dates


def column_cells(
    texts: pd.Series, dates: Optional[pd.Series]
) -> dict[str, Cell]:
    """
    列の欄のうち, 数, 日付, 真偽値の欄を読む関数

    Parameters
    ----------
    texts: pd.Series
        つないだ表の列に書いてある文字
    dates: Optional[pd.Series]
        日付の列なら, 書き方をそろえた列

    Returns
    ----------
    cells: dict[str, Cell]
        書いてある文字から, 読んだ値 (どれでもない文字は無い)
    """
    # 同じ文字は 1 回だけ読む. 日付の列で文字が変わった値は, 日付として読めた値
    values = texts if dates is None else dates
    pairs = {text: value for text, value in zip(texts, values)
             if isinstance(text, str)}
    cells = {
        text: read_cell(text) if value == text else (
            dated_cell(text, pd.Timestamp(value))
        ) for text, value in pairs.items()
    }
    cells = {text: cell for text, cell in cells.items() if cell is not None}

    return cells


def check_moments(
    name: str, known: Sequence[str], fresh: Sequence[str],
    cells: dict[str, Cell], place: str
) -> None:
    """
    時差, 月と日の順, 時刻の細かさが, 前からある日時と足す日時で違わないかを
    確かめる関数

    どれも違う日時として読まれるので, 学習に使った行と同じ行を見落とす

    Parameters
    ----------
    name: str
        列の名前
    known: Sequence[str]
        学習に渡したデータと今の評価の, 違う文字
    fresh: Sequence[str]
        足す行だけにある, 違う文字
    cells: dict[str, Cell]
        column_cells の結果
    place: str
        学習に渡したデータの, 理由の文での呼び方

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        違う場合
    """
    old, new = (
        {text: cells[text] for text in texts if text in cells and (
            cells[text].days or cells[text].clock
        )} for texts in (known, fresh)
    )
    if not old or not new:
        return
    zones = {cell.zoned: text for text, cell in (*old.items(), *new.items())
             if cell.clock}
    if len(zones) > 1 and any(cell.clock for cell in new.values()):
        raise ValueError(
            f"列「{name}」に、時差の付いた日時 (例: {zones[True][:SHOWN]}) と、"
            f"付いていない日時 (例: {zones[False][:SHOWN]}) があるので、同じ日時"
            f"かを決められません。{place}や今の評価と同じ書き方にそろえてから"
            "足してください。"
        )
    turned = turned_days(old, new)
    if turned is not None:
        raise ValueError(
            f"列「{name}」に、月から書いた日付 (例: {turned[0][:SHOWN]}) と、日"
            f"から書いた日付 (例: {turned[1][:SHOWN]}) があるので、同じ日付かを"
            f"決められません。{place}や今の評価と同じ書き方にそろえてから足して"
            "ください。"
        )

    # 日付がたまに書いてあるだけのメモの列では, 時刻の細かさはそろわない
    if len(old) < len(known) / 2:
        return
    lost = lost_part(list(old.values()), list(new.values()))
    if lost is None:
        return
    part, lacking = lost
    shown = [f"{place}と今の評価 (例: {next(iter(old))[:SHOWN]}) ",
             f"足すデータ (例: {next(iter(new))[:SHOWN]}) "]
    have, lack = shown if lacking else shown[::-1]
    raise ValueError(
        f"列「{name}」の{part}が、{have}にはあり、{lack}には 1 つも無いので、"
        f"同じ日時かを決められません。{part}の有無をそろえて書き出し直してから"
        "足してください。"
    )


def compare_words(
    name: str, texts: pd.Series, known: pd.Series, fresh: pd.Series,
    dates: Optional[pd.Series], place: str
) -> tuple[Optional[pd.Series], Optional[pd.DataFrame]]:
    """
    日付の列か, 数や日付に「不明」などが混ざった列の値を, 書き方の違いを除いて
    比べられるようにする関数

    Parameters
    ----------
    name: str
        列の名前
    texts: pd.Series
        つないだ表の列に書いてある文字
    known: pd.Series
        学習に渡したデータと今の評価に書いてある文字 (空の値は除く)
    fresh: pd.Series
        足す行だけに書いてある文字 (空の値は除く)
    dates: Optional[pd.Series]
        日付の列なら, 書き方をそろえた列
    place: str
        学習に渡したデータの, 理由の文での呼び方

    Returns
    ----------
    found: tuple[Optional[pd.Series], Optional[pd.DataFrame]]
        書き方をそろえた列 (数も日付も無い列なら None) と, Compared の rough の
        表 (同じ値かもしれない組が無ければ None)

    Raises
    ----------
    ValueError
        書き方が違って, 同じ値かを決められない値がある場合
    """
    cells = column_cells(texts, dates)
    if not cells:
        return dates, None
    sides = known.unique(), fresh.unique()
    check_moments(name, *sides, cells, place)
    pair, mixed = alike_cells(*sides, cells)

    # 数や日付がたまに書いてあるだけのメモの列では, 列の全てを断らずに, ほかの
    # 列も同じ行だけを外す
    often = sum(text in cells for text in sides[0]) >= len(sides[0]) / 2
    if pair is not None and often:
        raise ValueError(
            f"列「{name}」の値 (例: {pair[0][:SHOWN]}) は、{place}や今の評価にある"
            f"値 (例: {pair[1][:SHOWN]}) と書き方が違うだけの同じ値かもしれず、"
            "同じ行かを決められません。書き方をそろえてから足してください。"
        )
    plain = dates if dates is not None else pd.Series([
        cells[text].key if text in cells else (
            None if is_blank(text) else text
        ) for text in texts
    ], dtype=object)
    if pair is None and not mixed:
        return plain, None
    values = rough_values(cells)
    rough = pd.DataFrame({
        "value": [values.get(text, value)
                  for text, value in zip(texts, plain)],
        "form": [cells[text].form if text in cells else "" for text in texts]
    }, dtype=object)

    return plain, rough


def check_cells(
    rows: EvaluationRows, tables: Sequence[EvaluationRows],
    names: Sequence[str], place: str
) -> Compared:
    """
    足す行の数, 真偽値, 日付が, つないだ表でも同じ種類の値として読めるかを
    確かめ, 同じ行かを比べる値を作る関数

    読めない値を黙って空の値にすると, 学習に使った行と同じ行を見落とす

    Parameters
    ----------
    rows: EvaluationRows
        つないだ表
    tables: Sequence[EvaluationRows]
        学習に渡したデータと今の評価
    names: Sequence[str]
        確かめる列の名前
    place: str
        学習に渡したデータの, 理由の文での呼び方

    Returns
    ----------
    compared: Compared
        比べる値

    Raises
    ----------
    ValueError
        読めない値がある場合と, 書き方が違って同じ値かを決められない場合
    """
    ends = list(accumulate(len(table.frame) for table in tables))
    count = ends[-1]
    compared = Compared()
    for name in names:
        texts, column = rows.texts[name], rows.frame[name]
        known, more = texts[:count].dropna(), texts[count:].dropna()
        if known.empty or more.empty:
            continue
        fresh = more[~more.isin(set(known))]
        unsure = unsure_digits([
            texts[start:end].dropna().unique()
            for start, end in zip([0, *ends], ends)
        ], more.unique())
        if unsure:
            compared.unsure[name] = texts.isin(unsure).to_numpy(dtype=bool)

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
        dates = read_dates(name, column, known, fresh, place) if (
            is_dated(column[:count])
        ) else None
        plain, rough = compare_words(name, texts, known, fresh, dates, place)
        if plain is not None:
            compared.plain[name] = plain
        if rough is not None:
            compared.rough[name] = rough

    return compared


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
    ModelDataError
        学習に渡したデータを読めないか, 要る列が無い場合
    ValueError
        読めない値がある場合と, 書き方が違って同じ値かを決められない場合
    """
    with reading(model.place, model.path.name, model.position):
        trained = read_trained(model, work)
        check_needed(model, evaluation, trained.rows, keys)
    path = work / "joined.csv"
    options = write_joined(
        model, [trained.rows.texts, evaluation.texts, added.cells], path
    )

    # モデルで読む前に, 足すデータの値を列の名前を付けて確かめる (正解の列は,
    # 読めない値を正解の無い行として数える)
    whole = JOINED.format(model.place.rstrip())
    with reading(whole, path.name):
        rows = table_rows(path, {**options, "derive": None})
        if rows.texts.empty or len(rows.frame) != (
            len(trained.order) + len(evaluation.frame) + len(added.cells)
        ):
            raise NotSetAside(NOT_PLAIN)
    compared = check_cells(rows, [trained.rows, evaluation], [
        name for name in rows.frame.columns
        if name not in model.bundle.targets
    ], model.place)
    with reading(whole, path.name):
        table = read_table(model.bundle, path, options)
    joined = JoinedTable(
        table, options, trained.learned,
        [name for name in rows.frame.columns
         if name in trained.rows.frame.columns], compared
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
    codes = loose_codes(compared_values(joined, names), names)

    return codes


def compared_values(joined: JoinedTable, names: Sequence[str]) -> pd.DataFrame:
    """
    選んだ列の, 同じ行かを比べる値の表を返す関数

    Parameters
    ----------
    joined: JoinedTable
        つないだ表
    names: Sequence[str]
        比べる列の名前

    Returns
    ----------
    frame: pd.DataFrame
        書き方をそろえた値の表
    """
    frame = exact_rows(joined.table.rows, names)
    for name in names:
        if name in joined.compared.plain:
            frame[name] = joined.compared.plain[name]

    return frame


def alike_rows(
    joined: JoinedTable, names: Sequence[str], marked: np.ndarray
) -> np.ndarray:
    """
    印の付いた行を, 書き方の種類を変えて書き直しただけかもしれない行を返す関数

    1021 と 1021 円のどちらの書き方も前からある列では, 1021 が 1021 円を書き直し
    たものかを決められない

    Parameters
    ----------
    joined: JoinedTable
        つないだ表
    names: Sequence[str]
        比べる列の名前
    marked: np.ndarray
        行ごとの, 印が付いているか

    Returns
    ----------
    alike: np.ndarray
        行ごとの真偽値
    """
    rough = joined.compared.rough
    chosen = [name for name in names if name in rough]
    if not chosen:
        return np.zeros(len(marked), dtype=bool)
    frame = compared_values(joined, names)
    for name in chosen:
        frame[name] = rough[name]["value"]
    values = loose_codes(frame, names)
    kinds = pd.DataFrame(dict(enumerate(
        [pd.Series(values), *(rough[name]["form"] for name in chosen)]
    )))
    forms = loose_codes(kinds, list(kinds.columns))

    # 種類を除くと同じ行のほうが, 種類も同じ行より多ければ, 種類の違う行がある
    alike = np.bincount(values, weights=marked)[values] > (
        np.bincount(forms, weights=marked)[forms]
    )

    return alike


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
        raise NotSetAside(HELD.format(model.place))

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

    # 桁の落ちた番号と, 種類の違う書き方の値は, 同じ値かを言い切れない
    unsure = joined.compared.unsure
    for doubtful in (
        *(unsure[name] for name in names if name in unsure),
        alike_rows(joined, shared, sided), alike_rows(joined, names, held),
        *(alike_rows(joined, [name], sided) for name in {*keys, group}
          if name is not None)
    ):
        marks["undecided"] = marks["undecided"] | doubtful
    marks = {name: rows[start:] for name, rows in marks.items()}
    marks["unlabeled"] = ~labeled_rows(bundle, table.rows)[start:]
    findings = Findings(
        marks, [codes[start:] for codes in (whole, *others)], before,
        {name: array[start:] for name, array in table.inputs.items()}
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
    ModelDataError
        学習に渡したデータを読めないか, 要る列が無い場合
    ValueError
        読めない値がある場合, 書き方が違って同じ値かを決められない場合と, 正解
        のクラスを見分けられない場合
    """
    # 足すデータの値を確かめるところは, 1 つのモデルのデータのことではない
    with reading(model.place, model.path.name, model.position):
        check_bundle(model.bundle, model.path)
    with tempfile.TemporaryDirectory() as work:
        joined = join_tables(model, evaluation.rows, added, keys, Path(work))
    with reading(EVALUATION):
        before = read_table(model.bundle, path,
                            merged_options(model.bundle, options))
    with reading(model.place, model.path.name, model.position):
        findings = compare_rows(model, evaluation, joined, before, apart, keys)

    # 正解の名前を決められない行は, 正解の無い行として数える
    findings.labels, findings.classes = answer_names(
        model, joined, evaluation.rows,
        len(joined.learned) + len(evaluation.order)
    )
    for values in findings.labels.values():
        findings.marks["unlabeled"] |= np.array([
            value is None for value in values
        ], dtype=bool)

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
    model: Model, path: Path, options: dict, findings: Findings,
    kept: np.ndarray
) -> None:
    """
    書いた評価に, モデルが学習に使った行が無く, 今の行も足した行も書く前と同じ
    値でモデルに渡ることを確かめる関数

    Parameters
    ----------
    model: Model
        比べるモデル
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
    with reading(LONGER):
        after = read_table(model.bundle, path,
                           merged_options(model.bundle, options))
    with reading(model.place, position=model.position):
        if after.learned.any():
            raise NotSetAside(LEARNED.format(model.place))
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
    with reading(EVALUATION):
        table = read_evaluation(evaluation, evaluation_options)
        result["before"] = len(table.order)
        if table.rows.texts.empty:
            raise NotSetAside(NOT_PLAIN)
    names = file_columns(table.rows, evaluation_options)
    check_keys(keys, table.rows, EVALUATION)
    with reading(ADDED), tempfile.TemporaryDirectory() as work:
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
    with reading(EVALUATION):
        raw, changed = longer_file(evaluation, table, evaluation_options,
                                   cells)
    target = directory / added_name(evaluation)
    target.write_bytes(raw)
    with reading(LONGER):
        check_longer(target, changed, table.rows, cells)
    for model, findings in zip(models, found):
        check_model(model, target, changed, findings, kept)
    side = {"path": target.name, "rows": len(table.order) + len(cells),
            "options": changed, "loader": "csv"}

    return side


def check_given(model: dict, path: Path) -> None:
    """
    推論パッケージと, 学習に渡したデータを渡されたかを確かめる関数

    Parameters
    ----------
    model: dict
        add_evaluation_items の models の 1 つ
    path: Path
        学習に渡したデータ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        どちらかを渡していない場合と, データが無い場合
    """
    lacking = [what for key, what in (
        ("bundle", "推論パッケージ (bundle)"),
        ("path", "学習に渡したデータの場所 (path)")
    ) if not model.get(key)]
    if lacking:
        raise ValueError(
            f"{'と、'.join(lacking)} の無いモデルがあります。比べるどのモデルに"
            "も、推論パッケージと、学習に渡したデータの場所を渡してください。"
        )
    if not path.exists():
        raise ValueError(f"{path} がありません。")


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
    ModelDataError
        推論パッケージかデータを渡していない場合と, データが無い場合
    ValueError
        モデルが 1 つも無い場合
    """
    if not models:
        raise ValueError("比べるモデルを 1 つ以上選んでください。")
    found = []
    for position, model in enumerate(models):
        path = Path(model.get("path") or "").expanduser()
        with reading(TRAINED.format(path.name), path.name, position):
            check_given(model, path)
        bundle = model["bundle"]
        if not isinstance(bundle, Bundle):
            bundle = load_bundle(bundle)
        options = merged_options(bundle, model.get("options") or {})
        found.append(Model(bundle, path, options, position))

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
        片方だけがフォルダの場合 (学習に渡したデータなら ModelDataError)
    """
    folder = evaluation.is_dir()
    for data, place, position in ((ADDED, path, None), *(
        (model.place, model.path, model.position) for model in models
    )):
        with reading(data, position=position):
            if folder != place.is_dir():
                raise ValueError(
                    f"{data}の種類が、今の評価と違います。同じ置き方のデータを"
                    "選んでください。"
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
        のまとまりの列は, 書かなくても見る. 今の評価にある人や物の新しい行は,
        どのモデルも学習していないので足す (番号が同じでも, ほかの列の値が違え
        ば足す)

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
          重なる行. 前処理が重複とみなす行も), undecided (学習に使っていない
          と言い切れない行. 人や物の番号が空の行, どちらかの側で番号の桁が
          落ちていて同じ番号かを決められない行, 1021 と 1021 円のように書き方
          が違うだけの同じ行かもしれない行と, 正解の名前がモデルによって違う
          行), unlabeled (正解の無い行), failed (どれかのモデルが予測できない
          行)
        - unused_columns: 今の評価に無いので使わなかった列の名前
        - unit: 数えた単位の名前 (表は行, フォルダは件)
        - reason: 書けない理由の文 (書けたら None). 学習に使った行を 1 つでも
          見分けられないとき, 今の評価に学習に使った行があるとき, 足せる行が
          無いとき, 学習に渡したデータにも今の評価にも無い行のうち undecided,
          unlabeled, failed が半分を超えて残りが偏りうるときは書かない
        - reason_model: reason が 1 つのモデルと, その学習に渡したデータのこと
          なら, models の何番目か (0 から). ほかの理由か, 書けたら None

        書き方の違う同じ値は, 数, 日付, 真偽値, 全角と半角, 大文字と小文字,
        波線や横線や引用符の種類, 見えない文字の違いなら, 同じ値とみなす (書く
        値は変えない). 次のように書き換えた行は, 学習に使った行と同じ行とは
        見分けられずに足される

        - 桁を丸めた小数と, 別の単位に直した数
        - 「山田 太郎」と「山田太郎」のように, 言葉の間の空白の有無が違う値
        - 電話番号のように, 数字の間の横線の有無が違う値
        - 空の欄を「なし」などの言葉にした値と, 別の言い方にした言葉
        - 5/1/2026 のように月も日も 12 以下の日付だけで, 月と日の順が違う値
        - 一部の行だけ, 秒などが 00 になった日時
        - モデルが使わない番号の列まで書き換えた行

        同じ人や物を表す列があれば, その列の値が変わっていない行は key_columns
        で外せる

    Raises
    ----------
    FileExistsError
        ディレクトリが既にある場合
    ModelDataError
        1 つのモデルの学習に渡したデータが原因の場合 (ValueError の 1 つ).
        position が models の何番目か (0 から). 推論パッケージかデータを渡して
        いない場合, データが無いか読めない場合, データの種類が今の評価と違う
        場合, 学習に使った列か key_columns の列が無い場合と, 学習に使った列が
        今の評価に無い場合
    ValueError
        今の評価か足すデータが無いか読めない場合, モデルが 1 つも無い場合,
        足すデータの種類が今の評価と違う場合, 今の評価にある列が足すデータに
        無い場合, key_columns の列が今の評価に無い場合, 数や日付として読めない
        値がある場合, 正解に知らないクラスがある場合. 書き方が違って同じ値か
        を決められない場合も (日付の書き方か月と日の順が違う, 時差が片方にだけ
        ある, 時刻や秒が片方に 1 つも無い, 1021 と 1021 円のように単位が違う)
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
        "unit": "件" if evaluation.is_dir() else "行", "reason": None,
        "reason_model": None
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
        result["reason"] = str(error)
        result["reason_model"] = getattr(error, "position", None)
        return result
    finally:
        shutil.rmtree(writing, ignore_errors=True)
    result["evaluation"] = {**side, "path": str(final / side["path"])}
    result["added"] = side["rows"] - result["before"]

    return result
