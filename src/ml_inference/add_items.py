"""
取り分けた評価の表に, 後から集めた行を足す

評価の行が少ないと, 2 つのモデルの差がはっきりしない. 新しく集めた行を足すとき
は, 比べるモデルのどれか 1 つでも学習に使った行を入れてはいけない. 元の行の指紋
だけで見分けると, 日付の書き方だけが違う行や, 同じ人の別の行を見落とす. そこで,
モデルの学習に渡したデータ (取り分けた残り), 今の評価, 足すデータを 1 つの表に
つないで読み, 同じ行か, 書き直された同じ行かもしれないか (rewritten.py) を見る.
今の評価のファイルは変えず, 今の行の後ろに足した行を並べた新しいファイルを書く
(行の位置が件の識別子なので, 今の行の識別子は変わらない)
"""
import contextlib
import csv
import os
import re
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ml_inference.add_folder_items import add_folders
from ml_inference.add_pair_items import add_pairs, reading_pairs
from ml_inference.add_rules import (
    ADDED, EDITED, END, EVALUATION, KNOWN, LEFT_OUT, REASONS, SHOWN, Findings,
    Model, added_name, check_keys, check_lacking, chosen_rows, merged_options,
    named_list, reading, refused_reason, trained_place
)
from ml_inference.bundle import Bundle, load_bundle
from ml_inference.class_labels import (
    class_names, label_names, matched_names, number_name, rewriting_steps
)
from ml_inference.csv_rows import CsvRows, quoted
from ml_inference.evaluation import (
    EvaluationRows, exact_rows, is_dated, table_data, table_rows
)
from ml_inference.learned import read_learned_columns
from ml_inference.pair_sides import pair_roots
from ml_inference.predict import unused_columns
from ml_inference.rewritten import (
    crowded_value, doubtful_rows, key_column, new_keys, renewed_rows,
    rewritten_rows, strange_columns, strange_form, value_codes
)
from ml_inference.row_links import (
    key_codes, linked_rows, loose_codes, near_rows
)
from ml_inference.set_aside import (
    KEPT_OPTIONS, NO_ROWS, NOT_PLAIN, NOT_TABLE, TABLE_FILES, UNSURE,
    NotSetAside, ReadTable, as_csv, check_bundle, csv_options, dropped_rows,
    group_name, item_codes, labeled_rows, plain_options, read_table,
    repeated_codes, target_columns, written_labels, written_rows
)
from ml_inference.side_rules import check_outside, not_numbers
from ml_inference.truth import is_blank
from ml_inference.widen import (
    file_columns, own_options, read_evaluation, unmarked_table
)
from ml_inference.written import (
    derived_names, derived_specs, is_number, read_times
)

# 1 つの列を書き直しただけの行を見分けられる割合の, 使う人に知らせる線
CLEAR = 0.9

# 真偽値の列に書いてある文字 (小文字にしたもの)
BOOLEANS = {"true", "false"}

# 値の中の数
FIGURE = re.compile(r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?")

# 理由の文での, 途中の表と書いた評価の呼び方
JOINED = "{}、今の評価、足すデータをつないだ表"
LONGER = "行を足した評価"

# 行を足せない理由の文
NO_RECORD = (
    "{}で学習した推論パッケージに、学習に使った行の記録がありません。足す行が"
    "学習に使われていないと確かめられないので、" + END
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
    "せん。正解が無い、予測に使う値が無いか読めない、人や物の番号が無いか、書き方"
    "が違って同じ番号かもしれない、もうある行とほとんど同じ、正解の名前がモデルに"
    "よって違う。"
)
BIASED = (
    "足すデータのうち、学習に渡したデータにも今の評価にも見つからない行の、半分"
    "より多くを外すことになります。残りの行だけを足すと評価が偏るおそれがあるの"
    f"で、{END}正解の列、予測に使う列、番号の列の値を確かめてください。"
)
UNLOADED = "{}で学習した推論パッケージを読めません ({})。"
NO_BUNDLE = "推論パッケージ {} がありません。"
MIXED = (
    "列「{}」の今までの値 (例: {}) は、足すデータの値 (例: {}) と合わせると、学習"
    "のときと同じようには読めなくなります。書き方をそろえてから足してください。"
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

# 足した結果に添える知らせの文. 「今までの値」は, 学習に渡したデータと今の評価の値
UNREAD = (
    "列「{}」に、今までの値 (例: {}) と同じようには読めない値 (例: {}) があるの"
    "で、その {:,} 行は足していません。足すには、書き方をそろえてください。"
)
STRANGE = (
    "列「{}」の値の書き方が、今まで ({}) と足すデータ ({}) で違います。モデルが"
    "値を読み違えるおそれがあるので、確かめてください。"
)
EXAMPLE = "例: {}"
EMPTY = "空"
RETYPED = (
    "モデルが使わない列 ({}) は、足した行の値と合わせると、今の評価の行の値も、"
    "数から文字のように違う種類の値として読まれます。"
)
MOVED = (
    "列 ({}) は、値の書き方か、空かどうかが今までと違います。2 つ以上の列が変わ"
    "っていると、学習に使った行が足すデータにあっても、見つけられずに足すことが"
    "あります。"
)
FILLED = (
    "列 ({}) は、今までの値が全て空で、足すデータで値が入っただけなので、書き方は"
    "直さなくてかまいません。"
)
REFILLED = (
    "ただし、今までの行の空の所を後から埋めたデータだと、学習に使った行が足すデー"
    "タにあっても、見つけられずに足すことがあります。"
)
ALIKE = (
    "{:,} 行は、学習に渡したデータか今の評価の行とほとんど同じで、その行の値を"
    "書き直したものかもしれないので、足していません。"
)
CROWDED = (
    "そのうち {:,} 行は、列「{}」が「{}」の行です。この値の行が今までより急に増え"
    "た ({:,} 行) ので、新しくできた店や入れたばかりの機械のように、新しい行まで"
    "外して評価が偏ったのかもしれません。"
)
BLURRED = (
    "違う行どうしの値がよく似たデータなので、学習に使った行の値を書き直した行が"
    "足すデータにあっても、見つけられずに足すことがあります。"
)
RENEWED = (
    "{:,} 行は、番号の列 ({}) のほかの値が全て、学習に渡したデータか今の評価の行"
    "と同じです。番号を振り直したか、名前の書き方を変えただけの同じ行かもしれない"
    "ので、足していません。前と同じ番号や書き方にそろえて、足し直してください。"
)
TRUSTED = (
    "{:,} 行は、番号の列 ({}) のほかのほとんどの値が、学習に渡したデータか今の評価"
    "の行と同じですが、番号が新しいので、新しい行とみなしました。番号を振り直した"
    "データなら、学習に使った行かもしれません。"
)
UNPROVED = (
    "番号の列 ({}) のほかは、違う行どうしの値がよく似たデータです。番号を振り直し"
    "たか、名前の書き方を変えた行が足すデータにあると、見つけられずに足すことが"
    "あります。番号や名前の付け方が前と同じかを確かめてください。"
)

# 知らせの文に続ける, 次にすること (1 行も足さなかったときと, 足した後の順). 足した
# 行は評価に入っているので, 足した後は, 足した行のことで足し直しを勧めない
WITH_KEYS = (
    "注文番号のように、1 行ごとに違う番号の列があれば、選んで足し直してください。"
    "番号で新しい行かどうかが分かります。"
)
IF_NEW = (
    "新しく集めた行だけのデータなら、そのままでかまいません。学習に使った行も入っ"
    "ていれば、測った結果は実際より良く見えることがあります。"
)
MOVED_NEXT = (
    "書き方を今までとそろえて、足し直してください。",
    IF_NEW + "次に足すときは、書き方を今までとそろえてください。"
)
FILLED_NEXT = (
    "今までの行が入っていれば、除いてから足し直してください。",
    IF_NEW + "次に足すときは、今までの行を除いてください。"
)
ALIKE_NEXT = (
    WITH_KEYS,
    "足していない行も新しい行で、注文番号のように、1 行ごとに違う番号の列があれば、"
    "その列を選んで、同じデータをもう一度足してください。番号で新しい行かどうかが"
    "分かります。"
    "もう足した行が、2 度入ることはありません。"
)
BLURRED_NEXT = (
    WITH_KEYS,
    IF_NEW + "次に足すときは、注文番号のように、1 行ごとに違う番号の列があれば、選"
    "んでください。番号で新しい行かどうかが分かります。"
)
TRUSTED_NEXT = (
    "前と同じ番号にそろえて、足し直してください。",
    "番号を振り直していなければ、そのままでかまいません。振り直していれば、測った"
    "結果は実際より良く見えることがあります。次に足すときは、前と同じ番号にそろえ"
    "てください。"
)


@dataclass
class AddedRows:
    # 今の評価のファイルにある列の順の, 足すデータに書いてある文字
    cells: pd.DataFrame
    # 今の評価に無いので使わない列の名前
    unused: list[str]


@dataclass
class JoinedTable:
    # 学習に渡したデータ, 今の評価, 足すデータの順につないだ表 (モデルの使う列に
    # 読めない値のある, 足すデータの行は除く)
    table: ReadTable
    # その読み込みの設定
    options: dict
    # 学習に渡したデータの行ごとの, 学習か検証に使ったか
    learned: np.ndarray
    # 学習に渡したデータにもある列の名前
    shared: list[str]
    # 除いた行も入れて, 同じ順につないだ, 書いてある文字の表
    texts: pd.DataFrame
    # table の行ごとの, texts での位置
    places: np.ndarray
    # 読めない値のある列の名前から, 知らせる文
    notes: dict[str, str]


@dataclass
class KeyMarks:
    # 同じ人や物を表す列ごとの, 行の番号
    links: list[np.ndarray]
    # 行ごとの, 誰の行かを言い切れないか
    unsure: np.ndarray
    # 行ごとの, 使う人の選んだ番号から, 前に無い人や物の行と分かるか
    fresh: np.ndarray


@dataclass(kw_only=True)
class RowFindings(Findings):
    # 足す前の評価を, モデルで読んだ表
    before: ReadTable
    # 足すデータの行の, モデルに渡す値 (読めない行は 0)
    inputs: dict[str, np.ndarray]
    # 足すデータの行ごとの, 前からある行を書き直したものかもしれないか
    alike: np.ndarray
    # そのうち, 使う人の選んだ番号だけが前からある行と違うか
    renewed: np.ndarray
    # 前からある行と似ていても, 使う人の選んだ番号が新しいので外さない行か
    doubtful: np.ndarray
    # 似た行のうち, まれな値の急に増えた行に偏って外したことを知らせる文
    crowd: Optional[str]
    # 1 つの列を書き直しただけの行を見分けられる割合 (使う人の選んだ番号の列が
    # あれば, その番号を振り直しただけの行を見分けられる割合)
    clear: float
    # 列の名前から, 知らせる文
    notes: dict[str, str]
    # 書き方か, 空かどうかが前からある行と違う列の名前 (2 つ以上の列が違うとき)
    moved: list[str] = field(default_factory=list)
    # 前からある行に, 空でない値のある列の名前
    written: set[str] = field(default_factory=set)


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
    check_keys(keys, trained.frame.columns, model.place)


def used_columns(bundle: Bundle, names: Sequence[str]) -> list[str]:
    """
    モデルが予測に使う列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    names: Sequence[str]
        データにある列の名前

    Returns
    ----------
    used: list[str]
        names のうち, 目的変数を除いた使う列 (どれを使うかが分からなければ,
        目的変数のほかの全て)
    """
    unused = unused_columns(bundle, list(names))
    text = bundle.dataset.info.get("text_column")
    if unused is None and text in names:
        return [text]
    apart = {*(unused or []), *bundle.targets}
    used = [name for name in names if name not in apart]

    return used


def joined_texts(
    tables: Sequence[pd.DataFrame], options: dict
) -> pd.DataFrame:
    """
    書いてある文字の表を, 1 つにつなぐ関数

    Parameters
    ----------
    tables: Sequence[pd.DataFrame]
        つなぐ順の表 (列は最後の表に合わせる)
    options: dict
        読み込みの設定

    Returns
    ----------
    texts: pd.DataFrame
        条件から作った列を除いた表 (無い列の値は空)
    """
    names = [name for name in tables[-1].columns
             if name not in derived_names(options)]
    texts = pd.concat([table.reindex(columns=names) for table in tables],
                      ignore_index=True)

    return texts


def write_joined(
    model: Model, texts: pd.DataFrame, held: np.ndarray, path: Path
) -> dict:
    """
    つないだ文字の表を, 学習のときと同じように読める CSV に書く関数

    Parameters
    ----------
    model: Model
        比べるモデル
    texts: pd.DataFrame
        joined_texts の表
    held: np.ndarray
        行ごとの, 今の評価の行か
    path: Path
        書く場所

    Returns
    ----------
    options: dict
        読み込みの設定
    """
    bundle, options = model.bundle, csv_options(model.options)

    # 前処理で名前を変えたクラスは, 今の評価では変えた後の名前になっている.
    # 元の値と混ぜると列の型が変わるので, 学習に渡したデータの値で埋める
    # (今の評価の正解は, 行を照らすときには使わない)
    if bundle.form == "class" and rewriting_steps(bundle):
        texts = texts.copy()
        for name in set(bundle.targets) & set(texts.columns):
            known = texts[name][:held.argmax()].dropna()
            texts.loc[held, name] = known.iloc[0] if len(known) else None

    # 改行や引用符を含む値も, 1 行のまま読めるように全て囲む
    texts.to_csv(path, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)

    # 列の名前の行を書いたので, 位置で選んだ列も名前で選ぶ
    if derived_specs(options):
        options["derive"] = [{**spec, "column": str(spec.get("column"))}
                             for spec in derived_specs(options)]

    return options


def number_shape(text: str) -> str:
    """
    数の書き方の形を返す関数

    Parameters
    ----------
    text: str
        数の列に書いてある文字

    Returns
    ----------
    shape: str
        数を 9 に置き替えた文字 (1,200 円 は 9 円, 1.5e3 は 9)
    """
    shape = "9" if number_name(text) is not None else (
        FIGURE.sub("9", text.strip())
    )

    return shape


def unread_rows(
    rows: EvaluationRows, tables: Sequence[EvaluationRows],
    names: Sequence[str]
) -> dict[str, np.ndarray]:
    """
    つないだ表では, 数, 真偽値, 日付の値を前からある表と同じように読めない列と,
    そこに読めない値のある行を返す関数

    読めない値が 1 つでもあると, 列の全てが文字になることがある. 空の値や文字と
    してモデルに渡すと, 予測が変わる

    Parameters
    ----------
    rows: EvaluationRows
        つないだ表
    tables: Sequence[EvaluationRows]
        学習に渡したデータと今の評価
    names: Sequence[str]
        モデルが使う列の名前

    Returns
    ----------
    unread: dict[str, np.ndarray]
        列の名前から, 足す行のうち読めない値のある行の真偽値 (どの値のせいかが
        分からなければ, 全て False)
    """
    count = sum(len(table.frame) for table in tables)
    unread = {}
    for name in names:
        texts, column = rows.texts[name], rows.frame[name]
        known, fresh = texts[:count].dropna(), texts[count:]
        before = pd.concat([
            table.frame[name] if name in table.frame.columns
            else pd.Series(np.nan, index=table.frame.index)
            for table in tables
        ], ignore_index=True)
        if known.empty or fresh.isna().all():
            continue
        whole = True
        if is_number(before):
            whole = is_number(column) and not (
                column[:count].isna() & before.notna()
            ).any()
            lost = fresh.notna() & (column[count:].isna() | (not whole))
            if lost.any():
                # (1,200) のように, 前から空の値として読まれる書き方もある
                shapes = set(map(number_shape, known.unique()))
                lost[lost] = ~fresh[lost].map(number_shape).isin(shapes)
        elif set(known.str.lower()) <= BOOLEANS:
            lost = ~fresh.str.lower().isin(BOOLEANS)
        elif is_dated(column[:count]):
            lost = read_times(column)[count:].isna()
        else:
            continue
        lost &= fresh.notna() & ~fresh.isin(set(known))
        if lost.any() or not whole:
            unread[name] = lost.to_numpy(dtype=bool)

    return unread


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
        足すデータの値と合わせると, モデルの使う列を前と同じようには読めない場合
    """
    with reading(model.place, model.path.name, model.position):
        trained = read_trained(model, work)
        check_needed(model, evaluation, trained.rows, keys)
    texts = joined_texts(
        [trained.rows.texts, evaluation.texts, added.cells], model.options
    )
    start = len(trained.order) + len(evaluation.frame)
    places, path = np.arange(len(texts)), work / "joined.csv"
    whole = JOINED.format(model.place.rstrip())
    notes: dict[str, str] = {}

    # モデルで読む前に, 使う列に読めない値のある行を除く
    for again in (False, True):
        options = write_joined(
            model, texts.iloc[places],
            (places >= len(trained.order)) & (places < start), path
        )
        with reading(whole, path.name):
            rows = table_rows(path, {**options, "derive": None})
            if rows.texts.empty or len(rows.frame) != len(places):
                raise NotSetAside(NOT_PLAIN)
        unread = unread_rows(rows, [trained.rows, evaluation], used_columns(
            model.bundle, texts.columns
        ))
        for name, lost in unread.items():
            shown = texts[name][start:]
            shown = shown[places[start:][lost]] if lost.any() else (
                shown.dropna()
            )
            known = texts[name][:start].dropna()
            examples = [str(values.iloc[0])[:SHOWN]
                        for values in (known, shown)]
            if again or not lost.any():
                raise ValueError(MIXED.format(name, *examples))
            notes[name] = UNREAD.format(name, *examples, int(lost.sum()))
        if not unread:
            break
        lost = np.any(list(unread.values()), axis=0)
        places = np.delete(places, start + np.flatnonzero(lost))
    with reading(whole, path.name, steps=True):
        table = read_table(model.bundle, path, options)
    joined = JoinedTable(
        table, options, trained.learned,
        [name for name in texts.columns
         if name in trained.rows.frame.columns], texts, places, notes
    )

    return joined


def spread_codes(joined: JoinedTable, numbers: np.ndarray) -> np.ndarray:
    """
    読んだ行の番号を, 読めない値のために除いた行も入れた並びにする関数

    Parameters
    ----------
    joined: JoinedTable
        つないだ表
    numbers: np.ndarray
        joined.table の行ごとの番号

    Returns
    ----------
    codes: np.ndarray
        joined.texts の行ごとの番号 (除いた行は, どの行とも違う番号)
    """
    codes = numbers.max(initial=0) + 1 + np.arange(len(joined.texts))
    codes[joined.places] = numbers

    return codes


def read_codes(joined: JoinedTable, names: Sequence[str]) -> np.ndarray:
    """
    読んだ値が, 書き方の違いを除いて同じ行に, 同じ番号を付ける関数

    Parameters
    ----------
    joined: JoinedTable
        つないだ表
    names: Sequence[str]
        比べる列の名前

    Returns
    ----------
    codes: np.ndarray
        spread_codes の番号
    """
    codes = spread_codes(joined, loose_codes(
        exact_rows(joined.table.rows, names), names
    ))

    return codes


def key_marks(
    joined: JoinedTable, keys: Sequence[str], group: Optional[str], start: int
) -> KeyMarks:
    """
    同じ人や物の行に同じ番号を付け, 誰の行かを言い切れない行と, 新しい人や物の
    行も見分ける関数

    Parameters
    ----------
    joined: JoinedTable
        つないだ表
    keys: Sequence[str]
        同じ人や物を表す列の名前
    group: Optional[str]
        まとまりで分けて学習したモデルの, まとまりの列の名前
    start: int
        足す行の始まりの位置

    Returns
    ----------
    marks: KeyMarks
        結果
    """
    count = len(joined.texts)
    marks = KeyMarks([], np.zeros(count, dtype=bool),
                     np.zeros(count, dtype=bool))
    names = [*keys, *([group] if group is not None else [])]
    for name in dict.fromkeys(names):
        plain, unsure = key_column(joined.texts[name], start)
        blank = pd.isna(plain)
        for numbers in (key_codes(plain), read_codes(joined, [name])):
            # 値が空の行は, どの行とも違う番号にする
            numbers[blank] = numbers.max(initial=0) + 1 + np.arange(
                blank.sum()
            )
            marks.links.append(numbers)
        marks.unsure |= unsure
        if name in keys:
            # まとまりの列は, 店の名前のように書き直されることもあるので, 使う
            # 人が選んだ列だけを信じる
            marks.fresh |= new_keys(plain, start)

    return marks


def step_marks(
    model: Model, joined: JoinedTable, start: int
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """
    前処理が重複とみなす行に同じ番号を付け, 重複として落とす行も返す関数

    Parameters
    ----------
    model: Model
        比べるモデル
    joined: JoinedTable
        つないだ表
    start: int
        足す行の始まりの位置

    Returns
    ----------
    found: tuple[list[np.ndarray], list[np.ndarray], np.ndarray]
        repeated_codes の 2 通りの番号と, dropped_rows の真偽値

    Raises
    ----------
    NotSetAside
        前からある行に, 前処理をかけられない場合
    """
    # 前処理をかけられない足す行があると, 全ての行にかけられない. その行は予測
    # できない行として外すので, 除いてかけ直す
    try:
        return part_marks(model, joined, np.arange(len(joined.places)))
    except NotSetAside:
        return part_marks(model, joined, np.flatnonzero(
            joined.table.ready | (joined.places < start)
        ))


def part_marks(
    model: Model, joined: JoinedTable, chosen: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """
    つないだ表の一部の行だけで, step_marks の結果を求める関数

    Parameters
    ----------
    model: Model
        比べるモデル
    joined: JoinedTable
        つないだ表
    chosen: np.ndarray
        使う行の, joined.table での位置 (小さい順)

    Returns
    ----------
    found: tuple[list[np.ndarray], list[np.ndarray], np.ndarray]
        step_marks の結果 (ほかの行は, どの行とも重複しない)

    Raises
    ----------
    NotSetAside
        前処理をかけられない行がある場合
    """
    table = joined.table
    order = np.sort(table.order[chosen])
    part = replace(
        table, values=table.values.iloc[chosen].reset_index(drop=True),
        data=replace(table.data, frame=table.data.frame.iloc[order]),
        order=np.searchsorted(order, table.order[chosen])
    )
    inner = replace(joined, places=joined.places[chosen])
    repeats, wide = (
        [spread_codes(inner, numbers) for numbers in codes]
        for codes in repeated_codes(model.bundle, part, joined.options)
    )
    dropped = np.zeros(len(joined.texts), dtype=bool)
    dropped[inner.places] = dropped_rows(model.bundle, part)

    return repeats, wide, dropped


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
        目的変数の名前から, 読めた足す行ごとの正解の名前 (決められない行は
        None) と, 今の評価とモデルの答えにあるクラス (クラスを予測しなければ
        空の辞書)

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

    # 数と比べて分ける手順は, 「不明」が 1 つでもあると列の全てにかけられない
    frame = rows.frame.copy()
    for spec in rewriting_steps(bundle):
        if spec["op"] == "condition":
            for name in bundle.targets:
                frame[name] = frame[name].mask(not_numbers(frame[name], spec))
    written = written_labels(bundle, replace(rows, frame=frame),
                             joined.options)
    for name in bundle.targets:
        values = pd.Series(written[name]) if name in written else (
            rows.written(name)
        )
        labels[name] = matched_names(values[start:], known)
        classes[name] = {*known, *matched_names(
            evaluation.written(name), known
        )} - {None}

    return labels, classes


def form_notes(
    joined: JoinedTable, names: Sequence[str], start: int, fresh: np.ndarray
) -> dict[str, str]:
    """
    足す行の値のほとんどが, 前からある行に無い形の列を知らせる文を作る関数

    Parameters
    ----------
    joined: JoinedTable
        つないだ表
    names: Sequence[str]
        モデルが使う列の名前
    start: int
        足す行の始まりの位置
    fresh: np.ndarray
        joined.texts の行ごとの, 見る足す行か

    Returns
    ----------
    notes: dict[str, str]
        列の名前から文
    """
    notes = {}
    rows = np.flatnonzero(fresh[joined.places])
    for name in names:
        # 数として読めた列の形は, 空かどうかだけが違う
        texts = joined.table.rows.texts[name]
        kinds = texts.where(texts.isna(), "9") if is_number(
            joined.table.rows.frame[name]
        ) else texts
        pair = strange_form(kinds, start, rows)
        if pair is not None:
            old, new = (
                EMPTY if is_blank(texts[place]) else (
                    EXAMPLE.format(str(texts[place])[:SHOWN])
                ) for place in pair
            )
            notes[name] = STRANGE.format(name, old, new)

    return notes


def crowd_note(
    texts: pd.DataFrame, codes: np.ndarray, start: int, rows: np.ndarray,
    alike: np.ndarray
) -> Optional[str]:
    """
    似ているとして外した行が, 前からある行ではまれな値の行に偏っていることを知ら
    せる文を作る関数

    Parameters
    ----------
    texts: pd.DataFrame
        つないだ表の, 比べる列の書いてある文字
    codes: np.ndarray
        その value_codes の番号
    start: int
        足す行の始まりの位置
    rows: np.ndarray
        つないだ表の行ごとの, 似ているかを見た足す行か
    alike: np.ndarray
        つないだ表の行ごとの, 似ているとして外したか

    Returns
    ----------
    note: Optional[str]
        文 (偏っていなければ None)
    """
    crowd = crowded_value(codes[:start], codes[rows], alike[rows])
    if crowd is None:
        return None
    column, same = crowd
    shown = str(texts.iloc[np.flatnonzero(rows)[same][0], column])[:SHOWN]
    note = CROWDED.format(int((alike[rows] & same).sum()),
                          texts.columns[column], shown, int(same.sum()))

    return note


def compare_rows(
    model: Model, evaluation: ReadTable, joined: JoinedTable,
    before: ReadTable, apart: set[str], keys: Sequence[str]
) -> RowFindings:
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
    findings: RowFindings
        足すデータの行ごとの結果

    Raises
    ----------
    NotSetAside
        今の評価に学習に使った行がある場合と, 重複した行を落とす前の前処理を
        かけられない場合
    """
    bundle, table, texts = model.bundle, joined.table, joined.texts
    first = len(joined.learned)
    start = first + len(evaluation.order)
    place = np.arange(len(texts))
    trained, held = place < first, (place >= first) & (place < start)
    learned, ready, blank = np.zeros((3, len(texts)), dtype=bool)
    learned[joined.places] = table.learned
    learned[:first] |= joined.learned
    ready[joined.places] = table.ready
    blank[joined.places] = ~labeled_rows(bundle, table.rows)

    # 中身が同じ行. 学習に渡したデータとは, 両方にある列だけで比べる
    names = [name for name in texts.columns if name not in apart]
    shared = [name for name in names if name in joined.shared]
    others = [spread_codes(joined, numbers)
              for numbers in item_codes(bundle, table)]
    whole = [read_codes(joined, names)]
    contents = [
        whole[0] if shared == names else read_codes(joined, shared), *others
    ]
    if before.learned.any() or near_rows(learned, contents)[held].any():
        raise NotSetAside(HELD.format(model.place))

    # 足す行は, モデルの使う列に読めない値があっても, 書いてある文字で比べる
    values = pd.DataFrame({name: value_codes(texts[name]) for name in texts})
    whole.append(loose_codes(values, names))
    contents.append(loose_codes(values, shared))

    # 同じ人や物の行と, 前処理が重複とみなす行. 同じ中身の行からまとまりへと
    # つながる行も, 学習に使った行と分けて置けない
    people = key_marks(joined, keys, group_name(bundle), start)
    repeats, wide, dropped = step_marks(model, joined, start)
    sided = trained | learned
    marks = {
        "learned": near_rows(learned, contents),
        "rest": near_rows(sided, contents),
        "grouped": linked_rows(sided, [*contents, *people.links, *repeats])
        | near_rows(sided, wide),
        "repeated": near_rows(held, [*whole, *others, *repeats, *wide])
        | dropped,
        "undecided": people.unsure, "unlabeled": blank, "failed": ~ready
    }

    # ほかの行は, 前からある行と似すぎていないかを見る. 番号で新しい人や物と
    # 分かる行は, 番号のほかが全て同じときだけ外し, 似ているだけなら知らせる
    known = np.any([marks[name] for name in KNOWN], axis=0)
    rest = ~known & (place >= start)
    alike, renewed, doubtful = np.zeros((3, len(texts)), dtype=bool)
    codes = values[joined.shared].to_numpy()
    answers = np.array([name in apart for name in joined.shared], dtype=bool)
    rows = rest & ~people.fresh
    alike[rows], clear = rewritten_rows(codes[:start], codes[rows], answers)
    crowd = crowd_note(texts[joined.shared], codes, start, rows, alike)
    if keys:
        numbers = np.array([name in keys for name in joined.shared])
        rows, part = rest & people.fresh, codes[:, ~answers]
        renewed[rows], clear = renewed_rows(part[:start], part[rows],
                                            numbers[~answers])
        clear = clear if (rest & ~people.unsure).any() else 1.0
        rows, part = rows & ~renewed, codes[:, ~numbers]
        doubtful[rows] = doubtful_rows(part[:start], part[rows],
                                       answers[~numbers])
    alike |= renewed
    marks["undecided"] = marks["undecided"] | alike

    # 足す行の書き方の変わり
    notes = form_notes(joined, used_columns(bundle, texts.columns), start,
                       rest)
    left = np.flatnonzero(rest & ~np.any(list(marks.values()), axis=0))
    moved = strange_columns(texts[shared], start, left)
    written = {name for name in shared
               if not all(map(is_blank, texts[name][:start].unique()))}
    inputs = {}
    for name, array in table.inputs.items():
        inputs[name] = np.zeros((len(texts), *array.shape[1:]), array.dtype)
        inputs[name][joined.places] = array
        inputs[name] = inputs[name][start:]
    findings = RowFindings(
        {name: marked[start:] for name, marked in marks.items()},
        [codes[start:] for codes in (*whole, *others)], before=before,
        inputs=inputs, alike=alike[start:], renewed=renewed[start:],
        doubtful=doubtful[start:], crowd=crowd, clear=clear,
        notes={**notes, **joined.notes}, moved=moved, written=written
    )

    return findings


def compare_model(
    model: Model, evaluation: ReadTable, path: Path, options: dict,
    added: AddedRows, apart: set[str], keys: Sequence[str]
) -> RowFindings:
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
    findings: RowFindings
        compare_rows の結果

    Raises
    ----------
    NotSetAside
        足す行が学習に使われていないと言い切れない場合
    ModelDataError
        学習に渡したデータを読めないか, 要る列が無い場合
    ValueError
        足すデータの値と合わせると, モデルの使う列を前と同じようには読めない場合
        と, 正解のクラスを見分けられない場合
    """
    # 足すデータの値を確かめるところは, 1 つのモデルのデータのことではない
    with reading(model.place, model.path.name, model.position):
        check_bundle(model.bundle, model.path)
    with tempfile.TemporaryDirectory() as work:
        joined = join_tables(model, evaluation.rows, added, keys, Path(work))
    with reading(EVALUATION, steps=True):
        before = read_table(model.bundle, path,
                            merged_options(model.bundle, options))
    with reading(model.place, model.path.name, model.position):
        findings = compare_rows(model, evaluation, joined, before, apart, keys)

    # 正解の名前を決められない行は, 正解の無い行として数える
    start = len(joined.learned) + len(evaluation.order)
    labels, findings.classes = answer_names(
        model, joined, evaluation.rows, start
    )
    read = joined.places[start:] - start
    for name, values in labels.items():
        findings.labels[name] = np.full(len(added.cells), None, dtype=object)
        findings.labels[name][read] = values
        findings.marks["unlabeled"][read] |= np.array([
            value is None for value in values
        ], dtype=bool)

    return findings


def moved_note(found: Sequence[RowFindings], added: bool) -> list[str]:
    """
    2 つ以上の列の書き方が前からある行と違うことを知らせる文を作る関数

    Parameters
    ----------
    found: Sequence[RowFindings]
        モデルごとの結果
    added: bool
        行を足したか

    Returns
    ----------
    notes: list[str]
        1 つの文 (無ければ空). 今までの値が全て空の列には, そろえる相手の書き方が
        無いので, 直さなくてよいことを書く
    """
    names = next((one.moved for one in found if one.moved), [])
    if not names:
        return []
    past = set().union(*(one.written for one in found))
    changed = [name for name in names if name in past]
    filled = [name for name in names if name not in past]
    note = ""
    if changed:
        note = MOVED.format(named_list(changed)) + MOVED_NEXT[added]
    if filled:
        note += FILLED.format(named_list(filled))
    if not changed:
        note += REFILLED + FILLED_NEXT[added]

    return [note]


def found_notes(
    found: Sequence[RowFindings], kept: np.ndarray, undecided: np.ndarray,
    keys: Sequence[str], added: bool
) -> list[str]:
    """
    足した結果に添える知らせの文を作る関数

    Parameters
    ----------
    found: Sequence[RowFindings]
        モデルごとの結果
    kept: np.ndarray
        足す行の真偽値
    undecided: np.ndarray
        言い切れない行として足さなかった行の真偽値
    keys: Sequence[str]
        同じ人や物を表す列の名前
    added: bool
        行を足したか (足した行は評価から外せないので, 次にすることが違う)

    Returns
    ----------
    notes: list[str]
        文 (無ければ空)
    """
    shown: dict[str, str] = {}
    for findings in found:
        for name, text in findings.notes.items():
            shown.setdefault(name, text)
    notes = [*shown.values(), *moved_note(found, added)]
    renewed = undecided & np.any([one.renewed for one in found], axis=0)
    alike = undecided & np.any([one.alike for one in found], axis=0) & ~renewed
    doubtful = kept & np.any([one.doubtful for one in found], axis=0)
    columns = named_list(keys)
    if renewed.any():
        notes.append(RENEWED.format(int(renewed.sum()), columns))
    if alike.any():
        crowd = next((one.crowd for one in found if one.crowd), "")
        notes.append(ALIKE.format(int(alike.sum())) + crowd + (
            "" if keys else ALIKE_NEXT[added]
        ))
    if doubtful.any():
        notes.append(TRUSTED.format(int(doubtful.sum()), columns)
                     + TRUSTED_NEXT[added])
    if any(one.clear < CLEAR for one in found):
        # 番号の列は 1 度だけ勧める
        advice = BLURRED_NEXT[added] if not alike.any() else (
            IF_NEW if added else ""
        )
        notes.append(UNPROVED.format(columns) if keys else BLURRED + advice)

    return notes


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
    cells: pd.DataFrame, needed: set[str]
) -> list[str]:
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
    needed: set[str]
        比べるモデルのどれかが使う列と, 目的変数の名前

    Returns
    ----------
    changed: list[str]
        ほかの列のうち, 今の評価の行の値が, 数や真偽値から, 書いてあるとおり
        の文字に変わって読まれる列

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
    changed = [
        name for name in evaluation.frame.columns if not np.array_equal(
            label_names(evaluation.written(name)),
            label_names(rows.written(name)[:count])
        )
    ]
    lost = [name for name in changed
            if name in needed or is_number(rows.frame[name])]
    if lost:
        raise NotSetAside(CHANGED.format(f"列 ({named_list(lost)}) がある"))

    return changed


def check_model(
    model: Model, path: Path, options: dict, findings: RowFindings,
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
    findings: RowFindings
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
    with reading(LONGER, steps=True):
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
        add_evaluation_items の値 (before, given, left_out, unused_columns,
        notes を書き込む)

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
    check_keys(keys, table.rows.frame.columns, EVALUATION)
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
    alike = np.any([findings.alike for findings in found], axis=0)
    told = (found, kept, left_out["undecided"], keys)
    result["notes"] = found_notes(*told, added=False)
    reason = refused_reason(kept, left_out, (NOTHING, UNUSABLE, BIASED),
                            alike)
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
    needed = {*apart, *(
        name for model in models for name in used_columns(model.bundle, names)
    )}
    with reading(LONGER):
        retyped = check_longer(target, changed, table.rows, cells, needed)
    late = [RETYPED.format(named_list(retyped))] if retyped else []
    result["notes"] += late
    for model, findings in zip(models, found):
        check_model(model, target, changed, findings, kept)
    result["notes"] = [*found_notes(*told, added=True), *late]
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
        どちらかを渡していない場合と, どちらかが無い場合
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
    bundle = model["bundle"]
    if not isinstance(bundle, Bundle) and not (
        Path(bundle).expanduser() / "inference.yaml"
    ).is_file():
        raise ValueError(NO_BUNDLE.format(bundle))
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
        推論パッケージかデータを渡していないか無い場合と, 推論パッケージを
        読めない場合
    ValueError
        モデルが 1 つも無い場合
    """
    if not models:
        raise ValueError("比べるモデルを 1 つ以上選んでください。")
    found = []
    for position, model in enumerate(models):
        path = Path(model.get("path") or "").expanduser()
        with reading(trained_place(path), path.name, position,
                     failed=UNLOADED):
            check_given(model, path)
            bundle = model["bundle"]
            if not isinstance(bundle, Bundle):
                bundle = load_bundle(bundle)
        options = merged_options(bundle, model.get("options") or {})
        found.append(Model(bundle, path, options, position))

    return found


def chosen_kind(
    evaluation: Path, path: Path, models: Sequence[Model]
) -> str:
    """
    今の評価, 足すデータ, 学習に渡したデータが同じ種類かを確かめ, 種類の名前を
    返す関数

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
    kind: str
        rows (表), folders (画像か音声のフォルダ), pairs (画像と領域の組)

    Raises
    ----------
    ValueError
        片方だけがフォルダの場合 (学習に渡したデータなら ModelDataError) と,
        組を使うモデルと使わないモデルがある場合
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
    paired = {model.bundle.from_items for model in models}
    if len(paired) > 1:
        raise ValueError(
            "画像と領域の組で測るモデルと、ほかのモデルがあります。同じ評価で"
            "測れるモデルだけを選んでください。"
        )
    kind = "pairs" if paired == {True} else ("folders" if folder else "rows")

    return kind


def input_folders(
    kind: str, places: Sequence[tuple[str, Path, dict, Optional[int]]]
) -> list[Path]:
    """
    中に書き出してはいけない, 渡されたデータのフォルダを返す関数

    Parameters
    ----------
    kind: str
        folders か pairs
    places: Sequence[tuple[str, Path, dict, Optional[int]]]
        今の評価, 足すデータ, 学習に渡したデータの, 理由の文での呼び方, 場所,
        読み込みの設定と, models の何番目か (学習に渡したデータだけ)

    Returns
    ----------
    roots: list[Path]
        フォルダ

    Raises
    ----------
    ValueError
        画像と領域のフォルダが決まらない場合 (学習に渡したデータなら
        ModelDataError)
    """
    roots: list[Path] = []
    for data, path, options, position in places:
        if kind != "pairs":
            roots.append(path)
            continue
        with reading_pairs(data, path, position):
            roots += pair_roots(path, options)[1]

    return roots


@contextlib.contextmanager
def written_folder(final: Path) -> Iterator[Path]:
    """
    ほかと名前の重ならないフォルダの中に書かせて, 書き終えたら移す関数

    途中で止まれば, 書きかけも, 書くために作った親のフォルダも残さない

    Parameters
    ----------
    final: Path
        書き終えたディレクトリの場所

    Yields
    ----------
    writing: Path
        中に書くディレクトリ

    Raises
    ----------
    OSError
        書けない場合
    """
    made = [place for place in final.parents if not place.exists()]
    try:
        final.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".writing-", dir=final.parent
        ) as work:
            writing = Path(work) / final.name
            writing.mkdir()
            yield writing
            writing.rename(final)
    finally:
        # 近い親から順に消す (書き終えていれば, 空でないので消さない)
        for place in made:
            with contextlib.suppress(OSError):
                place.rmdir()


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
    測り直す. 足せるのは set_aside_rows が取り分けられるデータで, 表の行, 画像か
    音声のフォルダのファイル, 画像と領域の組

    Parameters
    ----------
    evaluation: Union[str, Path]
        今の評価 (set_aside_rows, widen_evaluation か, この関数が書いた CSV
        かフォルダ)
    path: Union[str, Path]
        足すデータ (今の評価と同じ種類で, 同じ置き方のもの). 新しい行だけで
        も, 前の行も入った全体を書き出し直したものでもよい. 列は名前で合わせ
        るので, 並びが違っても, 今の評価に無い列があってもよい. 目的変数を
        条件で分けるなどして学習したなら, 正解は元のデータと同じ, 分ける前の
        値で書く
    directory: Union[str, Path]
        書くディレクトリ (新しく作る). CSV かフォルダの名前は, 今の評価の名前の
        後ろに _added を付けたもの
    models: Sequence[dict]
        比べる全てのモデル. bundle (推論パッケージかそのディレクトリ), path
        (学習に渡したデータ. 評価を取り分けたモデルでは, 残りの側), options
        (その読み込みの設定. 省ける) の辞書の並び. 渡さなかったモデルが学習に
        使った行は見分けられない
    evaluation_options: Optional[dict] = None
        今の評価の読み込みの設定 (set_aside_rows の返した options)
    options: Optional[dict] = None
        足すデータの読み込みの設定. 列の役割と作り方は, 省くと初めのモデルの
        学習のときと同じ. 画像と領域の組では masks, mask_suffix, groups
        (set_aside_rows と同じ). まとまりごとに分けて学習したモデルがあるか,
        今の評価にまとまりがあれば, groups が要る
    key_columns: Sequence[str] = ()
        会員番号のように, 同じ人や物を表す列の名前. どれか 1 つの列でも, 学習
        に渡したデータと同じ値の行は足さない. まとまりで分けて学習したモデル
        のまとまりの列は, 書かなくても見る. 番号が前からある値と同じ形で値
        だけが違う行は, ほかの列が似ていても新しい人や物の行とみなす. ただし,
        番号のほかが全て前からある行と同じ行が偶然より多ければ, 番号を振り直し
        ただけかもしれないので足さない. 今の評価にある人や物の行は, どのモデル
        も学習していないので, 今の評価の行とほとんど同じでなければ足す.
        フォルダでは, ラベルの表か metadata.csv の列. 組では group (options の
        groups) だけ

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
          と言い切れない行. 学習に渡したデータか今の評価の行と, 偶然では起きな
          いほど多くの列の値が同じ行, key_columns の番号だけが違う行が偶然より
          多いときのその行, 人や物の番号が空の行, 番号の数字だけが同じか, 桁が
          落ちていて同じ番号かを決められない行と, 正解の名前がモデルによって
          違う行. フォルダと組では, ほとんど同じ行と番号だけが違う行の代わり
          に, 学習に渡したデータか今の評価に, 同じ場所と名前で中身の違うファイ
          ルがある件, 前からある 1 件だけが持つ領域と同じ領域の組と, 重複を
          落とす前の前処理をかけられない件), unlabeled
          (正解の無い行), failed (どれかのモデルが予測できない行. モデルが使う
          数, 日付, 真偽値の列に, 前からある値と同じようには読めない値のある
          行も. フォルダでは, 予測に使う metadata.csv の列の値が, モデルが学習
          した値と違って空か, 数や日付でない件も)
        - unused_columns: 今の評価に無いので使わなかった列の名前
        - unit: 数えた単位の名前 (表は行, フォルダは件)
        - notes: 知らせる文の並び (無ければ空). 読めない値のために足さなかった
          行, 値の書き方が前からある行と違う列 (足した行をモデルが読み違える
          おそれがある), 書き方の変わった列が 2 つ以上あり, 書き直された行を
          見つけられないことがあること, 前からある行の書き直しかもしれないので
          足さなかった行 (急に増えた店などの行に偏っていれば, その値も),
          key_columns の番号が新しいので足した, 前からある行とほとんど同じ行,
          書き直された行を見分けにくいデータであること, 足した行のために値の
          種類の変わる使わない列. 列の名前と値の例を付ける. フォルダと組では,
          undecided と failed の件の, 細かい理由ごとの数と例と直し方 (列の値の
          ために外した件は, 列ごとの数も), 足した件のうち, 前からある別の場所の
          件と名前が同じものと, 前からある 2 件以上と領域が全く同じもの (どちら
          も中身は違うが, 保存し直したものかもしれない), 件にならないので使わな
          かったファイル. 行を足したかで, 次にすることの文が違う
        - reason: 書けない理由の文 (書けたら None). 学習に使った行を 1 つでも
          見分けられないとき, 今の評価に学習に使った行があるとき, 足せる行が
          無いとき, 学習に渡したデータにも今の評価にも無い行のうち undecided,
          unlabeled, failed が半分を超えて残りが偏りうるときは書かない (前から
          ある行の書き直しかもしれない行は, 半分に数えない. フォルダと組の,
          同じ名前で中身の違う件は数える). フォルダと組では, 外す理由を多い順
          に並べ, 1 つ目の直し方を書く
        - reason_model: reason が 1 つのモデルと, その学習に渡したデータのこと
          なら, models の何番目か (0 から). ほかの理由か, 書けたら None

        書き方の違う同じ値は, 数, 年から書いた日付, 真偽値, 全角と半角, 大文字
        と小文字, 波線や横線や引用符の種類, 見えない文字の違いなら, 同じ値と
        みなす (書く値は変えない). ほかの書き方の違いは読み分けず, 値が違う列
        として, 残りの列が前からある行と偶然では起きないほど同じかで決める.
        偶然の見込みは, 前からある行どうしで数える. 次の行は見分けられずに足さ
        れる

        - どの列も値の種類の少ない表 (短いアンケートなど) と, 1 つの列のほかは
          似た行の多い表で, その列を書き直した行. notes で知らせる (まとめて
          10 行あれば見つけられる表では, 知らせない)
        - 2 つ以上の列を書き直した行のうち, 数の少ないものと, 残りの列の値の
          種類が少ないもの. 値の形まで変わっていれば, notes で知らせる
        - key_columns の番号を同じ形のまま振り直し, ほかの列も書き直した行と,
          番号のほかの値の種類が少ない表で, 番号を振り直した行. notes で知ら
          せるが, 数が少ないか, 多くの列を書き直した行は知らせられない

        逆に, 前からある行ではめったに無かった繰り返し (同じ客がまた来るなど)
        や, 入れたばかりの機械の行が増えると, 新しい行でも undecided に数える.
        注文番号のように 1 行ごとに違う番号の列を key_columns に渡せば, 新しい
        番号の行は足せる

        フォルダと組では, 今の評価の件の場所と名前を変えずに, 足す件をその
        並びに置く (識別子を省いて測ると, 名前の順の位置なので, 前の件の位置は
        ずれる. id_column に path か, 組では id を選ぶと変わらない). 同じ件か
        は, ファイルか, 前処理をかけた後の中身で見分け, 表の列の値では見分け
        ない (列の値も予測に使うモデルでも同じ). 形式か画質を変えて別の名前で保
        存し直したファイルは見分けられず, 名前が同じで場所が違えば, 足して
        notes で知らせる. ファイルはハードリンクで置き, できない場所ではコピー
        する. ハードリンクのファイルは元と同じ実体なので, 書いた評価のファイル
        を書き換えると元も変わる. ラベルの表と
        metadata.csv は, 足す件の行を後ろに書き, 全体を UTF-8 にする. ラベルの
        表に行が無いかラベルが空の画像, 画像の無い領域と, 読み込みが探す深さ
        より深い所にあるファイルは, 件ではないので given に数えない

    Raises
    ----------
    FileExistsError
        ディレクトリが既にある場合
    ModelDataError
        1 つのモデルの学習に渡したデータが原因の場合 (ValueError の 1 つ).
        position が models の何番目か (0 から). 推論パッケージかデータを渡して
        いないか, 無いか, 読めない場合, 自作の前処理が止まった場合, データの
        種類が今の評価と違う場合, 学習に使った列か key_columns の列が無い場合
        と, 学習に使った列が今の評価に無い場合. 元の例外は __cause__ に持つ
    ValueError
        今の評価か足すデータが無いか読めない場合, モデルが 1 つも無い場合,
        足すデータの種類が今の評価と違う場合, 今の評価にある列が足すデータに
        無い場合, key_columns の列が今の評価に無い場合, 足すデータの値と合わせ
        ると, 前からある値を学習のときと同じようには読めなくなる場合, 正解に
        知らないクラスがある場合. フォルダと組では, モデルが予測に使う列が無い
        場合, 置き方が今の評価と違う場合, 知らない領域の値がある場合, 画像と
        領域を組にできないか画素が合わない場合, 渡したデータのフォルダの中に
        書こうとした場合も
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
        "unit": "件" if evaluation.is_dir() else "行", "notes": [],
        "reason": None, "reason_model": None
    }

    try:
        kind = chosen_kind(evaluation, path, compared)
        held = plain_options(evaluation_options or {})
        own = own_options if kind == "rows" else merged_options
        given = own(compared[0].bundle, options or {})
        if kind != "rows":
            # 「.」で終わる場所でも, フォルダの名前が分かるように
            evaluation, path = (Path(os.path.abspath(place))
                                for place in (evaluation, path))
            for model in compared:
                with reading(model.place, model.path.name, model.position):
                    check_bundle(model.bundle, model.path)
            check_outside(final, input_folders(kind, [
                (EVALUATION, evaluation, held, None),
                (ADDED, path, given, None),
                *((model.place, model.path, model.options, model.position)
                  for model in compared)
            ]))
        add = {"rows": add_rows, "folders": add_folders,
               "pairs": add_pairs}[kind]
        with written_folder(final) as writing:
            side = add(evaluation, path, writing, compared, held, given, keys,
                       result)
    except NotSetAside as error:
        result["reason"] = str(error)
        result["reason_model"] = getattr(error, "position", None)
        return result
    result["evaluation"] = {**side, "path": str(final / side["path"])}
    result["added"] = side["rows"] - result["before"]

    return result
