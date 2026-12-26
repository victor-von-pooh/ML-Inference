"""
評価に使う行に, 列を足した新しいデータから, 足した列の値を入れる

「この項目を足すと良くなるか」という問いでは, 新しいモデルが使う列が, 前に
取り分けた評価の行に無い. 新しいデータから同じ行を前からある列の中身で探し,
評価の CSV の後ろに足した列を書けば, 前のモデルも新しいモデルも同じ行で測れる.
取り違えた行の値を入れると比べた結果が全て間違うので, 1 つに決まらない行と,
新しいモデルが学習に使った行は外す
"""
import contextlib
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from ml_eda import row_digests

from ml_inference.bundle import Bundle, load_bundle
from ml_inference.class_labels import (
    class_names, matched_names, rewriting_steps
)
from ml_inference.csv_rows import added_options, joined, with_added
from ml_inference.evaluation import (
    EvaluationRows, derived_names, derived_specs, exact_numbers, is_number,
    plain_column, plain_rows, table_data, table_rows
)
from ml_inference.learned_types import is_narrow, shortest
from ml_inference.row_links import linked_rows, loose_codes
from ml_inference.set_aside import (
    KEPT_OPTIONS, NO_ROWS, NOT_PLAIN, NOT_TABLE, NotSetAside, ReadTable,
    as_csv, changed_words, check_file, content_columns, group_name,
    plain_options, read_table, repeated_codes, same_rows, side_files,
    side_names, uses_other_rows, written_labels, written_rows
)

# 外した理由 (結果の辞書の鍵. 1 つの行に 2 つ当てはまれば, 先のものに数える)
LEFT_OUT = ("learned", "undecided", "missing")

# 列の値を入れられない理由の文の終わり (取り分けの理由の終わりと置き換える)
SET_ASIDE_END = "評価に使う行を取り分けられません。"
END = "評価に使う行に、新しい列の値を入れられません。"

# 列の値を入れられない理由の文
NO_COLUMNS = f"新しいデータに、評価に使う行に無い列がないので、{END}"
NO_RECORD = (
    "新しいモデルがどの行を学習に使ったかを見分けられません。学習に使った行が"
    f"評価に混ざりうるので、{END}"
)
EDITED = (
    "新しいモデルを学習した後に、データの中身が変わっています。どの行を学習に"
    f"使ったかを見分けられないので、{END}"
)
OTHER_ROWS = (
    "新しいモデルは前後の行の値も使って予測します。行を抜き出すと予測が変わる"
    f"ので、{END}"
)
CHANGED = (
    "行を抜き出すと、新しいモデルが元のデータと違う値として読む列があるので、"
    f"{END}"
)
NONE_LEFT = f"新しいデータから同じ行を決められる評価の行が無いので、{END}"
NO_REST = f"評価に使う行を除くと、学習に使う行が残らないので、{END}"


@dataclass
class Matches:
    # 評価の行ごとの, 新しいデータの同じ行の位置 (決められない行は -1)
    places: np.ndarray
    # 評価の行ごとの, 前からある列の中身が同じ全ての行の位置
    found: list[list[int]]


def own_options(bundle: Bundle, options: dict) -> dict:
    """
    前の問題の推論パッケージで, 新しいデータを読む設定を返す関数

    列の位置や名前を決める設定は前のデータのものなので, 使うと足した列が
    読まれない

    Parameters
    ----------
    bundle: Bundle
        前の問題の推論パッケージ
    options: dict
        新しいデータの読み込みの設定

    Returns
    ----------
    result: dict
        列の役割と作り方だけを引き継ぎ, 他は打ち消した設定
    """
    recorded = (bundle.dataset.info.get("source") or {}).get("options") or {}
    result = plain_options({
        **{key: "infer" if key == "header" else None for key in recorded},
        **{key: recorded[key] for key in KEPT_OPTIONS if key in recorded},
        **options
    })

    return result


def read_new(
    previous: Bundle, bundle: Optional[Bundle], path: Path, options: dict
) -> tuple[ReadTable, dict]:
    """
    列を足した新しいデータを読み, 学習に使った行を照らす関数

    Parameters
    ----------
    previous: Bundle
        前の問題の推論パッケージ
    bundle: Optional[Bundle]
        新しいデータで学習した推論パッケージ (学習の前なら None)
    path: Path
        新しいデータ
    options: dict
        その読み込みの設定

    Returns
    ----------
    found: tuple[ReadTable, dict]
        読んだ表 (学習の前なら, 学習に使った行は無い) と, 使った設定

    Raises
    ----------
    NotSetAside
        1 つの表ではない場合, 前後の行の値を使うモデルの場合と, 学習に使っ
        た行を見分けられない場合
    ValueError
        読めない場合
    """
    if bundle is None:
        merged = own_options(previous, options)
        table = read_table(previous, path, merged)
        table = replace(table, learned=np.zeros(len(table.order), dtype=bool))
        return table, merged

    if uses_other_rows(bundle):
        raise NotSetAside(OTHER_ROWS)
    # 学習に使った行を 1 つでも見分けられなければ, 評価に混ざりうる
    recorded = bundle.dataset.info.get("source") or {}
    merged = plain_options({**(recorded.get("options") or {}), **options})
    try:
        table = read_table(bundle, path, merged)
    except NotSetAside as error:
        if str(error) in (NOT_TABLE, NO_ROWS, NOT_PLAIN):
            raise
        raise NotSetAside(NO_RECORD) from error
    if not table.sure:
        raise NotSetAside(NO_RECORD)
    if table.missing:
        raise NotSetAside(EDITED)

    return table, merged


def read_evaluation(path: Path, options: dict) -> ReadTable:
    """
    評価の CSV を, 推論パッケージに依らずに読む関数

    Parameters
    ----------
    path: Path
        評価の CSV
    options: dict
        読み込みの設定

    Returns
    ----------
    table: ReadTable
        読んだ表 (モデルに渡す値は無い)

    Raises
    ----------
    NotSetAside
        行を書いてある文字のまま取り出せない場合
    ValueError
        読めない場合
    """
    data = table_data(path, options)
    if data.source.get("loader") != "csv":
        raise NotSetAside(NOT_PLAIN)
    rows = table_rows(path, options, data)
    none = np.zeros(len(rows.frame), dtype=bool)
    table = ReadTable(rows, data, rows.frame, {}, np.arange(len(none)), ~none,
                      none, True, 0)

    return table


def file_columns(rows: EvaluationRows, options: dict) -> list[str]:
    """
    ファイルに書いてある列の名前を返す関数

    Parameters
    ----------
    rows: EvaluationRows
        読んだ表
    options: dict
        読み込みの設定

    Returns
    ----------
    names: list[str]
        読み込みの設定で作る列を除いた, 列の名前
    """
    made = derived_names(options)
    names = [name for name in rows.frame.columns if name not in made]

    return names


def joint_column(
    first: EvaluationRows, second: EvaluationRows, name: str
) -> pd.Series:
    """
    2 つの表の同じ列を, 値の書き方をそろえてつなぐ関数

    一部の行だけの列は, 元の表と違う型で読まれることがある (「不明」の行が
    無ければ, 文字の列が数の列になる). 型が違えば, 書かれている文字で比べる

    Parameters
    ----------
    first: EvaluationRows
        先に並べる表
    second: EvaluationRows
        後ろに並べる表
    name: str
        列の名前

    Returns
    ----------
    joint: pd.Series
        つないだ列 (同じ値は同じ指紋になる)
    """
    # Excel などで数になった番号は, 先頭の 0 があったかが分からないので, どち
    # らも数で比べる
    lost = first.lost_zeros(name) or second.lost_zeros(name)
    columns = []
    for rows in (first, second):
        written = rows.frame[name] if lost else rows.written(name)
        column = exact_numbers(written, rows.texts.get(name))
        columns.append(shortest(column) if is_narrow(column) else column)
    if is_number(columns[0]) != is_number(columns[1]):
        columns = [first.words(name), second.words(name)]

    joint = plain_column(pd.concat(columns, ignore_index=True))

    return joint


def compared_columns(
    previous: Bundle, evaluation: EvaluationRows, evaluation_options: dict,
    options: dict
) -> list[str]:
    """
    同じ行かを比べる, 前からある列の名前を返す関数

    Parameters
    ----------
    previous: Bundle
        前の問題の推論パッケージ
    evaluation: EvaluationRows
        評価の行
    evaluation_options: dict
        評価の行の読み込みの設定
    options: dict
        新しいデータの読み込みの設定

    Returns
    ----------
    names: list[str]
        評価の CSV にある列. 読み込みの設定で作った正解は, 評価の CSV では
        後ろに足した列なので除く (元の列を比べる)
    """
    recorded = (previous.dataset.info.get("source") or {}).get("options")
    made = {*derived_names(recorded or {}), *derived_names(options)}
    names = [name for name in file_columns(evaluation, evaluation_options)
             if name not in made or name not in previous.targets]

    return names


def check_columns(names: list[str], new: EvaluationRows) -> None:
    """
    前からある列が, 新しいデータに全てあるかを確かめる関数

    Parameters
    ----------
    names: list[str]
        前からある列の名前
    new: EvaluationRows
        新しいデータ

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        無い列がある場合
    """
    absent = [name for name in names if name not in new.frame.columns]
    if absent:
        raise NotSetAside(
            f"前からある列 ({'、'.join(absent[:3])}) が新しいデータに無いので"
            "、評価に使う行に、新しい列の値を入れられません。"
        )


def row_keys(
    previous: Bundle, evaluation: EvaluationRows, new: EvaluationRows,
    evaluation_options: dict, options: dict
) -> tuple[list[tuple], list[tuple]]:
    """
    前からある列の中身が全て同じ行に, 同じ鍵を付ける関数

    Parameters
    ----------
    previous: Bundle
        前の問題の推論パッケージ
    evaluation: EvaluationRows
        評価の行
    new: EvaluationRows
        新しいデータ
    evaluation_options: dict
        評価の行の読み込みの設定
    options: dict
        新しいデータの読み込みの設定

    Returns
    ----------
    keys: tuple[list[tuple], list[tuple]]
        評価の行と, 新しいデータの行の鍵

    Raises
    ----------
    NotSetAside
        前からある列が新しいデータに無い場合
    """
    names = compared_columns(previous, evaluation, evaluation_options,
                             options)
    check_columns(names, new)
    targets = [name for name in previous.targets if name in names]

    # 前処理で名前を変えたクラスは, 評価の CSV では変えた後の名前なので, 新し
    # いデータの正解にも同じ手順をかけて比べる
    labels = written_labels(previous, new, {}) if (
        previous.form == "class" and targets and rewriting_steps(previous)
    ) else {}
    count = len(evaluation.frame)
    parts = [
        matched_names(evaluation.written(name), class_names(previous)).tolist()
        + values.tolist() for name, values in labels.items()
    ]
    names = [name for name in names if name not in labels]
    joint = pd.DataFrame({
        name: joint_column(evaluation, new, name) for name in names
    })
    keys = list(zip(row_digests(joint, names), *parts))

    return keys[:count], keys[count:]


def match_rows(
    first: list[tuple], second: list[tuple], added: list[bytes]
) -> Matches:
    """
    評価の行ごとに, 新しいデータの同じ行を探す関数

    Parameters
    ----------
    first: list[tuple]
        評価の行の鍵
    second: list[tuple]
        新しいデータの行の鍵
    added: list[bytes]
        新しいデータの行ごとの, 足した列の値の指紋

    Returns
    ----------
    matches: Matches
        同じ行の位置. 前からある列の中身が同じ行が 2 つ以上あっても, 足した
        列の値まで同じなら, どれを選んでも同じなので初めの行にする
    """
    same: dict[tuple, list[int]] = {}
    for place, key in enumerate(second):
        same.setdefault(key, []).append(place)
    found = [same.get(key, []) for key in first]
    places = np.array([
        rows[0] if len({added[row] for row in rows}) == 1 else -1
        for rows in found
    ], dtype=np.int64)
    matches = Matches(places, found)

    return matches


def new_codes(
    previous: Bundle, bundle: Optional[Bundle], evaluation: EvaluationRows,
    table: ReadTable, evaluation_options: dict, options: dict
) -> list[np.ndarray]:
    """
    新しいデータの, 学習と評価に分けて置けない行に同じ番号を付ける関数

    Parameters
    ----------
    previous: Bundle
        前の問題の推論パッケージ
    bundle: Optional[Bundle]
        新しいデータで学習した推論パッケージ
    evaluation: EvaluationRows
        評価の行
    table: ReadTable
        新しいデータ
    evaluation_options: dict
        評価の行の読み込みの設定
    options: dict
        新しいデータの読み込みの設定

    Returns
    ----------
    codes: list[np.ndarray]
        決まりごとの, 行の番号

    Raises
    ----------
    NotSetAside
        重複した行を落とす前の前処理をかけられない場合
    """
    # 前からある列の中身が同じ行 (足した列だけが違う行と, 書き方だけが違う
    # 行も)
    names = [name for name in content_columns(previous, evaluation,
                                              evaluation_options)
             if name in table.rows.frame.columns]
    codes = [loose_codes(plain_rows(table.rows, names), names)]

    # 同じまとまり, 同じ文, 前処理が重複とみなす行 (取り分けたときと同じ)
    codes += same_rows(previous, table, options)
    codes += repeated_codes(previous, table, options)
    if bundle is not None:
        codes += repeated_codes(bundle, table, options)

    return codes


def left_out_rows(
    previous: Bundle, evaluation: EvaluationRows, matches: Matches,
    learned: np.ndarray
) -> dict[str, np.ndarray]:
    """
    外す評価の行を, 理由ごとに返す関数

    Parameters
    ----------
    previous: Bundle
        前の問題の推論パッケージ
    evaluation: EvaluationRows
        評価の行
    matches: Matches
        match_rows の結果
    learned: np.ndarray
        新しいデータの行ごとの, 学習に使った行か, それとつながる行か

    Returns
    ----------
    left_out: dict[str, np.ndarray]
        LEFT_OUT の理由から, 評価の行ごとの真偽値 (1 つの行は 1 つの理由に
        だけ数える)
    """
    marks = {
        "learned": np.array([bool(learned[rows].any()) for rows in (
            np.array(places, dtype=np.int64) for places in matches.found
        )], dtype=bool),
        "undecided": np.array([len(rows) > 1 for rows in matches.found],
                              dtype=bool) & (matches.places < 0),
        "missing": np.array([not rows for rows in matches.found], dtype=bool)
    }

    # 前の行の値を使うモデルが違う行の値を使わないように, まとまりで分けた
    # 推論パッケージではまとまりごと外す
    column = group_name(previous)
    codes = [] if column not in evaluation.frame.columns else [
        loose_codes(plain_rows(evaluation, [column]), [column])
    ]
    counted = np.zeros(len(matches.places), dtype=bool)
    left_out = {}
    for name in LEFT_OUT:
        left_out[name] = linked_rows(marks[name], codes) & ~counted
        counted |= left_out[name]

    return left_out


def widened_file(
    path: Path, table: ReadTable, options: dict, kept: np.ndarray,
    cells: pd.DataFrame, made: Sequence[dict]
) -> tuple[bytes, dict]:
    """
    選んだ評価の行の後ろに, 足した列を書いた CSV の中身を作る関数

    Parameters
    ----------
    path: Path
        評価の CSV
    table: ReadTable
        評価の行
    options: dict
        その読み込みの設定
    kept: np.ndarray
        書く行の位置
    cells: pd.DataFrame
        kept の順の, 足した列に書く文字
    made: Sequence[dict]
        新しいデータの読み込みの設定のうち, 足す列を作る設定

    Returns
    ----------
    file: tuple[bytes, dict]
        中身と読み込みの設定

    Raises
    ----------
    NotSetAside
        評価の CSV の文字コードや区切り文字で書けない場合
    """
    rows = written_rows(path, table, options)
    source = table.data.source
    fixed = {**options, "encoding": source["encoding"], "sep": source["sep"]}
    names = list(cells.columns)
    values = cells.astype(object).where(cells.notna(), "").to_numpy()
    try:
        header = rows.header and with_added(rows, rows.header, names)
        records = [with_added(rows, rows.rows[place], line)
                   for place, line in zip(kept, values)]
    except ValueError as error:
        raise NotSetAside(NOT_PLAIN) from error
    if names:
        fixed = added_options(rows, fixed, file_columns(table.rows, options),
                              names)
    if made:
        fixed["derive"] = [*derived_specs(options), *made]

    return joined(rows, records, header), fixed


def check_values(
    new: EvaluationRows, picked: np.ndarray, wide: EvaluationRows,
    names: list[str]
) -> None:
    """
    書いた評価の行の足した列が, 新しいデータの同じ行と同じ値で読まれるかを
    確かめる関数

    Parameters
    ----------
    new: EvaluationRows
        新しいデータ (CSV を読んだもの)
    picked: np.ndarray
        評価の行ごとの, 新しいデータの同じ行の位置
    wide: EvaluationRows
        読み直した評価の行
    names: list[str]
        足した列の名前

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        列が無いか, 値が違う場合
    """
    if not set(names) <= set(wide.frame.columns):
        raise NotSetAside(NOT_PLAIN)
    chosen = EvaluationRows(
        new.frame.iloc[picked].reset_index(drop=True), "行",
        texts=new.texts.iloc[picked].reset_index(drop=True)
    )
    joint = pd.DataFrame({
        name: joint_column(chosen, wide, name) for name in names
    })
    digests = row_digests(joint, names)
    if digests[:len(picked)] != digests[len(picked):]:
        raise NotSetAside(CHANGED)


def check_inputs(
    bundle: Bundle, table: ReadTable, picked: np.ndarray, path: Path,
    options: dict
) -> None:
    """
    新しいモデルが, 書いた評価の行を元のデータと同じ値で受け取ることを確か
    める関数

    Parameters
    ----------
    bundle: Bundle
        新しいデータで学習した推論パッケージ
    table: ReadTable
        新しいデータ
    picked: np.ndarray
        評価の行ごとの, 新しいデータの同じ行の位置
    path: Path
        書いた評価の CSV
    options: dict
        その読み込みの設定

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        モデルに渡す値が変わる場合
    """
    recorded = bundle.dataset.info.get("source") or {}
    merged = plain_options({**(recorded.get("options") or {}), **options})
    try:
        again = read_table(bundle, path, merged)
    except NotSetAside as error:
        raise NotSetAside(CHANGED) from error

    # 読み込みの設定などで値が行の並びに依ると, 間の行を外すと違う値になる
    ready = table.ready[picked]
    same = np.array_equal(again.ready, ready) and all(
        same_values(again.inputs[name][ready], array[picked][ready])
        for name, array in table.inputs.items()
    )
    if not same:
        raise NotSetAside(CHANGED)


def same_values(first: np.ndarray, second: np.ndarray) -> bool:
    """
    モデルに渡す値が, 小数の最後の桁のずれを除いて同じかを返す関数

    Parameters
    ----------
    first: np.ndarray
        値
    second: np.ndarray
        比べる値

    Returns
    ----------
    same: bool
        同じか
    """
    if first.dtype.kind != "f":
        return bool(np.array_equal(first, second))
    same = first.shape == second.shape and bool(np.allclose(
        first, second, rtol=1e-5, atol=1e-6, equal_nan=True
    ))

    return same


def chosen_rows(
    previous: Bundle, bundle: Optional[Bundle], evaluation: EvaluationRows,
    table: ReadTable, evaluation_options: dict, options: dict,
    names: list[str], result: dict
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    評価の行と同じ行を新しいデータから探し, 残す評価の行を選ぶ関数

    Parameters
    ----------
    previous: Bundle
        前の問題の推論パッケージ
    bundle: Optional[Bundle]
        新しいデータで学習した推論パッケージ
    evaluation: EvaluationRows
        評価の行
    table: ReadTable
        新しいデータ
    evaluation_options: dict
        評価の行の読み込みの設定
    options: dict
        新しいデータの読み込みの設定
    names: list[str]
        足した列の名前
    result: dict
        widen_evaluation の値 (left_out を書き込む)

    Returns
    ----------
    chosen: tuple[np.ndarray, dict[str, np.ndarray]]
        残す評価の行の位置と, 新しいデータの行の位置 (evaluation は残す行ご
        との同じ行, rest は評価の行とつながらない行)

    Raises
    ----------
    NotSetAside
        前からある列が新しいデータに無い場合と, 残る行が無い場合
    """
    first, second = row_keys(previous, evaluation, table.rows,
                             evaluation_options, options)
    matches = match_rows(first, second, row_digests(
        plain_rows(table.rows, names), names
    ) if names else [b""] * len(second))
    codes = new_codes(previous, bundle, evaluation, table,
                      evaluation_options, options)
    left_out = left_out_rows(previous, evaluation, matches,
                             linked_rows(table.learned, codes))
    result["left_out"] = {name: int(rows.sum())
                          for name, rows in left_out.items()}
    kept = np.flatnonzero(~np.any(list(left_out.values()), axis=0))
    if not len(kept):
        raise NotSetAside(NONE_LEFT)

    # 評価から外した行も, 新しいモデルの学習には渡さない
    held = np.zeros(len(table.order), dtype=bool)
    held[[place for rows in matches.found for place in rows]] = True
    places = {"evaluation": matches.places[kept],
              "rest": np.flatnonzero(~linked_rows(held, codes))}

    return kept, places


def write_rest(
    path: Path, table: ReadTable, options: dict,
    places: dict[str, np.ndarray], wide: pd.DataFrame,
    targets: Sequence[str], added: Sequence[str], target: Path
) -> dict:
    """
    新しいモデルを学習する残りの行を書き, 評価の行と同じ種類の値で読まれる
    ことを確かめる関数

    Parameters
    ----------
    path: Path
        新しいデータの CSV
    table: ReadTable
        読んだ新しいデータ
    options: dict
        その読み込みの設定
    places: dict[str, np.ndarray]
        chosen_rows の行の位置
    wide: pd.DataFrame
        足した列を書いた評価の行
    targets: Sequence[str]
        目的変数の名前
    added: Sequence[str]
        足した列の名前
    target: Path
        書く場所

    Returns
    ----------
    side: dict
        path (ファイルの名前), rows, options

    Raises
    ----------
    NotSetAside
        残りの行が無い場合と, 書いてある文字のまま取り出せない場合と, 評価の
        行と違う種類の値で読まれる列がある場合
    """
    if not len(places["rest"]):
        raise NotSetAside(NO_REST)
    none = {**places, "evaluation": places["evaluation"][:0]}
    raw, fixed = side_files(path, table, options, none, {})["rest"]
    target.write_bytes(raw)
    rest = check_file(target, fixed, table, places["rest"], ())

    # 正解の列は, 評価の行だけ名前を変えていることがあるので比べない. 前から
    # ある列は, 評価の行でも残りの行でも数なら, 元のデータで文字でもよい
    lost = [
        name for name in changed_words(
            table, places, rest.frame, wide,
            {name: np.array([]) for name in targets}
        ) if name in added or not (
            is_number(rest.frame[name]) and is_number(wide[name])
        )
    ]
    if lost:
        raise NotSetAside(
            "評価に使う行と残りの行で、書き方か種類が違って読まれる列 "
            f"({'、'.join(lost[:3])}) があるので、評価に使う行に、新しい列の値"
            "を入れられません。"
        )
    side = {"path": target.name, "rows": len(places["rest"]),
            "options": fixed}

    return side


def write_wide(
    previous: Bundle, bundle: Optional[Bundle], evaluation: Path, path: Path,
    directory: Path, evaluation_options: dict, options: dict, result: dict
) -> dict[str, dict]:
    """
    足した列を書いた評価の CSV と, 学習の前なら残りの行の CSV を書く関数

    Parameters
    ----------
    previous: Bundle
        前の問題の推論パッケージ
    bundle: Optional[Bundle]
        新しいデータで学習した推論パッケージ
    evaluation: Path
        評価の CSV
    path: Path
        新しいデータ
    directory: Path
        書くディレクトリ
    evaluation_options: dict
        評価の CSV の読み込みの設定
    options: dict
        新しいデータの読み込みの設定
    result: dict
        widen_evaluation の値 (total, left_out, columns を書き込む)

    Returns
    ----------
    sides: dict[str, dict]
        evaluation と rest の, path (ファイルの名前), rows, options

    Raises
    ----------
    NotSetAside
        列の値を入れられない場合
    ValueError
        読めない場合
    """
    before = read_evaluation(evaluation, evaluation_options)
    result["total"] = len(before.order)
    if path.is_dir():
        raise NotSetAside(NOT_TABLE)
    try:
        table, options = read_new(previous, bundle, path, options)
    except (NotSetAside, ValueError):
        # 前からある列が無いために読めないなら, その列を先に知らせる
        with contextlib.suppress(ValueError):
            check_columns(compared_columns(
                previous, before.rows, evaluation_options, options
            ), table_rows(path, options))
        raise

    # 足した列. 読み込みの設定で作る列は, 作り方を評価の行の設定にも足す
    known = {*before.rows.frame.columns, *previous.targets}
    names = [name for name in file_columns(table.rows, options)
             if name not in known]
    made = [spec for spec in derived_specs(options)
            if str(spec.get("name")) not in known]
    result["columns"] = [*names, *(str(spec["name"]) for spec in made)]
    # 学習の前なら, 列が足されていなくても評価の行を除いた残りの行が要る
    if not result["columns"] and bundle is not None:
        raise NotSetAside(NO_COLUMNS)
    kept, places = chosen_rows(previous, bundle, before.rows, table,
                               evaluation_options, options, names, result)

    # CSV でないデータは, 先に全体を CSV にする
    csv_names = side_names(path)
    new, plain = table, directory / "table.csv"
    if table.data.source["loader"] != "csv":
        new, options = as_csv(table, options, plain)
        path = plain
    if new.rows.texts.empty:
        raise NotSetAside(NOT_PLAIN)

    # 評価の行を書き, 読み直して確かめる
    raw, changed = widened_file(
        evaluation, before, evaluation_options, kept,
        new.rows.texts[names].iloc[places["evaluation"]], made
    )
    wide = directory / csv_names["evaluation"]
    wide.write_bytes(raw)
    again = check_file(wide, changed, before, kept, names)
    check_values(new.rows, places["evaluation"], again, names)
    sides = {"evaluation": {"path": wide.name, "rows": len(kept),
                            "options": changed}}
    if bundle is None:
        sides["rest"] = write_rest(
            path, new, options, places, again.frame, previous.targets, names,
            directory / csv_names["rest"]
        )
    else:
        check_inputs(bundle, table, places["evaluation"], wide, changed)
    plain.unlink(missing_ok=True)

    return sides


def widen_evaluation(
    previous: Union[str, Path, Bundle], evaluation: Union[str, Path],
    path: Union[str, Path], directory: Union[str, Path],
    bundle: Optional[Union[str, Path, Bundle]] = None,
    evaluation_options: Optional[dict] = None, options: Optional[dict] = None
) -> dict:
    """
    取り分けた評価の行に, 列を足した新しいデータから, 足した列の値を入れて
    CSV に書く関数

    同じ行かどうかは, 前からある列の中身が全て同じかで決める (日付や数の
    書き方の違いは, 同じ値とみなす)

    Parameters
    ----------
    previous: Union[str, Path, Bundle]
        評価の行を取り分けた, 前の問題の推論パッケージかそのディレクトリ
    evaluation: Union[str, Path]
        set_aside_rows か, この関数が書いた評価の CSV
    path: Union[str, Path]
        列を足した新しいデータ (表のファイル)
    directory: Union[str, Path]
        CSV を書くディレクトリ (新しく作る). CSV の名前は, 新しいデータの
        名前の後ろに _evaluation と _rest を付けたもの
    bundle: Optional[Union[str, Path, Bundle]] = None
        新しいデータで学習した推論パッケージ. 渡すと, 学習に使った行を評価
        から外す. 渡さなければ学習の前とみなし, 評価の行を除いた残りの行も
        書く (残りの行だけで学習すれば, 評価の行を外さずに測れる)
    evaluation_options: Optional[dict] = None
        評価の CSV の読み込みの設定 (set_aside_rows の返した options)
    options: Optional[dict] = None
        新しいデータの読み込みの設定

    Returns
    ----------
    result: dict
        - evaluation: 足した列を書いた評価の path (CSV の場所), rows (行の
          数), options (measure_bundle に渡す読み込みの設定). 元の行は書いて
          ある文字のまま. 書けなければ None
        - rest: 新しいデータから, 評価の行と, それと同じ中身の行を除いた残り
          の path, rows, options. bundle を渡した場合と, 書けなければ None
        - total: 元の評価の行の数
        - left_out: 評価から外した行の数. learned (新しいモデルが学習か検証
          に使った行と, その行と前からある列の中身が同じ行), undecided (前
          からある列の中身が同じ行が 2 つ以上あり, 足した列の値が違うので
          決められない行), missing (同じ中身の行が新しいデータに無い行).
          まとまりで分けた推論パッケージでは, まとまりごと外す
        - columns: 足した列の名前 (読み込みの設定で作る列も含む). 学習の前
          なら, 足した列が無くても評価の行と残りの行を書く
        - reason: 書けない理由の文 (書けたら None)

    Raises
    ----------
    FileExistsError
        ディレクトリが既にある場合
    ValueError
        データが無いか読めない場合と, 推論パッケージの使う列が無い場合
    """
    if not isinstance(previous, Bundle):
        previous = load_bundle(previous)
    if bundle is not None and not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    places = [Path(place).expanduser() for place in (evaluation, path)]
    for place in places:
        if not place.exists():
            raise ValueError(f"{place} がありません。")
    final = Path(directory).expanduser().resolve()
    if final.exists():
        raise FileExistsError(f"{final} は既にあります。")

    # 途中の失敗で書きかけを残さないように, 別の名前で書いてから移す
    writing = final.with_name(f".{final.name}.writing")
    if writing.exists():
        shutil.rmtree(writing)
    result: dict[str, Any] = {
        "evaluation": None, "rest": None, "total": 0,
        "left_out": dict.fromkeys(LEFT_OUT, 0), "columns": [], "reason": None
    }
    try:
        writing.mkdir(parents=True)
        sides = write_wide(
            previous, bundle, *places, writing,
            plain_options(evaluation_options or {}), options or {}, result
        )
        writing.rename(final)
    except NotSetAside as error:
        result["reason"] = str(error).replace(SET_ASIDE_END, END)
        return result
    finally:
        shutil.rmtree(writing, ignore_errors=True)
    for name, side in sides.items():
        result[name] = {**side, "path": str(final / side["path"])}

    return result
