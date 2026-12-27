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
from ml_inference.csv_rows import (
    added_options, in_utf8, joined, with_added
)
from ml_inference.evaluation import (
    EvaluationRows, exact_numbers, plain_column, plain_rows, table_data,
    table_rows
)
from ml_inference.learned_types import is_narrow, shortest
from ml_inference.row_links import linked_rows, loose_codes, near_rows
from ml_inference.set_aside import (
    KEPT_OPTIONS, NO_ROWS, NOT_PLAIN, NOT_TABLE, NotSetAside, ReadTable,
    as_csv, changed_words, check_file, content_columns, group_name,
    plain_options, read_table, repeated_codes, same_rows, side_files,
    side_names, uses_other_rows, written_labels, written_rows
)
from ml_inference.written import derived_names, derived_specs, is_number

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
    "行を抜き出すと、{}が元のデータと違う値として読む列があるので、" + END
)
NEW_MODEL, PREVIOUS_MODEL = "新しいモデル", "前のモデル"
NO_REST = f"評価に使う行を除くと、学習に使う行が残らないので、{END}"

# 測れる行が半分より少ないときの文. 理由ごとの行の数と, 次にすることを続ける
FEW_LEFT = (
    "評価に使う {total:,} 行のうち、測れるのは {kept:,} 行だけです ({counts})。"
    "残った行が偏っているかもしれないので、前のモデルとは比べません。{advice}"
)
NONE_LEFT = "評価に使う {total:,} 行は、どれも測れません ({counts})。{advice}"
COUNTS = {
    "learned": "新しいモデルが学習に使った行が {:,} 行",
    "undecided": "同じ行を 1 つに決められない行が {:,} 行",
    "missing": "新しいデータに見つからない行が {:,} 行"
}
ADVICE = {
    "learned": (
        "新しいデータから評価に使う行を除き、残りの行で学習し直すと測れます。"
    ),
    "undecided": (
        "前からある列の値が全て同じ行が新しいデータに 2 つ以上あります。行を"
        "見分けられる番号などの列を、前のデータにも新しいデータにも入れて"
        "ください。"
    ),
    "missing": (
        "評価に使う行も入ったデータに、前からある列の値と書き方を変えずに列を"
        "足すと見つかります。"
    )
}
OTHER_VALUES = (
    "列「{}」の値か書き方が前のデータと違います。前のデータとそろえると見つか"
    "ります。"
)

# 小数で 1 ずつ数えられる整数の上限. これより大きい番号は, 小数で読まれると下の
# 桁が落ち, 別の番号と同じ値になる
LARGEST = 2 ** 53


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


def rounded(column: pd.Series) -> np.ndarray:
    """
    小数で読まれて, 下の桁が落ちたかもしれない値の行を返す関数

    Parameters
    ----------
    column: pd.Series
        読んだ列

    Returns
    ----------
    marks: np.ndarray
        行ごとの真偽値 (小数の列でなければ全て偽)
    """
    if not pd.api.types.is_float_dtype(column):
        return np.zeros(len(column), dtype=bool)
    marks = column.abs().ge(LARGEST).fillna(False).to_numpy(dtype=bool)

    return marks


def joint_column(
    first: EvaluationRows, second: EvaluationRows, name: str
) -> pd.Series:
    """
    2 つの表の同じ列を, 値の書き方をそろえてつなぐ関数

    一部の行だけの列は, 元の表と違う型で読まれることがある (「不明」の行が
    無ければ, 文字の列が数の列になる). 型が違うか, 小数で読まれて番号の下の桁
    が落ちていれば, 書かれている文字で比べる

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
    blurred = not lost and any(
        rounded(rows.frame[name]).any() for rows in (first, second)
    )
    if blurred or is_number(columns[0]) != is_number(columns[1]):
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


def joint_rows(
    previous: Bundle, evaluation: EvaluationRows, new: EvaluationRows,
    evaluation_options: dict, options: dict
) -> pd.DataFrame:
    """
    評価の行と新しいデータの行の, 前からある列をつないだ表を作る関数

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
    joint: pd.DataFrame
        評価の行の後に新しいデータの行を並べた表 (全ての列が同じなら, 同じ
        行とみなす)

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
    joint = pd.DataFrame({
        name: pd.Series([
            *matched_names(evaluation.written(name), class_names(previous)),
            *labels[name]
        ], dtype=object) if name in labels
        else joint_column(evaluation, new, name) for name in names
    })

    return joint


def added_digests(rows: EvaluationRows, names: list[str]) -> list[bytes]:
    """
    新しいデータの行ごとに, 足した列の値の指紋を返す関数

    Parameters
    ----------
    rows: EvaluationRows
        新しいデータ
    names: list[str]
        足した列の名前

    Returns
    ----------
    digests: list[bytes]
        指紋 (足した列が無ければ, 全て同じ)
    """
    if not names:
        return [b""] * len(rows.frame)
    frame = plain_rows(rows, names)
    for name in names:
        if rounded(rows.frame[name]).any() and name in rows.texts.columns:
            frame[name] = rows.words(name)
    digests = row_digests(frame, names)

    return digests


def match_rows(
    joint: pd.DataFrame, count: int, added: list[bytes], blurred: np.ndarray
) -> Matches:
    """
    評価の行ごとに, 新しいデータの同じ行を探す関数

    Parameters
    ----------
    joint: pd.DataFrame
        joint_rows の表
    count: int
        評価の行の数
    added: list[bytes]
        新しいデータの行ごとの, 足した列の値の指紋
    blurred: np.ndarray
        新しいデータの行ごとの, 番号の下の桁が落ちているかもしれないか

    Returns
    ----------
    matches: Matches
        同じ行の位置. 前からある列の中身が同じ行が 2 つ以上あっても, 足した
        列の値まで同じなら, どれを選んでも同じなので初めの行にする
    """
    keys = row_digests(joint, list(joint.columns))
    same: dict[bytes, list[int]] = {}
    for place, key in enumerate(keys[count:]):
        same.setdefault(key, []).append(place)
    found = [same.get(key, []) for key in keys[:count]]
    places = np.array([
        rows[0] if len({added[row] for row in rows}) == 1
        and not blurred[rows].any() else -1 for rows in found
    ], dtype=np.int64)
    matches = Matches(places, found)

    return matches


def new_codes(
    previous: Bundle, bundle: Optional[Bundle], evaluation: EvaluationRows,
    table: ReadTable, evaluation_options: dict, options: dict
) -> tuple[list[np.ndarray], list[np.ndarray]]:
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
    codes: tuple[list[np.ndarray], list[np.ndarray]]
        決まりごとの行の番号と, 重複を落とす手順ごとの行の番号. 2 つ目では,
        先の手順で落ちた行も同じ会員の行などと同じ番号になる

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
    wide = []
    for model in (previous, bundle):
        if model is not None:
            repeats, others = repeated_codes(model, table, options)
            codes += repeats
            wide += others

    return codes, wide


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
        "undecided": np.array([bool(rows) for rows in matches.found],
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


def differing_column(joint: pd.DataFrame, count: int) -> Optional[str]:
    """
    その列だけを除けば, 評価の行の半分以上が新しいデータに見つかる列を返す
    関数

    Parameters
    ----------
    joint: pd.DataFrame
        joint_rows の表
    count: int
        評価の行の数

    Returns
    ----------
    name: Optional[str]
        最も多く見つかるようになる列. 1 つの列では決まらなければ None
    """
    # 列ごとの値に乱数を割り当てて足しておくと, 1 列を除いた和は引くだけで
    # 求まる
    rng = np.random.default_rng(0)
    parts = {}
    for name in joint.columns:
        digests = row_digests(joint[[name]], [name])
        codes, values = pd.factorize(np.array(digests, dtype=object))
        parts[name] = rng.integers(
            0, 2 ** 64, len(values), dtype=np.uint64
        )[codes]
    total = np.sum(list(parts.values()), axis=0, dtype=np.uint64)
    found = {
        name: int(np.isin((total - part)[:count], (total - part)[count:])
                  .sum())
        for name, part in parts.items()
    }
    best = max(found, key=lambda name: found[name])
    name = str(best) if found[best] * 2 >= count else None

    return name


def few_reason(
    left_out: dict[str, int], joint: pd.DataFrame, count: int
) -> Optional[str]:
    """
    測れる行が半分より少ないときの, 理由と次にすることの文を作る関数

    Parameters
    ----------
    left_out: dict[str, int]
        理由ごとの, 外す評価の行の数
    joint: pd.DataFrame
        joint_rows の表
    count: int
        評価の行の数

    Returns
    ----------
    reason: Optional[str]
        文. 半分以上を測れれば None
    """
    kept = count - sum(left_out.values())
    if kept * 2 >= count:
        return None

    # 学習に使った行のほかで半分より少なくなるなら, 学習し直しても測れない
    cause = "learned"
    if (kept + left_out["learned"]) * 2 < count:
        cause = max(("missing", "undecided"), key=lambda name: left_out[name])
    advice = ADVICE[cause]
    if cause == "missing":
        name = differing_column(joint, count)
        advice = advice if name is None else OTHER_VALUES.format(name)
    words = FEW_LEFT if kept else NONE_LEFT
    reason = words.format(total=count, kept=kept, counts="、".join(
        COUNTS[name].format(left_out[name]) for name in LEFT_OUT
        if left_out[name]
    ), advice=advice)

    return reason


def corrected_answers(
    previous: Bundle, joint: pd.DataFrame, missing: np.ndarray
) -> int:
    """
    見つからない評価の行のうち, 正解だけが新しいデータと違う行を数える関数

    Parameters
    ----------
    previous: Bundle
        前の問題の推論パッケージ
    joint: pd.DataFrame
        joint_rows の表
    missing: np.ndarray
        見つからない評価の行

    Returns
    ----------
    count: int
        正解を除いて比べると, 新しいデータに同じ行がある行の数
    """
    names = [name for name in joint.columns if name not in previous.targets]
    if not missing.any() or not names or len(names) == len(joint.columns):
        return 0
    keys = row_digests(joint, names)
    known = set(keys[len(missing):])
    count = sum(keys[place] in known for place in np.flatnonzero(missing))

    return count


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
        評価の CSV の区切り文字で書けない場合
    """
    rows = written_rows(path, table, options)
    source = table.data.source
    fixed = {**options, "encoding": source["encoding"], "sep": source["sep"]}
    names = list(cells.columns)
    values = cells.astype(object).where(cells.notna(), "").to_numpy()

    # 足した列に元の文字コードで書けない文字があれば, 全体を UTF-8 にする
    try:
        "".join([*names, *values.ravel()]).encode(rows.encoding)
    except UnicodeEncodeError:
        rows = in_utf8(rows)
        fixed["encoding"] = rows.encoding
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
        raise NotSetAside(CHANGED.format(NEW_MODEL))


def check_inputs(
    bundle: Bundle, table: ReadTable, picked: np.ndarray, path: Path,
    options: dict, model: str
) -> None:
    """
    モデルが, 書いた評価の行を元のデータと同じ値で受け取ることを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        モデルの推論パッケージ
    table: ReadTable
        元のデータ (bundle で読んだもの)
    picked: np.ndarray
        書いた評価の行ごとの, 元のデータの同じ行の位置
    path: Path
        書いた評価の CSV
    options: dict
        その読み込みの設定
    model: str
        モデルの呼び方 (理由の文に使う)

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
        raise NotSetAside(CHANGED.format(model)) from error

    # 読み込みの設定などで値が行の並びに依ると, 間の行を外すと違う値になる
    ready = table.ready[picked]
    same = np.array_equal(again.ready, ready) and all(
        same_values(again.inputs[name][ready], array[picked][ready])
        for name, array in table.inputs.items()
    )
    if not same:
        raise NotSetAside(CHANGED.format(model))


def check_previous(
    previous: Bundle, sources: Sequence[tuple[Path, dict, np.ndarray]],
    path: Path, options: dict
) -> None:
    """
    前のモデルが, 書いた評価の行を, 書く前と同じ値で受け取ることを確かめる
    関数

    前のモデルの値だけが変わると, 新しいモデルが実際より良く見える

    Parameters
    ----------
    previous: Bundle
        前の問題の推論パッケージ
    sources: Sequence[tuple[Path, dict, np.ndarray]]
        比べる元のデータの場所, 読み込みの設定, 書いた評価の行ごとの同じ行の
        位置. 前のモデルで読める初めのものと比べる (間の問いで足した列を前の
        モデルが使うなら, 元の評価の行は読めない)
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
    recorded = previous.dataset.info.get("source") or {}
    for source, given, picked in sources:
        merged = plain_options({**(recorded.get("options") or {}), **given})
        try:
            table = read_table(previous, source, merged)
        except (NotSetAside, ValueError):
            continue
        check_inputs(previous, table, picked, path, options, PREVIOUS_MODEL)
        return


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
        widen_evaluation の値 (left_out と corrected を書き込む)

    Returns
    ----------
    chosen: tuple[np.ndarray, dict[str, np.ndarray]]
        残す評価の行の位置と, 新しいデータの行の位置 (evaluation は残す行ご
        との同じ行, rest は評価の行とつながらない行)

    Raises
    ----------
    NotSetAside
        前からある列が新しいデータに無い場合と, 残る行が半分より少ない場合
    """
    count, frame = len(evaluation.frame), table.rows.frame
    joint = joint_rows(previous, evaluation, table.rows, evaluation_options,
                       options)
    # 書いてある文字が分からない表では, 桁の落ちた番号が誰のものか決められない
    blurred = np.zeros(len(frame), dtype=bool)
    for name in joint.columns:
        if name not in table.rows.texts.columns:
            blurred |= rounded(frame[name])
    matches = match_rows(joint, count, added_digests(table.rows, names),
                         blurred)
    codes, wide = new_codes(previous, bundle, evaluation, table,
                            evaluation_options, options)

    # 片方のモデルだけが欠損や条件の手順で先に落とす行も, 同じ会員の行なら,
    # 学習と評価に分けて置かない
    learned = linked_rows(table.learned, codes) | near_rows(table.learned,
                                                            wide)
    left_out = left_out_rows(previous, evaluation, matches, learned)
    result["left_out"] = {name: int(rows.sum())
                          for name, rows in left_out.items()}
    result["corrected"] = corrected_answers(previous, joint,
                                            left_out["missing"])
    reason = few_reason(result["left_out"], joint, count)
    if reason is not None:
        raise NotSetAside(reason)
    kept = np.flatnonzero(~np.any(list(left_out.values()), axis=0))

    # 評価から外した行も, 新しいモデルの学習には渡さない
    held = np.zeros(len(table.order), dtype=bool)
    held[[place for rows in matches.found for place in rows]] = True
    held = linked_rows(held, codes)
    places = {"evaluation": matches.places[kept],
              "rest": np.flatnonzero(~(held | near_rows(held, wide)))}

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
    given, given_options = path, options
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
        check_inputs(bundle, table, places["evaluation"], wide, changed,
                     NEW_MODEL)
    check_previous(previous, [
        (evaluation, evaluation_options, kept),
        (given, own_options(previous, given_options), places["evaluation"])
    ], wide, changed)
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
        - corrected: missing のうち, 正解だけが新しいデータと違う行の数
        - columns: 足した列の名前 (読み込みの設定で作る列も含む). 学習の前
          なら, 足した列が無くても評価の行と残りの行を書く
        - reason: 書けない理由の文 (書けたら None). 外した行が半分を超えた
          ときも, 残った行が偏っているかもしれないので書かない. 外した行の
          数は left_out で分かる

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
        "left_out": dict.fromkeys(LEFT_OUT, 0), "corrected": 0,
        "columns": [], "reason": None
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
