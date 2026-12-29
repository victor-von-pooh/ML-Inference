"""
書き方を変えて書き出し直した行を, add_evaluation_items が同じ行と見分けるか,
見分けられないと断るかのテスト
"""
import csv
import io
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pytest
from test_add_items import (
    HEADER, NONE, RECIPE, Case, added, check_measures, lines_of, new_line,
    prepared, table_lines
)
from test_set_aside import (
    SIGN, bundle_from, dropping, ids_in, signed_rows, write_lines
)

# 作る値の番号を, 値にする関数
Maker = Callable[[int], str]

# 値の書き方を変える関数
Change = Callable[[str], str]


def quoted_line(values: list[str]) -> str:
    """
    値を, 区切り文字を含んでも読めるように全て囲んだ行にする関数

    Parameters
    ----------
    values: list[str]
        値の並び

    Returns
    ----------
    line: str
        CSV の行
    """
    file = io.StringIO()
    csv.writer(file, quoting=csv.QUOTE_ALL, lineterminator="").writerow(values)
    line = file.getvalue()

    return line


def changed_lines(side: dict, change: Change, place: int) -> list[str]:
    """
    評価か残りの行の, 1 つの列の書き方を変える関数

    Parameters
    ----------
    side: dict
        evaluation か rest
    change: Change
        書き方を変える関数
    place: int
        変える列の位置

    Returns
    ----------
    lines: list[str]
        CSV の行
    """
    rows = list(csv.reader(lines_of(side)))
    lines = [quoted_line([
        change(value) if at == place else value for at, value in enumerate(row)
    ]) for row in rows]

    return lines


def day_case(root: Path, make: Maker) -> Case:
    """
    日付の列 day の値を変えたデータで, 評価を取り分けて学習する関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    make: Maker
        行の番号から, day の値を作る関数

    Returns
    ----------
    case: Case
        2 つのモデルと, 評価と残り
    """
    rows = [line.split(",") for line in table_lines()]
    case = prepared(root, [
        quoted_line([*row[:2], make(place), *row[3:]])
        for place, row in enumerate(rows)
    ])

    return case


def day_number(place: int) -> str:
    """
    番号ごとに違う 4 桁か 5 桁の数を返す関数

    Parameters
    ----------
    place: int
        行の番号

    Returns
    ----------
    text: str
        数の文字
    """
    text = str(1021 + place * 37)

    return text


def day_time(place: int, form: str = "%Y-%m-%d %H:%M:%S") -> str:
    """
    番号ごとに違う日時を返す関数

    Parameters
    ----------
    place: int
        行の番号
    form: str = "%Y-%m-%d %H:%M:%S"
        書き方

    Returns
    ----------
    text: str
        日時の文字 (日も時も分も秒も, 0 でない値がある)
    """
    time = pd.Timestamp("2026-01-03 04:05:06") + pd.Timedelta(
        hours=31 * place, minutes=7 * place, seconds=11 * place
    )
    text = time.strftime(form)

    return text


MIXED: dict[str, tuple[Maker, Change]] = {
    "date": (lambda place: day_time(place, "%Y-%m-%d"),
             lambda text: text.replace("-", "/")),
    "day_first": (lambda place: day_time(place, "%d/%m/%Y"),
                  lambda text: text.lstrip("0").replace("/0", "/")),
    "comma": (day_number, lambda text: f"{int(text):,}"),
    "decimal": (day_number, lambda text: f"{text}.0"),
    "yen": (lambda place: f"{day_number(place)}円",
            lambda text: f"{int(text[:-1]):,} 円"),
}


@pytest.mark.parametrize("name", MIXED)
def test_values_among_words_are_compared(tmp_path: Path, name: str) -> None:
    """
    「不明」が 3 割混ざった列でも, 数と日付の書き方だけを変えた行を同じ行と
    見分け, 足す行の文字は変えずに書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        MIXED の名前

    Returns
    ----------
    None
    """
    make, change = MIXED[name]
    case = day_case(
        tmp_path, lambda place: "不明" if place % 10 < 3 else make(place)
    )

    def rewrite(text: str) -> str:
        return text if text == "不明" else change(text)

    fresh = [quoted_line(new_line(place, day="*").replace(
        "*", rewrite(make(200 + place)).replace(",", "@")
    ).split(",")).replace("@", ",") for place in range(9)]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *changed_lines(case.rest, rewrite, 2),
        *changed_lines(case.evaluation, rewrite, 2), *fresh
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": 84, "repeated": 36}
    written = csv.reader(lines_of(result["evaluation"])[-9:])
    assert list(written) == list(csv.reader(fresh))
    check_measures(case, result["evaluation"])


def test_units_that_are_dropped(tmp_path: Path) -> None:
    """
    1021 円の円が全て落ちたように, 同じ値かを決められない書き方は, 列の名前と
    値の例を付けて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = day_case(tmp_path, lambda place: (
        "無料" if place % 10 < 3 else f"{day_number(place)}円"
    ))
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *changed_lines(case.rest, lambda text: text.rstrip("円"), 2),
        *(new_line(place, day="無料") for place in range(9))
    ])
    with pytest.raises(ValueError) as caught:
        added(case, "more", source)
    known = next(row[2] for row in csv.reader(lines_of(case.rest))
                 if row[2] != "無料")
    text = str(caught.value)
    assert f"列「day」の値 (例: {known[:-1]}) は" in text
    assert f"(例: {known})" in text and "(data_rest.csv)" in text


def test_units_that_are_written_at_times(tmp_path: Path) -> None:
    """
    円の付いた数と付かない数がどちらも前からある列では, 円が落ちただけかもしれ
    ない行だけを, 言い切れない行として外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = day_case(tmp_path, lambda place: (
        day_number(place) + "円" * (place % 2)
    ))
    rest = [line for line in changed_lines(case.rest, str, 2) if "円" in line]
    held = [line for line in changed_lines(case.evaluation, str, 2)
            if "円" in line]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        rest[0], *(line.replace("円", "") for line in (*rest[1:4], held[0])),
        *(new_line(place, day=day_number(place)) for place in range(9))
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": 1, "undecided": 4}
    check_measures(case, result["evaluation"])


def test_values_in_notes(tmp_path: Path) -> None:
    """
    数がたまに書いてあるだけのメモの列では, 初めての書き方があっても列の全てを
    断らず, 書き直しただけかもしれない行だけを外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = day_case(tmp_path, lambda place: (
        f"{place}個" if place % 10 < 3 else f"相談 {place}"
    ))
    line = next(line for line in changed_lines(case.rest, str, 2)
                if "個" in line)
    source = write_lines(tmp_path / "new.csv", HEADER, [
        line.replace("個", ""),
        *(new_line(place, day=str(place)) for place in range(4))
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "undecided": 1}
    assert result["added"] == 4


ZONED = "%Y-%m-%dT%H:%M:%S+09:00"
MOMENTS: dict[str, tuple[str, str, str]] = {
    "zone_dropped": (ZONED, "%Y-%m-%d %H:%M:%S", "時差の付いた日時"),
    "zone_added": ("%Y-%m-%d %H:%M:%S", ZONED, "時差の付いた日時"),
    "second_dropped": ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                       "秒が、学習に渡したデータ"),
    "second_zeroed": ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:00",
                      "秒が、学習に渡したデータ"),
    "second_added": ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S",
                     "秒が、足すデータ"),
    "minute_dropped": ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:00",
                       "分が、学習に渡したデータ"),
    "time_dropped": ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d",
                     "時刻が、学習に渡したデータ"),
    "time_added": ("%Y-%m-%d", "%Y-%m-%d %H:%M", "時刻が、足すデータ"),
    "day_first": ("%m/%d/%Y", "%d/%m/%Y", "月から書いた日付"),
    "month_first": ("%d/%m/%Y", "%m/%d/%Y", "月から書いた日付"),
}


@pytest.mark.parametrize("words", [False, True])
@pytest.mark.parametrize("name", MOMENTS)
def test_moments_that_changed_are_refused(
    tmp_path: Path, name: str, words: bool
) -> None:
    """
    時差, 時刻, 秒が片方の側にだけあるか, 月と日の順が違えば, 日付の列でも
    「不明」の混ざった列でも, 列の名前を付けて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        MOMENTS の名前
    words: bool
        「不明」を混ぜるか

    Returns
    ----------
    None
    """
    before, after, reason = MOMENTS[name]

    def day(place: int, form: str) -> str:
        return "不明" if words and place % 10 < 3 else day_time(place, form)

    case = day_case(tmp_path, lambda place: day(place, before))
    rows = [line.split(",") for line in table_lines()]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *(",".join([*row[:2], day(place, after), *row[3:]])
          for place, row in enumerate(rows)),
        *(new_line(place, day=day(200 + place, after)) for place in range(9))
    ])
    with pytest.raises(ValueError, match=f"列「day」.*{reason}") as caught:
        added(case, "more", source)
    assert "(data_rest.csv)" in str(caught.value)


SAME_MOMENTS: dict[str, tuple[str, Change]] = {
    "utc": (ZONED, lambda text: pd.Timestamp(text).tz_convert("UTC").strftime(
        "%Y-%m-%dT%H:%M:%SZ")),
    "zero_seconds": ("%Y-%m-%d %H:%M:00", lambda text: text[:-3]),
    "seconds_written": ("%Y-%m-%d %H:%M", lambda text: f"{text}:00"),
    "midnight": ("%Y-%m-%d", lambda text: f"{text} 00:00:00"),
}


@pytest.mark.parametrize("name", SAME_MOMENTS)
def test_same_moments_are_found(tmp_path: Path, name: str) -> None:
    """
    世界時に正しく直した日時と, 0 の秒や時刻を省いた日時は, 同じ行と見分ける
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        SAME_MOMENTS の名前

    Returns
    ----------
    None
    """
    form, change = SAME_MOMENTS[name]
    case = day_case(tmp_path, lambda place: day_time(place, form))
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *changed_lines(case.rest, change, 2),
        *changed_lines(case.evaluation, change, 2),
        *(new_line(place, day=change(day_time(200 + place, form)))
          for place in range(9))
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": 84, "repeated": 36}
    check_measures(case, result["evaluation"])


def test_zones_of_parquet(tmp_path: Path) -> None:
    """
    Parquet の時差の付いた日時の列を, 時差の無い日時の評価に足そうとすると断る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = day_case(tmp_path, day_time)
    frame = pd.read_csv(case.rest["path"], dtype={"id": str})
    frame["day"] = pd.to_datetime(frame["day"])
    frame.to_parquet(tmp_path / "plain.parquet")
    assert added(case, "plain", tmp_path / "plain.parquet")["left_out"] == {
        **NONE, "learned": 84
    }
    frame["day"] = frame["day"].dt.tz_localize("Asia/Tokyo")
    frame.to_parquet(tmp_path / "zoned.parquet")
    with pytest.raises(ValueError, match="列「day」.*時差の付いた日時"):
        added(case, "zoned", tmp_path / "zoned.parquet")


def number_case(root: Path, start: int, step: int) -> Case:
    """
    桁の多い番号の列 id を持つデータで, 評価を取り分けて学習する関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    start: int
        初めの番号
    step: int
        番号の間

    Returns
    ----------
    case: Case
        2 つのモデルと, 評価と残り
    """
    case = prepared(root, [
        f"{start + place * step},{x},{int(x > 0)}"
        for place, (_, x) in enumerate(signed_rows())
    ], "id,x,y", {**RECIPE, "steps": dropping("id")})

    return case


SHORTENED: dict[str, tuple[int, Change]] = {
    "exponent": (4_901_234_567_000, lambda text: f"{int(text):.5E}"),
    "float": (12_345_678_901_234_567, lambda text: repr(float(text))),
    "zeros": (12_345_678_901_234_567, lambda text: text[:15] + "00"),
}


@pytest.mark.parametrize("side", ["added", "evaluation", "trained"])
@pytest.mark.parametrize("name", SHORTENED)
def test_shortened_numbers_are_undecided(
    tmp_path: Path, name: str, side: str
) -> None:
    """
    表計算ソフトや小数の列を通って桁が落ちた番号が, 足すデータ, 今の評価, 学習
    に渡したデータのどれにあっても, 同じ番号かもしれない行を言い切れない行と
    して外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        SHORTENED の名前
    side: str
        桁の落ちた番号のある側

    Returns
    ----------
    None
    """
    start, change = SHORTENED[name]
    # 小数では持てない奇数の番号だけにする
    case = number_case(tmp_path, start, 258)
    models = case.models()
    lines = lines_of(case.evaluation if side == "evaluation" else case.rest)
    if side == "added":
        lines = [line.replace('"', "")
                 for line in changed_lines(case.rest, change, 0)]
    elif side == "evaluation":
        path = write_lines(tmp_path / "held.csv", "id,x,y", [
            line.replace('"', "")
            for line in changed_lines(case.evaluation, change, 0)
        ])
        case = replace(case, evaluation={**case.evaluation, "path": str(path)})
    else:
        path = write_lines(tmp_path / "short.csv", "id,x,y", [
            line.replace('"', "")
            for line in changed_lines(case.rest, change, 0)
        ])
        models = [{"path": path, "bundle": bundle_from(
            tmp_path, "short", path, {**RECIPE, "steps": dropping("id")}, SIGN
        )}]
    fresh = [f"{place + 1},{place + 5.5},1" for place in range(12)]
    source = write_lines(tmp_path / "new.csv", "id,x,y",
                         [*lines[:10], *fresh])
    result = added(case, "more", source, models=models)

    # 記録も小数で読むモデルでは, 学習に使った行だと分かる行もある
    left_out = result["left_out"]
    assert left_out["learned"] + left_out["undecided"] == 10
    assert left_out["undecided"] > 0 and result["added"] == 12
    if side != "trained":
        assert left_out["learned"] == 0
    assert ids_in(result["evaluation"])[-12:] == [
        line.split(",")[0] for line in fresh
    ]


def test_measured_values_with_exponents(tmp_path: Path) -> None:
    """
    1.5e+20 のような測った値の列は, どちらの側も同じ桁で書いてあれば, 桁の落ち
    た番号とはみなさずに比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = day_case(tmp_path, lambda place: f"{1.5 + place / 100:.2f}e+20")
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *lines_of(case.rest),
        *(new_line(place, day=f"{3 + place / 100:.2f}e+20")
          for place in range(9))
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": 84}


ALIKE: dict[str, tuple[str, Change]] = {
    "wave": ("10〜20 番", lambda text: text.replace("〜", "～")),
    "minus": ("本店−2 階", lambda text: text.replace("−", "-")),
    "wide_minus": ("本店-2 階", lambda text: text.replace("-", "－")),
    "quotes": ("“駅前”の‘店’", lambda text: text.translate(
        str.maketrans("“”‘’", "\"\"''"))),
    "unseen": ("本店", lambda text: f"\ufeff{text[0]}\u200b{text[1:]}"),
}


@pytest.mark.parametrize("name", ALIKE)
def test_marks_that_look_the_same(tmp_path: Path, name: str) -> None:
    """
    波線, 横線, 引用符の種類と見えない文字だけが違う行を同じ行と見分け, 足す行
    には, 書いてあった文字のまま書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        ALIKE の名前

    Returns
    ----------
    None
    """
    shop, change = ALIKE[name]
    assert change(shop) != shop
    case = prepared(tmp_path, [
        quoted_line([*row[:3], shop, *row[4:]])
        for row in (line.split(",") for line in table_lines())
    ])
    fresh = [quoted_line([
        *row[:3], change(shop), *row[4:]
    ]) for row in (new_line(place).split(",") for place in range(9))]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *changed_lines(case.rest, change, 3),
        *changed_lines(case.evaluation, change, 3), *fresh
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": 84, "repeated": 36}
    rows = list(csv.reader(lines_of(result["evaluation"])))
    assert {row[3] for row in rows[:36]} == {shop}
    assert {row[3] for row in rows[36:]} == {change(shop)}
    check_measures(case, result["evaluation"])


def test_number_of_a_row_in_the_evaluation(tmp_path: Path) -> None:
    """
    番号の列を key_columns に渡すと, 学習に渡したデータにある番号の行は外し, 今の
    評価にある番号の行は, ほかの値が違えば足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    taught, held = ids_in(case.rest)[0], ids_in(case.evaluation)[0]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        new_line(0, id=taught), new_line(1, id=held), new_line(2),
        lines_of(case.evaluation)[1]
    ])
    result = added(case, "more", source, key_columns=["id"])
    assert result["left_out"] == {**NONE, "grouped": 1, "repeated": 1}
    assert ids_in(result["evaluation"])[-2:] == [held, "902"]
    assert np.sum(np.array(ids_in(result["evaluation"])) == held) == 2
