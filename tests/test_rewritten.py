"""
書き直された同じ行を, 値の書き方を読み分けずに見つける部品のテスト
"""
from typing import Callable, Optional

import numpy as np
import pandas as pd
import pytest

from ml_inference import rewritten
from ml_inference.rewritten import (
    key_column, new_keys, plain_value, rewritten_rows, strange_form,
    tail_chance, value_codes, value_form
)

# 列の値を書き直す関数 (どれも, 書き方の一覧では読めないもの)
CHANGES: dict[str, Callable[[pd.Series], pd.Series]] = {
    "writing": lambda column: "<" + column + ">",
    "blank": lambda column: pd.Series("", index=column.index),
    "value": lambda column: column.iloc[::-1].set_axis(column.index)
}


def days(count: int, step: str, form: str = "%Y-%m-%d") -> list[str]:
    """
    等しい間の日時を返す関数

    Parameters
    ----------
    count: int
        数
    step: str
        間
    form: str = "%Y-%m-%d"
        書き方

    Returns
    ----------
    texts: list[str]
        日時の文字
    """
    texts = pd.date_range("2025-04-01", periods=count, freq=step).strftime(
        form
    ).tolist()

    return texts


def business_tables(
    rng: np.random.Generator, count: int
) -> dict[str, pd.DataFrame]:
    """
    仕事でよくある表を作る関数

    Parameters
    ----------
    rng: np.random.Generator
        乱数
    count: int
        行の数

    Returns
    ----------
    tables: dict[str, pd.DataFrame]
        表の名前から, 書いてある文字の表
    """
    def pick(*values: str) -> np.ndarray:
        return rng.choice(values, count)

    def figures(mean: float, spread: float, form: str) -> list[str]:
        return [form % value for value in rng.normal(mean, spread, count)]

    tables = {
        "sales": {
            "日付": days(count, "1D", "%Y/%m/%d"),
            "売上": figures(300000, 90000, "%d円"),
            "客数": figures(200, 40, "%d"), "天気": pick("晴", "曇", "雨")
        },
        "sensor": {
            "時刻": days(count, "10min", "%Y-%m-%d %H:%M:%S"),
            "温度": figures(25, 2, "%.1f"), "湿度": figures(60, 5, "%.0f%%"),
            "気圧": figures(1013, 5, "%.1fhPa"), "状態": pick("正常", "警告")
        },
        "bookings": {
            "番号": [f"R{place:05d}" for place in range(count)],
            "予約日": days(count, "1D"), "開始": pick("09:00", "13:30"),
            "人数": pick("1", "2", "3", "4")
        },
        "houses": {
            "面積": figures(60, 15, "%.1f㎡"),
            "階": [f"{value}階" for value in rng.integers(1, 12, count)],
            "築年": rng.integers(1980, 2025, count).astype(str),
            "駅": pick("渋谷", "新宿", "池袋", "上野"),
            "家賃": figures(120000, 40000, "%d")
        },
        "measures": {f"x{place}": figures(0, 1, "%.4f") for place in range(6)}
    }

    return {name: pd.DataFrame(table) for name, table in tables.items()}


def found_rows(
    known: pd.DataFrame, fresh: pd.DataFrame, answer: Optional[str] = None
) -> tuple[np.ndarray, float]:
    """
    書いてある文字の表を番号にして, 書き直された行を探す関数

    Parameters
    ----------
    known: pd.DataFrame
        前からある行
    fresh: pd.DataFrame
        足す行
    answer: Optional[str] = None
        目的変数の名前

    Returns
    ----------
    found: tuple[np.ndarray, float]
        rewritten_rows の結果
    """
    codes = np.stack([
        value_codes(pd.concat([known[name], fresh[name]])) for name in known
    ], axis=1)
    found = rewritten_rows(codes[:len(known)], codes[len(known):], np.array(
        [name == answer for name in known]
    ))

    return found


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("name", [
    "sales", "sensor", "bookings", "houses", "measures"
])
def test_rows_rewritten_in_one_column(name: str, change: str) -> None:
    """
    どの 1 つの列を, 知らない書き方, 空, 新しい値のどれに書き直しても全て見つけ,
    新しい行の誤りも増えないことを, 書き直した行だけ, 半分, 1 割の表で確かめる
    関数

    Parameters
    ----------
    name: str
        business_tables の名前
    change: str
        CHANGES の名前

    Returns
    ----------
    None
    """
    table = business_tables(np.random.default_rng(1), 800)[name]
    known, fresh = table[:600], table[600:]
    assert found_rows(known, fresh)[1] >= 0.95
    for column in table:
        for count, new in ((200, 0), (100, 100), (20, 180)):
            rows = known.iloc[::600 // count].copy()
            rows[column] = CHANGES[change](rows[column])
            found, _ = found_rows(known, pd.concat([rows, fresh[:new]]))
            assert found[:len(rows)].all()
            assert found[len(rows):].sum() <= 0.03 * max(new, 200)


def test_new_rows_are_kept() -> None:
    """
    前からある行と同じ集まりから来た新しい行を外すのは, 表を 10 回作り直した平均
    で 2% までのことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    lost: dict[str, list[float]] = {}
    for seed in range(10):
        tables = business_tables(np.random.default_rng(seed), 800)
        for name, table in tables.items():
            found, _ = found_rows(table[:600], table[600:])
            lost.setdefault(name, []).append(found.mean())
    assert max(map(np.mean, lost.values())) <= 0.02


def test_one_row_among_many() -> None:
    """
    3 万行の表に, 書き直された 5 行と新しい 500 行を足しても, 書き直された行だけ
    を見つけることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    count, rng = 30500, np.random.default_rng(0)
    table = pd.DataFrame({
        **{f"x{place}": rng.integers(0, 2000, count).astype(str)
           for place in range(4)},
        **{f"kind{place}": rng.integers(0, 5, count).astype(str)
           for place in range(4)}
    })
    known, fresh = table[:30000], table[30000:]
    assert len(known) * len(table.columns) > rewritten.EFFORT
    for name in ("x0", "kind3"):
        rows = known[100:105].assign(**{name: "?"})
        found, share = found_rows(known, pd.concat([rows, fresh]))
        assert found[:5].all() and found[5:].mean() <= 0.02
        assert share >= 0.95

    # どの列が書き直されていても, 1 行だけで見つける (値が 2 種類の列だけの表も)
    few = pd.DataFrame(rng.integers(0, 2, (20000, 40)).astype(str))
    for old in (known, few):
        rows = old[-old.shape[1]:].copy()
        for place in range(len(rows)):
            rows.iloc[place, place] = "?"
        assert found_rows(old, rows)[0].all()


def test_tables_that_cannot_tell() -> None:
    """
    値の種類が少ない表では, 書き直された行を見分けられないことが, 返す割合から分
    かることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    table = pd.DataFrame({f"問{place}": rng.integers(1, 6, 240).astype(str)
                          for place in range(4)})
    rows = table[200:].merge(table[:200].drop_duplicates(), how="left",
                             indicator=True)
    rows = rows[rows.pop("_merge") == "left_only"]
    found, share = found_rows(table[:200], rows)
    assert len(rows) > 10 and not found.any() and share == 0

    # 1 つの列だけが種類の多い表では, その列を書き直すと見分けられない
    table["番号"] = [f"R{place}" for place in range(240)]
    assert found_rows(table[:200], table[200:])[1] <= 0.01

    # 比べる行か列が無い
    assert found_rows(table[:0], table[200:])[1] == 0
    names = table[["問0"]]
    found, share = found_rows(names[:200], names[200:], "問0")
    assert not found.any() and share == 0
    assert len(found_rows(table[:200], table[:0])[0]) == 0


@pytest.mark.parametrize("old, new, most", [
    (0.05, 0.3, 0.06), (0.2, 0.5, 0.03)
])
def test_customers_that_come_again(
    old: float, new: float, most: float
) -> None:
    """
    前からいる客の新しい来店は, 日付と金額のほかが同じでも, 前にもある割合で同じ
    客が来ていれば, ほとんど外さないことを確かめる関数

    Parameters
    ----------
    old: float
        前からある行のうち, 2 度目からの来店の割合
    new: float
        新しい行のうち, 前からいる客の割合
    most: float
        外す割合の上限

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(1)
    who: list[int] = []
    for place in range(1200):
        again = who and rng.random() < (old if place < 1000 else new)
        who.append(int(rng.choice(who[:1000])) if again else place)
    table = pd.DataFrame({
        "会員": [f"M{number:05d}" for number in who],
        "年齢": rng.integers(18, 80, 1200)[who].astype(str),
        "地区": rng.choice(["東", "西", "南", "北"], 1200)[who],
        "来店日": days(1200, "2h"),
        "金額": np.exp(rng.normal(8, 1, 1200)).astype(int).astype(str)
    })
    found, _ = found_rows(table[:1000], table[1000:])
    assert found.mean() <= most

    # 同じ客の, 日付だけが違う行は外す
    rows = table[:100].assign(来店日="2026-01-01")
    found, _ = found_rows(table[:1000], pd.concat([rows, table[1000:]]))
    assert found[:100].all()


def kind_table(
    twins: int, hits: int, count: int, others: int, answer: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    1 つの列だけが前からある行と同じ行を, 決まった数だけ持つ番号の表を作る関数

    Parameters
    ----------
    twins: int
        前からある 999 行のうち, その列の値が別の行と同じ行の数
    hits: int
        足す行のうち, その列の値が前からある行と同じ行の数
    count: int
        足す行の数
    others: int
        どの行でも違う値の列の数
    answer: bool = False
        違う値の列の 1 つを目的変数にするか

    Returns
    ----------
    table: tuple[np.ndarray, np.ndarray, np.ndarray]
        rewritten_rows の引数
    """
    known = np.tile(np.arange(1, 1000)[:, None], (1, others + 1))
    known[:twins, 0] = 1
    fresh = np.tile(np.arange(1000, 1000 + count)[:, None], (1, others + 1))
    fresh[:hits, 0] = np.arange(500, 500 + hits)
    answers = np.zeros(others + 1, dtype=bool)
    answers[-1] = answer

    return known, fresh, answers


@pytest.mark.parametrize("twins, count, others, answer, line", [
    (99, 100, 1, False, 20), (19, 100, 2, False, 10), (99, 100, 2, True, 20)
], ids=["one", "two", "answer"])
def test_lines_of_the_kinds(
    monkeypatch: pytest.MonkeyPatch, twins: int, count: int, others: int,
    answer: bool, line: int
) -> None:
    """
    同じ列だけが違う行が, 偶然の数の何倍から書き直された行になるかを, 違う列が
    1 つの場合, 2 つの場合と, 正解も違う場合で確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        点の線の置き換え
    twins: int
        kind_table の引数
    count: int
        kind_table の引数
    others: int
        kind_table の引数
    answer: bool
        kind_table の引数
    line: int
        書き直された行になる, 一番少ない数

    Returns
    ----------
    None
    """
    # 点では見つけられないようにする
    monkeypatch.setattr(rewritten, "value_points", lambda known, codes, own: (
        np.ones(codes.shape) * (own + 1)
    ))
    for hits in (line - 1, line):
        found, _ = rewritten_rows(*kind_table(twins, hits, count, others,
                                              answer))
        assert found.sum() == (hits if hits == line else 0)
        assert not found[hits:].any()

    # 行が少なければ, 偶然の何倍でも決めない
    found, _ = rewritten_rows(*kind_table(99, 3, 10, 1))
    assert not found.any()

    # 試す型が増えると, 線が厳しくなる
    known, fresh, answers = kind_table(99, 5, 14, 1)
    assert rewritten_rows(known, fresh, answers)[0].sum() == 5
    fresh[-1, 1] = 700
    assert not rewritten_rows(known, fresh, answers)[0].any()

    # 正解だけが同じ型は, 試す型に数えない
    known, fresh, answers = kind_table(99, 5, 14, 2, True)
    fresh[-1, 2] = 700
    assert rewritten_rows(known, fresh, answers)[0].sum() == 5

    # 試す型の数に上限があれば, 多い型から試す
    monkeypatch.setattr(rewritten, "MOST_KINDS", 1)
    known, fresh, answers = kind_table(99, 20, 100, 1)
    fresh[-1, 1] = 700
    assert rewritten_rows(known, fresh, answers)[0].sum() == 20


def test_rows_with_a_known_answer() -> None:
    """
    正解だけが前からある行と同じ行は外さず, 正解でない列なら 1 つでも外すことを,
    1 行だけの場合と多い場合で確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    known = np.tile(np.arange(1, 201)[:, None], (1, 3))
    for count in (1, 40):
        fresh = np.tile(np.arange(201, 201 + count)[:, None], (1, 3))
        fresh[:, 2] = np.arange(1, 1 + count)
        for answer, found in ((True, 0), (False, count)):
            marks = np.array([False, False, answer])
            assert rewritten_rows(known, fresh, marks)[0].sum() == found

            # 空の値が同じでも, 正解のほかに同じ列があるとはみなさない
            blank = [rows * [1, 0, 1] for rows in (known, fresh)]
            assert rewritten_rows(*blank, marks)[0].sum() == found


def test_rows_with_the_same_blank() -> None:
    """
    珍しい空の値が前からある行と同じだけの新しい行は, 外さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    known = np.stack([
        np.arange(1, 301), np.arange(300) % 5 + 1, np.arange(1, 301)
    ], axis=1)
    known[7, 2] = 0
    found, _ = rewritten_rows(known, np.array([[301, 3, 0]]),
                              np.zeros(3, dtype=bool))
    assert not found.any()


def test_rows_written_twice() -> None:
    """
    前からある行に全く同じ行が重なっていても, 1 つの列だけが書き直された 1 行を
    見つけることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    known = np.stack([np.arange(1, 301), np.arange(300) % 5 + 1] * 2, axis=1)
    known = np.vstack([known, known[:30]])
    found, _ = rewritten_rows(known, np.array([[301, 1, 1, 1]]),
                              np.zeros(4, dtype=bool))
    assert found.all()


def test_same_new_rows_are_counted_once(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    足すデータの中で重なる行は 1 行と数え, 同じ結果にすることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        点の線の置き換え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(rewritten, "value_points", lambda known, codes, own: (
        np.ones(codes.shape) * (own + 1)
    ))
    known, fresh, answers = kind_table(99, 10, 90, 1)
    twice = np.vstack([fresh, np.repeat(fresh[:1], 30, axis=0)])
    assert not rewritten_rows(known, twice, answers)[0].any()
    known, fresh, answers = kind_table(99, 20, 100, 1)
    twice = np.vstack([fresh[:1], fresh])
    assert rewritten_rows(known, twice, answers)[0].tolist() == (
        [True] * 21 + [False] * 80
    )


@pytest.mark.parametrize("value, plain", [
    ("1,200", "1200"), ("-1,234,567.50", "-1234567.5"), ("１２", "12"),
    ("001", "1"), ("1,2", "1,2"), ("1,2000", "1,2000"), (" ABC ", "abc"),
    ("2025/1/9", "2025-01-09"), ("2025年1月9日", "2025-01-09"),
    ("2025.01.09", "2025-01-09"), ("2025-01-09 00:00:00", "2025-01-09"),
    ("2025/1/9 5:07", "2025-01-09t05:07:00"),
    ("2025-01-09T05:07:08.250", "2025-01-09t05:07:08.25"),
    ("1/9/2025", "1/9/2025"), ("20250109", "20250109"), ("", None),
    (None, None), (float("nan"), None), (1.0, "1")
])
def test_plain_values(value: object, plain: Optional[str]) -> None:
    """
    桁区切り, 数, 年から書いた日付だけをそろえ, 読み方が 1 つに決まらない値は
    変えないことを確かめる関数

    Parameters
    ----------
    value: object
        値
    plain: Optional[str]
        そろえた文字

    Returns
    ----------
    None
    """
    assert plain_value(value) == plain


@pytest.mark.parametrize("known, fresh, same", [
    ("1021", "1021番", True), ("090-1234", "0901234", True),
    ("M-0012", "12", True), ("P00", "N00", False), ("A1", "B1", False),
    ("1-11", "11-1", False), ("1-11", "111", True), ("abc", "abd", False),
    ("4901234567890", "4.90123E+12", True),
    ("4901234567890", "4.90223E+12", False),
    ("4.90123E+12", "4901234567890", True),
    ("12345678901234567", "12345678901234500", True),
    ("12345678901234567", "12345678901234600", True),
    ("12345678901234567", "12345678901235600", False),
    ("12345678901234567", "12345678901234568", False),
    ("1200", "1201", False), ("4901234567890", "4901234567891", False),
    ("1200", "不明", True), ("佐藤", "鈴木", False)
])
def test_keys_that_may_be_the_same(known: str, fresh: str, same: bool) -> None:
    """
    数字だけが同じ番号と, 桁が落ちて同じかもしれない番号だけに, 言い切れない印が
    付くことを確かめる関数

    Parameters
    ----------
    known: str
        前からある番号
    fresh: str
        足す番号
    same: bool
        言い切れないか

    Returns
    ----------
    None
    """
    plain, unsure = key_column([known, "7", None, fresh, known, ""], 3)
    assert unsure.tolist() == [False, False, False, same, False, True]
    assert plain[4] == plain[0] and plain[5] is None and plain[2] is None

    # 前からある件が無ければ, 空の値だけが言い切れない
    assert key_column([fresh, None], 0)[1].tolist() == [False, True]


def test_new_keys() -> None:
    """
    前からある番号と同じ形で値だけが違う番号だけが, 新しい人や物の番号になること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    known = ["M0012", "M0345", "2025-01-02", None]
    fresh = ["M0999", "M00999", "M000999", "M0012", "X-0999", "999", None,
             "2025/1/3", "M099"]
    plain, _ = key_column([*known, *fresh], len(known))
    assert new_keys(plain, len(known)).tolist() == [False] * 4 + [
        True, True, False, False, False, False, False, True, False
    ]


def test_forms_of_values() -> None:
    """
    足す値のほとんどが前に無い形のときだけ, 両方の例の位置を返し, 文のように形の
    決まらない列では返さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert value_form(plain_value("12階")) == value_form("3階") == "9a"
    assert value_form("2025-01-02") == value_form("2025-01-02t05:00:00")
    assert value_form("1.5") == value_form("-3") == "9" and value_form(
        None
    ) == ""
    known = ["", *(f"{place}階" for place in range(200))]

    def pair(fresh: list, rows: Optional[np.ndarray] = None) -> object:
        values = [*known, *fresh]
        chosen = np.arange(len(known), len(values)) if rows is None else rows
        return strange_form(values, len(known), chosen)

    assert pair(["3階", "5"]) is None and pair(["3階", "5", "6"]) == (1, 202)
    assert pair(["5"]) == (1, 201) and pair([""]) is None
    assert pair(["5", "6", "3階"], np.array([203])) is None
    assert pair([]) is None

    # 前の件が少なければ, 1 件だけの新しい形は偶然でも起きる
    assert strange_form(["1階"] * 50 + ["5"], 50, np.array([50])) is None
    known = ["1階"] * 200
    assert pair([""] * 3) == (0, 200)
    known = [f"{'相談 ' * (place % 40)}{'!' * (place // 40)}"
             for place in range(200)]
    assert pair(["電話?" * place for place in range(1, 9)]) is None


def test_chances() -> None:
    """
    2 項分布の上側の確率が, 数え上げた値と同じことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert tail_chance(2, 2, 0.1) == pytest.approx(0.01)
    assert tail_chance(1, 3, 0.2) == pytest.approx(1 - 0.8 ** 3)
    assert tail_chance(9, 10, 0.5) == pytest.approx(11 / 1024)
