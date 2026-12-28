"""
CSV に書いてある文字と, 列の種類を見分ける written.py のテスト
"""
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import pandas as pd
import pytest
from test_set_aside import SPLIT, bundle_from, dropping, write_lines

from ml_inference import predict
from ml_inference.bundle import load_bundle
from ml_inference.written import (
    WordColumn, is_word, read_words, word_columns
)

# 店の番号を数にする手順ごとの, 店によって違う数を答える重み
WEIGHTS = {"one_hot": [[1.0, 2.0, 3.0]], "label_encode": [[1.0]]}

# 値を 2 つに書き換える手順の, 書き換えた後の値
MANY = {"positive": "多い", "negative": "少ない"}
YES = {"positive": "はい", "negative": "いいえ"}


def shop_bundle(root: Path, op: str, shops: list[str],
                before: Sequence[dict] = (), kinds: int = 3) -> Path:
    """
    日付の順に並ぶデータから, 店の番号だけで値を答えるモデルの推論パッケージを
    作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    op: str
        店の番号を数にする手順
    shops: list[str]
        店の番号 (行ごとに順に繰り返す)
    before: Sequence[dict] = ()
        店の番号を数にする前の手順
    kinds: int = 3
        前の手順をかけた後の, 店の番号の種類の数

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    days = pd.date_range("2026-01-01", periods=60).strftime("%Y-%m-%d")
    source = write_lines(root / "data.csv", "day,shop,y", [
        f"{day},{shops[place % len(shops)]},{place % 2}"
        for place, day in enumerate(days)
    ])
    path = bundle_from(root, "shops", source, {
        "target": "y", "task": "regression",
        "steps": [*before, *dropping("day"), {"op": op, "columns": ["shop"]}],
        "split": {**SPLIT, "method": "time"}
    }, [row[:kinds] for row in WEIGHTS[op]], {"time_column": "day"})

    return path


def answers(root: Path, bundle: Path, shops: list[str],
            order: Sequence[int] = ()) -> list[float]:
    """
    店の番号の CSV を書いて予測し, 日付の順の答えを返す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    bundle: Path
        推論パッケージ
    shops: list[str]
        日付の順の, 店の番号
    order: Sequence[int] = ()
        CSV に書く行の順 (空なら日付の順)

    Returns
    ----------
    values: list[float]
        答え
    """
    lines = [f"2026-05-{place + 1:02d},{shop}"
             for place, shop in enumerate(shops)]
    source = write_lines(root / "shops.csv", "day,shop", [
        lines[place] for place in order or range(len(lines))
    ])
    result = predict(bundle, source).set_index("day").sort_index()
    values = [float(value) for value in result["prediction"]]

    return values


@pytest.mark.parametrize("value, word", [
    ("本部", True), ("01", True), ("1.0", True), ("1E5", True),
    ("+1", True), ("-0", True), ("1.50", True), ("", True),
    ("0", False), ("1", False), ("-12", False), ("1.5", False),
    ("123456789012345678", False), ("1e-05", False)
])
def test_words_are_told_from_numbers(value: str, word: bool) -> None:
    """
    数の列からは覚えられない値だけを, 文字の値とみなすことを確かめる関数

    Parameters
    ----------
    value: str
        前処理が覚えた値
    word: bool
        文字の値か

    Returns
    ----------
    None
    """
    assert is_word(value) == word


@pytest.mark.parametrize("op", list(WEIGHTS))
@pytest.mark.parametrize("before", [
    [], [{"op": "neighbor_rows", "columns": ["shop"], "offsets": [-1]},
         *dropping("shop_prev1")]
], ids=["そのまま", "前の行の値を並べてから"])
def test_codes_are_read_as_learned(
    tmp_path: Path, op: str, before: list[dict]
) -> None:
    """
    「本部」の行が無い CSV でも, 学習のときと同じ「01」「02」として予測する
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    op: str
        店の番号を数にする手順
    before: list[dict]
        店の番号を数にする前の, 店の番号の列を読むだけの手順

    Returns
    ----------
    None
    """
    bundle = shop_bundle(tmp_path, op, ["01", "02", "本部"], before)
    shops = ["01", "02", "", "02", "01"]
    first, second, blank, *others = answers(
        tmp_path, bundle, [*shops, "本部"]
    )[:5]
    assert first != second and others == [second, first]
    alone = answers(tmp_path, bundle, shops)
    assert alone == [first, second, blank, second, first]

    # 日付の順に並べ替えて読んでも, 自分の行の文字に戻す
    assert answers(tmp_path, bundle, shops, [3, 0, 4, 2, 1]) == alone

    # 書いてある文字の残っていない表は, 渡された値のまま予測する
    frame = pd.read_csv(tmp_path / "shops.csv")
    assert pd.api.types.is_float_dtype(frame["shop"])
    assert len(predict(bundle, frame)) == 5


def test_numbers_stay_numbers(tmp_path: Path) -> None:
    """
    学習のときに数だった列は, 書き方が違っても数として読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = shop_bundle(tmp_path, "one_hot", ["1", "2", "3"])
    plain = answers(tmp_path, bundle, ["1", "2"])
    assert answers(tmp_path, bundle, ["1.0", "02"]) == plain
    assert plain[0] != plain[1]


@pytest.mark.parametrize("op", list(WEIGHTS))
@pytest.mark.parametrize("before, shops, kinds", [
    ([{"op": "condition", "column": "shop", "compare": ">", "value": 10,
       **MANY}], ["5", "15", "25"], 2),
    ([{"op": "condition", "column": "shop", "value": 1, **YES}],
     ["0", "1"], 2),
    ([{"op": "impute", "columns": ["shop"], "strategy": "constant",
       "value": "不明"}], ["1.0", "", "3.0"], 3),
    # 埋めた値と同じ文字が書いてあっても, 元の列は数
    ([{"op": "impute", "columns": ["shop"], "strategy": "constant",
       "value": "05"}], ["1", "", "3"], 3),
    ([{"op": "impute", "columns": ["shop"], "strategy": "most_frequent"},
      {"op": "clip", "columns": ["shop"], "factor": 0.0},
      {"op": "condition", "column": "shop", "compare": ">=", "value": 3,
       "positive": "01", "negative": "02"}], ["1", "", "3", "9"], 2)
], ids=["多い", "はい", "不明", "05", "切り詰めてから 01"])
def test_values_made_by_steps_are_not_words(
    tmp_path: Path, op: str, before: list[dict], shops: list[str], kinds: int
) -> None:
    """
    数の列に前の手順が入れた文字を, 元の列が文字だった印とみなさず, 数のまま
    予測することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    op: str
        店の番号を数にする手順
    before: list[dict]
        値を書き換えるか, 欠けた値を埋める手順
    shops: list[str]
        店の番号
    kinds: int
        手順をかけた後の, 店の番号の種類の数

    Returns
    ----------
    None
    """
    bundle = shop_bundle(tmp_path, op, shops, before, kinds)
    given = [*shops, "05", "01", ""]
    found = answers(tmp_path, bundle, given)
    frame = pd.read_csv(tmp_path / "shops.csv")
    expected = predict(bundle, frame)["prediction"].tolist()
    assert found == expected and len(set(found[:len(shops)])) == kinds


@pytest.mark.parametrize("op", list(WEIGHTS))
def test_only_values_that_do_not_fit_become_words(
    tmp_path: Path, op: str
) -> None:
    """
    数のままで学習のときの値に合う行は数のまま, 合わない行だけを書いてある文字
    で予測することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    op: str
        店の番号を数にする手順

    Returns
    ----------
    None
    """
    bundle = shop_bundle(tmp_path, op, ["01", "2", "本部"])
    first, second = answers(tmp_path, bundle, ["01", "2", "本部"])[:2]
    unknown = answers(tmp_path, bundle, ["7", "本部"])[0]
    assert len({first, second, unknown}) == 3

    # 空の行のある整数の列は, 表のソフトで書き直すと 1.0 の形になる
    for shops in (["2.0", "", "2.0"], ["01", "2.0", "", "2"], ["2", "01"],
                  ["7", "01", "2.0"], ["7.0", "2"]):
        places = {"01": first, "2": second, "2.0": second}
        assert answers(tmp_path, bundle, shops) == [
            places.get(shop, unknown) for shop in shops
        ]


def test_tidied_words_are_read_as_words(tmp_path: Path) -> None:
    """
    文字の書き方をそろえる手順のあるモデルでも, 数の行だけの CSV を予測できる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    tidy = {"op": "normalize_text", "columns": ["shop"]}
    bundle = shop_bundle(tmp_path, "one_hot", ["01", "2", "本部"], [tidy])
    first, second = answers(tmp_path, bundle, ["01", "2", "本部"])[:2]
    assert answers(tmp_path, bundle, ["2.0", "01", "2"]) == [
        second, first, second
    ]
    assert answers(tmp_path, bundle, ["2", "2"]) == [second, second]


@pytest.mark.parametrize("texts, values, expected", [
    # 数の 1 が覚えた値に合うので, 書いてある「01」が別の値として残っていても数
    (["01", "1"], ["01", "1", "本部"], [1, 1]),
    # 替える値が 1 つも無い列は, 知らない値があっても数のまま
    (["7", "10"], ["01", "10", "本部"], [7, 10]),
    (["07", "10"], ["01", "10", "本部"], [7, 10]),
    # 1 つでも替える値があれば, 数で合う値も, どちらでも合わない値も文字にする
    (["10", "01"], ["01", "10", "本部"], ["10", "01"]),
    (["07", "01"], ["01", "本部"], ["07", "01"]),
    # 空の行があって小数で読まれた整数は, 覚えた値と同じ文字にする
    (["2.0", "", "01"], ["01", "2"], ["2", None, "01"])
], ids=["数で合う", "知らない数", "知らない番号", "数でも合う値",
        "どちらでも合わない", "小数の形の整数"])
def test_whole_column_becomes_words(
    texts: list[str], values: list[str], expected: list
) -> None:
    """
    書いてある文字でだけ覚えた値に合う値があれば, 列の値を全て文字にし, 無けれ
    ば全て数のまま残すことを確かめる関数

    Parameters
    ----------
    texts: list[str]
        CSV に書いてある文字
    values: list[str]
        前処理が覚えた値
    expected: list
        読み直した値 (欠けた値は None)

    Returns
    ----------
    None
    """
    # 空の行は, 文字で読んだ表でも欠損になる
    written = pd.Series(texts).replace("", None)
    found = WordColumn(frozenset(values), False)
    words = read_words(pd.to_numeric(written), written, found)
    seen = [None if pd.isna(value) else value for value in words]
    assert [(type(value), value) for value in seen] == [
        (type(value), value) for value in expected
    ]


def test_filtered_shops_are_all_kept(tmp_path: Path) -> None:
    """
    店を絞って学習したモデルで, 数の行だけの CSV を渡しても, 絞った店の行が
    1 つも外れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    chosen = {"op": "filter_rows", "column": "shop", "compare": "in",
              "value": ["01", "02", "10"]}
    bundle = shop_bundle(
        tmp_path, "one_hot", ["01", "02", "10", "12", "本部"], [chosen]
    )
    whole = answers(tmp_path, bundle, ["01", "02", "10", "12", "本部"])
    assert len(set(whole[:3])) == 3
    assert [math.isnan(value) for value in whole] == [False] * 3 + [True] * 2
    found = answers(tmp_path, bundle, ["01", "02", "10", "12"])
    assert found[:3] == whole[:3] and math.isnan(found[3])


def test_summed_rows_keep_the_order_of_shops(tmp_path: Path) -> None:
    """
    日と店ごとに行をまとめるモデルの結果が, 数の行だけの CSV でも, 学習したとき
    と同じ番号の順に並ぶことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    summed = {"op": "aggregate_rows", "by": ["day", "shop"],
              "columns": ["y"], "time": "day"}
    bundle = shop_bundle(tmp_path, "label_encode",
                         ["01", "02", "10", "12", "本部"], [summed])
    source = write_lines(tmp_path / "days.csv", "day,shop", [
        f"2026-05-{day:02d},{shop}"
        for day in (1, 2) for shop in ("12", "02", "10", "01", "02")
    ])
    result = predict(bundle, source)
    assert result["shop"].tolist() == ["01", "02", "10", "12"] * 2
    values = result["prediction"].tolist()
    assert values == values[:4] * 2 and values[:4] == sorted(set(values))


@pytest.mark.parametrize("name, words", [(None, []), ("flag", ["shop"])])
def test_columns_rewritten_by_a_condition(
    tmp_path: Path, name: Optional[str], words: list[str]
) -> None:
    """
    条件が書き換えた列は, 覚えた値が文字でも文字の列とみなさず, 別の列に書いた
    だけなら, 元の列を文字の列とみなすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: Optional[str]
        条件が書く列の名前 (無ければ, 元の列を書き換える)
    words: list[str]
        文字の列とみなす列

    Returns
    ----------
    None
    """
    rule = {"op": "condition", "column": "shop", "value": "本部",
            "positive": "01", "negative": "02"}
    before = [{**rule, "name": name}, *dropping(name)] if name else [rule]
    bundle = shop_bundle(tmp_path, "one_hot", ["01", "本部"], before, 2)
    assert list(word_columns(load_bundle(bundle))) == words


def test_past_answers_made_by_a_condition(tmp_path: Path) -> None:
    """
    雨の量を「雨」か「晴れ」に書き換えて, 前の日の答えから予測するモデルが, 今
    までと同じに予測することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    days = pd.date_range("2026-01-01", periods=60).strftime("%Y-%m-%d")
    source = write_lines(tmp_path / "rain.csv", "day,rain", [
        f"{day},{place * 7 % 5 % 3}" for place, day in enumerate(days)
    ])
    bundle = bundle_from(tmp_path, "rain", source, {
        "target": "rain", "task": "classification", "steps": [
            *dropping("day"),
            {"op": "condition", "column": "rain", "compare": ">", "value": 0,
             "positive": "雨", "negative": "晴れ"},
            {"op": "label_encode", "columns": ["rain"]},
            {"op": "lag", "columns": ["rain"], "lags": [1]}
        ], "split": {**SPLIT, "method": "time"}
    }, [[-1.0], [1.0]], {"time_column": "day"})
    found = predict(bundle, source)["prediction"]
    expected = predict(bundle, pd.read_csv(source))["prediction"]
    assert found.tolist() == expected.tolist()
    assert found.iloc[1:].nunique() == 2
