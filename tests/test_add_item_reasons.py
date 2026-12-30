"""
フォルダの件と, 画像と領域の組を足さない理由を数えて知らせる文のテスト
"""
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_inference.add_item_reasons import (
    BIASED, CAUSES, KEPT_NOTES, NOTHING, REMAINDERS, UNUSABLE, ItemFindings,
    cause_notes, column_counts, counted_causes, first_twins, kept_notes,
    key_example, refused_items, value_text
)
from ml_inference.add_rules import LEFT_OUT


def marked(*places: int) -> np.ndarray:
    """
    8 件のうち, 選んだ件だけが True の真偽値を返す関数

    Parameters
    ----------
    *places: int
        件の位置

    Returns
    ----------
    items: np.ndarray
        件ごとの真偽値
    """
    items = np.isin(np.arange(8), places)

    return items


def findings(name: str, **changes: Any) -> ItemFindings:
    """
    1 つのモデルの結果を返す関数

    Parameters
    ----------
    name: str
        モデルの名前 (例の文に入る)
    **changes: Any
        causes と suspects

    Returns
    ----------
    found: ItemFindings
        8 件の結果. 件の場所は a から h
    """
    causes, suspects = changes.get("causes", {}), changes.get("suspects", {})
    examples = {key: (lambda index, key=key: f"{name}の {key} {index}")
                for key in (*causes, *suspects)}
    found = ItemFindings(
        {}, [], places=list("abcdefgh"), causes=causes, suspects=suspects,
        examples=examples
    )

    return found


def left(**given: np.ndarray) -> dict[str, np.ndarray]:
    """
    足さなかった理由ごとの件を返す関数

    Parameters
    ----------
    **given: np.ndarray
        当てはまる件のある理由

    Returns
    ----------
    left_out: dict[str, np.ndarray]
        chosen_rows の結果と同じ形
    """
    left_out = {**dict.fromkeys(LEFT_OUT, marked()), **given}

    return left_out


def test_items_are_counted_once() -> None:
    """
    2 つのモデルの理由を合わせ, 1 つの件を初めの理由だけに数え, どの理由でもない
    件は残りの理由に数えて, 当てはまるモデルの例を書くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 7 の件は, もう片方のモデルが学習に使ったので数えない
    first = findings("1 つ目", causes={
        "names": marked(1, 7), "keys": marked(), "links": marked(5)
    })
    second = findings("2 つ目", causes={
        "names": marked(0, 1), "steps": marked(1, 2), "links": marked(7)
    })
    found = [first, second]
    left_out = left(undecided=marked(0, 1, 2, 3), unlabeled=marked(4),
                    failed=marked(5, 6), learned=marked(7))
    counted = counted_causes(found, left_out)
    assert {name: np.flatnonzero(items).tolist()
            for name, items in counted.items()} == {
        "names": [0, 1], "steps": [2], "labels": [3], "unlabeled": [4],
        "links": [5], "unread": [6]
    }
    examples = {"names": (2, "2 つ目の names 0"),
                "steps": (1, "2 つ目の steps 2"), "labels": (1, "d"),
                "links": (1, "1 つ目の links 5"), "unread": (1, "g")}
    assert cause_notes(found, counted) == [
        CAUSES[name].note.format(*example) + CAUSES[name].advice
        for name, example in examples.items()
    ]
    assert counted_causes(found, left(learned=marked(7))) == {}


def test_same_names_are_told_for_added_items() -> None:
    """
    前からある件を保存し直したものかもしれない件は, 足したものだけを, どちらの
    モデルの分も理由ごとに数えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = [findings("1 つ目", suspects={"namesakes": marked(0, 3)}),
             findings("2 つ目", suspects={"namesakes": marked(2, 3),
                                          "shared": marked(1, 4)})]
    assert kept_notes(found, marked(2, 3, 4)) == [
        KEPT_NOTES["namesakes"].format(2, "2 つ目の namesakes 2"),
        KEPT_NOTES["shared"].format(1, "2 つ目の shared 4")
    ]
    assert kept_notes(found, marked(5)) == []


@pytest.mark.parametrize("kept, text", [((6, 7), BIASED), ((), UNUSABLE)])
def test_most_frequent_reason_comes_first(kept: tuple, text: str) -> None:
    """
    断る文に, 数の多い理由から並べ, 1 つ目の直し方だけを書くことを確かめる関数

    Parameters
    ----------
    kept: tuple
        足せる件の位置
    text: str
        文の始まり

    Returns
    ----------
    None
    """
    counted = {"names": marked(0), "steps": marked(1, 2), "unread": marked(3)}
    left_out = left(undecided=marked(0, 1, 2), failed=marked(3))
    names, steps, unread = (CAUSES[name] for name in counted)
    assert refused_items(marked(*kept), left_out, counted) == (
        f"{text.format(4)}外すのは、多い順に、{steps.label}件が 2 件、"
        f"{names.label}件が 1 件、{unread.label}件が 1 件です。{steps.advice}"
    )


def test_reasons_when_nothing_is_left() -> None:
    """
    足す候補が無いときと, 半分までしか外さないときの理由を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert refused_items(marked(), left(learned=marked(0)), {}) == NOTHING
    assert refused_items(marked(1, 2), left(undecided=marked(3, 4)),
                         {"names": marked(3, 4)}) is None


def test_places_of_twins() -> None:
    """
    同じ番号の, 前からある初めの件の位置を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    codes = np.array([5, 3, 5, -1, 3, 5, 9, 9])
    assert first_twins(codes, 4).tolist() == [1, 0, -1, -1]
    assert first_twins(codes, 0).tolist() == [-1] * 8


def test_values_of_keys() -> None:
    """
    番号を決められない列だけを例に書き, 空の値と長い値を読める文にすることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    columns = pd.DataFrame({"人": ["1", "2", "3"], "機械": ["A", " ", None]})
    unsure = {"人": np.array([False, False, False]),
              "機械": np.array([False, True, True])}
    example = key_example(["a", "b"], columns, unsure, 1)
    assert example(0) == "a の列 機械 が空" and example(1) == "b の列 機械 が空"
    assert value_text("a", "列 x ", "0" * 99) == f"a の列 x が「{'0' * 32}」"


def test_every_reason_has_its_sentences() -> None:
    """
    理由の名前と文がそろい, 文が「。」で終わることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert set(REMAINDERS) < set(CAUSES)
    for cause in CAUSES.values():
        assert cause.kind in LEFT_OUT and "。" not in cause.label
        assert cause.advice.endswith("。")
        assert not cause.note or cause.note.endswith("。")


def test_columns_are_counted_one_by_one() -> None:
    """
    列の値のために外した件を, どちらのモデルの分も列ごとに数え, ほかの理由で外した
    件は数えず, 列が多ければ初めの 5 つだけを書くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = [findings("1 つ目", causes={"columns": marked(0, 1, 5)}),
             findings("2 つ目", causes={"columns": marked(1, 2)})]
    found[0].columns = {("高さ", "空の"): marked(0, 1, 5),
                        ("高さ", "数でない"): marked(5)}
    found[1].columns = {("高さ", "空の"): marked(1, 2),
                        ("説明", "空の"): marked(1)}
    left_out = left(failed=marked(0, 1, 2, 3), learned=marked(5))
    counted = counted_causes(found, left_out)
    told = ("列ごとの数は、「高さ」が空の件が 3 件、「説明」が空の件が 1 件"
            "です。")
    assert column_counts(found, counted) == told
    columns, unread = CAUSES["columns"], CAUSES["unread"]
    assert cause_notes(found, counted) == [
        columns.note.format(3, "1 つ目の columns 0") + told + columns.advice,
        unread.note.format(1, "d") + unread.advice
    ]
    assert refused_items(marked(), left_out, counted, found) == (
        f"{UNUSABLE.format(4)}外すのは、多い順に、{columns.label}件が 3 件、"
        f"{unread.label}件が 1 件です。{told}{columns.advice}"
    )
    assert column_counts(found, {"unread": marked(3)}) == ""

    found[1].columns = {(f"列{number}", "空の"): marked(1)
                        for number in range(6)}
    text = column_counts(found[1:], counted)
    assert "「列4」が空の件が 1 件などです。" in text and "列5" not in text
