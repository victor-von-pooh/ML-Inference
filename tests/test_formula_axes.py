"""
計算の都合で書き換えた式で, 使う人が書いた式, 図の軸の座標の名前と範囲, 書いた式と計
算する値の違いを, 結果の文と推論パッケージの説明に出すことのテスト
"""
from pathlib import Path
from typing import Any

import pytest

from ml_inference import describe_bundle, infer, make_bundle
from ml_inference.formulas import (
    axes_sentence, value_axes, value_notes, written_formula
)
from test_formulas import (
    PICTURE, RESTORE, formula_spec, picture_dataset, save_formula,
    write_pictures
)


def axis(name: str, count: int, low: float = 0, high: float = 1) -> dict:
    """
    図の軸 1 つの設定を作る関数

    Parameters
    ----------
    name: str
        座標の名前
    count: int
        点の数
    low: float = 0
        範囲の下限
    high: float = 1
        範囲の上限

    Returns
    ----------
    row: dict
        設定
    """
    row = {"name": name, "low": low, "high": high, "count": count}

    return row


def spec_of(shape: list[int], ui: Any) -> dict:
    """
    文を作るのに要る項目だけの, 式の定義を作る関数

    Parameters
    ----------
    shape: list[int]
        1 件の答えの形
    ui: Any
        画面のための項目

    Returns
    ----------
    spec: dict
        定義
    """
    spec = {"formula": "reshape(u(x), -1, 1)", "ui": ui,
            "inputs": {"x": {"shape": [2, 3]}},
            "outputs": {"value": {"shape": [2, *shape]}}}

    return spec


def test_range_of_an_answer_is_told(tmp_path: Path) -> None:
    """
    結果の文と推論パッケージの説明に, 使う人が書いた式と図の軸が出ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset, axes = picture_dataset(tmp_path), [
        axis("x", PICTURE[1], -1), axis("t", PICTURE[2], 0, 0.5)
    ]
    spec = {**formula_spec(*RESTORE), "ui": {
        "formula": "u(cat(写真, x, t, dim=1))", "axes": axes
    }}
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    fresh = write_pictures(tmp_path / "fresh", 2, 7)
    sentences = infer(tmp_path / "bundle", fresh)["sentences"]
    assert ("求めた値は「求めた値」で、式は「u(cat(写真, x, t, dim=1))」です。"
            in sentences)
    size = " x ".join(map(str, PICTURE if PICTURE[0] > 1 else PICTURE[1:]))
    assert (f"1 件の答えは {size} の値で、上から下へ x が -1 から 1 まで、左から右"
            "へ t が 0 から 0.5 まで動きます。") in sentences
    formula = describe_bundle(tmp_path / "bundle")["formula"]
    assert formula["formula"] == "u(cat(写真, x, t, dim=1))"
    assert formula["axes"] == axes


@pytest.mark.parametrize(("shape", "axes", "sentence"), [
    ([200], [axis("x", 200)],
     "1 件の答えは 200 個の値で、始めから終わりへ x が 0 から 1 まで動きます。"),
    ([1, 200], [axis("x", 200)],
     "1 件の答えは 200 個の値で、始めから終わりへ x が 0 から 1 まで動きます。"),
    ([2, 200], [axis("x", 200)],
     "1 件の答えは 2 x 200 の値で、始めから終わりへ x が 0 から 1 まで動きます。"),
    ([1, 4, 5, 6], [axis("x", 4), axis("y", 5), axis("t", 6, 0, 2)],
     "1 件の答えは 4 x 5 x 6 の値で、1 つ目の軸で x が 0 から 1 まで、2 つ目の軸"
     "で y が 0 から 1 まで、3 つ目の軸で t が 0 から 2 まで動きます。")
])
def test_every_number_of_axes_has_a_sentence(
    shape: list[int], axes: list[dict], sentence: str
) -> None:
    """
    座標の数ごとに, 答えの形と図の軸の文が合うことを確かめる関数

    Parameters
    ----------
    shape: list[int]
        1 件の答えの形
    axes: list[dict]
        図の軸
    sentence: str
        文

    Returns
    ----------
    None
    """
    assert axes_sentence(spec_of(shape, {"axes": axes})) == sentence


def test_notes_of_a_value_are_told(tmp_path: Path) -> None:
    """
    書いた式と計算する値の違いが, 式の次の文に出ることを確かめる関数

    推論パッケージの画面は, 先頭の文を除いた文をカードに並べる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    notes = ["式の値は 2 番目の軸に件が並ぶので、件を先頭に移しています。",
             "動き は、値を使いません。"]
    dataset = picture_dataset(tmp_path)
    spec = {**formula_spec(*RESTORE), "ui": {"formula": "q", "notes": notes}}
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    formula = describe_bundle(tmp_path / "bundle")["formula"]
    assert formula["formula"] == "q" and formula["sentences"][1:3] == notes
    fresh = write_pictures(tmp_path / "fresh", 2, 7)
    sentences = infer(tmp_path / "bundle", fresh)["sentences"]
    assert [text for text in sentences if text in notes] == notes


@pytest.mark.parametrize("ui", [
    None, "x", {}, {"formula": 3, "axes": "x", "notes": "x"},
    {"axes": [{"name": "x"}], "notes": [3, ""]},
    {"axes": [axis("x", 100)]}, {"formula": "", "axes": []},
    {"axes": [{**axis("x", 200), "low": "0"}]}
])
def test_other_hints_are_ignored(ui: Any) -> None:
    """
    ほかの道具が書いた項目や, 答えの形と合わない軸では, 定義の式だけを出すことを確
    かめる関数

    Parameters
    ----------
    ui: Any
        画面のための項目

    Returns
    ----------
    None
    """
    spec = spec_of([200], ui)
    assert written_formula(spec) == spec["formula"]
    assert value_axes(spec) == [] and axes_sentence(spec) == ""
    assert value_notes(spec) == []
