"""
CSV に書いてある文字と, 列の種類を見分ける written.py のテスト
"""
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest
from test_set_aside import SPLIT, bundle_from, dropping, write_lines

from ml_inference import predict
from ml_inference.written import is_word

# 店の番号を数にする手順ごとの, 店によって違う数を答える重み
WEIGHTS = {"one_hot": [[1.0, 2.0, 3.0]], "label_encode": [[1.0]]}


def shop_bundle(root: Path, op: str, shops: list[str]) -> Path:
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
        店の番号 (行ごとに順に繰り返す. 全部で 3 種類)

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
        "steps": [*dropping("day"), {"op": op, "columns": ["shop"]}],
        "split": {**SPLIT, "method": "time"}
    }, WEIGHTS[op], {"time_column": "day"})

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
def test_codes_are_read_as_learned(tmp_path: Path, op: str) -> None:
    """
    「本部」の行が無い CSV でも, 学習のときと同じ「01」「02」として予測する
    ことを確かめる関数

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
    bundle = shop_bundle(tmp_path, op, ["01", "02", "本部"])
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
