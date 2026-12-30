"""
式で求めた 1 件に 1 つの数を, 学習で表の列とそのまま比べていれば, 新しいデータの同じ
列の値とも比べることのテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from ml_inference import describe_bundle, infer, make_bundle, truth_metric
from ml_inference.result import TRUTH_KEY
from test_formula_beside import (
    COUNT, IMAGE, MODELS, column_of, shots_dataset, write_shots
)
from test_formula_columns import FRESH, ROOM, SCALED, room_dataset
from test_formula_points import HEAT
from test_formulas import formula_spec, save_formula

# 新しい部屋の家賃 (2 つ目はまだ分からない)
RENTED = FRESH.assign(rent=[5.0, None, 12.0])


def told(source: Optional[str]) -> dict:
    """
    ML-Found が定義に残す, 正解とそのまま比べた記録を返す関数

    Parameters
    ----------
    source: Optional[str]
        比べた数の, データの中の名前 (None なら書かない)

    Returns
    ----------
    ui: dict
        定義の ui
    """
    ui = {"truth": {"data": "正解", "compared": "差", **(
        {} if source is None else {"source": source}
    )}}

    return ui


def room_value(
    root: Path, source: Optional[str], steps: Optional[list] = None
) -> Path:
    """
    部屋の表から家賃を求める式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    source: Optional[str]
        学習で比べた列
    steps: Optional[list] = None
        前処理の手順

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    dataset = room_dataset(root, steps)
    spec = formula_spec("u(x, t)", [2, 1], ROOM, HEAT, ui=told(source))
    save_formula(root, spec)
    make_bundle(root / "bundle", spec, dataset, root / "w.pt")

    return root / "bundle"


def test_value_is_compared_with_a_column(tmp_path: Path) -> None:
    """
    表の列と比べた値は, 値のある行だけの RMSE を求め, 列が無い表では入れ方を伝える
    """
    bundle = room_value(tmp_path, "rent")
    result = infer(bundle, RENTED)
    metric, values = result[TRUTH_KEY], result["frame"]["求めた値"]
    gaps = (values - RENTED["rent"])[[0, 2]]
    assert (metric["metric"], metric["column"]) == ("rmse", "rent")
    assert (metric["rows"], metric["missing"]) == (2, 1)
    assert metric["value"] == pytest.approx(np.sqrt((gaps ** 2).mean()))
    assert describe_bundle(bundle)["formula"]["truth"]["column"] == "rent"

    metric = infer(bundle, FRESH)[TRUTH_KEY]
    assert metric["value"] is None
    assert "正解の値「rent」が無いので" in metric["reason"]

    # 数でない値が混ざれば, 推論は止めずに理由だけを伝える
    metric = infer(bundle, FRESH.assign(rent=[5, "相談", 12]))[TRUTH_KEY]
    assert metric["value"] is None
    assert "「相談」は数ではないので" in metric["reason"]


def test_value_named_like_the_column(tmp_path: Path) -> None:
    """
    求めた値に正解の列と同じ名前を付けていても, 渡した表の列の値と比べる
    """
    spec = formula_spec("u(x, t)", [2, 1], ROOM, HEAT, ui=told("rent"),
                        name="rent")
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, room_dataset(tmp_path),
                tmp_path / "w.pt")
    result = infer(tmp_path / "bundle", RENTED)
    gaps = (result["frame"]["rent"] - RENTED["rent"])[[0, 2]]
    assert result[TRUTH_KEY]["value"] == pytest.approx(
        np.sqrt((gaps ** 2).mean())
    )


@pytest.mark.parametrize(("source", "steps"), [
    (None, None), ("rent", SCALED), ("rent", [{"op": "log"}]),
    ("rent_lag1", [{"op": "lag", "columns": ["rent"], "lags": [1]}]),
    ("kind", None)
], ids=["old", "scaled", "auto", "made", "dropped"])
def test_other_values_are_not_compared(
    tmp_path: Path, source: Optional[str], steps: Optional[list]
) -> None:
    """
    比べた列の記録が無い値と, 列の値を前処理で変えるか作るかして学習した値は比べない
    """
    bundle = room_value(tmp_path, source, steps)
    result = infer(bundle, RENTED)
    assert TRUTH_KEY not in result and "truth" not in result["formula"]
    with pytest.raises(ValueError, match="記録が無いので、正解と比べられ"):
        truth_metric(bundle, result["frame"], RENTED)


def test_value_is_compared_with_a_column_beside_files(tmp_path: Path) -> None:
    """
    写真から数を求めた値は, 一緒に置いた表の列と比べる
    """
    spec = formula_spec("E(image)[:, :1]", [2, 1], IMAGE, MODELS,
                        ui=told("columns.明るさ"))
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, shots_dataset(tmp_path),
                tmp_path / "w.pt")
    fresh = write_shots(tmp_path / "fresh", 5, 9)
    result = infer(tmp_path / "bundle", fresh)
    values = np.concatenate([*result["frame"]["output"]])
    gaps = values - column_of(fresh, "明るさ").numpy()[:, 0]
    metric = result[TRUTH_KEY]
    assert (metric["column"], metric["rows"]) == ("明るさ", 5)
    assert metric["value"] == pytest.approx(np.sqrt((gaps ** 2).mean()))

    # 学習に使った写真は誤差に入れない
    metric = infer(tmp_path / "bundle", tmp_path / "shots")[TRUTH_KEY]
    assert metric["learned"] == COUNT and metric["value"] is None
