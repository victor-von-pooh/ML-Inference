"""
番号の列で, 表の行や種類を選ぶ式の推論パッケージのテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import export_dataset, load_data
from test_formula_points import HEAT
from test_formulas import formula_spec, save_formula

from ml_inference import load_bundle, make_bundle, predict
from ml_inference.formulas import whole_items

# 部屋の広さと階の列を受け取る入力
ROOM = {
    "x": {"shape": [2, 1], "dtype": "float32", "source": "area"},
    "k": {"shape": [2, 1], "dtype": "float32", "source": "floor"},
}


def floor_bundle(
    root: Path, formula: str, floors: Optional[np.ndarray] = None
) -> tuple[Path, torch.nn.Module]:
    """
    部屋の広さと階から値を求める式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (bundle に作る)
    formula: str
        式
    floors: Optional[np.ndarray] = None
        40 部屋の階 (省くと 3 から 7)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    rng = np.random.default_rng(0)
    pd.DataFrame({
        "area": rng.uniform(1, 3, 40),
        "floor": 3 + np.arange(40) % 5 if floors is None else floors,
        "rent": rng.uniform(1, 3, 40),
    }).to_csv(root / "rooms.csv", index=False)
    export_dataset(load_data(root / "rooms.csv"), {
        "format_version": 1, "steps": [],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }, root / "dataset")
    spec = formula_spec(formula, [2, 1], ROOM, HEAT)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")

    return root / "bundle", model


@pytest.mark.parametrize("formula", [
    "u(x, k) * arange(5)[k - 3]",
    "u(x, k) + sum(one_hot(k[:, 0], 8) * arange(8), dim=1, keepdim=True)"
], ids=["row", "kind"])
def test_number_column(tmp_path: Path, formula: str) -> None:
    """
    番号の列で表の行や種類を選ぶ式も, 推論パッケージになり, 新しい行の答えがモデ
    ルを直接計算した値と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    formula: str
        式

    Returns
    ----------
    None
    """
    place, model = floor_bundle(tmp_path, formula)
    assert load_bundle(place).info["model"]["whole"] is False
    fresh = pd.DataFrame({"area": [1.5, 2.5, 2.0], "floor": [7, 3, 5]})
    result = predict(place, fresh)
    expected = model(*[
        torch.tensor(fresh[[name]].to_numpy(dtype=np.float32))
        for name in fresh
    ]).detach().numpy()[:, 0]
    assert result.iloc[:, -1].to_numpy(dtype=float) == pytest.approx(
        expected, rel=1e-5
    )


@pytest.mark.parametrize("formula, floors", [
    ("x / max(k)", np.full(40, 5)),
    ("x * arange(8)[k] / max(k)", None)
], ids=["same", "number"])
def test_mixed_numbers(
    tmp_path: Path, formula: str, floors: Optional[np.ndarray]
) -> None:
    """
    整数の列でも, 一緒に渡した行で答えが変わる式を見落とさないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    formula: str
        全ての行の最大値で割る式
    floors: Optional[np.ndarray]
        40 部屋の階 (None なら 3 から 7)

    Returns
    ----------
    None
    """
    place, _ = floor_bundle(tmp_path, formula, floors)
    assert load_bundle(place).info["model"]["whole"] is True


def test_whole_items() -> None:
    """
    大きさを変えた後も, 整数だけの列は列ごとの範囲の中の整数になり, 小数のある列
    は変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = torch.tensor([[7.0, 100.0, 0.5], [3.0, 300.0, 2.0],
                           [5.0, 200.0, 4.0]])
    resized = values * torch.tensor([[0.25], [0.6], [1.0]])
    numbers = whole_items(resized, values)
    assert numbers.tolist() == [
        [3.0, 100.0, 0.125], [3.0, 180.0, pytest.approx(1.2)],
        [5.0, 200.0, 4.0]
    ]
