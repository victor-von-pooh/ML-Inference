from pathlib import Path

import numpy as np
import pandas as pd
import torch
from conftest import linear_spec
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model

from ml_inference import infer, load_bundle, make_bundle, newest_lag


def weather_bundle(
    tmp_path: Path, steps: list, drop: list, width: int
) -> Path:
    """
    日ごとの 2 つの値 (y と h) を 3 日先を当てる推論パッケージを作る
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: list
        lag の手順 (先へずらす手順と欠損を除く手順の前に置く)
    drop: list
        最後に削除する列
    width: int
        学習に使う列の数

    Returns
    ----------
    bundle: Path
        推論パッケージのディレクトリ
    """
    # 30 日分の値 (y は 1 ずつ, h は 2 ずつ, 予測しない c は 3 ずつ増える)
    frame = pd.DataFrame({
        "date": pd.date_range("2026-11-01", periods=30).strftime(
            "%Y-%m-%d"
        ),
        "y": np.arange(30, dtype=float),
        "h": np.arange(30, dtype=float) * 2,
        "c": np.arange(30, dtype=float) * 3,
    })
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "w.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "y", "task": "forecasting",
        "targets": ["y", "h"],
        "steps": [
            *steps,
            {"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": drop},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(load_data(source), recipe, tmp_path / "ds")

    # 重みは全て 0.5 の線形のモデル
    spec = linear_spec(width, 2)
    model = build_model(spec)
    with torch.no_grad():
        model.nodes["head"].weight.fill_(0.5)
        model.nodes["head"].bias.fill_(0.0)
    torch.save(model.state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", tmp_path / "w.pt")

    return tmp_path / "bundle"


def test_newest_lag(tmp_path: Path) -> None:
    """
    モデルが読む値のうち最も新しい値が何期前かを数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前の日と 3 日前の値を読むと 1 期前 (前の段から受け取る列は数えない)
    lagged = {"op": "lag", "columns": ["y", "h"], "lags": [1, 3],
              "time": "date", "freq": "1D"}
    path = weather_bundle(tmp_path / "a", [lagged], ["date", "c"], 4)
    bundle = load_bundle(path)
    assert newest_lag(bundle) == 1
    assert newest_lag(bundle, given=["y"]) == 1
    assert newest_lag(bundle, given=["y", "h"]) is None
    assert infer(bundle, tmp_path / "a" / "w.csv")["newest_lag"] == 1

    # 移動平均は gap 期前から
    averaged = {"op": "lag", "columns": ["y"], "lags": [], "windows": [3],
                "gap": 2, "time": "date", "freq": "1D"}
    path = weather_bundle(tmp_path / "b", [averaged], ["date", "c"], 1)
    assert newest_lag(load_bundle(path)) == 2

    # 元の列 (c) を消さずに読むと 0 期前
    kept = {"op": "lag", "columns": ["y"], "lags": [2], "time": "date",
            "freq": "1D"}
    path = weather_bundle(tmp_path / "c", [kept], ["date"], 2)
    bundle = load_bundle(path)
    assert "c" in bundle.dataset.features
    assert newest_lag(bundle) == 0
