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
    日ごとの 2 つの値 (y と h) を 3 日先まで当てる推論パッケージを作る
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
    # 30 日分の値 (y は 1 ずつ, h は 2 ずつ増える)
    frame = pd.DataFrame({
        "date": pd.date_range("2026-11-01", periods=30).strftime(
            "%Y-%m-%d"
        ),
        "y": np.arange(30, dtype=float),
        "h": np.arange(30, dtype=float) * 2,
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
    # 前の日の値だけを読むと 1 期前 (前の段から受け取る列は数えない)
    lagged = {"op": "lag", "columns": ["y", "h"], "lags": [1, 3],
              "time": "date", "freq": "1D"}
    path = weather_bundle(tmp_path / "a", [lagged], ["date"], 4)
    bundle = load_bundle(path)
    assert newest_lag(bundle) == 1
    assert newest_lag(bundle, given=["y"]) == 1
    assert newest_lag(bundle, given=["y", "h"]) is None
    assert infer(bundle, tmp_path / "a" / "w.csv")["newest_lag"] == 1

    # 移動平均は gap 期前から
    averaged = {"op": "lag", "columns": ["y"], "lags": [], "windows": [3],
                "gap": 2, "time": "date", "freq": "1D"}
    path = weather_bundle(tmp_path / "b", [averaged], ["date"], 1)
    assert newest_lag(load_bundle(path)) == 2


def test_extend_rows(tmp_path: Path) -> None:
    """
    手元の値で出せる一番先の答えまで, 先の行を足して推論することを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 日前と 2 日前の値で 3 日先を当てる (足せる行は 1 つ)
    lagged = {"op": "lag", "columns": ["y", "h"], "lags": [1, 2],
              "time": "date", "freq": "1D"}
    path = weather_bundle(tmp_path, [lagged], ["date"], 4)
    given = pd.read_csv(tmp_path / "w.csv")
    plain = infer(path, given, decision={})
    result = infer(path, given, decision={}, extend=True)
    assert plain["added_rows"] == 0
    assert result["added_rows"] == 1

    # 足した行は 11/30 の次の日で, 11/30 までの値から 12/4 の答えを出す
    # (予測する他の列 h が空でも, 欠損の行として落とさない)
    frame = result["frame"]
    assert len(frame) == 31
    last = frame.iloc[-1]
    assert last["date"] == "2026-12-01"
    assert str(last["target_time"])[:10] == "2026-12-04"
    assert last["status"] == "ok"
    assert pd.isna(last["y"]) and pd.isna(last["h"])
    # (前の行は足さないときと同じ答え)
    assert np.allclose(frame["prediction"].iloc[:30].dropna(),
                       plain["frame"]["prediction"].dropna())
    # 0.5 × (29 + 58 + 28 + 56)
    assert np.isclose(last["prediction"], 85.5)

    # 何段も先の予測とは一緒に使えない
    try:
        infer(path, given, forecast=True, extend=True)
    except ValueError as error:
        assert "一緒に使えません" in str(error)
    else:
        raise AssertionError("エラーにならない")
