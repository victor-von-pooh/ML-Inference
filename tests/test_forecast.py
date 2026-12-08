from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import linear_spec
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model

from ml_inference import (
    backtest, describe_bundle, forecast, infer, make_bundle, predict
)
from ml_inference.dropped import history_reasons


def test_forecast_steps_per_series(tmp_path: Path) -> None:
    """
    系列ごとに, 予測した値を次の入力に使って先の行を順に埋めることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つの系列で y が 1 ずつ増える (a は 0 から, b は 100 から)
    frame = pd.DataFrame({
        "s": ["a"] * 30 + ["b"] * 30,
        "y": np.r_[np.arange(30), 100 + np.arange(30)].astype(float),
    })
    source = tmp_path / "s.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "y", "task": "forecasting",
        "steps": [
            {"op": "lag", "columns": ["y"], "lags": [1], "by": ["s"]},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["s"]},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(load_data(source), recipe, tmp_path / "ds")

    # 次の値は前の値 + 1 のモデル
    spec = linear_spec(1, 1)
    model = build_model(spec)
    with torch.no_grad():
        model.nodes["head"].weight.fill_(1.0)
        model.nodes["head"].bias.fill_(1.0)
    torch.save(model.state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", tmp_path / "w.pt")

    # 各系列の後ろに 3 つと 2 つの先の行 (系列が交互に並んでも系列ごと)
    future = pd.DataFrame({"s": ["a", "b", "a", "b", "a"], "y": np.nan})
    given = pd.concat([frame, future], ignore_index=True)
    result = forecast(tmp_path / "bundle", given)
    tail = result.iloc[60:]
    assert list(tail["step"]) == [1, 1, 2, 2, 3]
    assert np.allclose(tail["prediction"], [30, 130, 31, 131, 32])
    assert np.allclose(tail["y"], [30, 130, 31, 131, 32])
    assert result["step"].iloc[:60].isna().all()
    assert (tail["status"] == "ok").all()

    # infer では先の行だけの結論
    concluded = infer(tmp_path / "bundle", given, forecast=True)
    assert len(concluded["frame"]) == 5
    assert concluded["sentences"][0] == "5 件のうち 5 件を予測。"


def test_forecast_edge_cases(tmp_path: Path) -> None:
    """
    過去の途中の欠損, 数でない予測, 文字の目的の列を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前の値 + x の系列 (x が無限大なら予測も無限大)
    frame = pd.DataFrame({"x": np.ones(30), "y": np.arange(30.0)})
    source = tmp_path / "s.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "y", "task": "forecasting",
        "steps": [{"op": "lag", "columns": ["y"], "lags": [1]},
                  {"op": "drop_missing"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(load_data(source), recipe, tmp_path / "ds")
    spec = linear_spec(2, 1)
    model = build_model(spec)
    with torch.no_grad():
        model.nodes["head"].weight.copy_(torch.tensor([[1.0, 1.0]]))
        model.nodes["head"].bias.zero_()
    torch.save(model.state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", tmp_path / "w.pt")

    # 過去の途中の空の行は先の行にしない (infer の結果にも入れない)
    given = pd.concat([frame, pd.DataFrame({"x": [1.0, 1.0], "y": np.nan})],
                      ignore_index=True)
    given.loc[10, "y"] = np.nan
    result = forecast(tmp_path / "bundle", given)
    assert np.isnan(result.loc[10, "step"])
    assert list(result["step"].iloc[30:]) == [1, 2]
    assert np.allclose(result["prediction"].iloc[30:], [30, 31])
    assert len(infer(tmp_path / "bundle", given, forecast=True)["frame"]) == 2
    assert describe_bundle(tmp_path / "bundle")["forecastable"]

    # 先の行が無いとエラー
    with pytest.raises(ValueError, match="先の行"):
        infer(tmp_path / "bundle", frame, forecast=True)

    # 無限大の入力で止まり, 後ろの先の行は理由付き
    given = pd.concat(
        [frame, pd.DataFrame({"x": [np.inf, 1.0], "y": np.nan})],
        ignore_index=True
    )
    result = forecast(tmp_path / "bundle", given)
    assert list(result["status"].iloc[30:]) == ["skipped", "skipped"]
    assert "数ではありません" in result.loc[30, "reason"]
    assert "揃いません" in result.loc[31, "reason"]
    plain = predict(tmp_path / "bundle", given)
    assert plain.loc[30, "status"] == "skipped"

    # 数にできない目的の列
    given = frame.astype({"y": str})
    given.loc[3, "y"] = "12円"
    with pytest.raises(ValueError, match="数にできない"):
        forecast(tmp_path / "bundle", given)


def test_backtest_groups_by_time(tmp_path: Path) -> None:
    """
    時刻でずらす推論パッケージのたどり直しは, 差の幅を時刻ごとに選び直すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つの店の 40 日の売上 (日ごとに上下する)
    rng = np.random.default_rng(0)
    days = pd.date_range("2025-01-01", periods=40).strftime("%Y-%m-%d")
    level = 50 + 10 * rng.normal(size=40)
    frame = pd.DataFrame({
        "date": np.r_[days, days],
        "s": ["a"] * 40 + ["b"] * 40,
        "y": np.r_[level, level + 5],
    })
    source = tmp_path / "t.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "y", "task": "forecasting",
        "steps": [
            {"op": "lag", "columns": ["y"], "lags": [1], "by": ["s"],
             "time": "date"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["s", "date"]},
        ],
        "split": {"method": "random", "valid": 0.3, "seed": 0},
    }
    export_dataset(load_data(source), recipe, tmp_path / "ds")
    spec = linear_spec(1, 1)
    model = build_model(spec)
    with torch.no_grad():
        model.nodes["head"].weight.fill_(1.0)
        model.nodes["head"].bias.zero_()
    torch.save(model.state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", tmp_path / "w.pt")

    # 自動は日付ごと (2 つの店の同じ日は 1 つのまとまり), None は行ごと
    decision = {"type": "quantity", "under_cost": 3, "over_cost": 1}
    result = backtest(tmp_path / "bundle", frame, decision)
    assert result["group"] == {"name": "date", "count": 39}
    assert "date ごとに選び直した" in result["sentences"][1]
    rowwise = backtest(tmp_path / "bundle", frame, decision, group=None)
    assert rowwise["group"] is None


def test_short_history_reason(tmp_path: Path) -> None:
    """
    過去の値が足りない行の理由に, 前の何日分の行を足せばよいかを書くこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日ごとの 2 系列で, 時刻で 1 日前と 3 日前にずらす
    days = pd.date_range("2025-01-01", periods=20).strftime("%Y-%m-%d")
    frame = pd.DataFrame({
        "date": np.r_[days, days], "s": ["a"] * 20 + ["b"] * 20,
        "y": np.arange(40.0),
    })
    source = tmp_path / "s.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "y", "task": "forecasting",
        "steps": [
            {"op": "lag", "columns": ["y"], "lags": [1, 3], "by": ["s"],
             "time": "date", "freq": "1D"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["s", "date"]},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(load_data(source), recipe, tmp_path / "ds")
    spec = linear_spec(2, 1)
    torch.save(build_model(spec).state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", tmp_path / "w.pt")

    # 系列ごとの始めの 3 日は, 前の 3 日分の行を足すように知らせる
    result = predict(tmp_path / "bundle", frame)
    short = result["reason"].str.contains("前の 3 日分の行も一緒に", na=False)
    assert list(result.index[short]) == [0, 1, 2, 20, 21, 22]
    assert (result.loc[short, "status"] == "skipped").all()
    assert (result.loc[~short, "status"] == "ok").all()


def test_history_reasons_by_rows() -> None:
    """
    行でずらす過去の値と, 欠損でない理由の扱いを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 行でずらす移動平均 (2 つ前から 3 行) は前の 4 行が要る
    frame = pd.DataFrame({"y": np.arange(6.0)})
    steps = [{"op": "lag", "columns": ["y"], "lags": [], "windows": [3],
              "gap": 2}]
    lost = "前処理の後に欠損: y_mean3"
    reasons = history_reasons(steps, frame, [lost] * 4 + ["", "条件"])
    assert reasons[0].endswith("この行の前の 4 行も一緒に渡してください。")
    assert reasons[3] == reasons[0]
    assert reasons[4:] == ["", "条件"]
