from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import linear_spec
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model

from ml_inference import (
    describe_bundle, forecast, infer, make_bundle, predict, unused_columns,
    write_result
)


def lead_bundle(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    """
    日ごとの雨の量を, その日の気温と前の日の雨から 3 日先を当てる推論
    パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    bundle: Path
        推論パッケージの場所
    frame: pd.DataFrame
        学習のデータ (date, temp, memo, rain)
    """
    # 正解を 3 日先へずらし, メモの列は削除するレシピ
    days = 40
    frame = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=days).strftime(
            "%Y-%m-%d"
        ),
        "temp": np.linspace(0.0, 10.0, days),
        "memo": ["x"] * days,
        "rain": np.arange(days, dtype=float),
    })
    source = tmp_path / "w.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "rain", "task": "forecasting",
        "steps": [
            {"op": "lag", "columns": ["rain"], "lags": [1]},
            {"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["date", "memo"]},
        ],
        "split": {"method": "time", "valid": 0.2},
    }
    export_dataset(load_data(source), recipe, tmp_path / "ds")
    spec = linear_spec(2, 1)
    model = build_model(spec)
    torch.save(model.state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", tmp_path / "w.pt")

    return tmp_path / "bundle", frame


def test_unused_columns(tmp_path: Path) -> None:
    """
    推論に使わない入力の列 (学習に無かった列と, 削除した列) を返し,
    infer の結果と書き出しに残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前の推論の結果の列 (prediction など) と, 削除した memo は使わない
    bundle, frame = lead_bundle(tmp_path)
    given = frame.assign(prediction=1.0, status="ok")
    assert predict(bundle, given).attrs["unused_columns"] == [
        "memo", "prediction", "status"
    ]
    assert unused_columns(
        bundle_of(bundle), ["date", "temp", "rain", "memo", "other"]
    ) == ["memo", "other"]
    # 学習の手順が作った特徴量の列 (過去の値の列) は使った列
    assert unused_columns(
        bundle_of(bundle), ["date", "rain", "rain_lag1", "other"]
    ) == ["other"]
    result = infer(bundle, frame.assign(other=0))
    assert result["unused_columns"] == ["memo", "other"]
    write_result(result, tmp_path / "result")
    assert "unused_columns" in (tmp_path / "result" / "result.yaml").read_text(
        encoding="utf-8"
    )


def bundle_of(path: Path) -> object:
    """
    推論パッケージを読む関数

    Parameters
    ----------
    path: Path
        推論パッケージの場所

    Returns
    ----------
    bundle: object
        読んだ推論パッケージ
    """
    # 公開の読み方
    from ml_inference import load_bundle
    bundle = load_bundle(path)

    return bundle


def test_target_time(tmp_path: Path) -> None:
    """
    正解を先へずらしたデータセットの推論パッケージで, 予測の対象の時刻
    を表に足し, 何期も先の予測を止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 12 月 31 日の行の予測は 1 月 3 日の分
    bundle, frame = lead_bundle(tmp_path)
    given = pd.DataFrame({"date": ["2025-12-30", "2025-12-31"],
                          "temp": [1.0, 2.0], "rain": [0.0, 1.0],
                          "target_time": ["a", "b"]})
    result = predict(bundle, given)
    assert result["target_time"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-01-02", "2026-01-03"
    ]
    assert result["target_time (入力)"].tolist() == ["a", "b"]
    assert infer(bundle, given)["horizon"] == 3

    # 何期も先の予測は使えない
    assert not describe_bundle(bundle)["forecastable"]
    with pytest.raises(ValueError, match="「目的変数を先へずらす」の手順がある.*何期も先の予測は使えません"):
        forecast(bundle, given)
