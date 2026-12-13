from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from conftest import linear_spec
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model

from ml_inference import (
    future_rows, infer, lag_columns, load_bundle, make_bundle, newest_lag
)


def weather_bundle(
    tmp_path: Path, steps: list, drop: list, width: int,
    frame: Optional[pd.DataFrame] = None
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
    frame: Optional[pd.DataFrame] = None
        学習のデータ (省くと 30 日分の y, h, c)

    Returns
    ----------
    bundle: Path
        推論パッケージのディレクトリ
    """
    # 30 日分の値 (y は 1 ずつ, h は 2 ずつ, 予測しない c は 3 ずつ増える)
    frame = frame if frame is not None else pd.DataFrame({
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
    path = weather_bundle(tmp_path, [lagged], ["date", "c"], 4)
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

    # 何期も先の予測とは一緒に使えない
    try:
        infer(path, given, forecast=True, extend=True)
    except ValueError as error:
        assert "一緒に使えません" in str(error)
    else:
        raise AssertionError("エラーにならない")


def test_extend_cases(tmp_path: Path) -> None:
    """
    系列が複数ある場合, 日付の間が空いている場合, 足さない場合を確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つの系列 (a と b) を, 系列ごとに前の日の値で当てる
    days = pd.date_range("2026-11-01", periods=20).strftime("%Y-%m-%d")
    frame = pd.DataFrame({
        "s": ["a"] * 20 + ["b"] * 20, "date": [*days, *days],
        "y": np.r_[np.arange(20), 100 + np.arange(20)].astype(float),
        "h": np.r_[np.arange(20), np.arange(20)].astype(float),
    })
    lagged = {"op": "lag", "columns": ["y", "h"], "lags": [1],
              "by": ["s"], "time": "date", "freq": "1D"}
    path = weather_bundle(
        tmp_path / "a", [lagged], ["date", "s"], 2, frame
    )
    result = infer(path, frame, decision={}, extend=True)
    assert result["added_rows"] == 2
    tail = result["frame"].iloc[-2:]
    assert list(tail["s"]) == ["a", "b"]
    assert list(tail["date"]) == ["2026-11-21", "2026-11-21"]
    assert (tail["status"] == "ok").all()
    # 0.5 × (19 + 19) と 0.5 × (119 + 19)
    assert np.allclose(tail["prediction"], [19.0, 69.0])

    # 日付の間が空いていても, 最後の日付の次の日を足す
    single = pd.read_csv(tmp_path / "a" / "w.csv")
    single = single[single["s"] == "a"].drop(index=[5, 6])
    result = infer(path, single, decision={}, extend=True)
    assert result["added_rows"] == 1
    assert result["frame"]["date"].iloc[-1] == "2026-11-21"

    # 最後の行でずらす元の列が空の系列 (先の日の行を空のまま書き足した
    # 系列 a) には足さない. 系列 b には足す
    blank = frame.copy()
    blank.loc[19, ["y", "h"]] = None
    result = infer(path, blank, decision={}, extend=True)
    assert result["added_rows"] == 1
    assert list(result["frame"]["s"].iloc[-1:]) == ["b"]
    # (1 つの系列だけなら, 足さずにそのまま推論する)
    result = infer(path, blank[blank["s"] == "a"], decision={}, extend=True)
    assert result["added_rows"] == 0

    # その行の自分の値 (c) を読む推論パッケージは足さない
    kept = {"op": "lag", "columns": ["y"], "lags": [2], "time": "date",
            "freq": "1D"}
    path = weather_bundle(tmp_path / "b", [kept], ["date"], 2)
    given = pd.read_csv(tmp_path / "b" / "w.csv")
    result = infer(path, given, decision={}, extend=True)
    assert result["added_rows"] == 0
    assert len(result["frame"]) == 30


def test_extend_mixed_freq(tmp_path: Path) -> None:
    """
    間隔の違う lag が 2 つある推論パッケージでは, 先の行を足さないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 時間ごとのデータで, y は 3 日前, h は 2 時間前の値を読む (期の数
    # では 2 だが, 2 つ目の足した行の h_lag2 は 1 つ目の足した行を読む)
    hours = pd.date_range("2026-11-01", periods=24 * 8, freq="1h")
    frame = pd.DataFrame({
        "date": hours.strftime("%Y-%m-%d %H:%M:%S"),
        "y": np.arange(len(hours), dtype=float),
        "h": np.arange(len(hours), dtype=float) * 2,
    })
    steps = [
        {"op": "lag", "columns": ["y"], "lags": [3], "time": "date",
         "freq": "1D"},
        {"op": "lag", "columns": ["h"], "lags": [2], "time": "date",
         "freq": "1h"},
    ]
    path = weather_bundle(tmp_path, steps, ["date"], 2, frame)
    assert newest_lag(load_bundle(path)) == 2
    result = infer(path, frame, decision={}, extend=True)
    assert result["added_rows"] == 0
    assert len(result["frame"]) == len(frame)


def test_future_rows_columns(tmp_path: Path) -> None:
    """
    最後の行で空でないことを確かめる列を, 渡した列にできることを確かめる
    関数 (段をつないだ推論で, 他の段が lag で読む列も見るため)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前の日の y と h を読む推論パッケージ (c は読まない)
    lagged = {"op": "lag", "columns": ["y", "h"], "lags": [1],
              "time": "date", "freq": "1D"}
    bundle = load_bundle(
        weather_bundle(tmp_path, [lagged], ["date", "c"], 2)
    )
    assert lag_columns(bundle) == ["h", "y"]
    assert lag_columns(bundle, given=["y"]) == ["h"]

    # 既定では y と h を見るので, c が空でも足す
    frame = pd.read_csv(tmp_path / "w.csv")
    frame.loc[29, "c"] = None
    assert len(future_rows(bundle, frame, 1)) == 31
    # 他の段が c を lag で読むなら, c も見て足さない
    assert len(future_rows(bundle, frame, 1, columns=["h", "y", "c"])) == 30
    # (表に無い列は見ない)
    assert len(future_rows(bundle, frame, 1, columns=["h", "z"])) == 31


def test_lag_columns_within(tmp_path: Path) -> None:
    """
    足した行が最後の行の値を読む列だけを見ることと, 空白だけの文字も空と
    みなすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # y は前の日, h は 3 日前の値を読む (1 行足すと, 最後の行は y だけ読む)
    steps = [
        {"op": "lag", "columns": ["y"], "lags": [1], "time": "date",
         "freq": "1D"},
        {"op": "lag", "columns": ["h"], "lags": [3], "time": "date",
         "freq": "1D"},
    ]
    bundle = load_bundle(weather_bundle(tmp_path, steps, ["date", "c"], 2))
    assert lag_columns(bundle) == ["h", "y"]
    assert lag_columns(bundle, within=1) == ["y"]
    assert lag_columns(bundle, within=3) == ["h", "y"]

    # 最後の行の h が空でも, 足した行は読まないので足す
    frame = pd.read_csv(tmp_path / "w.csv")
    blank_h = frame.copy()
    blank_h.loc[29, "h"] = None
    assert len(future_rows(bundle, blank_h, 1)) == 31
    # 最後の行の y が空白だけの文字なら足さない
    blank_y = frame.astype({"y": object})
    blank_y.loc[29, "y"] = "  "
    assert len(future_rows(bundle, blank_y, 1)) == 30

    # データセットの無い推論パッケージは見る列が無い
    class Bare:
        """データセットを持たない推論パッケージの代わり"""
        dataset = None

    assert lag_columns(Bare()) == []  # type: ignore[arg-type]
