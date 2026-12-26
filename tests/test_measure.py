"""
推論パッケージや今のやり方を, 決まった評価のデータで測る measure_bundle と
measure_answers のテスト
"""
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import linear_spec
from ml_eda import export_dataset, load_data
from test_audio_output import (
    gain_spec, gain_weights, pair_dataset, write_pairs
)
from test_segments import STEPS, write_level
from test_shaped_rows import sales_tables
from test_targets import two_targets
from test_text_outputs import write_ctc_sounds
from test_truth_metric import ctc_bundle, segment_bundle, write_segments

from ml_inference import (
    infer, load_bundle, make_bundle, measure_answers, measure_bundle,
    read_source
)

# 学習用に全ての行を使う分割
ALL_TRAIN = {"method": "random", "valid": 0.0, "test": 0.0, "seed": 0}


def fixed_bundle(
    root: Path, name: str, train: pd.DataFrame, recipe: dict,
    weight: list, bias: list, load: Optional[dict] = None, **more: Any
) -> Path:
    """
    重みを決めた全結合の 1 層の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        推論パッケージの名前
    train: pd.DataFrame
        学習のデータ
    recipe: dict
        レシピ (format_version と split は省ける)
    weight: list
        (出力の幅, 入力の列の数) の重み
    bias: list
        出力ごとの偏り
    load: Optional[dict] = None
        学習のデータの読み込みの設定
    **more: Any
        make_bundle の他の引数

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    # 学習のデータは推論パッケージごとのファイルに書く
    source = root / f"{name}_train.csv"
    train.to_csv(source, index=False)
    dataset = root / f"{name}_dataset"
    export_dataset(
        load_data(source, **(load or {})),
        {"format_version": 1, "steps": [], "split": ALL_TRAIN, **recipe},
        dataset
    )
    torch.save({
        "nodes.head.weight": torch.tensor(weight, dtype=torch.float32),
        "nodes.head.bias": torch.tensor(bias, dtype=torch.float32),
    }, root / f"{name}.pt")
    path = root / name
    make_bundle(path, linear_spec(len(weight[0]), len(weight)), dataset,
                root / f"{name}.pt", **more)

    return path


def class_bundle(root: Path, name: str = "classes", **more: Any) -> Path:
    """
    yes の確率が 3^x / (1 + 3^x) になる 2 クラスの推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str = "classes"
        推論パッケージの名前
    **more: Any
        make_bundle の他の引数

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    # x が 1 なら 0.75, -1 なら 0.25, 2 なら 0.9
    train = pd.DataFrame({"x": [0.5, -0.5, 1.5, -1.5],
                          "label": ["yes", "no", "yes", "no"]})
    path = fixed_bundle(
        root, name, train, {"target": "label", "task": "classification"},
        [[0.0], [math.log(3)]], [0.0, 0.0], **more
    )

    return path


def line_bundle(
    root: Path, name: str, train: pd.DataFrame, steps: list[dict],
    load: Optional[dict] = None
) -> Path:
    """
    x の 2 倍を予測する回帰の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        推論パッケージの名前
    train: pd.DataFrame
        x と y のある学習のデータ
    steps: list[dict]
        x だけを入力に残す手順
    load: Optional[dict] = None
        学習のデータの読み込みの設定

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    path = fixed_bundle(
        root, name, train,
        {"target": "y", "task": "regression", "steps": steps}, [[2.0]],
        [0.0], load
    )

    return path


def values_of(result: dict, metric: str) -> dict:
    """
    測った結果から, 識別子ごとの分子と分母を取り出す関数

    Parameters
    ----------
    result: dict
        測った結果
    metric: str
        指標の名前

    Returns
    ----------
    values: dict
        識別子から [分子, 分母]
    """
    values = {item["id"]: item["values"][metric] for item in result["items"]}

    return values


def ratio_of(result: dict, metric: str) -> float:
    """
    測った結果の, 分子の和を分母の和で割った値を返す関数

    Parameters
    ----------
    result: dict
        測った結果
    metric: str
        指標の名前

    Returns
    ----------
    ratio: float
        値
    """
    pairs = np.array(list(values_of(result, metric).values()), dtype=float)
    ratio = float(pairs[:, 0].sum() / pairs[:, 1].sum())

    return ratio


def check_shape(result: dict, metrics: list[str]) -> None:
    """
    結果が, ML-Quest の measured に渡せる形かを確かめる関数

    ML-Quest に依存しないので, 受け取る側の決まり (使えるキー, 識別子の
    重なり, 分母が 0 なら分子も 0 など) をここに書く

    Parameters
    ----------
    result: dict
        測った結果
    metrics: list[str]
        測った指標の名前

    Returns
    ----------
    None
    """
    # JSON に書ける値だけ (NaN と無限大も通さない)
    json.dumps(result, allow_nan=False)
    names = [item["id"] for item in result["items"]]
    assert len(set(names)) == len(names)
    assert set(result["left_out"]) == {"failed", "unlabeled", "learned"}
    assert result["unit"] and result["data_version"]
    kinds = {tuple(item["groups"]) for item in result["items"]}
    assert len(kinds) <= 1
    for item in result["items"]:
        assert set(item) == {"id", "groups", "at", "values"}
        assert isinstance(item["id"], str) and item["id"]
        assert list(item["values"]) == metrics
        if item["at"] is not None:
            datetime.fromisoformat(item["at"])
        for pair in item["values"].values():
            assert pair is None or pair[1] > 0 or pair == [0.0, 0.0]


def test_class_values_by_hand(tmp_path: Path) -> None:
    """
    分類の 1 件ごとの分子と分母が手で計算した値になり, 途中の件が予測
    できなくても識別子がずれないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 件目は入力が空なので予測できず, 5 件目は正解が無い
    path = class_bundle(tmp_path)
    frame = pd.DataFrame({
        "x": [1.0, np.nan, -1.0, 2.0, -1.0, -2.0],
        "label": ["yes", "yes", "yes", "no", None, "no"],
    })
    metrics = ["accuracy", "loss", "precision", "recall"]
    result = measure_bundle(path, frame, metrics, positive="yes")
    check_shape(result, metrics)
    assert result["left_out"] == {"failed": 1, "unlabeled": 1, "learned": 0}
    assert result["unit"] == "行" and result["learned_checked"] is True

    # 予測は順に yes, no, yes, no
    assert values_of(result, "accuracy") == {
        "0": [1.0, 1.0], "2": [0.0, 1.0], "3": [0.0, 1.0], "5": [1.0, 1.0],
    }
    assert values_of(result, "precision") == {
        "0": [1.0, 1.0], "2": [0.0, 0.0], "3": [0.0, 1.0], "5": [0.0, 0.0],
    }
    assert values_of(result, "recall") == {
        "0": [1.0, 1.0], "2": [0.0, 1.0], "3": [0.0, 0.0], "5": [0.0, 0.0],
    }
    losses = [top for top, _ in values_of(result, "loss").values()]
    assert losses == pytest.approx(
        [-math.log(p) for p in (0.75, 0.25, 0.1, 0.9)], abs=1e-5
    )

    # 陽性を no にすると, 分母に入る件が変わる
    other = measure_bundle(path, frame, "precision", positive="no")
    assert values_of(other, "precision") == {
        "0": [0.0, 0.0], "2": [0.0, 1.0], "3": [0.0, 0.0], "5": [1.0, 1.0],
    }


def test_class_names_are_matched(tmp_path: Path) -> None:
    """
    空のある整数のクラスと, 前処理の条件で 2 つに分けた目的変数でも, 正解を
    クラスの名前と比べられることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 空があると, CSV の整数の列は小数で読まれる
    train = pd.DataFrame({"x": [0.5, -0.5, 1.5, -1.5], "y": [1, 0, 1, 0]})
    recipe = {"target": "y", "task": "classification"}
    weight = [[0.0], [1.0]]
    path = fixed_bundle(tmp_path, "whole", train, recipe, weight, [0.0, 0.0])
    source = tmp_path / "evaluation.csv"
    pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1, None, 0]}).to_csv(
        source, index=False
    )
    result = measure_bundle(path, source, "accuracy")
    assert values_of(result, "accuracy") == {"0": [1.0, 1.0],
                                             "2": [0.0, 1.0]}

    # 評価のデータの正解は, 分ける前の数
    split = fixed_bundle(
        tmp_path, "split", train.assign(y=[80.0, 10.0, 70.0, 20.0]),
        {**recipe, "steps": [
            {"op": "condition", "column": "y", "compare": ">=", "value": 60,
             "positive": "多い", "negative": "少ない"}
        ]}, weight, [0.0, 0.0]
    )
    chosen = load_bundle(split).classes[1]
    frame = pd.DataFrame({"x": [1.0, 2.0], "y": [90.0, 30.0]})
    hits = [float((value >= 60) == (chosen == "多い")) for value in frame["y"]]
    result = measure_bundle(split, frame, "accuracy")
    assert values_of(result, "accuracy") == {"0": [hits[0], 1.0],
                                             "1": [hits[1], 1.0]}
    assert sorted(hits) == [0.0, 1.0]


def test_learned_rows_are_left_out(tmp_path: Path) -> None:
    """
    学習に使った件が外れ, 指紋の無い推論パッケージでは照らし合わせて
    いないと分かることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0 と 2 番目が学習に使った行
    path = class_bundle(tmp_path)
    frame = pd.DataFrame({"x": [0.5, 1.0, -1.5, -1.0],
                          "label": ["yes", "yes", "no", "yes"]})
    result = measure_bundle(path, frame, "accuracy")
    assert result["left_out"] == {"failed": 0, "unlabeled": 0, "learned": 2}
    assert values_of(result, "accuracy") == {"1": [1.0, 1.0],
                                             "3": [0.0, 1.0]}
    assert result["learned_checked"] is True

    # infer の表から求めた当たりの割合と同じ
    table = infer(path, frame)["frame"]
    kept = table["learned"] == ""
    assert ratio_of(result, "accuracy") == (
        (table["prediction"] == table["label"])[kept].mean()
    )

    # 指紋が無ければ全ての件を数え, 照らし合わせていないと残す (データに
    # 元からある learned の列は, 照らし合わせの結果ではない)
    (path / "dataset" / "learned.npz").unlink()
    for given in (frame, frame.assign(learned="train")):
        old = measure_bundle(path, given, "accuracy")
        assert old["learned_checked"] is False
        assert old["left_out"]["learned"] == 0 and len(old["items"]) == 4


def test_values_in_original_unit(tmp_path: Path) -> None:
    """
    目的変数に対数や標準化をかけて学習した推論パッケージも, 元の単位で比べる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 標準化は 10 + 2x に戻る. 対数 (log(1 + y)) は 4^x - 1 に戻る
    train = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4],
                          "y": [1.0, 2.0, 3.0, 4.0]})
    recipe = {"target": "y", "task": "regression"}
    scaled = fixed_bundle(tmp_path, "scaled", train, recipe, [[1.0]], [0.0],
                          target_scale={"center": 10.0, "scale": 2.0})
    logged = fixed_bundle(
        tmp_path, "logged", train,
        {**recipe, "steps": [{"op": "log", "columns": ["y"]}]},
        [[math.log(4)]], [0.0]
    )
    frame = pd.DataFrame({"x": [1.0, 2.0], "y": [15.0, 13.0]})
    metrics = ["rmse", "mae"]
    result = measure_bundle(scaled, frame, metrics)
    check_shape(result, metrics)
    assert values_of(result, "rmse") == {
        "0": pytest.approx([9.0, 1.0]), "1": pytest.approx([1.0, 1.0])
    }
    result = measure_bundle(logged, frame, metrics)
    assert values_of(result, "mae") == {
        "0": pytest.approx([12.0, 1.0], abs=1e-4),
        "1": pytest.approx([2.0, 1.0], abs=1e-4),
    }

    # 今のやり方の値の列も同じ件に同じ印で並ぶ
    frame["old"] = [14.0, np.nan]
    current = measure_answers(frame, "old", metrics, "y")
    again = measure_bundle(logged, frame, metrics)
    assert values_of(current, "rmse") == {"0": [1.0, 1.0]}
    assert current["left_out"]["failed"] == 1
    assert current["data_version"] == again["data_version"]


def test_split_with_two_targets(tmp_path: Path) -> None:
    """
    正解の列が 2 つの推論パッケージで, 誤差を列で平均し, 書き出した分割の
    正解をどちらの列も元の単位に戻すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # a = x, b = 2x + 1 を当てるモデル. a を 1, b を 3 ずらした正解
    path = two_targets(tmp_path)
    frame = pd.DataFrame({"x": [20.0, 30.0], "a": [21.0, 30.0],
                          "b": [44.0, 61.0]})
    result = measure_bundle(path, frame, ["mae", "rmse"])
    assert values_of(result, "mae")["0"] == pytest.approx([4.0, 2.0],
                                                          abs=1e-3)
    assert values_of(result, "rmse")["0"] == pytest.approx([10.0, 2.0],
                                                           abs=1e-2)

    # 目的変数を標準化したレシピの分割は, 列ごとの平均と標準偏差で戻す
    source = pd.DataFrame({"x": np.linspace(0, 10, 50)})
    source = source.assign(a=source["x"], b=2 * source["x"] + 1)
    both = fixed_bundle(
        tmp_path, "both", source,
        {"targets": ["a", "b"], "task": "regression",
         "steps": [{"op": "standardize", "columns": ["a", "b"]}],
         "split": {"method": "random", "valid": 0.2, "test": 0.2,
                   "seed": 0}},
        [[0.0], [0.0]], [0.0, 0.0]
    )
    part = read_source(load_bundle(both), {
        "dataset": tmp_path / "both_dataset", "split": "test"
    }).frame
    assert np.allclose(part["b"], 2 * part["a"] + 1)
    assert np.allclose(part["a"], part["x"])


def test_split_as_evaluation(tmp_path: Path) -> None:
    """
    書き出した分割を評価のデータにすると, テスト用は学習に使った件が無く,
    学習用は全ての件が外れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解は x の 2 倍に 1 を足した値
    x = np.arange(20.0)
    path = fixed_bundle(
        tmp_path, "split", pd.DataFrame({"x": x, "y": 2 * x + 1}),
        {"target": "y", "task": "regression",
         "split": {"method": "random", "valid": 0.2, "test": 0.3,
                   "seed": 0}},
        [[2.0]], [0.0]
    )
    dataset = tmp_path / "split_dataset"
    result = measure_bundle(path, {"dataset": dataset, "split": "test"},
                            "mae")
    assert len(result["items"]) == 6 and result["learned_checked"] is True
    assert ratio_of(result, "mae") == pytest.approx(1.0)
    used = measure_bundle(path, {"dataset": dataset, "split": "train"},
                          "mae")
    assert used["items"] == [] and used["left_out"]["learned"] == 10

    # 分割は推論パッケージが無いと元の単位に戻せない
    with pytest.raises(ValueError, match="元のデータを渡して"):
        measure_answers({"dataset": dataset, "split": "test"}, [1.0], "mae",
                        "y")


def shuffled_days() -> pd.DataFrame:
    """
    日付の順に並んでいない, 行ごとに誤差の違う表を作る関数

    Returns
    ----------
    frame: pd.DataFrame
        day (同じ日と空の日もある), user, x, y (2x に行の位置を足した値)
    """
    # x の 2 倍を予測するモデルの絶対誤差が, 行の位置と同じになる
    x = np.array([3.0, 1.0, 4.0, 1.5, 9.0, 2.0, 6.0, 5.0])
    frame = pd.DataFrame({
        "day": ["2026-03-05", "2026-03-01", "2026-03-04", None,
                "2026-03-01", "2026-03-02", "2026-03-04", "2026-02-28"],
        "user": ["b", "a", "b", "c", "a", None, "c", "a"],
        "x": x, "y": 2 * x + np.arange(8),
    })

    return frame


def test_ids_follow_file_order(tmp_path: Path) -> None:
    """
    時刻の順に並べ替えて読む推論パッケージ, 表として読むもの, 行を落とす
    手順のあるものの全てで, 同じ件に同じ識別子が付くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習のデータは評価のデータと重ならない行
    frame = shuffled_days()
    train = pd.DataFrame({
        "day": pd.date_range("2025-01-01", periods=6).strftime("%Y-%m-%d"),
        "user": "z", "x": np.arange(100.0, 106.0), "y": np.arange(6.0),
    })
    drop = {"op": "drop_columns", "columns": ["day", "user"]}
    sorting = line_bundle(tmp_path, "sorting", train, [drop],
                          {"time_column": "day"})
    plain = line_bundle(tmp_path, "plain", train, [drop], {"kind": "table"})
    fewer = line_bundle(tmp_path, "fewer", train, [
        {"op": "filter_rows", "column": "x", "compare": ">", "value": 1.8},
        drop
    ], {"time_column": "day"})
    assert load_bundle(sorting).kind == "timeseries"
    assert load_bundle(plain).kind == "table"

    # 絶対誤差が識別子と同じなら, 識別子はファイルの行の位置
    users = ["b", "a", "b", "c", "a", None, "c", "a"]
    times = [None if pd.isna(day) else f"{day}T00:00:00"
             for day in frame["day"]]
    source = tmp_path / "evaluation.csv"
    frame.to_csv(source, index=False)
    versions = set()
    for path in (sorting, plain):
        for given in (source, frame):
            result = measure_bundle(path, given, "mae", group_column="user",
                                    time_column="day")
            check_shape(result, ["mae"])
            assert [item["id"] for item in result["items"]] == [
                str(place) for place in range(8)
            ]
            for place, item in enumerate(result["items"]):
                assert item["values"]["mae"] == pytest.approx([place, 1.0],
                                                              abs=1e-5)
                assert item["groups"] == {"user": users[place]}
                assert item["at"] == times[place]
            versions.add(result["data_version"])

    # 落とした行 (1 と 3 番目) は予測できなかった件で, 後ろはずれない
    result = measure_bundle(fewer, source, "mae")
    assert result["left_out"]["failed"] == 2
    assert [item["id"] for item in result["items"]] == [
        "0", "2", "4", "5", "6", "7"
    ]
    for name, pair in values_of(result, "mae").items():
        assert pair == pytest.approx([int(name), 1.0], abs=1e-5)

    # 今のやり方の答えも, ファイルの行の順に渡す
    current = measure_answers(source, 2 * frame["x"], "mae", "y")
    assert values_of(current, "mae") == {
        str(place): [place, 1.0] for place in range(8)
    }
    versions |= {result["data_version"], current["data_version"]}
    assert len(versions) == 1


def test_shaped_rows_keep_ids(tmp_path: Path) -> None:
    """
    記録の無い日を埋める推論パッケージでは足した行を数えず, 行をまとめる
    推論パッケージは断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 店の, 途中の日が抜けた表 (店の順も日の順もばらばら)
    frame = pd.DataFrame({
        "shop": ["西", "東", "西", "東", "東"],
        "date": ["2026-03-04", "2026-03-05", "2026-03-01", "2026-03-01",
                 "2026-03-02"],
        "x": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    frame["y"] = 2 * frame["x"] + np.arange(5)
    fill = {"op": "fill_dates", "by": ["shop"], "time": "date",
            "columns": ["x", "y"]}
    drop = {"op": "drop_columns", "columns": ["shop", "date"]}
    train = frame.assign(
        x=frame["x"] + 50,
        date=["2025-03-04", "2025-03-05", "2025-03-01", "2025-03-01",
              "2025-03-02"]
    )
    path = line_bundle(tmp_path, "filled", train, [fill, drop])
    source = tmp_path / "evaluation.csv"
    frame.to_csv(source, index=False)
    for given in (source, frame):
        result = measure_bundle(path, given, "mae")
        assert result["left_out"] == {"failed": 0, "unlabeled": 0,
                                      "learned": 0}
        assert values_of(result, "mae") == {
            str(place): pytest.approx([place, 1.0], abs=1e-5)
            for place in range(5)
        }

    # 1 日の 2 行を 1 行にまとめる
    _, raw = sales_tables()
    raw = raw.rename(columns={"visitors": "x", "sales": "y"})
    grouped = line_bundle(tmp_path, "grouped", raw, [
        {"op": "aggregate_rows", "by": ["shop", "date"],
         "columns": ["x", "y"], "time": "date"}, drop
    ])
    with pytest.raises(ValueError, match="行をまとめてから予測する"):
        measure_bundle(grouped, raw, "mae")


def test_lead_uses_truth_rows(tmp_path: Path) -> None:
    """
    2 日先を予測する推論パッケージは, 正解のある日の行を件にすることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 予測は 2 日前の x の 2 倍. 4 日目の記録は無い
    days = pd.to_datetime([
        "2026-05-06", "2026-05-01", "2026-05-02", "2026-05-03", "2026-05-05"
    ])
    frame = pd.DataFrame({
        "day": days.strftime("%Y-%m-%d"), "x": [6.0, 1.0, 2.0, 3.0, 5.0],
        "y": [60.0, 10.0, 20.0, 30.0, 50.0],
    })
    train = frame.assign(day=(days - pd.Timedelta(days=99)).strftime(
        "%Y-%m-%d"
    ), x=frame["x"] + 70)
    steps = [{"op": "lead", "horizon": 2, "time": "day", "freq": "1D"},
             {"op": "drop_columns", "columns": ["day"]}]
    path = line_bundle(tmp_path, "lead", train, steps)
    source = tmp_path / "evaluation.csv"
    frame.to_csv(source, index=False)
    result = measure_bundle(path, source, "mae", time_column="day")

    # 3 日目 (3 行目) は 1 日目から, 5 日目 (4 行目) は 3 日目から予測.
    # 残りの日は 2 日前の記録が無い
    assert values_of(result, "mae") == {
        "3": pytest.approx([28.0, 1.0]), "4": pytest.approx([44.0, 1.0])
    }
    assert [item["at"][:10] for item in result["items"]] == [
        "2026-05-03", "2026-05-05"
    ]
    assert result["left_out"]["failed"] == 3

    # 行の順でずらすものは, どの日の正解かを行からは決められない
    steps[0] = {"op": "lead", "horizon": 2}
    rows = line_bundle(tmp_path, "rows", train, steps,
                       {"time_column": "day"})
    with pytest.raises(ValueError, match="先の期を予測する"):
        measure_bundle(rows, source, "mae")


def test_data_version(tmp_path: Path) -> None:
    """
    データの中身の印が, 置き場所, 形式, 渡し方, 列の順を変えても同じで, 値を
    1 つ変えるか行を入れ替えると変わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日時, 整数, 桁の多い小数, 欠損のある数, 真偽値, 空のある文字の列
    path = class_bundle(tmp_path)
    frame = pd.DataFrame({
        "x": [1.0, 0.1 + 0.2, -1.0], "label": ["yes", "no", "yes"],
        "day": ["2026-01-03", "2026-01-01", None], "count": [1, 2, 3],
        "seen": [True, False, True], "memo": ["あ", None, "い\nう"],
        "score": [np.nan, 1.5, 2.0],
    })
    other = tmp_path / "other"
    other.mkdir()
    frame.to_csv(tmp_path / "a.csv", index=False)
    frame.to_csv(other / "b.csv", index=False, encoding="utf-8-sig")
    frame.to_csv(other / "c.tsv", index=False, sep="\t")
    frame.assign(day=pd.to_datetime(frame["day"])).to_parquet(
        other / "d.parquet"
    )
    sources = [
        tmp_path / "a.csv", other / "b.csv", other / "c.tsv",
        other / "d.parquet", frame, frame[list(frame.columns[::-1])],
        frame.set_index(pd.Index([7, 8, 9])),
        load_data(other / "d.parquet", kind="table"),
    ]
    versions = [measure_bundle(path, source, "accuracy")["data_version"]
                for source in sources]
    versions += [
        measure_answers(source, ["yes"] * 3, "accuracy",
                        "label")["data_version"] for source in sources
    ]
    assert len(set(versions)) == 1

    # 値を 1 つ, 行の順, 列の名前
    changed = []
    for column, value in [("x", 0.3), ("label", "yes"), ("count", 4),
                          ("day", "2026-01-02"), ("seen", True),
                          ("memo", "え"), ("score", 1.25)]:
        moved = frame.copy()
        moved.loc[1, column] = value
        changed.append(moved)
    changed += [frame.iloc[[1, 0, 2]], frame.iloc[:2],
                frame.rename(columns={"memo": "note"})]
    found = {
        measure_answers(source, ["yes"] * len(source), "accuracy",
                        "label")["data_version"] for source in changed
    }
    assert len(found) == len(changed) and versions[0] not in found


def test_refused_metrics(tmp_path: Path) -> None:
    """
    1 件ごとに分けられない指標を, できないことと代わりの指標が分かる文で
    断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分類の推論パッケージ
    path = class_bundle(tmp_path)
    frame = pd.DataFrame({"x": [1.0, 2.0], "label": ["yes", "no"]})
    cases = [
        ("f1", "f1 は全ての件をまとめて求める指標.*precision、recall"),
        ("auc", "auc は全ての件をまとめて求める指標.*loss、precision"),
        ("rmse", "この評価では rmse を測れません.*accuracy"),
        ("precision", "陽性のクラス"),
        ([], "1 つ以上"),
    ]
    for metrics, message in cases:
        with pytest.raises(ValueError, match=message):
            measure_bundle(path, frame, metrics)

    # 今のやり方の答えも同じ文. 種類の違う指標は一緒に測れない
    with pytest.raises(ValueError, match="f1 は全ての件をまとめて"):
        measure_answers(frame, ["yes", "no"], "f1", "label")
    with pytest.raises(ValueError, match="一緒に測れません"):
        measure_answers(frame, ["yes", "no"], ["accuracy", "mae"], "label")
    with pytest.raises(ValueError, match="陽性のクラス 犬 がありません"):
        measure_bundle(path, frame, "recall", positive="犬")


def test_answers_match_bundle(tmp_path: Path) -> None:
    """
    推論パッケージの予測を答えとして渡すと, 推論パッケージを測った数と同じに
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # モデルの知らないクラス maybe が正解の件も, 外れとして数える
    path = class_bundle(tmp_path)
    frame = pd.DataFrame({
        "x": [1.0, -1.0, 2.0, -3.0], "key": [11, 12, 13, 14],
        "label": ["yes", "yes", "maybe", "no"],
    })
    metrics = ["accuracy", "loss", "recall"]
    given = {"positive": "yes", "id_column": "key"}
    result = measure_bundle(path, frame, metrics, **given)
    table = infer(path, frame)["frame"]
    chance = table[["p:no", "p:yes"]].rename(columns=lambda c: c[2:])
    answers = measure_answers(frame, chance, metrics, "label", **given)
    check_shape(answers, metrics)
    assert list(values_of(result, "accuracy")) == ["11", "12", "13", "14"]
    assert values_of(result, "accuracy")["13"] == [0.0, 1.0]
    for metric in metrics:
        for name, pair in values_of(result, metric).items():
            assert values_of(answers, metric)[name] == pytest.approx(pair)
    assert answers["learned_checked"] is True

    # クラスの並びと, 答えの列. loss は確率が無いと測れない
    names = table["prediction"].tolist()
    listed = measure_answers(frame, names, "accuracy", "label")
    assert ratio_of(listed, "accuracy") == ratio_of(result, "accuracy")
    column = measure_answers(frame.assign(old=names), "old", "accuracy",
                             "label")
    assert column["items"] == listed["items"]
    with pytest.raises(ValueError, match="確率の表で"):
        measure_answers(frame, names, "loss", "label")
    with pytest.raises(ValueError, match="和が 1"):
        measure_answers(frame, chance * 2, "loss", "label")
    with pytest.raises(ValueError, match="答えの数"):
        measure_answers(frame, names[:2], "accuracy", "label")
    with pytest.raises(ValueError, match="どれとも合いません"):
        measure_answers(frame, [1, 0, 1, 0], "accuracy", "label")


def test_answers_from_rule_and_text(tmp_path: Path) -> None:
    """
    今のやり方の決まり (前の日の値) と, 文の答えを測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前の日の値. 最初の日と, 前の日の記録が無い日は答えが無い
    frame = pd.DataFrame({
        "day": ["2026-01-02", "2026-01-01", "2026-01-05", "2026-01-03"],
        "y": [12.0, 10.0, 20.0, 15.0],
    })
    source = tmp_path / "days.csv"
    frame.to_csv(source, index=False)
    rule = {"type": "lag", "periods": 1, "time": "day", "freq": "1D"}
    for given in (source, frame.assign(day=pd.to_datetime(frame["day"]))):
        result = measure_answers(given, rule, ["mae", "rmse"], "y",
                                 time_column="day")
        assert values_of(result, "rmse") == {"0": [4.0, 1.0],
                                             "3": [9.0, 1.0]}
        assert result["left_out"]["failed"] == 2

    # 文は編集の回数と正解の文字の数
    texts = pd.DataFrame({"truth": ["いぬ", "ねこ", None, "とり"]})
    result = measure_answers(texts, ["いね", "ねこ", "うし", None], "cer",
                             "truth")
    assert values_of(result, "cer") == {"0": [1.0, 2.0], "1": [0.0, 2.0]}
    assert result["left_out"] == {"failed": 1, "unlabeled": 1, "learned": 0}


def test_columns_are_checked(tmp_path: Path) -> None:
    """
    正解, 識別子, まとまり, 時刻の列が無いか使えないときに, 理由の分かる文で
    止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 重なる値, 空の値, 日時として読めない値
    path = class_bundle(tmp_path)
    frame = pd.DataFrame({
        "x": [1.0, 2.0, 3.0], "label": ["yes", "no", "yes"],
        "twin": ["a", "a", "b"], "empty": ["a", None, "b"],
        "number": [1, 1, 2],
    })
    cases = [
        ({"id_column": "twin"}, "同じ値の行"),
        ({"id_column": "empty"}, "空の行が 1 行"),
        ({"id_column": "none"}, "識別子の列 none がありません"),
        ({"group_column": "none"}, "まとまりの列 none がありません"),
        ({"time_column": "twin"}, "日時として読めません"),
        ({"target": "none"}, "正解の列 none がありません"),
        ({"target": "twin"}, "どれとも合いません"),
    ]
    for given, message in cases:
        with pytest.raises(ValueError, match=message):
            measure_bundle(path, frame, "accuracy", **given)

    # 2 つの列をつなぐと重ならない
    result = measure_bundle(path, frame.assign(number=[1, 2, 1]), "accuracy",
                            id_column=["twin", "number"])
    assert [item["id"] for item in result["items"]] == [
        "a / 1", "a / 2", "b / 1"
    ]


@pytest.mark.parametrize("form", ["segments", "audio", "text"])
def test_media_match_truth_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """
    時間の区間, 音声, 文の推論パッケージで, 1 件ごとの分子と分母の和が
    truth_metric の数と一致することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    form: str
        出力の形

    Returns
    ----------
    None
    """
    # 学習に使ったフォルダと, 途中の 1 件が読めない新しい 3 件のフォルダ
    fresh = tmp_path / "fresh"
    if form == "segments":
        path, _ = segment_bundle(tmp_path)
        write_level(fresh / "a.wav", [0.5] * 15 + [0.0] * (STEPS - 15))
        write_level(fresh / "c.wav", [0.5] * 9 + [0.0] * (STEPS - 9))
        write_segments(fresh, [("a.wav", 0.0, 0.1, "loud"),
                               ("c.wav", 0.0, 0.2, "quiet")])
        (fresh / "b.wav").write_bytes(b"RIFF....WAVEjunk")
        used, metric = tmp_path / "sounds", "segment_error"
    elif form == "audio":
        dataset = pair_dataset(tmp_path)
        path = tmp_path / "bundle"
        make_bundle(path, gain_spec(), dataset,
                    gain_weights(tmp_path / "w.pt"), form="audio")
        write_pairs(fresh, 3, 1)
        (fresh / "noisy" / "01.wav").write_bytes(b"RIFF....WAVEjunk")
        used, metric = tmp_path / "pairs", "si_sdr"
    else:
        pytest.importorskip("transformers")
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        path, _, _ = ctc_bundle(tmp_path)
        used, metric = tmp_path / "sounds", "cer"

        # 番号が同じ音は同じ波形なので, 学習に無い番号の音だけ残す
        write_ctc_sounds(fresh, ["a"] * 8 + ["cafe", "badge", "hide"])
        for name in range(8):
            (fresh / f"{name}.wav").unlink()
        table = (fresh / "metadata.csv").read_text("utf-8").splitlines()
        (fresh / "metadata.csv").write_text(
            "\n".join([table[0], *table[9:]]) + "\n", "utf-8"
        )
        (fresh / "8.wav").write_bytes(b"RIFF....WAVEjunk")

    # 比べた件が無いときの truth_metric の和は None
    for folder in (fresh, used):
        result = measure_bundle(path, folder, metric)
        check_shape(result, [metric])
        expected = infer(path, folder)["truth_metric"]
        pairs = np.array(
            list(values_of(result, metric).values())
        ).reshape(-1, 2)
        assert result["unit"] == "件" and result["learned_checked"] is True
        assert len(pairs) == expected["rows"]
        assert pairs.sum(axis=0) == pytest.approx(
            [expected["numerator"] or 0, expected["denominator"] or 0]
        )
        assert result["left_out"] == {
            "failed": expected["skipped"], "unlabeled": expected["missing"],
            "learned": expected["learned"],
        }
    assert result["left_out"]["learned"] > 0

    # 読めない件があっても後ろの識別子はずれない
    result = measure_bundle(path, fresh, metric)
    assert [item["id"] for item in result["items"]] == ["0", "2"]
    assert result["left_out"]["failed"] == 1

    # 置き場所を変えても同じ印で, ファイルを 1 つ変えると変わる
    moved = tmp_path / "moved"
    shutil.copytree(fresh, moved)
    again = measure_bundle(path, moved, metric)
    assert again["data_version"] == result["data_version"]
    sound = sorted(moved.rglob("*.wav"))[0]
    sound.write_bytes(sound.read_bytes()[:-1] + b"\x01")
    changed = measure_bundle(path, moved, metric)
    assert changed["data_version"] != result["data_version"]


def test_segments_without_truth(tmp_path: Path) -> None:
    """
    正解の区間が無い音声に区間を付けた件は, 値を空にして数を残すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # a は正解の区間があり, b には無い (表に行が無い)
    path, _ = segment_bundle(tmp_path)
    fresh = tmp_path / "fresh"
    for name in ("a", "b"):
        write_level(fresh / f"{name}.wav", [0.5] * 15 + [0.0] * (STEPS - 15))
    write_segments(fresh, [("a.wav", 0.0, 0.1, "loud")])
    result = measure_bundle(path, fresh, "segment_error")
    check_shape(result, ["segment_error"])
    counted = values_of(result, "segment_error")
    assert counted["0"][1] == pytest.approx(0.1) and counted["1"] is None
    assert result["no_denominator"] == {"segment_error": 1}


def test_reading_options(tmp_path: Path) -> None:
    """
    評価のデータの読み込みの設定を渡せることと, 推論パッケージの設定で読んだ
    行が評価のデータと合わなければ止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 区切りがセミコロンのファイル
    train = pd.DataFrame({"x": [1.0, 2.0], "y": [2.0, 4.0]})
    path = line_bundle(tmp_path, "plain", train, [])
    source = tmp_path / "evaluation.csv"
    frame = pd.DataFrame({"x": [5.0, 6.0, 7.0], "y": [11.0, 14.0, 14.0]})
    frame.to_csv(source, index=False, sep=";")
    result = measure_bundle(path, source, "mae", options={"sep": ";"})
    assert values_of(result, "mae") == {
        "0": pytest.approx([1.0, 1.0]), "1": pytest.approx([2.0, 1.0]),
        "2": pytest.approx([0.0, 1.0]),
    }

    # 列の名前の次の 1 行 (単位の行など) を飛ばして読む推論パッケージ
    frame.to_csv(source, index=False)
    short = line_bundle(tmp_path, "short", train, [],
                        {"header_row": 0, "data_start": 2})
    with pytest.raises(ValueError, match="options"):
        measure_bundle(short, source, "mae")
