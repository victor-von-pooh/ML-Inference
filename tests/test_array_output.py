"""
数値の配列の出力 (array) の, 誤差, 推論パッケージ, npy の書き出し, 渡した
データの正解と比べた数のテスト
"""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_eda import Data
from ml_eda.itemprep import ITEM_STEPS, ItemStep
from ml_eda.loaders import LOADERS, Loader
from ml_eda.targetprep import TARGET_STEPS

from ml_inference import (
    ARRAY_METRICS, array_errors, conclude_array, describe_bundle, error_means,
    infer, load_bundle, make_bundle, predict, read_result, relative_l2_note,
    truth_metric, write_result
)
from ml_inference.arrays import spread_note, zero_target_note
from ml_inference.conclude import range_text
from ml_inference.predict import default_batch, run_model

# 単位の違う 2 つのチャンネル (温度 K と流速 m/s) の, 平均と標準偏差
CENTER = np.array([300.0, 0.01])
SCALE = np.array([20.0, 0.003])
CHANNELS = ["temperature", "speed"]

# 1 件の空間の軸の長さ
SPACE = (6, 5)

# チャンネルの軸の設定 (元の配列での軸の番号から, 読み込みの設定の値)
AXIS_OPTIONS = {None: "none", 0: "first", -1: "last"}


@pytest.fixture(autouse=True)
def array_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    数値の配列の読み込み, 標準化, 正解をそろえる手順を ML-EDA の登録簿に
    入れるフィクスチャ (ML-EDA の約束の形だけを持つ小さなもの)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        登録簿を元に戻す道具

    Returns
    ----------
    None
    """
    # 1 件は読み込みが (チャンネル, 空間...) の並びにそろえて渡す
    monkeypatch.setitem(LOADERS, "array_file", Loader(
        "array_file", "array", (".npz",),
        lambda path, **_: float(path.suffix == ".npz"), load_fields,
        {"input_axis": "", "target_axis": ""}
    ))
    monkeypatch.setitem(ITEM_STEPS, "standardize_array", ItemStep(
        "standardize_array", "array", None,
        lambda item, params, state: single(
            (item - per_channel(state["center"], item.ndim))
            / per_channel(state["scale"], item.ndim)
        )
    ))
    monkeypatch.setitem(TARGET_STEPS, "align_array", ItemStep(
        "align_array", "array", None, lambda item, params, state: item
    ))


def single(array: np.ndarray) -> np.ndarray:
    """
    ML-EDA が書き出す型 (単精度) の配列にする関数

    Parameters
    ----------
    array: np.ndarray
        配列

    Returns
    ----------
    stored: np.ndarray
        float32 の配列 (複素数の配列は complex64)
    """
    stored = array.astype(
        np.complex64 if np.iscomplexobj(array) else np.float32
    )

    return stored


def per_channel(values: Any, ndim: int) -> np.ndarray:
    """
    チャンネルごとの数を, (チャンネル, 空間...) の配列に掛けられる形にする
    関数

    Parameters
    ----------
    values: Any
        チャンネルごとの数
    ndim: int
        配列の軸の数

    Returns
    ----------
    shaped: np.ndarray
        (チャンネル, 1, ...) の float64
    """
    # 空間の軸は長さ 1
    shaped = np.asarray(values, dtype=np.float64).reshape(
        (-1, *[1] * (ndim - 1))
    )

    return shaped


def first_axis(array: np.ndarray, axis: Optional[int]) -> np.ndarray:
    """
    元の軸の並びの 1 件を (チャンネル, 空間...) にする関数

    Parameters
    ----------
    array: np.ndarray
        元の軸の並びの 1 件
    axis: Optional[int]
        元の配列でのチャンネルの軸 (無ければ None)

    Returns
    ----------
    first: np.ndarray
        (チャンネル, 空間...) の配列
    """
    first = array[None] if axis is None else np.moveaxis(array, axis, 0)

    return first


def raw_axis(array: np.ndarray, axis: Optional[int]) -> np.ndarray:
    """
    (チャンネル, 空間...) の 1 件を元の軸の並びにする関数

    Parameters
    ----------
    array: np.ndarray
        (チャンネル, 空間...) の配列
    axis: Optional[int]
        元の配列でのチャンネルの軸 (無ければ None)

    Returns
    ----------
    raw: np.ndarray
        元の軸の並びの 1 件
    """
    raw = array[0] if axis is None else np.moveaxis(array, 0, axis)

    return raw


def load_fields(path: Path, **options: Any) -> Data:
    """
    配列 x と y を持つ npz を, ML-EDA の約束の形のデータにする関数

    Parameters
    ----------
    path: Path
        x (と, あれば y) の先頭の軸が件の npz
    **options: Any
        input_axis と target_axis (none, first, last)

    Returns
    ----------
    data: Data
        列 path と, 正解があれば列 target のデータ. 正解は file_loader に
        列 target の値を渡して読む
    """
    # 正解の無い件は, 列 target を空にする (y の値が全て -1 の件)
    axes = {name: axis for axis, name in AXIS_OPTIONS.items()}
    with np.load(path) as stored:
        blocks = {name: stored[name] for name in stored.files}
    frame = pd.DataFrame(
        {"path": [f"x[{index}]" for index in range(len(blocks["x"]))]}
    )
    if "y" in blocks:
        frame["target"] = [
            None if (item == -1).all() else f"y[{index}]"
            for index, item in enumerate(blocks["y"])
        ]
    data = Data(
        kind="array", frame=frame, roles={"path": "path"},
        item_loader=lambda index: single(first_axis(
            blocks["x"][index], axes[options["input_axis"]]
        )),
        file_loader=None if "y" not in blocks else (
            lambda place: single(first_axis(
                blocks["y"][int(place[2:-1])], axes[options["target_axis"]]
            ))
        )
    )

    return data


def make_fields(
    count: int, seed: int, space: tuple = SPACE, channels: int = 2
) -> np.ndarray:
    """
    温度と流速の場の見本を返す関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        乱数の種
    space: tuple = SPACE
        空間の軸の長さ
    channels: int = 2
        チャンネルの数 (1 なら温度だけ)

    Returns
    ----------
    fields: np.ndarray
        (件数, チャンネル, 空間...) の float64
    """
    rng = np.random.default_rng(seed)
    unit = rng.standard_normal((count, channels, *space))
    fields = np.stack([
        item * per_channel(SCALE[:channels], item.ndim)
        + per_channel(CENTER[:channels], item.ndim) for item in unit
    ])

    return fields


def save_fields(
    path: Path, inputs: np.ndarray, targets: Optional[np.ndarray] = None,
    axis: Optional[int] = 0
) -> Path:
    """
    (件数, チャンネル, 空間...) の見本を, 元の軸の並びの npz に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    inputs: np.ndarray
        入力
    targets: Optional[np.ndarray] = None
        正解 (無ければ書かない)
    axis: Optional[int] = 0
        元の配列でのチャンネルの軸 (無ければ None)

    Returns
    ----------
    path: Path
        書いたファイル
    """
    blocks = {"x": np.stack([raw_axis(item, axis) for item in inputs])}
    if targets is not None:
        blocks["y"] = np.stack([raw_axis(item, axis) for item in targets])
    np.savez(path, **blocks)

    return path


def field_dataset(
    root: Path, inputs: np.ndarray, targets: np.ndarray,
    axis: Optional[int] = 0, scale: Optional[dict] = None
) -> Path:
    """
    ML-EDA が書き出す形の, 数値の配列のデータセットを手で書く関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    inputs: np.ndarray
        (件数, チャンネル, 空間...) の入力 (元の単位)
    targets: np.ndarray
        inputs と同じ並びの正解 (元の単位)
    axis: Optional[int] = 0
        元の配列でのチャンネルの軸 (無ければ None)
    scale: Optional[dict] = None
        入力の標準化で引く値 center と割る値 scale (省くと CENTER と SCALE)

    Returns
    ----------
    dataset: Path
        書いたデータセット (最後の 2 件が検証用)
    """
    # 入力は標準化した値, 正解は元の単位のまま (読み込みと同じく float32 に
    # してから標準化し, 学習に使った件を値で見分けられるように)
    inputs = single(inputs)
    dataset = root / "dataset"
    dataset.mkdir()
    count = inputs.shape[1]
    ndim = inputs.ndim - 1
    state = scale or {"center": CENTER[:count].tolist(),
                      "scale": SCALE[:count].tolist()}
    splits = {}
    for name, chosen in (("train", slice(None, -2)), ("valid",
                                                      slice(-2, None))):
        items = single(np.stack([
            (item - per_channel(state["center"], ndim))
            / per_channel(state["scale"], ndim) for item in inputs[chosen]
        ]))
        answers = single(targets[chosen])
        np.save(dataset / f"{name}_items.npy", items)
        np.save(dataset / f"{name}_target_items.npy", answers)
        places = range(len(inputs))[chosen]
        pd.DataFrame({
            "path": [f"x[{index}]" for index in places],
            "target": [f"y[{index}]" for index in places],
        }).to_parquet(dataset / f"{name}.parquet")
        splits[name] = {
            "file": f"{name}.parquet", "rows": len(items),
            "items": f"{name}_items.npy", "shape": list(items.shape),
            "target_items": f"{name}_target_items.npy",
            "target_shape": list(answers.shape),
        }
    # 複素数の配列の欄だけが dtype を持つ
    sides = {
        name: {
            "name": key, "shape": list(array.shape[1:]),
            "channel_axis": axis, "channels": CHANNELS[:array.shape[1]],
            **({"dtype": "complex64"} if np.iscomplexobj(array) else {}),
        } for name, key, array in (("input", "x", inputs),
                                   ("target", "y", targets))
    }
    option = AXIS_OPTIONS[axis]
    info = {
        "format_version": 1, "name": "dataset",
        "created_at": "2026-12-27T00:00:00+09:00", "kind": "array",
        "task": "regression", "target": "target", "features": [],
        "classes": [], "text_column": None, "splits": splits,
        "arrays": sides,
        "source": {"name": "fields.npz", "loader": "array_file",
                   "options": {"input_axis": option, "target_axis": option}},
        "recipe": "recipe.yaml", "notes": [],
    }
    recipe = {
        "format_version": 1, "target": "target", "task": "regression",
        "steps": [],
        "item_steps": [{"op": "standardize_array", "state": state}],
        "target_steps": [{"op": "align_array", "state": {}}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    for name, content in (("dataset", info), ("recipe", recipe)):
        (dataset / f"{name}.yaml").write_text(
            yaml.safe_dump(content, allow_unicode=True), "utf-8"
        )

    return dataset


def shift_spec(space: tuple = SPACE, channels: int = 2) -> dict:
    """
    入力の場にチャンネルごとの定数を足して返すモデルの定義を返す関数

    Parameters
    ----------
    space: tuple = SPACE
        空間の軸の長さ
    channels: int = 2
        チャンネルの数

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義 ((件数, チャンネル, 空間...) から同じ形)
    """
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, channels, *space]}},
        "nodes": {
            "shift": {"unit": f"nn.Conv{len(space)}d",
                      "params": {"in_channels": channels,
                                 "out_channels": channels, "kernel_size": 1},
                      "inputs": "x"},
        },
        "outputs": {"field": "shift"},
    }

    return spec


def shift_weights(path: Path, shifts: list, space: tuple = SPACE) -> Path:
    """
    標準化した値にチャンネルごとの定数を足す重みを保存する関数

    Parameters
    ----------
    path: Path
        保存先
    shifts: list
        チャンネルごとの足す数 (標準化した値での大きさ)
    space: tuple = SPACE
        空間の軸の長さ

    Returns
    ----------
    path: Path
        保存先
    """
    size = len(shifts)
    weight = torch.eye(size).reshape(size, size, *[1] * len(space))
    torch.save({"nodes.shift.weight": weight,
                "nodes.shift.bias": torch.tensor(shifts)}, path)

    return path


def field_bundle(
    root: Path, shifts: tuple = (0.0, 0.0), axis: Optional[int] = 0,
    space: tuple = SPACE, **options: Any
) -> Path:
    """
    正解が入力と同じ場の, 小さな推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    shifts: tuple = (0.0, 0.0)
        出力がずれる大きさ (標準偏差を 1 とした大きさ)
    axis: Optional[int] = 0
        元の配列でのチャンネルの軸 (無ければ None)
    space: tuple = SPACE
        空間の軸の長さ
    **options: Any
        make_bundle に渡す設定

    Returns
    ----------
    path: Path
        推論パッケージ
    """
    # 正解の標準化は入力と同じ平均と標準偏差
    count = len(shifts)
    fields = make_fields(8, 0, space, count)
    dataset = field_dataset(root, fields, fields, axis)
    given = {
        "form": "array",
        "target_scale": {"center": CENTER[:count].tolist(),
                         "scale": SCALE[:count].tolist()},
        **options,
    }
    path = root / "bundle"
    make_bundle(path, shift_spec(space, count), dataset,
                shift_weights(root / "w.pt", list(shifts), space), **given)

    return path


def test_array_errors() -> None:
    """
    1 件ごとの誤差と, 全ての件の値へのまとめ方を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 手で数えられる 2 件 (2 チャンネル, 位置は 2 つ)
    target = np.array([[[3.0, 4.0], [0.0, 0.0]], [[1.0, 1.0], [2.0, 2.0]]])
    gap = np.array([[[1.0, -1.0], [1.0, 1.0]], [[0.0, 0.0], [2.0, -4.0]]])
    errors = array_errors(target + gap, target)
    assert tuple(errors) == ARRAY_METRICS
    assert errors["rmse"] == pytest.approx([1.0, np.sqrt(5.0)])
    assert errors["mae"] == pytest.approx([1.0, 1.5])
    assert errors["relative_l2"] == pytest.approx(
        [2.0 / 5.0, np.sqrt(20.0 / 10.0)]
    )

    # チャンネルごと. 正解が全て 0 のチャンネルは相対 L2 誤差を求められない
    apart = array_errors(target + gap, target, by_channel=True)
    assert apart["rmse"] == pytest.approx(
        np.array([[1.0, 1.0], [0.0, np.sqrt(10.0)]])
    )
    assert np.isnan(apart["relative_l2"][0, 1])
    assert apart["relative_l2"][1] == pytest.approx([0.0, np.sqrt(20 / 8)])

    # RMSE は全ての位置をまとめた値と同じ, 他は件の平均. 求められない件は
    # 平均に入れない
    means = error_means(errors)
    assert means["rmse"] == pytest.approx(np.sqrt((gap ** 2).mean()))
    assert means["mae"] == pytest.approx(np.abs(gap).mean())
    assert means["relative_l2"] == pytest.approx(
        errors["relative_l2"].mean()
    )
    assert error_means(apart)["relative_l2"] == pytest.approx(
        [0.1 * np.sqrt(2), np.sqrt(20 / 8)]
    )
    blank = array_errors(np.ones((2, 1, 3)), np.zeros((2, 1, 3)))
    assert np.isnan(error_means(blank)["relative_l2"])
    assert error_means(blank)["rmse"] == 1.0

    # 勾配を持つテンソルも受ける
    tensor = torch.tensor(target + gap, requires_grad=True)
    assert array_errors(tensor, torch.tensor(target))["mae"] == (
        pytest.approx([1.0, 1.5])
    )

    # 形の違いは, どの軸がどう違うかまで
    zeros = np.zeros((2, 1, 16, 32))
    cases = [
        (zeros, np.zeros((2, 2, 32, 32)),
         r"チャンネルの数が 1 \(正解は 2\)、空間の 1 番目の軸の長さが 16 "
         r"\(正解は 32\)です。"),
        (zeros, np.zeros((3, 1, 16, 32)), r"件の数が 2 \(正解は 3\)"),
        (zeros, np.zeros((2, 1, 16)), r"空間の軸の数が 2 \(正解は 1\)"),
        (np.zeros((2, 3)), np.zeros((2, 3)), "空間"),
        (np.zeros((0, 1, 3)), np.zeros((0, 1, 3)), "件か位置がありません"),
        (zeros * np.nan, zeros, "数でない値"),
    ]
    for estimates, targets, message in cases:
        with pytest.raises(ValueError, match=message):
            array_errors(estimates, targets)


def test_relative_l2_note() -> None:
    """
    0 から離れた値のチャンネルだけを挙げて, 相対 L2 誤差の読み方を述べる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 300 K の周りの 20 K の揺れは離れていて, 0 の周りの流速は離れていない
    note = relative_l2_note({"center": [300.0, 0.0], "scale": [20.0, 0.01]},
                            CHANNELS)
    assert note is not None
    assert note.startswith("temperature の値は、") and "speed" not in note
    assert relative_l2_note({"center": [0.0], "scale": [1.0]}, ["a"]) is None
    assert relative_l2_note(None, ["a"]) is None


def test_spread_note() -> None:
    """
    チャンネルの間でばらつきが 10 倍以上違うときだけ, 全体の RMSE の読み方を
    述べ, 出さないチャンネルごとの値を見るようには述べないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    note = spread_note({"center": [300.0, 0.0], "scale": [20.0, 0.003]},
                       CHANNELS)
    assert "ばらつきの大きいチャンネル (temperature) でほぼ決まります" in note
    assert "チャンネルごとの RMSE で見て" in note
    many = [f"c{index}" for index in range(9)]
    wide = spread_note({"center": [0.0] * 9, "scale": [1.0] * 8 + [0.1]},
                       many)
    assert "(c0、c1、c2、c3、c4、c5、c6、c7)" in wide
    assert "チャンネルごと" not in wide

    # ばらつきの近いチャンネル, 1 つのチャンネル, 標準化していない場合
    for scale, names in (
        ({"center": [0.0, 0.0], "scale": [1.0, 0.11]}, CHANNELS),
        ({"center": [0.0], "scale": [1.0]}, ["a"]), (None, CHANNELS),
    ):
        assert spread_note(scale, names) is None


def test_zero_target_note() -> None:
    """
    正解が全て 0 で相対 L2 誤差の平均から除いた件の数を, 全体とチャンネル
    ごとに述べることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 件目は全てのチャンネルが 0, 2 件目は流速だけが 0
    target = np.ones((3, 2, 4))
    target[0] = 0
    target[1, 1] = 0
    whole, apart = (
        array_errors(target + 1, target, by_channel)["relative_l2"]
        for by_channel in (False, True)
    )
    note = zero_target_note(whole, apart, CHANNELS)
    assert "正解が全て 0 の 1 件は" in note and "(speed は 2 件)" in note
    assert "temperature" not in note
    assert zero_target_note(whole, None, ["a"]).count("。") == 1
    assert zero_target_note(whole[2:], apart[2:], CHANNELS) is None
    assert "全ての件で 0" in zero_target_note(whole[:1], None, ["a"])


def test_range_text() -> None:
    """
    0 から離れた値の狭い範囲も, 両端の違いが見える桁で書くことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    cases = [
        ((101324.98, 101325.03), "101,324.980 から 101,325.030"),
        ((-101325.0, -101322.5), "-101,325.0 から -101,322.5"),
        ((0.010041, 0.010049), "0.010041 から 0.010049"),
        ((101300.0, 105000.0), "101,300 から 105,000"),
        ((-1.4634, 51.8249), "-1.463 から 51.82"), ((5.0, 5.0), "5 から 5"),
    ]
    for (low, high), text in cases:
        assert range_text(low, high) == text


def test_array_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 件の値の数が多い配列では 1 回に渡す件数を減らし, 件数を渡したときは
    それに従い, どちらでも予測が同じことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モデルを動かす関数を, 件数を記録するものに替える道具

    Returns
    ----------
    None
    """
    # 2 チャンネルの 64 × 128 は 16384 個の値なので, 4 件ずつ
    space = (64, 128)
    path = field_bundle(tmp_path, space=space)
    fresh = save_fields(tmp_path / "fresh.npz", make_fields(6, 1, space))
    used = []
    monkeypatch.setattr(
        import_module("ml_inference.predict"), "run_model",
        lambda bundle, tensors, batch_size, *rest: used.append(batch_size)
        or run_model(bundle, tensors, batch_size, *rest)
    )
    tables = [predict(path, fresh), infer(path, fresh)["frame"],
              predict(path, fresh, batch_size=6),
              infer(path, fresh, batch_size=5)["frame"]]
    assert used == [4, 4, 6, 5]
    for table in tables[1:]:
        for first, other in zip(tables[0]["output"], table["output"]):
            assert other == pytest.approx(first, rel=1e-5, abs=1e-6)

    # 入力と出力の大きい方で決め, 小さい配列と, 配列でない出力は 256 件
    for form, given, wanted, count in (
        ("array", [1, 16, 16], [1, 256, 256], 1),
        ("array", [1, 512, 512], [1, 4, 4], 1),
        ("array", [1, 16, 12], [1, 16, 12], 256),
        ("audio", [1, 32768], [2, 32768], 1),
        ("image", [1, 512, 512], [1, 512, 512], 256),
    ):
        bundle = SimpleNamespace(
            form=form, output_info={"target_shape": wanted},
            dataset=SimpleNamespace(info={"splits": {
                "train": {"rows": 3, "shape": [3, *given]},
            }})
        )
        assert default_batch(bundle) == count


def test_array_bundle(tmp_path: Path) -> None:
    """
    単位の違う 2 チャンネルの出力を, チャンネルごとの値で元の単位に戻し,
    1 件 1 つの npy に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # バージョン 23 で書き, 出力の欄はデータセットから埋める
    path = field_bundle(tmp_path)
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    assert info["format_version"] == 23
    assert info["output"] == {
        "form": "array", "channel_axis": 0, "channels": CHANNELS,
        "target_shape": [2, *SPACE],
    }
    assert info["procedure"] is None and info["check"] is None
    assert load_bundle(path).kind == "array"
    assert describe_bundle(path)["column_output"] is False

    # 正解の無いデータも推論できる. 温度も流速も元の単位に戻る
    fields = make_fields(3, 1)
    fresh = save_fields(tmp_path / "fresh.npz", fields)
    result = infer(path, fresh)
    outputs = result["frame"]["output"]
    assert outputs[0].dtype == np.float32
    for found, expected in zip(outputs, fields):
        assert found[0] == pytest.approx(expected[0], rel=1e-5)
        assert found[1] == pytest.approx(expected[1], rel=1e-4)

    # 結論は件数と, チャンネルごとの値の範囲
    assert result["form"] == "array"
    assert result["output_array"] == {
        "channel_axis": 0, "channels": CHANNELS, "target_shape": [2, *SPACE],
    }
    assert result["summary"]["predicted"] == 3
    ranges = result["summary"]["ranges"]
    assert [item["name"] for item in ranges] == CHANNELS
    assert ranges[1]["max"] == pytest.approx(fields[:, 1].max(), rel=1e-4)
    assert result["sentences"][0] == "3 件のうち 3 件を推論。"
    assert result["sentences"][1].startswith(
        "予測の値の範囲は、temperature が "
    )
    assert "speed が 0.00" in result["sentences"][1]
    assert result["truth_metric"]["reason"].startswith(
        "渡したデータに正解の配列「y」が見つからないので、正解と比べていません。"
    )
    assert "rmse" not in result["frame"].columns

    # 書き出すと 1 件 1 つの npy (float32)
    root = write_result(result, tmp_path / "result")
    back = read_result(root)
    assert back["form"] == "array"
    assert back["output_array"] == result["output_array"]
    assert back["frame"]["artifact"].tolist() == [
        f"artifacts/{index:06d}.npy" for index in range(3)
    ]
    stored = np.load(root / back["frame"]["artifact"][2])
    assert stored.dtype == np.float32
    assert np.array_equal(stored, outputs[2])


@pytest.mark.parametrize("axis, space, channels", [
    (None, (7,), 1), (None, (6, 5), 1), (None, (4, 3, 5), 1),
    (0, (7,), 2), (-1, (7,), 2), (-1, (6, 5), 2), (-1, (4, 3, 5), 2),
    (0, (4, 3, 5), 2),
])
def test_array_axes(
    tmp_path: Path, axis: Optional[int], space: tuple, channels: int
) -> None:
    """
    空間の軸が 1 つから 3 つの配列で, 出力が元の軸の並びに戻り, 正解と
    比べられることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    axis: Optional[int]
        元の配列でのチャンネルの軸 (無ければ None)
    space: tuple
        空間の軸の長さ
    channels: int
        チャンネルの数

    Returns
    ----------
    None
    """
    path = field_bundle(tmp_path, (0.0,) * channels, axis, space)
    fields = make_fields(2, 1, space, channels)
    fresh = save_fields(tmp_path / "fresh.npz", fields, fields, axis)
    result = infer(path, fresh)
    expected = np.load(fresh)["x"]
    for found, raw in zip(result["frame"]["output"], expected):
        assert found.shape == raw.shape
        assert found == pytest.approx(raw, rel=1e-3)
    assert result["truth_metric"]["value"] == pytest.approx(0, abs=1e-3)
    assert len(result["summary"]["ranges"]) == channels


def test_array_truth(tmp_path: Path) -> None:
    """
    元の単位の誤差が, 学習のスクリプトと同じ数え方で, 全体, チャンネル
    ごと, 1 件ごとに出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 出力が標準偏差の 0.1 倍と 0.5 倍だけずれるモデルなので, 温度の誤差は
    # 2 K, 流速の誤差は 0.0015 m/s
    path = field_bundle(tmp_path, (0.1, 0.5))
    inputs, targets = make_fields(4, 1), make_fields(4, 1)
    targets[1, 0] += 10.0
    targets[3] = -1
    fresh = save_fields(tmp_path / "fresh.npz", inputs, targets)
    result = infer(path, fresh)
    metric = result["truth_metric"]
    assert metric["metric"] == "rmse" and metric["column"] == "target"
    assert metric["reason"] is None
    assert (metric["rows"], metric["missing"], metric["learned"]) == (3, 1, 0)
    channels = {item["name"]: item for item in metric["channels"]}
    assert channels["temperature"]["rmse"] == pytest.approx(
        np.sqrt((2 ** 2 + 8 ** 2 + 2 ** 2) / 3), rel=1e-4
    )
    assert channels["temperature"]["mae"] == pytest.approx(4.0, rel=1e-4)
    assert channels["speed"]["rmse"] == pytest.approx(0.0015, rel=1e-3)

    # 全体の値は, 学習のスクリプトが元の単位の全ての件から求める値と同じ
    outputs = np.stack(result["frame"]["output"][:3])
    errors = array_errors(outputs, targets[:3])
    means = error_means(errors)
    assert metric["value"] == pytest.approx(means["rmse"], rel=1e-6)
    assert metric["value"] == metric["values"]["rmse"]
    assert metric["value"] == pytest.approx(
        np.sqrt(((outputs - targets[:3]) ** 2).mean()), rel=1e-6
    )
    assert metric["values"] == pytest.approx(means, rel=1e-6)
    assert "ばらつきの大きいチャンネル (temperature)" in metric["note"]
    assert "temperature、speed の値は、" in metric["note"]
    assert "平均に入れていません" not in metric["note"]

    # 1 件ごとの誤差は表の列で, 大きい順に並べられる. 比べなかった件は空
    frame = result["frame"]
    assert "items" not in metric
    assert [c for c in frame.columns if c.split(":")[0] in ARRAY_METRICS] == [
        "rmse", "mae", "relative_l2", "rmse:temperature", "rmse:speed",
        "mae:temperature", "mae:speed", "relative_l2:temperature",
        "relative_l2:speed",
    ]
    assert frame["rmse"][:3].to_numpy() == pytest.approx(errors["rmse"])
    assert frame["rmse:temperature"][:3].tolist() == pytest.approx(
        [2.0, 8.0, 2.0], rel=1e-4
    )
    assert frame.sort_values("rmse", ascending=False).index[0] == 1
    assert np.isnan(frame["rmse"][3])
    back = read_result(write_result(result, tmp_path / "result"))
    assert back["frame"]["rmse"][:3].to_numpy() == pytest.approx(
        errors["rmse"]
    )
    assert back["truth_metric"] == metric

    # 関数だけを使うと, 1 件ごとの誤差は並びで返る
    prediction = predict(path, fresh)
    alone = truth_metric(path, prediction, fresh)
    assert [item["row"] for item in alone["items"]] == [0, 1, 2]
    assert alone["items"][1]["rmse:temperature"] == pytest.approx(
        8.0, rel=1e-4
    )

    # 学習に使った件は比べない
    fields = make_fields(8, 0)
    learned = save_fields(tmp_path / "learned.npz", fields, fields)
    trained = infer(path, learned)["truth_metric"]
    assert trained["rows"] + trained["learned"] == 8
    assert trained["learned"] > 0


def test_array_truth_reasons(tmp_path: Path) -> None:
    """
    正解の形が学習と違うときは, 推論を止めずに理由だけを返すことを確かめる
    関数

    数でない値のある正解と, 入力と件数の違う正解は, ML-EDA の読み込みが
    推論の前に止める (test_array_reading.py). ここで数でない値も比べない
    のは, 読み込みを通さずに作ったデータが渡されたときのため

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = field_bundle(tmp_path)
    inputs = make_fields(2, 1)
    fresh = save_fields(tmp_path / "fresh.npz", inputs, inputs)
    prediction = predict(path, fresh)
    other = make_fields(2, 1, (4, 5))
    broken = inputs.copy()
    broken[1, 0, 0, 0] = np.nan
    cases = [
        (other, r"正解の配列 y\[0\] は、学習のときと形が違うので、.*空間の "
         r"1 番目の軸の長さが 4 \(学習は 6\)です。.*\(2, 6, 5\) の形で"),
        (inputs[:, :1], r"形が違うので、.*チャンネルの数が 1 \(学習は 2\)"),
        (broken, r"y\[1\] を読めない.*数でない値"),
    ]
    for targets, message in cases:
        source = save_fields(tmp_path / "bad.npz", inputs, targets)
        result = infer(path, source)
        assert result["summary"]["predicted"] == 2
        metric = result["truth_metric"]
        assert metric["value"] is None and "items" not in metric
        with pytest.raises(ValueError, match=message):
            raise ValueError(metric["reason"])

    # 正解を読めるデータを渡していない, 書き出した結果の表
    assert "source を渡して" in truth_metric(path, prediction)["reason"]
    assert "配列のファイルかフォルダではない" in truth_metric(
        path, prediction, pd.DataFrame({"a": [1]})
    )["reason"]
    written = prediction.drop(columns="output")
    assert "output の列" in truth_metric(path, written, fresh)["reason"]


def test_array_input_shape(tmp_path: Path) -> None:
    """
    入力の形が全て学習と違うと, どの軸がどう違うかを述べて止まり, 一部の件
    だけなら理由を付けて飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = field_bundle(tmp_path)
    fresh = save_fields(tmp_path / "fresh.npz", make_fields(2, 1, (9, 5)))
    with pytest.raises(ValueError, match=(
        r"入力の配列の形が、学習と違います。空間の 1 番目の軸の長さが 9 "
        r"\(学習は 6\)です。.*\(件数, 2, 6, 5\) の配列で保存し直して"
    )):
        predict(path, fresh)

    # 2 件目だけ形の違うデータ
    items = [make_fields(1, 1)[0], make_fields(1, 1, (9, 5))[0]]
    data = Data(kind="array", frame=pd.DataFrame({"path": ["a", "b"]}),
                item_loader=lambda index: items[index])
    result = predict(path, data)
    assert result["status"].tolist() == ["ok", "skipped"]
    assert "空間の 1 番目の軸の長さが 9" in result["reason"][1]
    assert result["output"][1] is None


def test_array_bundle_checks(tmp_path: Path) -> None:
    """
    数値の配列の推論パッケージを作るときと読むときのエラーを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 作るとき: 出力の形の違い, 欄の食い違い, 標準化の値の数, 手順,
    # データセット無し
    fields = make_fields(8, 0)
    dataset = field_dataset(tmp_path, fields, fields)
    spec = shift_spec()
    weights = shift_weights(tmp_path / "w.pt", [0.0, 0.0])
    narrow = {**spec, "nodes": {"shift": {
        **spec["nodes"]["shift"], "params": {
            "in_channels": 2, "out_channels": 1, "kernel_size": [3, 1],
        },
    }}}
    torch.save({"nodes.shift.weight": torch.zeros(1, 2, 3, 1),
                "nodes.shift.bias": torch.zeros(1)}, tmp_path / "n.pt")
    with pytest.raises(ValueError, match=(
        r"チャンネルの数が 1 \(正解は 2\)、空間の 1 番目の軸の長さが 4 "
        r"\(正解は 6\)"
    )):
        make_bundle(tmp_path / "bad", narrow, dataset, tmp_path / "n.pt",
                    form="array")
    cases = [
        ({"output_options": {"channel_axis": -1}}, "channel_axis が -1"),
        ({"output_options": {"channels": ["a", "b"]}}, "channels"),
        ({"output_options": {"target_shape": [2, 5, 6]}}, "target_shape"),
        ({"target_scale": {"center": 300.0, "scale": 20.0}},
         "チャンネルごとの 2 個"),
        ({"target_scale": {"center": [300.0], "scale": [20.0]}},
         "チャンネルごとの 2 個"),
        ({"procedure": {"name": "greedy", "steps": 2, "seed": 0}},
         "procedure"),
    ]
    for options, message in cases:
        with pytest.raises(ValueError, match=message):
            make_bundle(tmp_path / "bad", spec, dataset, weights,
                        form="array", **options)
    with pytest.raises(ValueError, match="数値の配列を 1 件ごと"):
        make_bundle(tmp_path / "bad", spec, None, weights, form="array",
                    procedure={"name": "ddim", "steps": 2, "seed": 0})
    assert not (tmp_path / "bad").exists()

    # 標準化の値を学習用の分割から求めると, チャンネルごとの値
    path = tmp_path / "bundle"
    info = make_bundle(path, spec, dataset, weights, form="array",
                       target_scale="train")
    scale = info["model"]["target_scale"]
    assert scale["center"] == pytest.approx(
        fields[:6].mean(axis=(0, 2, 3)), rel=1e-4
    )
    assert scale["scale"] == pytest.approx(
        fields[:6].std(axis=(0, 2, 3), ddof=1), rel=1e-4
    )

    # 読むとき: バージョンと出力の形の組, 出力の欄の形, 中のデータセット
    # との食い違い
    file = path / "inference.yaml"
    original = yaml.safe_load(file.read_text("utf-8"))
    output = original["output"]
    changes = [
        ({"format_version": 22}, "array はバージョン 23"),
        ({"output": {"form": "image"}}, "array はバージョン 23"),
        ({"output": {**output, "target_shape": [2]}}, "output.target_shape"),
        ({"output": {**output, "channels": ["a"]}}, "output.channels"),
        ({"output": {**output, "channels": ["a", "a"]}}, "重ならない名前"),
        ({"output": {**output, "channel_axis": None}}, "channel_axis"),
        ({"output": {**output, "channel_axis": 1}}, r"0 \(先頭\) か -1"),
        ({"output": {**output, "channel_axis": -1}}, "データセットの正解"),
        ({"model": {**original["model"], "kind": "logits"}}, "model.kind"),
        ({"dataset": None}, "dataset"),
    ]
    for change, message in changes:
        file.write_text(yaml.safe_dump({**original, **change},
                                       allow_unicode=True), "utf-8")
        with pytest.raises(ValueError, match=message):
            load_bundle(path)


def test_array_needs_target(tmp_path: Path) -> None:
    """
    正解の配列の無いデータセットでは, 出力の形 array を選べないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    fields = make_fields(8, 0)
    dataset = field_dataset(tmp_path, fields, fields)
    file = dataset / "dataset.yaml"
    info = yaml.safe_load(file.read_text("utf-8"))
    del info["arrays"]
    file.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
    with pytest.raises(ValueError, match="正解の配列がありません"):
        make_bundle(tmp_path / "bad", shift_spec(), dataset,
                    shift_weights(tmp_path / "w.pt", [0.0, 0.0]),
                    form="array")


def test_conclude_array_single() -> None:
    """
    チャンネルが 1 つか多すぎる配列は, 値の範囲を全体の 1 つで述べることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "status": ["ok", "skipped"], "reason": ["", "読めません。"],
        "output": [np.array([[1.0, 2.0], [3.0, 4.5]]), None],
    })
    single = {"channel_axis": None, "channels": ["y"],
              "target_shape": [1, 2, 2]}
    found = conclude_array(frame, single)
    assert found["summary"]["ranges"] == [
        {"name": None, "min": 1.0, "max": 4.5}
    ]
    assert found["sentences"][-1].startswith("予測の値の範囲は 1")
    assert found["frame"]["decision"].tolist() == ["", "予測なし"]

    # 9 チャンネル (読み切れないので全体だけ), 推論した件が無い表
    wide = {"channel_axis": 0, "channels": [f"c{i}" for i in range(9)],
            "target_shape": [9, 3]}
    many = pd.DataFrame({"status": ["ok"], "reason": [""],
                         "output": [np.arange(27.0).reshape(9, 3)]})
    assert conclude_array(many, wide)["summary"]["ranges"] == [
        {"name": None, "min": 0.0, "max": 26.0}
    ]
    none = conclude_array(frame.iloc[1:].reset_index(drop=True), single)
    assert none["summary"]["ranges"] == [] and len(none["sentences"]) == 1


def ranges_of(
    arrays: list[np.ndarray], **output: object
) -> tuple[list[dict], list[str]]:
    """
    推論した件の配列から, 結論の値の範囲と文を求める関数

    Parameters
    ----------
    arrays: list[np.ndarray]
        1 件ごとの出力
    **output: object
        出力の欄 (書かなければ, チャンネルの無い 1 つの値)

    Returns
    ----------
    found: tuple[list[dict], list[str]]
        summary の ranges と sentences
    """
    frame = pd.DataFrame({
        "status": ["ok"] * len(arrays), "reason": [""] * len(arrays),
        "output": pd.Series(arrays, dtype=object)
    })
    concluded = conclude_array(frame, {
        "channel_axis": None, "channels": ["y"], "target_shape": [1, 3, 1],
        **output
    })
    found = concluded["summary"]["ranges"], concluded["sentences"]

    return found


@pytest.mark.parametrize("empty", (0, 1, 2))
def test_range_skips_empty_values(empty: int) -> None:
    """
    空 (NaN) か無限大の値のある件が, 先頭でも途中でも終わりでも, その件の残りの値も含
    めて, 数である値だけで範囲を求めるか. 点の数は件ごとに違ってよい
    """
    arrays = [np.array([[0.5], [1.0], [2.0]]), np.array([[0.0], [3.0]])]
    arrays.insert(empty, np.array([[-7.0], [np.nan], [9.0], [np.inf]]))
    ranges, sentences = ranges_of(arrays)
    assert ranges == [{"name": None, "min": -7.0, "max": 9.0}]
    assert sentences[-1] == "予測の値の範囲は -7 から 9。"


def test_range_without_numbers_is_not_told() -> None:
    """
    全ての値が空なら, 範囲の文を出さないか. 空だけの件があっても, ほかの件の範囲は出
    すか
    """
    lost = np.full((3, 1), np.nan)
    ranges, sentences = ranges_of([lost, lost])
    assert ranges == [] and len(sentences) == 1
    ranges, _ = ranges_of([lost, np.array([[1.0], [2.0]])])
    assert ranges == [{"name": None, "min": 1.0, "max": 2.0}]


def test_channel_ranges_skip_empty_values() -> None:
    """
    チャンネルごとの範囲でも, 数である値だけを使い, 空だけのチャンネルは除くか. 複素
    数では大きさの範囲になるか
    """
    first = np.array([[np.nan, 1.0], [5.0, np.nan], [np.nan, np.nan]])
    second = np.array([[-2.0, 4.0], [np.nan, 6.0], [np.nan, np.nan]])
    ranges, sentences = ranges_of(
        [first, second], channel_axis=0, channels=["u", "v", "w"],
        target_shape=[3, 2]
    )
    assert ranges == [{"name": "u", "min": -2.0, "max": 4.0},
                      {"name": "v", "min": 5.0, "max": 6.0}]
    assert "u が -2 から 4" in sentences[-1] and "w" not in sentences[-1]
    wave = np.array([[3 + 4j], [complex(np.nan, 0)], [1j]])
    ranges, _ = ranges_of([wave], dtype="complex64")
    assert ranges == [{"name": None, "min": 1.0, "max": 5.0}]
