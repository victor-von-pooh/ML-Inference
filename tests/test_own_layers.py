# 学習したモデル (推論パッケージ) の部品ごとに, 知りたい情報をどれだけ読み取れる
# かを測る measure_layers
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import save_weights
from ml_eda import export_dataset, load_data
from ml_modelcontrol import ModelLayers
from test_formulas import (
    PICTURE, formula_spec, picture_dataset, save_formula, write_pictures
)
from test_measure import ALL_TRAIN
from test_truth_metric import segment_bundle

from ml_inference import (
    layer_items, load_bundle, make_bundle, measure_bundle, measure_layers
)
from ml_inference.audio import write_wav
from ml_inference.layers import NOT_FINITE, LayerSide, gathered_layers
from ml_inference.own_layers import OwnModel, blank_model

RATE = 8000
LENGTH = 1600


def write_sounds(folder: Path, count: int, seed: int) -> Path:
    """
    長さが同じで高さの違う音と, 高さと人を書いた表を置く関数

    Parameters
    ----------
    folder: Path
        作るフォルダ
    count: int
        音の数
    seed: int
        乱数の種

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    folder.mkdir()
    rng = np.random.default_rng(seed)
    times = np.arange(LENGTH) / RATE
    rows = []
    for number in range(count):
        high = number % 2
        pitch = (1500 if high else 200) * (1 + rng.uniform(0, 0.3))
        sound = 0.5 * np.sin(2 * np.pi * pitch * times + rng.uniform(0, 6))
        name = f"{number:03d}.wav"
        write_wav(folder / name, sound[None].astype(np.float32), RATE)
        rows.append({"file_name": name, "pitch": pitch,
                     "tone": ["low", "high"][high]})
    pd.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)

    return folder


def sound_bundle(root: Path, spec: dict) -> Path:
    """
    音の高低を答える推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    spec: dict
        モデルの定義 (重みは乱数のまま)

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    export_dataset(load_data(write_sounds(root / "train", 12, 1)), {
        "format_version": 1, "target": "tone", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["pitch"]}],
        "item_steps": [{"op": "mix_channels", "channels": 1}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, root / "dataset")
    make_bundle(root / "bundle", spec, root / "dataset",
                save_weights(spec, root / "w.pt"))

    return root / "bundle"


def sound_spec(nodes: dict, output: str = "head") -> dict:
    """
    1 つの波形を受け取るモデルの定義を返す関数

    Parameters
    ----------
    nodes: dict
        ノードの名前から, 部品, 引数, 入力元の組
    output: str = "head"
        出力の入力元

    Returns
    ----------
    spec: dict
        定義
    """
    spec = {
        "format_version": 3,
        "inputs": {"x": {"shape": [2, 1, LENGTH], "dtype": "float32"}},
        "nodes": {
            name: {"unit": unit, "params": params, "inputs": source}
            for name, (unit, params, source) in nodes.items()
        }, "outputs": {"y": output}
    }

    return spec


def test_own_parts_are_measured(tmp_path: Path) -> None:
    """
    学習したモデルの部品ごとに, 目的変数でない列も読み取れることと, 件の並び, 版,
    特徴の値が measure_bundle とモデルの計算と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    path = sound_bundle(tmp_path, sound_spec({
        "conv": ("nn.Conv1d", {"in_channels": 1, "out_channels": 8,
                               "kernel_size": 9}, "x"),
        "act": ("nn.ReLU", {}, "conv"),
        "mean": ("op.Mean", {"dim": 2}, "act"),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2}, "mean")
    }))
    sounds = write_sounds(tmp_path / "sounds", 40, 0)
    told: list = []
    result = measure_layers(
        {"bundle": path}, sounds, "pitch", "mae", id_column="path", seed=1,
        progress=lambda done, whole: told.append((done, whole))
    )
    assert [(entry["name"], entry["node"], entry["layer"], entry["width"])
            for entry in result["layers"]] == [
        ("conv", "conv", None, 8), ("head", "head", None, 2)
    ]
    assert [entry["name"] for entry in result["untrained"]] == [
        "conv", "head"
    ]
    assert result["untrained"][0]["values"] != result["layers"][0]["values"]
    assert result["model"] == {"bundle": str(path)}
    assert result["learned_checked"] is True and result["skipped"] == {}
    assert told[-1] == (80, 80) and (40, 80) in told

    # 同じ件を, 同じ識別子と版で測る
    usual = measure_bundle(path, sounds, "accuracy", id_column="path")
    items = layer_items(result, result["layers"][0])
    assert [item["id"] for item in items] == [
        item["id"] for item in usual["items"]
    ]
    assert result["data_version"] == usual["data_version"]
    assert result["left_out"] == usual["left_out"]

    # 特徴は, 前処理をかけた入力をモデルに通した値
    own = OwnModel(path, sounds, None)
    found = own.gather([5, 0, 3], untrained=False, batch_size=2)
    assert found.untrained == {}
    bundle = load_bundle(path)
    waves = torch.stack([
        torch.from_numpy(bundle.dataset.transform_item(
            sounds / f"{number:03d}.wav"
        )) for number in (5, 0, 3)
    ])
    nodes = bundle.model().nodes
    with torch.no_grad():
        wanted = nodes["conv"](waves).relu().mean(dim=2)
        assert np.allclose(found.trained["conv"], wanted, atol=1e-5)
        assert np.allclose(found.trained["head"], nodes["head"](wanted),
                           atol=1e-5)


def test_public_part_matches_public_model(tmp_path: Path) -> None:
    """
    公開のモデルを部品に使う推論パッケージでは, 中の層ごとの数が, 同じ公開のモデ
    ルをそのまま測った数と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("transformers")
    from test_layer_measure import save_sound_model
    model = str(save_sound_model(tmp_path / "model"))
    path = sound_bundle(tmp_path, sound_spec({
        "ear": ("hf.AudioFeatures",
                {"model_name": model, "sampling_rate": RATE}, "x"),
        "head": ("nn.Linear", {"in_features": 16, "out_features": 2},
                 "ear:summary")
    }))
    sounds = write_sounds(tmp_path / "sounds", 40, 0)
    own, public = (
        measure_layers(given, sounds, "tone", ["accuracy", "loss"])
        for given in ({"bundle": path}, {"name": model})
    )
    assert [(entry["name"], entry["node"], entry["layer"])
            for entry in own["layers"]] == [
        ("ear:0", "ear", 0), ("ear:1", "ear", 1), ("ear:2", "ear", 2),
        ("head", "head", None)
    ]
    assert [(entry["name"], entry["node"], entry["layer"])
            for entry in public["layers"]] == [
        ("0", "", 0), ("1", "", 1), ("2", "", 2)
    ]
    assert own["items"] == public["items"]
    assert own["data_version"] == public["data_version"]
    assert own["blind"] == public["blind"]
    assert public["learned_checked"] is False and public["skipped"] == {}
    for mine, theirs in zip(own["layers"], public["layers"]):
        assert np.allclose(mine["values"]["loss"]["tops"],
                           theirs["values"]["loss"]["tops"], atol=1e-3)

    # 比べる側は, 公開のモデルの重みも乱数に戻す
    bundle = load_bundle(path)
    weights = [
        torch.cat([value.flatten() for value in made.parameters()])
        for made in (bundle.model(), blank_model(bundle, 0),
                     blank_model(bundle, 0), blank_model(bundle, 1))
    ]
    assert torch.equal(weights[1], weights[2])
    assert not torch.allclose(weights[0], weights[1])
    assert not torch.allclose(weights[1], weights[3])


def table_bundle(root: Path, train: pd.DataFrame) -> Path:
    """
    2 層の全結合の, 表を分類する推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    train: pd.DataFrame
        学習のデータ (a, b, side の列)

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    train.to_csv(root / "train.csv", index=False)
    export_dataset(load_data(root / "train.csv"), {
        "format_version": 1, "target": "side", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["other"]},
                  {"op": "standardize", "columns": "auto"}],
        "split": ALL_TRAIN,
    }, root / "dataset")
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 2], "dtype": "float32"}},
        "nodes": {
            "even": {"unit": "op.Standardize", "params": {"size": 2},
                     "inputs": "x"},
            "first": {"unit": "nn.Linear", "params": {
                "in_features": 2, "out_features": 6}, "inputs": "even"},
            "act": {"unit": "nn.Tanh", "params": {}, "inputs": "first"},
            "head": {"unit": "nn.Linear", "params": {
                "in_features": 6, "out_features": 2}, "inputs": "act"}
        }, "outputs": {"y": "head"}
    }
    weights = torch.load(save_weights(spec, root / "w.pt"))
    weights["nodes.even.mean"] = torch.tensor([1.0, -2.0])
    torch.save(weights, root / "w.pt")
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")

    return root / "bundle"


def table_rows(count: int, seed: int) -> pd.DataFrame:
    """
    2 つの数, それで決まるクラス, 別の数の表を作る関数

    Parameters
    ----------
    count: int
        行数
    seed: int
        乱数の種

    Returns
    ----------
    frame: pd.DataFrame
        表
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"a": rng.normal(size=count),
                          "b": rng.normal(5, 2, size=count)})
    frame["side"] = np.where(frame["a"] > 0, "yes", "no")
    frame["other"] = frame["a"] + 0.5 * frame["b"]

    return frame


def test_learned_rows_only_teach(tmp_path: Path) -> None:
    """
    学習に使った行は読み取り器の当てはめだけに使い, 測った行に入れないことと, 予測
    できない行と答えの無い行を数えて外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    train, fresh = table_rows(40, 1), table_rows(30, 2)
    path = table_bundle(tmp_path, train)
    fresh.loc[3, "a"] = np.nan
    fresh.loc[[5, 6], "other"] = np.nan
    source = tmp_path / "all.csv"
    pd.concat([train[:25], fresh]).to_csv(source, index=False)
    result = measure_layers({"bundle": str(path)}, source, "other", "mae")
    assert result["left_out"] == {"failed": 1, "unlabeled": 2, "learned": 25}
    kept = [str(25 + place) for place in range(30) if place not in (3, 5, 6)]
    assert [item["id"] for item in result["items"]] == kept
    for entry in (*result["layers"], *result["untrained"], result["blind"]):
        assert len(entry["values"]["mae"]["tops"]) == 27
    assert sum(result["reasons"].values()) == 1

    # 学習に使った行の答えも, 当てはめには使う
    alone = tmp_path / "fresh.csv"
    fresh.to_csv(alone, index=False)
    other = measure_layers({"bundle": path}, alone, "other", "mae")
    assert other["left_out"]["learned"] == 0
    assert other["blind"]["values"] != result["blind"]["values"]

    # 学習に使った行だけでは測れない
    with pytest.raises(ValueError, match="全てこの推論パッケージの学習に使った"):
        measure_layers({"bundle": path}, tmp_path / "train.csv", "other",
                       "mae")

    # 記録の無い推論パッケージでは, 照らしていないと分かる
    (path / "dataset" / "learned.npz").unlink()
    old = measure_layers({"bundle": path}, source, "other", "mae",
                         untrained=False)
    assert old["learned_checked"] is False
    assert old["left_out"]["learned"] == 0 and len(old["items"]) == 52


def test_random_side_keeps_statistics(tmp_path: Path) -> None:
    """
    乱数の重みのモデルでも, 学習のデータの平均と幅を持つ部品の値は同じにすることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    path = table_bundle(tmp_path, table_rows(40, 1))
    bundle = load_bundle(path)
    model, blank = bundle.model(), blank_model(bundle, 1)
    assert model.nodes["even"].mean.tolist() == [1.0, -2.0]
    assert torch.equal(blank.nodes["even"].mean, model.nodes["even"].mean)
    assert not torch.allclose(blank.nodes["first"].weight,
                              model.nodes["first"].weight)
    assert not blank.training


def test_formula_parts_are_measured(tmp_path: Path) -> None:
    """
    式でつないだ推論パッケージでは, 式の中のモデルの部品ごとに測ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    spec = formula_spec("G(E(image))", [2, *PICTURE])
    model = save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, picture_dataset(tmp_path),
                tmp_path / "w.pt")
    for name, seed in (("light", 2), ("dark", 3)):
        write_pictures(tmp_path / "new" / name, 10, seed)
    result = measure_layers({"bundle": tmp_path / "bundle"},
                            tmp_path / "new", "label", "accuracy")
    assert [(entry["name"], entry["width"]) for entry in result["layers"]] == [
        (f"{name}.line", model.models[name].nodes["line"].out_features)
        for name in ("E", "G")
    ]
    assert len(result["items"]) == 20


@pytest.mark.parametrize("model, words", [
    ({}, "どちらか 1 つ"), ("model", "どちらか 1 つ"),
    ({"name": "a", "bundle": "b"}, "どちらか 1 つ")
])
def test_one_model_is_chosen(
    tmp_path: Path, model: Any, words: str
) -> None:
    """
    公開のモデルと推論パッケージの, どちらか 1 つを選ばないと断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    model: Any
        渡すモデル
    words: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=words):
        measure_layers(model, tmp_path, "tone", "accuracy")


def test_partly_missing_parts_are_left_out() -> None:
    """
    分けて渡した回の一部でだけ取り出せなかった層を除き (同じ部品のほかの層は残す),
    どの層も取り出せなければ理由を伝えて断ることと, まとめて計算できない件を 1 件
    ずつ計算し直すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def compute(model: Any, x: torch.Tensor) -> ModelLayers:
        if len(x) > 1 and (x > 8).any():
            raise RuntimeError("大きすぎます。")
        layers = ModelLayers(found={("a", None): x, ("b", 1): -x,
                                    ("b", 2): 2 * x})
        if (x == 3).any():
            layers.found.pop(("b", 2))
            layers.skipped["b", 2] = "軸が決まりません。"
        return layers

    side = LayerSide(5, [torch.nn.Identity()], compute)
    side.run([0, 1], [torch.tensor([[1.0], [2.0]])])
    assert list(side.found.trained) == ["a", "b:1", "b:2"]
    side.run([2], [torch.tensor([[3.0]])])
    side.run([3, 4], [torch.tensor([[9.0], [torch.inf]])])
    found = gathered_layers(side)
    assert found.parts == {"a": ("a", None), "b:1": ("b", 1)}
    assert found.trained["a"][:4, 0].tolist() == [1, 2, 3, 9]
    assert found.skipped == {"b:2": "軸が決まりません。"}
    assert found.reasons == ["", "", "", "", NOT_FINITE]

    side = LayerSide(1, [torch.nn.Identity()], lambda model, x: ModelLayers(
        skipped={("b", 2): "軸が決まりません。"}
    ))
    side.run([0], [torch.ones(1, 1)])
    with pytest.raises(ValueError, match="軸が決まりません。このモデルには"):
        gathered_layers(side)


def test_other_kinds_stop(tmp_path: Path) -> None:
    """
    1 件に 1 つの答えを出さない推論パッケージを, 理由を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    path, _ = segment_bundle(tmp_path)
    with pytest.raises(ValueError, match="まだ層ごとに測れません"):
        measure_layers({"bundle": path}, tmp_path / "sounds", "label",
                       "accuracy")
