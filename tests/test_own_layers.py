# 学習したモデル (推論パッケージ) の部品ごとに, 知りたい情報をどれだけ読み取れる
# かを測る measure_layers
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import save_weights
from ml_eda import Data, export_dataset, load_data
from ml_modelcontrol import GraphModel, ModelLayers, build_model, model_layers
from test_formulas import (
    PICTURE, formula_spec, picture_dataset, save_formula, write_pictures
)
from test_measure import ALL_TRAIN, fixed_bundle, line_bundle
from test_truth_metric import segment_bundle

from ml_inference import (
    layer_items, load_bundle, make_bundle, measure, measure_bundle,
    measure_layers, own_layers
)
from ml_inference.audio import write_wav
from ml_inference.bundle import Bundle
from ml_inference.layers import (
    NOT_FINITE, LayerSide, gathered_layers, layer_name
)
from ml_inference.learned_types import learned_marks
from ml_inference.own_layers import (
    OwnModel, blank_model, check_kind, fixed_nodes, is_apart, item_order,
    node_weights
)
from ml_inference.predict import SPLIT_RECORD, predict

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


def ear_spec() -> dict:
    """
    畳み込みと全結合の, 音の高低を答えるモデルの定義を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    spec: dict
        定義
    """
    spec = sound_spec({
        "conv": ("nn.Conv1d", {"in_channels": 1, "out_channels": 8,
                               "kernel_size": 9}, "x"),
        "act": ("nn.ReLU", {}, "conv"),
        "mean": ("op.Mean", {"dim": 2}, "act"),
        "head": ("nn.Linear", {"in_features": 8, "out_features": 2}, "mean")
    })

    return spec


def chosen_model(path: Path, source: Any, **settings: Any) -> OwnModel:
    """
    全ての件を調べ終えた OwnModel を返す関数

    Parameters
    ----------
    path: Path
        推論パッケージのディレクトリ
    source: Any
        評価のデータ
    **settings: Any
        choose の残りの引数

    Returns
    ----------
    own: OwnModel
        gather を呼べる状態のもの
    """
    own = OwnModel(path, source, None)
    count = len(own.rows.frame)
    own.choose(np.ones(count, dtype=bool), [*map(str, range(count))], count,
               **settings)

    return own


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
    assert result["model"] == {"bundle": str(path), "fixed": []}
    assert result["learned_checked"] is True and result["skipped"] == {}
    assert told[0] == (0, 80) and told[-1] == (80, 80)
    assert (20, 80) in told and (40, 80) in told
    assert told == sorted(told)

    # 同じ件を, 同じ識別子と版で測る
    usual = measure_bundle(path, sounds, "accuracy", id_column="path")
    items = layer_items(result, result["layers"][0])
    assert [item["id"] for item in items] == [
        item["id"] for item in usual["items"]
    ]
    assert result["data_version"] == usual["data_version"]
    assert result["left_out"] == usual["left_out"]

    # 特徴は, 前処理をかけた入力をモデルに通した値
    own = chosen_model(path, sounds)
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
    side.found.untrained = dict(side.found.trained)
    found = gathered_layers(side)
    assert found.parts == {"a": ("a", None), "b:1": ("b", 1)}
    assert list(found.untrained) == ["a", "b:1"]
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


def mixed_sounds(root: Path, count: int) -> Path:
    """
    学習に使った 12 個の音の後に, 新しい音を並べたフォルダを作る関数 (sound_bundle
    の後に呼ぶ)

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    count: int
        新しい音の数

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    folder = root / "mixed"
    shutil.copytree(root / "train", folder)
    fresh = write_sounds(root / "fresh", count, 7)
    tables = [pd.read_csv(folder / "metadata.csv")]
    for place in sorted(fresh.glob("*.wav")):
        shutil.copy(place, folder / f"new{place.name}")
    more = pd.read_csv(fresh / "metadata.csv")
    tables.append(more.assign(file_name="new" + more["file_name"]))
    pd.concat(tables).to_csv(folder / "metadata.csv", index=False)

    return folder


def test_rows_are_matched_after_steps(tmp_path: Path) -> None:
    """
    日付の順でない表で渡しても, 行ごとに自分の前の日の値を使うことと, 前処理が記録
    の無い日の行を足しても, 自分の行の値を使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    days = pd.date_range("2025-01-01", periods=60).astype(str)
    frame = pd.DataFrame({"day": days, "y": np.arange(60) * 3.0 + 7})
    path = fixed_bundle(tmp_path, "lag", frame[:30], {
        "target": "y", "task": "forecasting", "steps": [
            {"op": "lag", "columns": ["y"], "lags": [1]},
            {"op": "drop_missing"}
        ]
    }, [[1.0]], [0.0])
    mixed = frame.sample(frac=1, random_state=3).reset_index(drop=True)
    mixed.to_csv(tmp_path / "mixed.csv", index=False)
    first = int(mixed.index[mixed["day"] == days[0]][0])
    others = [place for place in range(60) if place != first]
    for source in (tmp_path / "mixed.csv", mixed):
        own = chosen_model(path, source)
        found = own.gather(range(60), untrained=False, batch_size=7)
        assert np.allclose(found.trained["head"][others, 0],
                           mixed["y"][others] - 3)
        assert [bool(reason) for reason in found.reasons] == [
            place == first for place in range(60)
        ]
        used = set(mixed["day"][own.learned])
        assert used <= set(days[:30]) and len(used) >= 28

    # 3 日に 1 日だけ記録のある, 日付の逆の順の表
    sparse = pd.DataFrame({"day": days[::-3], "x": np.arange(20) + 1.0})
    sparse["y"] = 2 * sparse["x"]
    filled = line_bundle(tmp_path, "filled", sparse[:8], [
        {"op": "fill_dates", "by": [], "time": "day", "columns": ["x", "y"]},
        {"op": "drop_columns", "columns": ["day"]}
    ])
    own = chosen_model(filled, sparse)
    assert len(own.data.frame) > len(sparse)
    found = own.gather(range(20), untrained=False, batch_size=7)
    assert np.allclose(found.trained["head"][:, 0], sparse["y"])


def test_items_are_read_in_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    音は 1 回に渡す件数ずつ読み, 上限に届いたら残りを読まないことと, 分けて読んでも
    まとめて読んだときと同じ結果になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    path = sound_bundle(tmp_path, ear_spec())
    sounds = write_sounds(tmp_path / "sounds", 60, 0)
    (sounds / "007.wav").write_bytes(b"xx")
    sizes, read = [], []
    forward, load = torch.nn.Conv1d.forward, Data.load_item
    monkeypatch.setattr(torch.nn.Conv1d, "forward", lambda self, input: (
        sizes.append(len(input)) or forward(self, input)
    ))
    monkeypatch.setattr(Data, "load_item", lambda self, index: (
        read.append(index) or load(self, index)
    ))
    settings: dict = {"id_column": "path", "untrained": False}
    parts = measure_layers({"bundle": path}, sounds, "pitch", "mae",
                           batch_size=8, **settings)
    assert max(sizes) == 8 and parts["left_out"]["failed"] == 1
    read.clear()
    few = measure_layers({"bundle": path}, sounds, "pitch", "mae", limit=20,
                         batch_size=8, **settings)
    # 選ぶときに 8 件ずつ 3 回と, 測るときに 20 件
    assert len(read) == 24 + 20 and few["over_limit"] == 40
    assert {item["id"] for item in few["items"]} < {
        item["id"] for item in parts["items"]
    }

    monkeypatch.setattr(own_layers, "is_apart", lambda *_: False)
    whole = measure_layers({"bundle": path}, sounds, "pitch", "mae",
                           batch_size=8, **settings)
    assert whole["items"] == parts["items"]
    assert whole["reasons"] == parts["reasons"]
    for one, two in zip(whole["layers"], parts["layers"]):
        assert np.allclose(one["values"]["mae"]["tops"],
                           two["values"]["mae"]["tops"], atol=1e-5)


def test_new_items_are_chosen_first(tmp_path: Path) -> None:
    """
    件数の上限を超えたら, 学習に使っていない件から選び, 足りない分だけを学習に使っ
    た件で埋めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    sound = sound_bundle(tmp_path, ear_spec())
    sounds = mixed_sounds(tmp_path, 30)
    train, fresh = table_rows(40, 1), table_rows(30, 2)
    (tmp_path / "t").mkdir()
    table = table_bundle(tmp_path / "t", train)
    rows = tmp_path / "all.csv"
    pd.concat([train, fresh]).to_csv(rows, index=False)

    # (学習に使ったのは, 音では 12 個のうち検証の分も, 表では 40 行)
    for path, source, target, used in (
        (sound, sounds, "pitch", 12), (table, rows, "other", 40)
    ):
        for limit in (20, 30, 38):
            result = measure_layers(
                {"bundle": path}, source, target, "mae", limit=limit,
                untrained=False, batch_size=5
            )
            assert len(result["items"]) == min(limit, 30)
            assert result["left_out"]["learned"] == max(limit - 30, 0)
            assert result["over_limit"] == used + 30 - limit


@pytest.mark.parametrize("when", ["before", "between"])
def test_unread_items_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """
    1 件も読めないときと, 調べた後に読めなくなった件があるときに, 件ごとの理由が分
    かることと, 読めない件をモデルに渡さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    when: str
        読めなくなる時

    Returns
    ----------
    None
    """
    path = sound_bundle(tmp_path, ear_spec())
    sounds = write_sounds(tmp_path / "sounds", 12, 0)
    if when == "before":
        for place in sounds.glob("*.wav"):
            place.write_bytes(b"xx")
        with pytest.raises(ValueError) as caught:
            measure_layers({"bundle": path}, sounds, "tone", "accuracy")
        told = str(caught.value)
        assert told.startswith("読めた件が 1 つもありません (中身を読めません")
        return
    own = chosen_model(path, sounds)
    for number in (1, 4):
        (sounds / f"{number:03d}.wav").write_bytes(b"xx")
    given = []
    monkeypatch.setattr(own_layers, "model_layers", lambda model, value: (
        given.append(value.clone()) or model_layers(model, value)
    ))
    found = own.gather(range(12), untrained=False, batch_size=4)
    assert [place for place, reason in enumerate(found.reasons) if reason
            ] == [1, 4]
    assert [len(value) for value in given] == [3, 3, 4]
    assert all(value.abs().sum(dim=(1, 2)).min() > 0 for value in given)
    alone = own.gather([5], untrained=False)
    assert np.allclose(found.trained["conv"][5], alone.trained["conv"][0],
                       atol=1e-5)


def test_settings_reach_the_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読み込みの設定, 1 回に渡す件数, デバイスが予測まで届き, 学習に使った行を
    measure_bundle と同じものを渡して照らすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    train, fresh = table_rows(40, 1), table_rows(30, 2)
    path = table_bundle(tmp_path, train)
    source = tmp_path / "all.csv"
    pd.concat([train[:25], fresh]).to_csv(source, index=False)
    compared, predicted, read = [], [], []

    def marks(bundle: Any, data: Any, table: Any, *more: Any) -> Any:
        compared.append(more)
        return learned_marks(bundle, data, table, *more)

    def told(*given: Any, **more: Any) -> Any:
        predicted.append(given)
        return predict(*given, **more)

    monkeypatch.setattr(own_layers, "evaluation_input", lambda *given: (
        read.append(given[2]) or measure.evaluation_input(*given)
    ))
    monkeypatch.setattr(own_layers, "learned_marks", marks)
    monkeypatch.setattr(measure, "learned_marks", marks)
    monkeypatch.setattr(own_layers, "predict", told)
    options = {"encoding": "utf-8"}
    result = measure_layers(
        {"bundle": path}, source, "other", "mae", options=options,
        batch_size=7, device="cpu:0", untrained=False
    )
    assert result["left_out"]["learned"] == 25
    assert predicted[0][2:] == (None, 7, "cpu:0") and read == [options]
    measure_bundle(path, source, "accuracy", options=options)
    mine, usual = compared
    assert mine[0].equals(usual[0]) and len(mine[0].columns)
    assert mine[1] is usual[1] is True


def test_unknown_marks_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    分けて調べた回の 1 つでも, 学習に使った件を照らし合わせられなければ, 照らしてい
    ないと伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    path = sound_bundle(tmp_path, ear_spec())
    sounds = write_sounds(tmp_path / "sounds", 12, 0)
    answers = iter([True, False, True])

    def marks(_: Any, data: Any, table: Any, texts: Any, *more: Any) -> Any:
        assert len(data.frame) == len(table) == len(texts) == 4
        return np.zeros(4, dtype=bool), next(answers), set()

    monkeypatch.setattr(own_layers, "learned_marks", marks)
    assert chosen_model(path, sounds, batch_size=4).checked is False


@pytest.mark.parametrize("flag", [
    "from_rank", "from_search", "from_group", "from_anomaly", "from_uplift",
    "from_price", "from_demand", "from_items", "from_ready", "from_noise",
    "from_points", "from_takes", "from_tables", "from_language", "procedure",
    "segments", "whole", "seed", "tabled"
])
def test_every_other_kind_stops(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    """
    1 件ごとの値にならない種類と式を, 1 つずつ断ることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    flag: str
        断る種類

    Returns
    ----------
    None
    """
    formula = flag in ("whole", "seed", "tabled")

    class Kind:
        form = "segments" if flag == "segments" else "value"
        info = {"model": {"seed": 0} if flag == "seed" else {}}
        spec: dict = {}
        from_formula = True

        def __getattr__(self, name: str) -> bool:
            return name == flag

    monkeypatch.setattr(own_layers, "is_whole", lambda _: flag == "whole")
    monkeypatch.setattr(own_layers, "is_tabled", lambda _: flag == "tabled")
    words = "この推論パッケージの式は" if formula else "この種類の推論パッケージは"
    with pytest.raises(ValueError, match=words):
        check_kind(Kind())
    flag = ""
    monkeypatch.setattr(own_layers, "is_whole", lambda _: False)
    monkeypatch.setattr(own_layers, "is_tabled", lambda _: False)
    Kind.form, Kind.info = "value", {"model": {}}
    check_kind(Kind())


@pytest.mark.parametrize("given", [None, 3, ["a"]])
def test_bundle_place_is_needed(tmp_path: Path, given: Any) -> None:
    """
    推論パッケージの場所でない値を, 理由を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    given: Any
        渡す値

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="そのディレクトリの場所を"):
        measure_layers({"bundle": given}, tmp_path, "tone", "accuracy")


def test_random_side_reads_no_public_weights(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    重みを読む引数の名前が違う部品でも, 比べる側は公開の重みを読まないことと, 入力
    の幅の直し方は学習したモデルと同じになることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    torchvision = pytest.importorskip("torchvision")
    kinds = torchvision.models._api.WeightsEnum
    public = torchvision.models.googlenet(weights=None, init_weights=False)
    read = []
    monkeypatch.setattr(kinds, "get_state_dict", lambda self, *_, **__: (
        read.append(self) or public.state_dict()
    ))
    spec = {
        "format_version": 3,
        "inputs": {"x": {"shape": [2, 3, 32, 32], "dtype": "float32"}},
        "nodes": {"body": {"unit": "tv.Model", "params": {
            "name": "googlenet", "weights": "DEFAULT"
        }, "inputs": "x"}}, "outputs": {"y": "body"}
    }
    model = build_model(spec, seed=3).eval()
    assert len(read) == 1
    # (はじめの重みのファイルは, 推論パッケージには入っていない)
    spec["nodes"]["body"]["weights"] = {"path": "none.pt"}
    bundle = Bundle(path=Path("."), info={"model": {}}, dataset=None,
                    spec=spec, cache={"model": model})
    blank = blank_model(bundle, 0)
    assert len(read) == 1
    assert spec["nodes"]["body"]["params"]["weights"] == "DEFAULT"
    scales = [part.transform_input for made in (model, blank)
              for part in made.modules() if hasattr(part, "transform_input")]
    assert scales == [True, True]
    weights = [
        [value for name, value in made.state_dict().items()
         if name.endswith("weight") and value.ndim > 1]
        for made in (model, blank)
    ]
    assert not any(torch.equal(*pair) for pair in zip(*weights))
    assert fixed_nodes(bundle, blank, 0) == []


def test_fixed_parts_are_named_like_layers() -> None:
    """
    部分モデルの中と, 式の中のモデルの部品も, 層と同じ名前で返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    line = {"unit": "nn.Linear",
            "params": {"in_features": 4, "out_features": 4}}
    size = {"shape": [2, 4], "dtype": "float32"}
    model = build_model({
        "format_version": 3, "inputs": {"x": size}, "subgraphs": {"block": {
            "inputs": {"z": size}, "nodes": {
                "one": {**line, "inputs": "z"},
                "two": {**line, "inputs": "one"}
            }, "outputs": {"o": "two"}
        }}, "nodes": {
            "deep": {"unit": "sub.block", "inputs": "x"},
            "head": {**line, "inputs": "deep"}
        }, "outputs": {"y": "head"}
    }).eval()
    names = {layer_name(*place)
             for place in model_layers(model, torch.zeros(2, 4)).found}
    assert set(node_weights(model)) == names == {"deep.one", "deep.two",
                                                 "head"}
    formula = torch.nn.Module()
    formula.models = torch.nn.ModuleDict({"m": model})
    assert set(node_weights(formula)) == {f"m.{name}" for name in names}

    # 自分で書いた部品が, 同じ名前の入れ物を持っていても, 1 つの部品
    for inside in ("models", "nodes"):
        own = torch.nn.Module()
        setattr(own, inside, torch.nn.ModuleList(
            [torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)]
        ))
        model.nodes["head"] = own
        assert set(node_weights(model)) == names
        assert len(node_weights(model)["head"]) == 2


def test_random_side_of_own_parts(tmp_path: Path) -> None:
    """
    重みの大きさをそろえる部品の途中の値は乱数の重みに合わせたままにすることと, 大
    きさの変わる値を写せることと, 同じ重みを読む部品を見つけることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    normed = torch.nn.utils.parametrizations.spectral_norm

    class Turn(torch.nn.Module):
        def transform_input(self, value: torch.Tensor) -> torch.Tensor:
            return value

    class Own(GraphModel):
        def __init__(self, seed: int, size: int):
            # (定義は渡さず, 部品だけを並べる)
            torch.nn.Module.__init__(self)
            self.eval_nodes = []
            torch.manual_seed(seed)
            self.nodes = torch.nn.ModuleDict({
                "even": normed(torch.nn.Linear(4, 4)),
                "same": torch.nn.Linear(4, 4), "flat": torch.nn.Linear(4, 4),
                "seen": torch.nn.Identity(), "turn": Turn(),
                "part": torch.nn.Sequential(torch.nn.Linear(4, 4),
                                            torch.nn.Linear(4, 5)),
                "body": torch.nn.Sequential(torch.nn.Linear(4, 4),
                                            torch.nn.Linear(4, 4)),
                "norm": torch.nn.BatchNorm1d(4, affine=False)
            })
            self.nodes["seen"].register_buffer("values", torch.ones(size))
            torch.nn.init.zeros_(self.nodes["flat"].weight)
            with torch.no_grad():
                self.nodes["same"].weight.copy_(torch.eye(4))
                self.nodes["part"][0].weight.copy_(torch.eye(4))
                self.nodes["body"][0].weight.copy_(torch.eye(4))

    trained = Own(5, 3)
    trained.nodes["norm"].running_mean.fill_(7)
    bundle = Bundle(path=tmp_path, info={"model": {}}, dataset=None,
                    spec={"nodes": {}}, cache={"model": trained})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(own_layers, "build_model",
                      lambda _, seed, **__: Own(seed, 1))
        blank = blank_model(bundle, 0)
        # (値が全て同じ重みは, 読んだ重みとは決められない)
        assert fixed_nodes(bundle, blank, 0) == ["same", "body"]
    # 入力の幅の直し方と同じ名前の関数は, 学習したモデルのものに替えない
    assert "transform_input" not in vars(blank.nodes["turn"])
    bare = dict(Own(0, 1).named_buffers())
    kept = dict(blank.named_buffers())
    names = [name for name in kept if "parametrizations" in name]
    assert names and all(torch.equal(kept[name], bare[name])
                         for name in names)
    assert kept["nodes.seen.values"].tolist() == [1.0, 1.0, 1.0]
    assert kept["nodes.norm.running_mean"].tolist() == [0.0] * 4


def test_every_input_makes_the_mark() -> None:
    """
    入力を 2 つ受け取るモデルでは, どちらか 1 つでも違えば別の件とみなすことを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    side = LayerSide(3, [torch.nn.Identity()], lambda _, one, two: (
        ModelLayers(found={("a", None): one + two})
    ))
    side.run([0, 1, 2], [torch.ones(3, 2),
                         torch.tensor([[1.0, 2], [1, 3], [1, 2]])])
    first, second, third = side.found.digests
    assert first == third != second


def test_model_returns_after_a_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中で止めても, 推論パッケージの持つモデルを元のデバイスに戻すことを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    path = sound_bundle(tmp_path, ear_spec())
    sounds = write_sounds(tmp_path / "sounds", 12, 0)
    (sounds / "000.wav").write_bytes(b"xx")
    bundle = load_bundle(path)
    own = chosen_model(bundle, sounds)
    moved = []
    monkeypatch.setattr(type(bundle.model()), "to", lambda self, place: (
        moved.append(place) or self
    ))

    def stop(*_: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        own.gather(range(12), untrained=False, progress=stop)
    assert moved == ["cpu", "cpu"]


def test_order_follows_the_ids() -> None:
    """
    件を選ぶ順が識別子だけで決まり, データの中の並びに依らないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = [f"{number}.wav" for number in range(30)]
    turned = names[::-1]
    order = [names[place] for place in item_order(np.arange(30), names)]
    assert [turned[place] for place in item_order(np.arange(30), turned)
            ] == order != sorted(order, key=names.index)
    some = item_order(np.array([4, 9, 2]), names)
    assert [names[place] for place in some] == [
        name for name in order if name in ("4.wav", "9.wav", "2.wav")
    ]


def test_only_single_items_are_read_apart(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 件の中身だけで決まる種類だけを分けて読むことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    def apart(
        kind: str = "image", columns: bool = False,
        sources: tuple[str, ...] = ("items",), shape: Any = (3, 8, 8),
        **record: Any
    ) -> bool:
        monkeypatch.setattr(own_layers, "trained_shape", lambda _: shape)
        bundle = SimpleNamespace(
            kind=kind, from_columns=columns, input_plan=lambda: {
                str(place): {"source": source}
                for place, source in enumerate(sources)
            }
        )
        found = is_apart(bundle, Data(kind=kind, frame=pd.DataFrame(),
                                      source=record))
        return found

    assert apart() and apart("audio") and apart("text", sources=("items",) * 2)
    assert not apart("array") and not apart(columns=True)
    assert not apart(sources=("items", "features")) and not apart(shape=None)
    assert not apart("audio", **{SPLIT_RECORD: {"overlap": 0.5}})


@pytest.mark.parametrize("known, limit, words", [
    (9, 40, "答えのある件が、まとまりの列 person で数えて 9 個しか"),
    (40, 10, r"件数の上限 \(10\) までに選んだ件が、まとまりの列 person")
])
def test_too_few_items_stop_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, known: int, limit: int,
    words: str
) -> None:
    """
    件が少なすぎることを, 時間の掛かる計算の前に伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    known: int
        答えのある件の数
    limit: int
        件数の上限
    words: str
        理由の文

    Returns
    ----------
    None
    """
    path = sound_bundle(tmp_path, ear_spec())
    sounds = write_sounds(tmp_path / "sounds", 40, 0)
    table = pd.read_csv(sounds / "metadata.csv")
    table["person"] = [f"p{row % 10}" for row in range(40)]
    table.loc[known:, "pitch"] = np.nan
    table.to_csv(sounds / "metadata.csv", index=False)
    calls = []
    for name in ("check", "gather"):
        monkeypatch.setattr(OwnModel, name, lambda *_, name=name: (
            calls.append(name)
        ))
    with pytest.raises(ValueError, match=words):
        measure_layers({"bundle": path}, sounds, "pitch", "mae", limit=limit,
                       group_column="person")
    assert set(calls) == (set() if known < 10 else {"check"})


def test_told_with_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    特徴を取り出せなかった部品と, 乱数の重みにできなかった部品が結果に入ることと,
    モデルを読み終えてから初めの進みを知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    path = sound_bundle(tmp_path, ear_spec())
    sounds = write_sounds(tmp_path / "sounds", 12, 0)
    events: list = []

    def found(model: Any, value: torch.Tensor) -> ModelLayers:
        layers = model_layers(model, value)
        layers.skipped["conv", None] = "軸が決まりません。"
        return layers

    def told(*given: Any) -> Any:
        events.append("predict")
        return predict(*given)

    monkeypatch.setattr(own_layers, "model_layers", found)
    monkeypatch.setattr(own_layers, "fixed_nodes", lambda *_: ["head"])
    monkeypatch.setattr(own_layers, "predict", told)
    result = measure_layers(
        {"bundle": path}, sounds, "pitch", "mae",
        progress=lambda *given: events.append(given)
    )
    assert result["skipped"] == {"conv": "軸が決まりません。"}
    assert result["model"]["fixed"] == ["head"]
    assert events[:2] == [(0, 24), "predict"]
