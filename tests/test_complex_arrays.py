"""
複素数の配列 (電波や光の波など) を受けるモデルと出すモデルの推論で, 虚部が
消えないことのテスト

test_array_output の array_parts は, 小さな読み込みと手順を ML-EDA の登録簿に
入れる, このファイルの全てのテストにもかかるフィクスチャ
"""
import warnings
from importlib import import_module
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_eda import Data
from ml_modelcontrol import build_model
from test_array_output import (
    CHANNELS, array_parts, field_bundle, field_dataset, make_fields,
    save_fields
)

from ml_inference import (
    array_errors, describe_bundle, error_means, infer, load_bundle,
    make_bundle, predict, read_result, write_result
)
from ml_inference.predict import finite_raw

# 複素数の入力の前処理ができない ML-EDA では飛ばすテストの目印
complex_eda = pytest.mark.skipif(
    not hasattr(import_module("ml_eda.arrayprep"), "COMPLEX_DTYPE"),
    reason="複素数の配列の前処理ができない ML-EDA"
)

# 1 件の波の長さ
LENGTH = 12

# 入力と正解の標準化 (複素数は平均を引かず, 大きさで割る)
WAVE_SCALE = {"center": [0.0, 0.0], "scale": [2.0, 0.5]}


@pytest.fixture(autouse=True)
def lost_imaginary() -> Iterator[None]:
    """
    虚部を捨てる変換の警告を, エラーにするフィクスチャ

    Parameters
    ----------
    None

    Yields
    ----------
    None
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*discards the imaginary")
        yield


def make_waves(
    count: int, seed: int, channels: int = 2, space: tuple = (LENGTH,)
) -> np.ndarray:
    """
    複素数の波の見本を返す関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        乱数の種
    channels: int = 2
        チャンネルの数
    space: tuple = (LENGTH,)
        空間の軸の長さ

    Returns
    ----------
    waves: np.ndarray
        (件数, チャンネル, 空間...) の complex64
    """
    rng = np.random.default_rng(seed)
    shape = (count, channels, *space)
    waves = (rng.standard_normal(shape)
             + 1j * rng.standard_normal(shape)).astype(np.complex64)

    return waves


def wave_spec(nodes: dict, last: str, dtype: str, shape: tuple) -> dict:
    """
    入力が 1 つのモデルの定義を返す関数

    Parameters
    ----------
    nodes: dict
        ノード
    last: str
        出力にするノード
    dtype: str
        入力の型
    shape: tuple
        1 件の入力の形

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義
    """
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, *shape], "dtype": dtype}},
        "nodes": nodes, "outputs": {"wave": last},
    }

    return spec


def wave_nodes(complex_input: bool) -> dict:
    """
    位相を混ぜる, 複素数を出す小さなモデルのノードを返す関数

    Parameters
    ----------
    complex_input: bool
        入力が複素数か

    Returns
    ----------
    nodes: dict
        ノード (最後は out)
    """
    # 実数の入力は, 虚部が 0 の複素数にしてから
    nodes = {} if complex_input else {
        "lifted": {"unit": "complex.FromRealImag", "inputs": "x"}
    }
    sizes = {"kernel_size": 3, "padding": 1}
    nodes.update({
        "wide": {"unit": "complex.Conv1d",
                 "params": {"in_channels": 2, "out_channels": 4, **sizes},
                 "inputs": "x" if complex_input else "lifted"},
        "act": {"unit": "complex.Cardioid", "inputs": "wide"},
        "out": {"unit": "complex.Conv1d",
                "params": {"in_channels": 4, "out_channels": 2, **sizes},
                "inputs": "act"},
    })

    return nodes


def same_spec(array: np.ndarray) -> dict:
    """
    入力をそのまま返すモデルの定義を返す関数

    Parameters
    ----------
    array: np.ndarray
        (件数, チャンネル, 空間...) の入力

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義
    """
    spec = wave_spec(
        {"same": {"unit": "nn.Identity", "inputs": "x"}}, "same",
        "complex64" if np.iscomplexobj(array) else "float32", array.shape[1:]
    )

    return spec


# 実数の入力を, 虚部が 0 の複素数にして返すモデルの定義
LIFTED_SPEC = wave_spec(
    {"lifted": {"unit": "complex.FromRealImag", "inputs": "x"}}, "lifted",
    "float32", (2, LENGTH)
)


def wave_bundle(
    root: Path, inputs: np.ndarray, targets: np.ndarray,
    spec: Optional[dict] = None, axis: Optional[int] = 0,
    target_scale: Any = None
) -> tuple[Path, torch.nn.Module]:
    """
    書き出したデータセットの形の見本から, 推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    inputs: np.ndarray
        (件数, チャンネル, 空間...) の入力
    targets: np.ndarray
        正解
    spec: Optional[dict] = None
        モデルの定義 (省くと入力をそのまま返すモデル)
    axis: Optional[int] = 0
        元の配列でのチャンネルの軸 (無ければ None)
    target_scale: Any = None
        正解の標準化 (make_bundle に渡す値)

    Returns
    ----------
    made: tuple[Path, torch.nn.Module]
        推論パッケージと, 同じ重みのモデル
    """
    count = inputs.shape[1]
    scale = {name: values[:count] for name, values in WAVE_SCALE.items()}
    dataset = field_dataset(root, inputs, targets, axis, scale)
    spec = spec or same_spec(inputs)
    model = build_model(spec, seed=0).eval()
    torch.save(model.state_dict(), root / "w.pt")
    make_bundle(root / "bundle", spec, dataset, root / "w.pt", form="array",
                target_scale=target_scale)

    return root / "bundle", model


def test_complex_errors() -> None:
    """
    複素数の誤差が, 実部だけでなく差の大きさ (絶対値) になることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 3 + 4j だけずれた予測の誤差は 5. 虚部だけのずれも誤差になる
    targets = np.full((2, 2, 4), 6 + 8j, dtype=np.complex64)
    estimates = targets + (3 + 4j)
    estimates[1, 1] = targets[1, 1] + 2j
    errors = array_errors(estimates, targets, by_channel=True)
    assert errors["rmse"] == pytest.approx(np.array([[5, 5], [5, 2]]))
    assert errors["mae"] == pytest.approx(np.array([[5, 5], [5, 2]]))
    assert errors["relative_l2"] == pytest.approx(
        np.array([[0.5, 0.5], [0.5, 0.2]])
    )
    whole = array_errors(torch.from_numpy(estimates), targets)
    assert whole["rmse"] == pytest.approx(np.sqrt([25, (25 + 4) / 2]))

    # 位相が反対の予測は, 大きさが同じでも外れ
    assert array_errors(-targets, targets)["relative_l2"] == pytest.approx(2)

    # 片方だけが複素数なら, 実部だけと比べずに止まる
    with pytest.raises(ValueError, match="予測は複素数で、正解は実数なので"):
        array_errors(estimates, targets.real)
    with pytest.raises(ValueError, match="予測は実数で、正解は複素数なので"):
        array_errors(estimates.real, targets)

    # 虚部だけが数でない値も見落とさない
    estimates.imag[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="数でない値"):
        array_errors(estimates, targets)


def test_complex_finite() -> None:
    """
    虚部だけが数でない出力も, 数でない予測として見分けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    raw = make_waves(3, 0)
    raw.imag[1, 0, 2] = np.nan
    raw.real[2, 1, 0] = np.inf
    assert finite_raw(raw).tolist() == [True, False, False]


@pytest.mark.parametrize("complex_input", [
    pytest.param(True, marks=complex_eda), False
])
def test_complex_prediction(tmp_path: Path, complex_input: bool) -> None:
    """
    複素数を出すモデルの予測が, 学習したモデルを直接動かした値と虚部まで
    同じで, 複素数の npy に書けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    complex_input: bool
        入力も複素数か (実数なら波の大きさ)

    Returns
    ----------
    None
    """
    targets, fresh = make_waves(8, 0), make_waves(3, 1)
    dtype = "complex64" if complex_input else "float32"
    inputs = targets * 1j if complex_input else np.abs(targets)
    fresh = fresh if complex_input else np.abs(fresh)
    path, model = wave_bundle(
        tmp_path, inputs, targets,
        wave_spec(wave_nodes(complex_input), "out", dtype, (2, LENGTH)),
        target_scale=WAVE_SCALE
    )
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    assert info["format_version"] == 25
    assert info["output"] == {
        "form": "array", "channel_axis": 0, "channels": CHANNELS,
        "target_shape": [2, LENGTH], "dtype": "complex64",
    }
    assert describe_bundle(path)["output"]["dtype"] == "complex64"

    # 学習と同じ標準化をして直接動かした値を, 元の単位に戻したもの
    width = np.array(WAVE_SCALE["scale"], dtype=np.float32)[:, None]
    with torch.no_grad():
        expected = model(torch.from_numpy(fresh / width)).numpy() * width
    assert np.abs(expected.imag).max() > 0.1
    result = infer(path, save_fields(tmp_path / "fresh.npz", fresh))
    outputs = np.stack(result["frame"]["output"])
    assert outputs.dtype == np.complex64
    assert np.abs(outputs - expected).max() < 1e-4

    # 結論は大きさの範囲 (複素数には大小が無い)
    sizes = np.abs(outputs)
    assert [item["max"] for item in result["summary"]["ranges"]] == (
        pytest.approx(sizes.max(axis=(0, 2)).tolist())
    )
    assert result["sentences"][1].startswith(
        "予測の値の大きさ (絶対値) の範囲は、temperature が "
    )

    # 書き出した npy も複素数で, 読む側は型を見分けられる
    root = write_result(result, tmp_path / "result")
    back = read_result(root)
    assert back["output_array"]["dtype"] == "complex64"
    stored = np.load(root / back["frame"]["artifact"][2])
    assert stored.dtype == np.complex64
    assert np.array_equal(stored, outputs[2])


@complex_eda
@pytest.mark.parametrize("axis, space, channels", [
    (None, (7,), 1), (-1, (7,), 2), (0, (6, 5), 2), (-1, (6, 5), 2)
])
def test_complex_axes(
    tmp_path: Path, axis: Optional[int], space: tuple, channels: int
) -> None:
    """
    入力をそのまま返すモデルで, 渡した複素数の配列が元の軸の並びと値で
    返ることを確かめる関数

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
    waves = make_waves(8, 0, channels, space)
    scale = {name: values[:channels] for name, values in WAVE_SCALE.items()}
    path, _ = wave_bundle(tmp_path, waves, waves, axis=axis,
                          target_scale=scale)
    fresh = save_fields(tmp_path / "fresh.npz",
                        make_waves(3, 1, channels, space), axis=axis)
    outputs = np.stack(predict(path, fresh)["output"])
    assert outputs.dtype == np.complex64
    assert outputs == pytest.approx(np.load(fresh)["x"], abs=1e-6)


@pytest.mark.parametrize("complex_input", [
    pytest.param(True, marks=complex_eda), False
])
def test_complex_truth(tmp_path: Path, complex_input: bool) -> None:
    """
    渡したデータの複素数の正解と比べた誤差が, 差の大きさになることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    complex_input: bool
        入力も複素数か (実数なら波の実部)

    Returns
    ----------
    None
    """
    # 正解は入力から 1 つ目のチャンネルが 3 + 4j, 2 つ目が 2j だけずれる.
    # 虚部を捨てると 3 と 0 になる
    shift = np.array([3 + 4j, 2j], dtype=np.complex64)[:, None]
    waves, fresh = make_waves(8, 0), make_waves(4, 1)
    if not complex_input:
        waves, fresh = waves.real, fresh.real
    path, _ = wave_bundle(
        tmp_path, waves, waves + 0j, None if complex_input else LIFTED_SPEC,
        target_scale=WAVE_SCALE
    )
    source = save_fields(tmp_path / "fresh.npz", fresh, fresh + shift)
    result = infer(path, source)
    metric = result["truth_metric"]
    assert metric["reason"] is None and metric["rows"] == 4
    channels = {item["name"]: item for item in metric["channels"]}
    assert channels["temperature"]["rmse"] == pytest.approx(5, rel=1e-5)
    assert channels["speed"]["mae"] == pytest.approx(2, rel=1e-5)
    assert metric["value"] == pytest.approx(np.sqrt((25 + 4) / 2), rel=1e-5)
    outputs = np.stack(result["frame"]["output"])
    assert metric["values"] == pytest.approx(
        error_means(array_errors(outputs, fresh + shift)), rel=1e-5
    )

    # 正解が実数のデータは, 予測の実部と比べずに理由を出す
    source = save_fields(tmp_path / "real.npz", fresh, np.abs(fresh))
    metric = infer(path, source)["truth_metric"]
    assert metric["value"] is None and "items" not in metric
    assert "予測は複素数で、正解は実数なので" in metric["reason"]

    # 学習に使った件は, 値から見分けて比べない
    mixed = np.concatenate([waves, fresh])
    learned = save_fields(tmp_path / "learned.npz", mixed, mixed + 0j)
    metric = infer(path, learned)["truth_metric"]
    assert (metric["learned"], metric["rows"]) == (8, 4)


@complex_eda
def test_magnitude_output(tmp_path: Path) -> None:
    """
    複素数の入力から実数を出すモデルの予測が, 実数のまま返ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    waves, fresh = make_waves(8, 0), make_waves(3, 1)
    spec = wave_spec({"polar": {"unit": "complex.ToPolar", "inputs": "x"}},
                     "polar:magnitude", "complex64", (2, LENGTH))
    path, _ = wave_bundle(tmp_path, waves, np.abs(waves), spec,
                          target_scale=WAVE_SCALE)
    bundle = load_bundle(path)
    assert bundle.info["format_version"] == 25
    assert "dtype" not in bundle.output_info
    source = save_fields(tmp_path / "fresh.npz", fresh, np.abs(fresh))
    result = infer(path, source)
    outputs = np.stack(result["frame"]["output"])
    assert outputs.dtype == np.float32
    assert outputs == pytest.approx(np.abs(fresh), rel=1e-5)
    assert "dtype" not in result["output_array"]
    assert result["sentences"][1].startswith("予測の値の範囲は、")
    assert result["truth_metric"]["value"] == pytest.approx(0, abs=1e-5)


def test_input_type_stops(tmp_path: Path) -> None:
    """
    入力の型 (実数か複素数か) が学習と違うと, 予測を返さずに理由を書いて
    止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 実数のモデルに複素数
    real = tmp_path / "real"
    real.mkdir()
    path = field_bundle(real)
    fields = make_fields(3, 1)
    source = save_fields(tmp_path / "waves.npz", fields * (1 + 1j))
    with pytest.raises(ValueError, match="入力の配列が複素数で、学習の実数"):
        predict(path, source)

    # 複素数のモデルに実数
    waves = make_waves(8, 0)
    path, _ = wave_bundle(tmp_path, waves, waves, target_scale=WAVE_SCALE)
    source = save_fields(tmp_path / "sizes.npz", np.abs(make_waves(3, 1)))
    with pytest.raises(ValueError, match="入力の配列が実数で、学習の複素数"):
        predict(path, source)


@complex_eda
def test_mixed_input_types(tmp_path: Path) -> None:
    """
    一部の件だけ入力の型が学習と違うと, その件に理由を付けて飛ばすことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    waves, fresh = make_waves(8, 0), make_waves(3, 1)
    path, _ = wave_bundle(tmp_path, waves, waves, target_scale=WAVE_SCALE)
    items = [fresh[0], np.abs(fresh[1]), fresh[2]]
    data = Data(kind="array", frame=pd.DataFrame({"path": ["a", "b", "c"]}),
                roles={"path": "path"}, item_loader=items.__getitem__)
    frame = predict(path, data)
    assert frame["status"].tolist() == ["ok", "skipped", "ok"]
    assert frame["reason"][1].startswith("入力の配列が実数で、")
    assert frame["output"][2] == pytest.approx(fresh[2], abs=1e-6)


def test_output_type_stops(tmp_path: Path) -> None:
    """
    モデルの出力の型 (実数か複素数か) が正解と違うと, 推論パッケージを作る
    ときに理由を書いて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 複素数を出すモデルと実数の正解 (実部だけを答えにしない)
    waves = make_waves(8, 0)
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    with pytest.raises(ValueError, match="モデルの出力が複素数ですが、.*"
                       "complex.ToPolar"):
        wave_bundle(first, waves, np.abs(waves))
    assert not (first / "bundle").exists()

    # 実数を出すモデルと複素数の正解
    with pytest.raises(ValueError, match="モデルの出力が実数ですが、正解は"
                       "複素数です。.*complex.FromChannels"):
        wave_bundle(second, np.abs(waves), waves)
    assert not (second / "bundle").exists()


@pytest.mark.parametrize("complex_data, changes, message", [
    (True, {"format_version": 23}, "output.dtype.*バージョン 25 に"),
    (True, {"format_version": 24}, "output.dtype.*バージョン 25 に"),
    (True, {"dtype": None}, "output に dtype: complex64 を書いて"),
    (True, {"dtype": "float32"}, "複素数の配列なら complex64 に"),
    (False, {"format_version": 25}, "実数だけのデータセット.*できません"),
    (False, {"format_version": 25, "dtype": "complex64"},
     "実数だけのデータセット.*できません"),
])
def test_complex_bundle_checks(
    tmp_path: Path, complex_data: bool, changes: dict, message: str
) -> None:
    """
    バージョンか出力の型が, データセットの配列の型と合わない推論パッケージは
    読むときに止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    complex_data: bool
        データセットの配列が複素数か
    changes: dict
        inference.yaml の書き換える値 (dtype は output の値. None なら消す)
    message: str
        エラーの文に含まれる言葉

    Returns
    ----------
    None
    """
    waves = make_waves(8, 0)
    waves = waves if complex_data else np.abs(waves)
    path, _ = wave_bundle(tmp_path, waves, waves)
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    info["output"].pop("dtype", None)
    dtype = changes.get("dtype", "complex64" if complex_data else None)
    if dtype is not None:
        info["output"]["dtype"] = dtype
    info["format_version"] = changes.get("format_version", 25)
    (path / "inference.yaml").write_text(
        yaml.safe_dump(info, allow_unicode=True), "utf-8"
    )
    with pytest.raises(ValueError, match=message):
        load_bundle(path)


def test_complex_train_scale(tmp_path: Path) -> None:
    """
    正解の標準化を学習用の分割から求めると, 平均を引かずに大きさで割ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つ目のチャンネルは全て 0 なので, 割る値は 1
    waves = make_waves(8, 0) * 3 + (5 - 2j)
    waves[:, 1] = 0
    path, _ = wave_bundle(tmp_path, waves.real, waves, LIFTED_SPEC,
                          target_scale="train")
    scale = load_bundle(path).info["model"]["target_scale"]
    size = float(np.sqrt((np.abs(waves[:-2, 0]) ** 2).mean()))
    assert scale["center"] == [0.0, 0.0]
    assert scale["scale"] == pytest.approx([size, 1.0], rel=1e-6)

    # 予測は, 求めた値を掛けて元の単位に戻る
    fresh = make_waves(2, 1).real
    outputs = np.stack(predict(
        path, save_fields(tmp_path / "fresh.npz", fresh)
    )["output"])
    assert outputs[:, 0] == pytest.approx(
        fresh[:, 0] / WAVE_SCALE["scale"][0] * size, rel=1e-5
    )
