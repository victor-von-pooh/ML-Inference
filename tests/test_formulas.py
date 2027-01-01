"""
式でつないだモデル (画像を縮めて戻す G(E(image)) など) の推論パッケージのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import yaml
from ml_eda import STEP_NAMES, export_dataset, load_data, load_dataset
from ml_modelcontrol import build_model
from PIL import Image
from test_array_output import (
    array_parts, field_dataset, make_fields, save_fields
)
from test_bundle_v3 import SOURCE, license_info, pretrained_spec
from test_complex_arrays import WAVE_SCALE, make_waves
from test_materials import TEXT, export_goods, write_goods

from ml_inference import (
    describe_bundle, formulas, infer, make_bundle, predict, read_result,
    truth_metric, write_result
)
from ml_inference.formulas import CHECKED_ITEMS, WHOLE_NOTE
from ml_inference.procedures import make_generator
from ml_inference.result import TRUTH_KEY
from ml_inference.units import spec_units

# 画像 1 件の形と, 縮めた数の個数
PICTURE = (3, 8, 8)
SMALL = 4

# 式の定義の inputs (件数は仮の 2)
IMAGE = {"image": {"shape": [2, *PICTURE], "dtype": "float32", "source": "x"}}

# 戻した画像の式と値の形
RESTORE = ("G(E(image))", [2, *PICTURE])

# 画像の前処理 (値を変えないものと, 標準化するもの)
RESIZE = {"op": "resize", "width": 8, "height": 8}
STEPS = [RESIZE, {"op": "normalize"}]


def layer(
    before: tuple, after: tuple, dtype: str = "float32",
    unit: str = "nn.Linear"
) -> dict:
    """
    平らにして 1 層を通し, 決まった形に戻すモデルの定義を返す関数

    Parameters
    ----------
    before: tuple
        1 件の入力の形
    after: tuple
        1 件の出力の形
    dtype: str = "float32"
        入力の型
    unit: str = "nn.Linear"
        1 層の部品

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義 (入力の名前は x)
    """
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, *before], "dtype": dtype}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "x"},
            "line": {"unit": unit, "inputs": "flat",
                     "params": {"in_features": int(np.prod(before)),
                                "out_features": int(np.prod(after))}},
            "shaped": {"unit": "nn.Unflatten", "inputs": "line",
                       "params": {"dim": 1, "unflattened_size": [*after]}},
        },
        "outputs": {"out": "shaped"},
    }

    return spec


# 画像を縮めるモデルと, 縮めた数から戻すモデル
MODELS = {"E": {"spec": layer(PICTURE, (SMALL,)), "inputs": ["image"]},
          "G": {"spec": layer((SMALL,), PICTURE)}}


def formula_spec(
    formula: str, shape: list, inputs: Optional[dict] = None,
    models: Optional[dict] = None, dtype: str = "float32", **more: Any
) -> dict:
    """
    式の定義を返す関数

    Parameters
    ----------
    formula: str
        式
    shape: list
        式の値の形 (先頭が件数)
    inputs: Optional[dict] = None
        入力 (省くと画像)
    models: Optional[dict] = None
        使えるモデル (式に出てくるものだけを書く. 省くと MODELS)
    dtype: str = "float32"
        式の値の型
    **more: Any
        足す項目

    Returns
    ----------
    spec: dict
        定義のバージョン 4
    """
    models = MODELS if models is None else models
    spec = {
        "format_version": 4, "name": "求めた値", "formula": formula,
        "inputs": inputs or IMAGE,
        "models": {name: model for name, model in models.items()
                   if f"{name}(" in formula},
        "outputs": {"value": {"shape": shape, "dtype": dtype}}, **more,
    }

    return spec


def save_formula(
    root: Path, spec: dict, extra: Optional[dict] = None
) -> torch.nn.Module:
    """
    式の重みを, 学習の書き出しと同じ 1 つのファイルに書く関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (w.pt に書く)
    spec: dict
        式の定義
    extra: Optional[dict] = None
        同じファイルに入れる, ほかの式のモデルの重み

    Returns
    ----------
    model: torch.nn.Module
        同じ重みのモデル
    """
    model = build_model(spec, seed=0).eval()
    torch.save({**model.state_dict(), **(extra or {})}, root / "w.pt")

    return model


def picture_dataset(root: Path, steps: Optional[list] = None) -> Path:
    """
    明るい画像と暗い画像のデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    steps: Optional[list] = None
        画像の前処理 (省くと大きさをそろえて標準化)

    Returns
    ----------
    dataset: Path
        データセット
    """
    write_pictures(root / "pictures" / "light", 6, 0)
    write_pictures(root / "pictures" / "dark", 6, 1)
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": steps or STEPS,
        "split": {"method": "stratified", "valid": 0.34, "seed": 0},
    }
    export_dataset(load_data(root / "pictures"), recipe, root / "dataset")

    return root / "dataset"


def write_pictures(folder: Path, count: int, seed: int) -> Path:
    """
    画像を書く関数

    Parameters
    ----------
    folder: Path
        書くディレクトリ
    count: int
        枚数
    seed: int
        乱数の種

    Returns
    ----------
    folder: Path
        書いたディレクトリ
    """
    # どの画像にも一番明るい画素があり, 最大の値は同じ
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for index in range(count):
        pixels = rng.integers(0, 200, (8, 8, 3), dtype=np.uint8)
        pixels[0, 0] = 255
        Image.fromarray(pixels).save(folder / f"{index}.png")

    return folder


def picture_tensor(folder: Path, dataset: Path) -> torch.Tensor:
    """
    新しい画像を, 学習と同じ前処理をしたテンソルにする関数

    Parameters
    ----------
    folder: Path
        画像のディレクトリ
    dataset: Path
        データセット

    Returns
    ----------
    tensor: torch.Tensor
        (件数, チャンネル, 高さ, 幅)
    """
    made = load_dataset(dataset)
    tensor = torch.from_numpy(np.stack([
        made.transform_item(np.asarray(Image.open(path).convert("RGB")))
        for path in sorted(folder.iterdir())
    ]))

    return tensor


def values_of(
    bundle: Path, source: Any, batch_size: Optional[int] = None
) -> np.ndarray:
    """
    推論パッケージの答えを, 件を先頭に積んで返す関数

    Parameters
    ----------
    bundle: Path
        推論パッケージ
    source: Any
        新しいデータ
    batch_size: Optional[int] = None
        1 回に渡す件数 (省くと既定の件数)

    Returns
    ----------
    values: np.ndarray
        (件数, 1 件の形)
    """
    given = {} if batch_size is None else {"batch_size": batch_size}
    rows = predict(bundle, source, **given)
    assert set(rows["status"]) == {"ok"}, list(rows["reason"])
    values = np.stack(list(rows["output"]))

    return values


def close(
    got: np.ndarray, model: torch.nn.Module, *tensors: torch.Tensor
) -> bool:
    """
    推論パッケージの答えが, モデルを直接計算した値と同じかを返す関数

    Parameters
    ----------
    got: np.ndarray
        推論パッケージの答え
    model: torch.nn.Module
        同じ重みのモデル
    *tensors: torch.Tensor
        モデルの入力

    Returns
    ----------
    same: bool
        同じなら True
    """
    with torch.no_grad():
        expected = model(*tensors).numpy()
    same = np.allclose(got, expected.reshape(got.shape), atol=1e-4)

    return same


def test_picture_formulas(tmp_path: Path) -> None:
    """
    1 つの重みのファイルから, 戻した画像と縮めた数の 2 つの推論パッケージを
    作り, 新しい画像の答えが直接の計算と同じことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    fresh = write_pictures(tmp_path / "fresh", 5, 7)
    pixels = picture_tensor(fresh, dataset)

    # 画像を戻す式の答えは画像
    spec = formula_spec(*RESTORE)
    model = save_formula(tmp_path, spec)
    info = make_bundle(tmp_path / "a", spec, dataset, tmp_path / "w.pt")
    assert info["format_version"] == 26 and info["target"] is None
    assert info["output"] == {"form": "image", "shape": [*PICTURE]}
    assert info["model"]["whole"] is False and info["model"]["seed"] is None
    assert info["inputs"] == {"image": {"source": "items"}}
    for size in (None, 1, 2):
        assert close(values_of(tmp_path / "a", fresh, size), model, pixels)

    # 縮めた数は, 使わない G の重みが同じファイルにあっても作れて, 表の列に
    # も入る
    state = torch.load(tmp_path / "w.pt")
    spec = formula_spec("E(image)", [2, SMALL])
    small = build_model(spec)
    small.load_state_dict({name: state[name] for name in small.state_dict()})
    info = make_bundle(tmp_path / "b", spec, dataset, tmp_path / "w.pt")
    assert info["output"] == {"form": "vector", "shape": [SMALL]}
    assert set(torch.load(tmp_path / "b" / "final_model.pt")) == set(
        small.state_dict()
    )
    rows = predict(tmp_path / "b", fresh)
    names = [f"求めた値 {number}" for number in range(1, SMALL + 1)]
    assert close(np.stack(list(rows["output"])), small, pixels)
    assert close(rows[names].to_numpy(), small, pixels)

    # 重みを写さない推論パッケージも, 同じファイルから使うものだけを読む
    make_bundle(tmp_path / "c", spec, dataset, tmp_path / "w.pt",
                copy_weights=False)
    assert close(values_of(tmp_path / "c", fresh), small, pixels)


def test_formula_result(tmp_path: Path) -> None:
    """
    結果の文と推論パッケージの説明に, 何を求めたかが入り, 正解とは比べない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解のある画像 (クラスのフォルダ) を渡しても, 正解と比べない
    dataset = picture_dataset(tmp_path)
    spec = formula_spec(
        "mean(mean(mean((G(E(image)) - image)^2, dim=3), dim=2), dim=1)", [2]
    )
    model = save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    result = infer(tmp_path / "bundle", tmp_path / "pictures")
    text = "".join(result["sentences"])
    assert f"求めた値は「求めた値」で、式は「{spec['formula']}」です。" in text
    assert f"前処理 ({STEP_NAMES['normalize']}) で変えて" in text
    assert WHOLE_NOTE not in text and TRUTH_KEY not in result

    # 1 件に 1 つの数は 1 つの列
    fresh = write_pictures(tmp_path / "fresh", 3, 7)
    rows = predict(tmp_path / "bundle", fresh)
    assert close(rows["求めた値"].to_numpy(), model,
                 picture_tensor(fresh, dataset))

    # 結果の表に列が残る
    write_result(infer(tmp_path / "bundle", fresh), tmp_path / "out")
    kept = read_result(tmp_path / "out")["formula"]
    assert kept["name"] == "求めた値" and kept["formula"] == spec["formula"]
    head = (tmp_path / "out" / "predictions.csv").read_text("utf-8-sig")
    assert "求めた値" in head.splitlines()[0].split(",")

    # 画面が使う説明
    told = describe_bundle(tmp_path / "bundle")
    assert told["target"] is None and told["task"] == ""
    assert told["classes"] == [] and told["targets"] == []
    formula = told["formula"]
    assert formula["name"] == "求めた値" and formula["whole"] is False
    assert formula["formula"] == spec["formula"] and formula["seed"] is None
    assert formula["sentences"][0] in text


def counted_items(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """
    式が一度に計算した件数を, 計算するたびに書き足す並びを返す関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    counts: list[int]
        件数の並び
    """
    counts, value_of = [], formulas.formula_value

    def counted(
        model: torch.nn.Module, tensors: list, count: int, generator: Any
    ) -> torch.Tensor:
        counts.append(count)
        return value_of(model, tensors, count, generator)

    monkeypatch.setattr(formulas, "formula_value", counted)

    return counts


@pytest.mark.parametrize("formula, shape", [
    RESTORE, ("G(E(image)) - mean(G(E(image)), dim=0)", [2, *PICTURE])
])
def test_few_items_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, formula: str, shape: list
) -> None:
    """
    推論パッケージを作るときに, 1 件の計算が大きくてもメモリが足りるように, 見本
    を何件も一度に計算しないことを確かめる関数

    1 件だけにすると, 件の軸と大きさ 1 の軸の取り違えと, 件どうしで計算する式が
    見えない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え
    formula: str
        式 (1 件ずつ計算できるものと, 件どうしで計算するもの)
    shape: list
        式の値の形

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    spec = formula_spec(formula, shape)
    save_formula(tmp_path, spec)
    counts = counted_items(monkeypatch)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    assert max(counts) == CHECKED_ITEMS > 1


@pytest.mark.parametrize("formula, shape", [
    ("G(E(image)) - mean(G(E(image)), dim=0)", [2, *PICTURE]),
    ("E(image) / max(abs(image))", [2, SMALL]),
])
def test_items_together(tmp_path: Path, formula: str, shape: list) -> None:
    """
    一緒に渡した件どうしで計算する式は, 1 回に渡す件数を変えても全ての件を
    一度に計算し, そのことを伝えることを確かめる関数

    2 つ目の式は, 見本の画像の最大の値が全て同じなので, 見本のままでは件
    どうしの計算が見えない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    shape: list
        式の値の形

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path, [RESIZE])
    spec = formula_spec(formula, shape)
    model = save_formula(tmp_path, spec)
    info = make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    assert info["model"]["whole"] is True and WHOLE_NOTE in info["notes"]

    # 渡した件の中だけで計算する
    fresh = write_pictures(tmp_path / "fresh", 5, 7)
    for path in fresh.iterdir():
        pixels = np.asarray(Image.open(path)) // (1 + int(path.stem))
        Image.fromarray(pixels.astype(np.uint8)).save(path)
    pixels = picture_tensor(fresh, dataset)
    for size in (None, 1, 2):
        assert close(values_of(tmp_path / "bundle", fresh, size), model,
                     pixels)
    assert WHOLE_NOTE in infer(tmp_path / "bundle", fresh)["sentences"]


def test_formula_draws(tmp_path: Path) -> None:
    """
    乱数を引く式は, 決めた種で毎回同じ答えになり, 件を足しても前の件の答えが
    変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    fresh = write_pictures(tmp_path / "fresh", 5, 7)
    spec = formula_spec("E(image) + noise(E(image))", [2, SMALL])
    save_formula(tmp_path, spec)
    info = make_bundle(tmp_path / "a", spec, dataset, tmp_path / "w.pt")
    assert info["model"]["seed"] == 0 and info["model"]["whole"] is False
    first = values_of(tmp_path / "a", fresh)
    for size in (None, 1, 2):
        assert np.array_equal(values_of(tmp_path / "a", fresh, size), first)
    (fresh / "4.png").unlink()
    assert np.allclose(values_of(tmp_path / "a", fresh), first[:4],
                       atol=1e-5)
    assert "式の中の乱数の種は 0 です。" in "".join(
        infer(tmp_path / "a", fresh)["sentences"]
    )

    # 種を変えると, 別の答えになる
    info = make_bundle(tmp_path / "b", spec, dataset, tmp_path / "w.pt",
                       seed=3)
    assert info["model"]["seed"] == 3
    assert not np.allclose(values_of(tmp_path / "b", fresh), first[:4])


@pytest.mark.parametrize("formula", [
    "E(image) * noise(mean(E(image)))", f"E(image) + normal(1, {SMALL})",
    f"mean(reshape(E(image), -1, 1, {SMALL}) * uniform(1, 7, 1), dim=1)",
])
def test_shared_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, formula: str
) -> None:
    """
    1 つの乱数を全ての件で使う式は, 引いた値を使い回して分けて計算し, 一度に計
    算したときと同じ答えになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え
    formula: str
        式

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    spec = formula_spec(formula, [2, SMALL])
    model = save_formula(tmp_path, spec)
    info = make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt",
                       seed=3)

    # 値を使い回さない古い読む側は, 一度に計算する
    assert info["model"]["whole"] is info["model"]["shared_draws"] is True
    assert WHOLE_NOTE not in info["notes"]

    # 正しい値は, 同じ種で一度に計算したもの
    fresh = write_pictures(tmp_path / "fresh", 7, 7)
    with torch.no_grad():
        expected = model(picture_tensor(fresh, dataset),
                         generator=make_generator(3)).numpy()
    counts = counted_items(monkeypatch)
    for size, wanted in ((None, [1, 6]), (1, [1] * 7), (4, [1, 4, 2])):
        counts.clear()
        got = values_of(tmp_path / "bundle", fresh, size)
        assert counts == wanted and np.allclose(got, expected, atol=1e-5)
    result = infer(tmp_path / "bundle", fresh)
    assert result["formula"]["whole"] is False
    assert WHOLE_NOTE not in result["sentences"]


@pytest.mark.parametrize("formula", [
    # 件どうしで計算する式 (平均, 最大, 順位, 件数) に, 全ての件で同じ乱数を足す
    f"E(image) - mean(E(image), dim=0) + normal(1, {SMALL})",
    f"E(image) / max(abs(image)) + normal(1, {SMALL})",
    f"argsort(E(image), dim=0) + normal(1, {SMALL})",
    f"E(image) * 件数 + normal(1, {SMALL})",
    # 件ごとの乱数と, 件数で大きさか範囲が変わる乱数も引く
    f"E(image) + noise(E(image)) + normal(1, {SMALL})",
    "E(image) + mean(normal(件数, 1))",
])
def test_mixed_items_stay_together(tmp_path: Path, formula: str) -> None:
    """
    件どうしの計算か, 件数で変わる乱数のある式は, 全ての件で同じ乱数を使っていて
    も分けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path, [RESIZE])
    spec = formula_spec(formula, [2, SMALL])
    save_formula(tmp_path, spec)
    info = make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    assert info["model"]["whole"] is True
    assert "shared_draws" not in info["model"]
    assert WHOLE_NOTE in info["notes"]


@pytest.mark.parametrize("values, wanted", [
    # 一番大きい途中の値は, 入力の画像 (3 x 8 x 8) を並べ直したもの
    (3 * 192, [1, 3, 3, 1]), (100, [1] * 8), (10 ** 6, [1, 7])
])
def test_large_items_are_few(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, values: int, wanted: list
) -> None:
    """
    1 件の計算が大きい式では, 途中の値の大きさから 1 回に渡す件数を減らすことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え
    values: int
        1 回に計算する途中の値の数の上限
    wanted: list
        件数の並び

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    spec = formula_spec(*RESTORE)
    model = save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    fresh = write_pictures(tmp_path / "fresh", 8, 7)
    counts = counted_items(monkeypatch)
    monkeypatch.setattr(formulas, "MADE_VALUES", values)
    got = values_of(tmp_path / "bundle", fresh)
    assert counts == wanted
    assert close(got, model, picture_tensor(fresh, dataset))


@pytest.mark.parametrize("axis", [0, -1, None])
def test_array_formulas(tmp_path: Path, axis: Optional[int]) -> None:
    """
    渡した配列と同じ形の答えは, 元の軸の並びに戻して返し, 違う形の答えは式の
    並びのまま返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    axis: Optional[int]
        元の配列でのチャンネルの軸 (無ければ None)

    Returns
    ----------
    None
    """
    count = 1 if axis is None else 2
    fields = make_fields(8, 0, (6, 5), count)
    dataset = field_dataset(tmp_path, fields, fields, axis)
    shape = (count, 6, 5)
    inputs = {"field": {"shape": [2, *shape], "dtype": "float32",
                        "source": "x"}}
    models = {"G": {"spec": layer(shape, shape), "inputs": ["field"]}}
    fresh = make_fields(4, 5, (6, 5), count)
    path = save_fields(tmp_path / "fresh.npz", fresh, fresh, axis)
    made = load_dataset(dataset)
    given = torch.from_numpy(np.stack([
        made.transform_item(item.astype(np.float32)) for item in fresh
    ]))

    # 同じ形の答え. チャンネルの名前に, 渡した配列の名前を付けない
    spec = formula_spec("G(field)", [2, *shape], inputs, models)
    model = save_formula(tmp_path, spec)
    info = make_bundle(tmp_path / "a", spec, dataset, tmp_path / "w.pt")
    assert info["output"] == {
        "form": "array", "channel_axis": axis, "target_shape": [*shape],
        "channels": ["求めた値"] if count == 1 else [
            "チャンネル 1", "チャンネル 2"
        ],
    }
    values = values_of(tmp_path / "a", path)
    assert values.shape == (4, *(
        (6, 5) if axis is None else (2, 6, 5) if axis == 0 else (6, 5, 2)
    ))
    first = values[:, None] if axis is None else np.moveaxis(
        values, 1 if axis == 0 else -1, 1
    )
    assert close(first, model, given)

    # 渡した配列に正解があっても, 正解と比べない
    result = infer(tmp_path / "a", path)
    assert TRUTH_KEY not in result
    with pytest.raises(ValueError, match="正解と比べられません"):
        truth_metric(tmp_path / "a", result["frame"], path)

    # 違う形の答え
    spec = formula_spec("mean(G(field), dim=1)", [2, 6, 5], inputs, models)
    model = save_formula(tmp_path, spec)
    info = make_bundle(tmp_path / "b", spec, dataset, tmp_path / "w.pt")
    assert info["output"]["target_shape"] == [1, 6, 5]
    values = values_of(tmp_path / "b", path)
    assert values.shape == (4, 6, 5) and close(values, model, given)


def test_arrays_without_truth(tmp_path: Path) -> None:
    """
    正解の配列を入れていない立体のデータでも, 渡した配列と同じ形の答えと, 違う形の
    答えを受け取れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    shape = (2, 4, 6, 5)
    given = np.random.default_rng(0).normal(size=(9, *shape))
    for place, items in (("learned", given[:6]), ("fresh", given[6:])):
        (tmp_path / place).mkdir()
        for number, item in enumerate(items):
            np.save(tmp_path / place / f"{number}.npy",
                    item.astype(np.float32))
    dataset = tmp_path / "dataset"
    export_dataset(load_data(tmp_path / "learned"), {
        "format_version": 1, "task": "none", "steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}
    }, dataset)
    inputs = {"field": {"shape": [2, *shape], "dtype": "float32",
                        "source": "x"}}
    models = {"G": {"spec": layer(shape, shape), "inputs": ["field"]}}
    fresh = torch.from_numpy(given[6:].astype(np.float32))
    for formula, one in (("G(field)", shape),
                         ("mean(G(field), dim=1)", shape[1:])):
        spec = formula_spec(formula, [2, *one], inputs, models)
        model = save_formula(tmp_path, spec)
        make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt",
                    overwrite=True)
        values = values_of(tmp_path / "bundle", tmp_path / "fresh")
        assert values.shape == (3, *one) and close(values, model, fresh)
        assert TRUTH_KEY not in infer(tmp_path / "bundle", tmp_path / "fresh")


def test_complex_formula(tmp_path: Path) -> None:
    """
    複素数の値を求める式は複素数のまま返し, その大きさを求める式は実数を返す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    waves = make_waves(8, 0)
    dataset = field_dataset(tmp_path, waves, waves, 0, WAVE_SCALE)
    shape = waves.shape[1:]
    inputs = {"wave": {"shape": [2, *shape], "dtype": "complex64",
                       "source": "x"}}
    models = {"G": {"spec": layer(shape, shape, "complex64",
                                  "complex.Linear"), "inputs": ["wave"]}}
    fresh = make_waves(3, 5)
    path = save_fields(tmp_path / "fresh.npz", fresh)
    given = torch.from_numpy(np.stack([
        load_dataset(dataset).transform_item(item) for item in fresh
    ]))
    for formula, dtype in (("G(wave)", "complex64"),
                           ("abs(G(wave))", "float32")):
        spec = formula_spec(formula, [2, *shape], inputs, models, dtype)
        model = save_formula(tmp_path, spec)
        info = make_bundle(tmp_path / "bundle", spec, dataset,
                           tmp_path / "w.pt", overwrite=True)
        assert info["format_version"] == 26
        assert info["output"].get("dtype", "float32") == dtype
        values = values_of(tmp_path / "bundle", path)
        assert np.iscomplexobj(values) == (dtype == "complex64")
        assert close(values, model, given)


def test_formula_materials(tmp_path: Path) -> None:
    """
    写真と説明文の 2 つを使う式に, それぞれの入力データが渡ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    dataset = export_goods(tmp_path, folder, "image", [TEXT])
    known = load_dataset(dataset).info
    split = known["splits"]["train"]
    picture = split["shape"][1:]
    words = split["materials"]["text"]["shape"][1:]
    text = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, *words], "dtype": "int64"}},
        "nodes": {
            "words": {"unit": "nn.Embedding", "inputs": "x",
                      "params": {"num_embeddings": 64, "embedding_dim": 4}},
            "mean": {"unit": "op.Mean", "inputs": "words",
                     "params": {"dim": 1}},
        },
        "outputs": {"out": "mean"},
    }
    spec = formula_spec(
        "sum(E(photo) * F(memo), dim=1)", [2], {
            "photo": {"shape": [2, *picture], "dtype": "float32",
                      "source": known["materials"][0]["name"]},
            "memo": {"shape": [2, *words], "dtype": "int64",
                     "source": "text"},
        }, {"E": {"spec": layer(tuple(picture), (4,)), "inputs": ["photo"]},
            "F": {"spec": text, "inputs": ["memo"]}}
    )
    model = save_formula(tmp_path, spec)
    info = make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    assert info["inputs"] == {
        "photo": {"source": "items"},
        "memo": {"source": "items", "material": "text"},
    }

    # 検証用の分割の件は, 書き出した配列をそのまま渡した値と同じ
    rows = predict(tmp_path / "bundle", folder)
    split = known["splits"]["valid"]
    tensors = [torch.from_numpy(np.load(dataset / name)) for name in (
        split["items"], split["materials"]["text"]["items"]
    )]
    with torch.no_grad():
        expected = model(*tensors).numpy()
    values = rows["求めた値"].to_numpy()
    assert all(np.isclose(values, one, atol=1e-4).any() for one in expected)


@pytest.mark.parametrize("formula, shape, inputs, message", [
    ("G(E(image)) * mean(answer)", [2, *PICTURE],
     {**IMAGE, "answer": {"shape": [2], "dtype": "int64", "source": "y"}},
     "は、正解 (answer) も使って計算します"),
    ("E(image) * p", [2, SMALL],
     {**IMAGE, "p": {"shape": [2, 1], "low": 0.0, "high": 1.0}},
     "は、座標 (p) とデータの両方から計算します"),
    ("E(image)", [2, SMALL],
     {"image": {"shape": [2, *PICTURE], "dtype": "float32"}},
     "の入力 image が、データセットのどの値かが分かりません"),
    ("E(image)", [2, SMALL], {"image": {**IMAGE["image"], "source": "絵"}},
     "の入力 image が、データセットのどの値かが分かりません"),
    ("mean(E(image))", [], None, "は、渡した件を 1 つにまとめた値を求めます"),
    ("mean(E(image), dim=0)", [SMALL], None,
     "は、渡した件を 1 つにまとめた値を求めます"),
])
def test_formula_refused(
    tmp_path: Path, formula: str, shape: list, inputs: Optional[dict],
    message: str
) -> None:
    """
    まだ推論パッケージにできない式を, 理由を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    shape: list
        式の値の形
    inputs: Optional[dict]
        入力
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    spec = formula_spec(formula, shape, inputs)
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError) as caught:
        make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    assert message in str(caught.value)
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize("target, told", [
    ("amount", True), ("sold", False)
])
def test_formula_target_unit(
    tmp_path: Path, target: str, told: bool
) -> None:
    """
    標準化した正解で学習した式の答えは, 元の単位の値ではないことを伝える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    target: str
        正解の列 (amount は標準化した数, sold はクラス)
    told: bool
        伝えるか

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    dataset = export_goods(tmp_path, folder, "image", None, target)
    shape = load_dataset(dataset).info["splits"]["train"]["shape"][1:]
    spec = formula_spec("sum(E(photo), dim=1)", [2], {
        "photo": {"shape": [2, *shape], "dtype": "float32", "source": "x"}
    }, {"E": {"spec": layer(tuple(shape), (SMALL,)), "inputs": ["photo"]}})
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    text = "".join(infer(tmp_path / "bundle", folder)["sentences"])
    steps = STEP_NAMES["standardize"]
    assert (f"学習に使った正解の値は、前処理 ({steps}) で変えた" in text
            ) is told


def test_joined_value_same_length(tmp_path: Path) -> None:
    """
    渡した件を 1 つにまとめた値の長さが, 仮の件数や見本の件数とたまたま同じ
    でも断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    fields = make_fields(4, 0, (6, 5), 2)
    dataset = field_dataset(tmp_path, fields, fields)
    shape = (2, 6, 5)
    spec = formula_spec("mean(G(field), dim=0)", [*shape], {
        "field": {"shape": [2, *shape], "dtype": "float32", "source": "x"}
    }, {"G": {"spec": layer(shape, shape), "inputs": ["field"]}})
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError, match="1 件ごとの答えが無い"):
        make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")


def test_formula_needs_dataset(tmp_path: Path) -> None:
    """
    学習に使ったデータセットの無い式, 形の違うデータセット, 足りない重みを
    断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    spec = formula_spec("E(image)", [2, SMALL])
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError, match="学習に使ったデータセットが必要"):
        make_bundle(tmp_path / "bundle", spec, None, tmp_path / "w.pt")

    # 1 件の形が違うデータセット
    wide = formula_spec("E(image)", [2, SMALL], {
        "image": {"shape": [2, 3, 8, 4], "dtype": "float32", "source": "x"}
    }, {"E": {"spec": layer((3, 8, 4), (SMALL,)), "inputs": ["image"]}})
    with pytest.raises(ValueError, match="学習に使ったデータセットを選んで"):
        make_bundle(tmp_path / "bundle", wide, dataset, tmp_path / "w.pt")

    # G の重みが無いファイル
    with pytest.raises(ValueError, match="式で使う G の重みがありません"):
        make_bundle(tmp_path / "bundle", formula_spec(*RESTORE), dataset,
                    tmp_path / "w.pt")


@pytest.mark.parametrize("options, message", [
    ({"form": "image"}, "出力の形 (form) は渡さないでください"),
    ({"kind": "values", "target_scale": {"center": 0, "scale": 1}},
     "出力の扱い方 (kind)、目的の値の標準化 (target_scale) は渡さない"),
    ({"seed": 1}, "計算の中で乱数を引きません"),
])
def test_formula_options(
    tmp_path: Path, options: dict, message: str
) -> None:
    """
    式の定義で決まる設定と, 使わない種を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    options: dict
        make_bundle に渡す設定
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    spec = formula_spec("E(image)", [2, SMALL])
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError) as caught:
        make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt",
                    **options)
    assert message in str(caught.value)

    # 式でないモデルには種を渡せない
    with pytest.raises(ValueError, match="式でつないだモデルだけに"):
        make_bundle(tmp_path / "bundle", layer(PICTURE, (2,)), dataset,
                    tmp_path / "w.pt", seed=1)


@pytest.mark.parametrize("change, message", [
    ({"format_version": 3}, "バージョン 26 にしてください"),
    ({"model": {"whole": None}}, "model.whole"),
    ({"model": {"shared_draws": 1}}, "model.shared_draws"),
    ({"model": {"seed": "3"}}, "model.seed (乱数の種) は整数"),
    ({"model": {"seed": 3}}, "model.seed (乱数の種) が、式の定義と合い"),
    ({"output": {"form": "class"}}, "式の推論パッケージの output.form は"),
    ({"output": {"form": "vector", "shape": [5]}},
     "inference.yaml の output が、式の定義と合いません"),
])
def test_formula_bundle_checked(
    tmp_path: Path, change: dict, message: str
) -> None:
    """
    書き替えて式の定義と合わなくなった推論パッケージを, 違う答えを出さずに
    止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        inference.yaml で書き替える項目
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    spec = formula_spec("E(image)", [2, SMALL])
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    path = tmp_path / "bundle" / "inference.yaml"
    info = yaml.safe_load(path.read_text("utf-8"))
    for name, value in change.items():
        if name == "model":
            info[name].update(value)
        else:
            info[name] = value
    path.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
    fresh = write_pictures(tmp_path / "fresh", 2, 7)
    with pytest.raises(ValueError) as caught:
        predict(tmp_path / "bundle", fresh)
    assert message in str(caught.value)


def test_formula_units(tmp_path: Path) -> None:
    """
    式の中のモデルの部品も調べ, 登録の無い部品の場所を伝えることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spec = formula_spec(*RESTORE)
    assert ("E/line", "nn.Linear") in spec_units(spec)
    assert ("G/line", "nn.Linear") in spec_units(spec)

    # 自作の部品を登録していない PC
    (tmp_path / "w.pt").touch()
    spec["models"]["G"] = {"spec": layer((SMALL,), PICTURE,
                                         unit="my.missing_unit")}
    with pytest.raises(ValueError, match="my.missing_unit"):
        make_bundle(tmp_path / "bundle", spec, None, tmp_path / "w.pt")


def test_formula_pretrained(tmp_path: Path) -> None:
    """
    式の中のモデルの再配布できない重みも, 推論パッケージに写さずに出どころ
    から読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    SOURCE["seed"] = 1
    dataset = picture_dataset(tmp_path)
    models = {**MODELS, "B": {"spec": pretrained_spec(SMALL)}}
    spec = formula_spec("B(E(image))", [2, 3], models=models)
    model = save_formula(tmp_path, spec)
    path = tmp_path / "bundle"
    info = make_bundle(path, spec, dataset, tmp_path / "w.pt",
                       pretrained={"B.base": license_info(False)})
    [record] = info["model"]["pretrained"]
    assert record["node"] == "B.base" and record["place"] == "source"
    kept = torch.load(path / "final_model.pt", weights_only=True)
    assert set(kept) == {"models.E.nodes.line.weight",
                         "models.E.nodes.line.bias"}
    pinned = yaml.safe_load((path / "model_spec.yaml").read_text("utf-8"))
    pinned = pinned["models"]["B"]["spec"]["nodes"]["base"]
    assert pinned["params"]["revision"] == "abc123"

    # 出どころから読んだ重みで, 同じ答えになる
    fresh = write_pictures(tmp_path / "fresh", 3, 7)
    assert close(values_of(path, fresh), model,
                 picture_tensor(fresh, dataset))
    assert describe_bundle(path)["pretrained_warnings"] == []
