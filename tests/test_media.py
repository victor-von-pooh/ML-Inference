from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import (
    SUBMISSIONS, add_submission, flat_spec, save_weights
)
from ml_eda import export_dataset, load_data, load_dataset
from ml_modelcontrol import build_model

from ml_inference import load_bundle, make_bundle, predict

# 画像の読み書き (任意の依存. 無い環境では画像のテストを飛ばす)
Image = pytest.importorskip("PIL.Image")


def image_bundle(tmp_path: Path) -> tuple[dict, Path]:
    """
    明るい画像と暗い画像を分ける, 画像の推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ (推論パッケージは bundle, データセットは ds)

    Returns
    ----------
    made: tuple[dict, Path]
        モデルの定義と重み
    """
    # 明るい画像と暗い画像 (大きさは 2 通り)
    rng = np.random.default_rng(0)
    for label, base in (("light", 200), ("dark", 50)):
        (tmp_path / "pets" / label).mkdir(parents=True)
        for index in range(6):
            size = (12, 10) if index == 0 else (8, 8)
            pixels = np.clip(
                base + rng.normal(0, 10, (*size[::-1], 3)), 0, 255
            ).astype(np.uint8)
            Image.fromarray(pixels).save(
                tmp_path / "pets" / label / f"{index}.png"
            )
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [{"op": "resize", "width": 8, "height": 8},
                       {"op": "normalize"}],
        "split": {"method": "stratified", "valid": 0.34, "seed": 0},
    }
    export_dataset(load_data(tmp_path / "pets"), recipe, tmp_path / "ds")
    spec = flat_spec([3, 8, 8], 2)
    weights = save_weights(spec, tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", weights)
    made = (spec, weights)

    return made


def test_images(tmp_path: Path) -> None:
    """
    画像の推論パッケージで, クラスのフォルダの無い新しい画像のディレクトリを推論
    できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # クラスのフォルダの無い新しい画像 (大きさの違うものと読めないもの)
    spec, weights = image_bundle(tmp_path)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    Image.fromarray(np.full((8, 8, 3), 210, np.uint8)).save(fresh / "a.png")
    Image.fromarray(np.full((20, 16, 3), 40, np.uint8)).save(fresh / "b.png")
    (fresh / "c.png").write_bytes(b"not an image")
    result = predict(tmp_path / "bundle", fresh)
    names = result["path"].map(lambda value: Path(value).name)
    assert list(result["status"]) == ["ok", "ok", "skipped"]
    assert names.iloc[2] == "c.png" and "読めません" in result["reason"][2]
    ok = result[result["status"] == "ok"]
    assert np.allclose(ok[["p:dark", "p:light"]].sum(axis=1), 1.0)

    # 手で前処理してモデルに通した確率と同じ
    dataset = load_dataset(tmp_path / "ds")
    image = np.asarray(Image.open(fresh / "a.png").convert("RGB"))
    x = torch.from_numpy(dataset.transform_item(image)[None])
    model = build_model(spec)
    model.load_state_dict(torch.load(weights))
    with torch.no_grad():
        expected = model(x).softmax(dim=1)[0].numpy()
    got = ok.loc[names == "a.png", ["p:dark", "p:light"]].to_numpy()[0]
    assert np.allclose(got, expected, atol=1e-5)


@pytest.mark.parametrize("table", SUBMISSIONS)
def test_images_ignore_folder_table(tmp_path: Path, table: str) -> None:
    """
    画像のディレクトリに置いた表をラベルに使わず, 2 段下の画像も含めて全て
    の画像を推論することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    table: str
        置く提出の見本の表の種類

    Returns
    ----------
    None
    """
    # 直下の 2 枚と 2 段下の 1 枚と, 提出の見本の表
    image_bundle(tmp_path)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    Image.fromarray(np.full((8, 8, 3), 210, np.uint8)).save(fresh / "a.png")
    Image.fromarray(np.full((8, 8, 3), 40, np.uint8)).save(fresh / "b.png")
    deep = add_submission(fresh, table)

    # 表に無い画像も落ちず, 2 段下の画像は同じ中身の画像と同じ予測
    rows = predict(tmp_path / "bundle", fresh).set_index("path")
    assert sorted(rows.index) == ["a.png", "b.png", deep]
    assert set(rows["status"]) == {"ok"}
    assert rows.loc[deep, "prediction"] == rows.loc["a.png", "prediction"]


def test_images_ignore_folder_table_without_loader(tmp_path: Path) -> None:
    """
    データセットの記録に読み込みの名前が無くても, 画像のディレクトリに
    置いた表をラベルに使わずに推論することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 読み込みの名前を外した推論パッケージ
    image_bundle(tmp_path)
    bundle = load_bundle(tmp_path / "bundle")
    bundle.dataset.info["source"].pop("loader")

    # 直下の 2 枚と 2 段下の 1 枚と, 一部の画像にだけ当たる表
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    Image.fromarray(np.full((8, 8, 3), 210, np.uint8)).save(fresh / "a.png")
    Image.fromarray(np.full((8, 8, 3), 40, np.uint8)).save(fresh / "b.png")
    deep = add_submission(fresh, "partial")

    # 表に無い画像も落ちない
    rows = predict(bundle, fresh).set_index("path")
    assert sorted(rows.index) == ["a.png", "b.png", deep]
    assert set(rows["status"]) == {"ok"}


@pytest.mark.parametrize("trained", ["L", "RGB"])
def test_image_channels(tmp_path: Path, trained: str) -> None:
    """
    中身の手順のある画像の推論パッケージで, 学習とチャンネル数の違う画像
    (カラー, 灰色, 透明度のある PNG, パレットの PNG, JPEG) を学習の
    チャンネル数にそろえて推論することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    trained: str
        学習の画像のモード (L は 1 チャンネル, RGB は 3 チャンネル)

    Returns
    ----------
    None
    """
    # 学習の画像は全て同じモード (手順にチャンネル数をそろえるものは無い)
    rng = np.random.default_rng(0)
    for label, base in (("light", 200), ("dark", 50)):
        (tmp_path / "shapes" / label).mkdir(parents=True)
        for index in range(6):
            pixels = np.clip(
                base + rng.normal(0, 10, (8, 8, 3)), 0, 255
            ).astype(np.uint8)
            Image.fromarray(pixels).convert(trained).save(
                tmp_path / "shapes" / label / f"{index}.png"
            )
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [{"op": "resize", "width": 8, "height": 8},
                       {"op": "normalize"}],
        "split": {"method": "stratified", "valid": 0.34, "seed": 0},
    }
    export_dataset(load_data(tmp_path / "shapes"), recipe, tmp_path / "ds")
    channels = 1 if trained == "L" else 3
    spec = flat_spec([channels, 8, 8], 2)
    weights = save_weights(spec, tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", weights)

    # 学習と違うモードの画像 (JPEG はスマホの写真のように大きさも違う)
    color = np.zeros((8, 8, 3), np.uint8)
    color[:, :, 0], color[:, :, 1], color[:, :, 2] = 250, 120, 30
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    image = Image.fromarray(color)
    image.save(fresh / "a_rgb.png")
    image.convert("RGBA").save(fresh / "b_rgba.png")
    image.convert("P").save(fresh / "c_palette.png")
    image.convert("L").save(fresh / "d_gray.png")
    image.convert("LA").save(fresh / "e_gray_alpha.png")
    image.resize((32, 24)).save(fresh / "f_photo.jpg")
    result = predict(tmp_path / "bundle", fresh)
    assert list(result["status"]) == ["ok"] * 6, list(result["reason"])

    # 学習と同じモードにしてから手で前処理した確率と同じ
    dataset = load_dataset(tmp_path / "ds")
    model = build_model(spec)
    model.load_state_dict(torch.load(weights))
    names = result["path"].map(lambda value: Path(value).name)
    for name in ("a_rgb.png", "b_rgba.png", "d_gray.png"):
        source = Image.open(fresh / name)
        if trained == "L":
            gray = np.asarray(source.convert("RGB"), np.float32) @ np.array(
                [0.299, 0.587, 0.114], np.float32
            )
            pixels = np.clip(np.round(gray), 0, 255).astype(np.uint8)
        else:
            pixels = np.asarray(source.convert("RGB"))
        x = torch.from_numpy(dataset.transform_item(pixels)[None])
        with torch.no_grad():
            expected = model(x).softmax(dim=1)[0].numpy()
        got = result.loc[names == name, ["p:dark", "p:light"]].to_numpy()[0]
        assert np.allclose(got, expected, atol=1e-5)


def test_pointclouds(tmp_path: Path) -> None:
    """
    点群の推論パッケージで, 点の数の違う新しい点群を推論できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 平らな点群と丸い点群
    rng = np.random.default_rng(1)

    def cloud(kind: str, count: int) -> np.ndarray:
        """
        平らか丸い点群を作る関数

        Parameters
        ----------
        kind: str
            flat か ball
        count: int
            点の数

        Returns
        ----------
        points: np.ndarray
            (点の数, 3) の座標
        """
        # 平らは z が 0, 丸いは球の上
        points = rng.normal(size=(count, 3))
        if kind == "flat":
            points[:, 2] = 0
        else:
            points /= np.linalg.norm(points, axis=1, keepdims=True)

        return points

    for kind in ("flat", "ball"):
        (tmp_path / "shapes" / kind).mkdir(parents=True)
        for index in range(6):
            np.savetxt(tmp_path / "shapes" / kind / f"{index}.xyz",
                       cloud(kind, 40 + index))
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [{"op": "sample_points", "points": 32},
                       {"op": "normalize_cloud"}],
        "split": {"method": "stratified", "valid": 0.34, "seed": 0},
    }
    export_dataset(load_data(tmp_path / "shapes"), recipe, tmp_path / "ds")
    spec = flat_spec([32, 3], 2)
    weights = save_weights(spec, tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", weights)

    # 点の数の違う新しい点群のディレクトリ
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    np.savetxt(fresh / "a.xyz", cloud("flat", 100))
    np.savetxt(fresh / "b.xyz", cloud("ball", 10))
    result = predict(tmp_path / "bundle", fresh)
    assert list(result["status"]) == ["ok", "ok"]
    assert set(result["prediction"]) <= {"flat", "ball"}

    # 写真を渡すと, 要る種類を伝えて止まる
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (8, 8)).save(photos / "a.png")
    for given in (photos, photos / "a.png"):
        with pytest.raises(ValueError, match="^この推論パッケージが使うのは点群です"):
            predict(tmp_path / "bundle", given)
