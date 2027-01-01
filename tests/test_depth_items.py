"""
深度のような数を書いた画像を, 学習のときと同じ値にしてモデルに渡すことのテスト
"""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from ml_eda import Data, export_dataset, load_data
from PIL import Image
from test_formulas import formula_spec, save_formula

from ml_inference import make_bundle, predict
from ml_inference.items import match_channels
from ml_inference.predict import ItemReader

# 画像の縦と横と, 学習に使う数
HIGH, WIDE, COUNT = 10, 12, 8

# 測れなかった所の印と, ミリをメートルに直す手順
MARK = 65535
METERS = {"op": "raw_values", "scale": 0.001, "missing": MARK}
RAW = {"op": "raw_values"}
SMALL = {"op": "resize", "width": 6, "height": 5}


def write_depths(folder: Path, tail: str, count: int = COUNT) -> list[str]:
    """
    深度の画像を置く関数

    Parameters
    ----------
    folder: Path
        置くフォルダ
    tail: str
        png (16 ビット. 測れなかった所は印) か tif (小数. 測れなかった所は数でない
        値と無限大)
    count: int = COUNT
        枚数

    Returns
    ----------
    places: list[str]
        ファイルの名前
    """
    folder.mkdir(parents=True)
    places = [f"{index:02}.{tail}" for index in range(count)]
    for index, place in enumerate(places):
        values = np.random.default_rng(index).integers(
            500, 9000, (HIGH, WIDE)
        ).astype(np.float64)
        values[2, :4], values[3, :4] = (
            (MARK, MARK) if tail == "png" else (np.nan, np.inf)
        )
        Image.fromarray(values.astype(
            np.uint16 if tail == "png" else np.float32
        )).save(folder / place)

    return places


def write_photos(folder: Path) -> list[str]:
    """
    色のある写真を置く関数

    Parameters
    ----------
    folder: Path
        置くフォルダ

    Returns
    ----------
    places: list[str]
        ファイルの名前
    """
    folder.mkdir(parents=True)
    places = [f"{index:02}.png" for index in range(COUNT)]
    for index, place in enumerate(places):
        Image.fromarray(np.random.default_rng(index).integers(
            0, 255, (HIGH, WIDE, 3), dtype=np.uint8
        )).save(folder / place)

    return places


def make(
    root: Path, data: Data, steps: list[dict[str, Any]], shape: list[int],
    formula: str = "one", more: Any = None
) -> tuple[Path, np.ndarray]:
    """
    入力をそのまま返す式の推論パッケージと, データセットに書き出した入力を返す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (dataset と bundle に書く)
    data: Data
        読んだデータ
    steps: list[dict[str, Any]]
        件のファイルにかける 1 件ごとの前処理
    shape: list[int]
        1 件の入力の形
    formula: str = "one"
        式
    more: Any = None
        足す入力データと, その入力データを使う式の入力 (materials と inputs)

    Returns
    ----------
    made: tuple[Path, np.ndarray]
        推論パッケージと, データセットの配列 (全ての分割を並べたもの)
    """
    more = more or {"materials": [], "inputs": {}}
    export_dataset(data, {
        "format_version": 1, "task": "none", "item_steps": steps,
        "split": {"method": "random", "valid": 0.25, "seed": 0},
        "materials": more["materials"],
    }, root / "dataset")
    spec = formula_spec(formula, [2, *shape], {
        "one": {"shape": [2, *shape], "dtype": "float32", "source": "x"},
        **more["inputs"],
    }, {})
    save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")
    kept = np.concatenate([
        np.asarray(np.load(root / "dataset" / f"{name}_items.npy"))
        for name in ("train", "valid")
    ])

    return root / "bundle", kept


def in_order(items: np.ndarray) -> np.ndarray:
    """
    件の並びの違いを除くために, 中身の順に並べる関数

    Parameters
    ----------
    items: np.ndarray
        (件, ...) の配列

    Returns
    ----------
    ordered: np.ndarray
        並べ替えた配列
    """
    flat = items.reshape(len(items), -1)
    ordered: np.ndarray = items[np.lexsort(flat.T)]

    return ordered


@pytest.mark.parametrize("tail, steps, shape, most", [
    ("png", [METERS], [1, HIGH, WIDE], (8, 9)),
    ("png", [RAW], [1, HIGH, WIDE], (9000, MARK)),
    ("tif", [RAW], [1, HIGH, WIDE], (8000, 9000)),
    ("tif", [{**RAW, "scale": 0.5}], [1, HIGH, WIDE], (4000, 4500)),
    ("png", [SMALL, METERS], [1, 5, 6], (8, 9)),
    ("tif", [RAW, SMALL], [1, 5, 6], (8000, 9000)),
    ("png", [SMALL], [1, 5, 6], (0, 1)),
    ("tif", [], [1, HIGH, WIDE], (0, 1)),
])
def test_depth_reaches_the_model_as_in_the_dataset(
    tmp_path: Path, tail: str, steps: list[dict[str, Any]], shape: list[int],
    most: tuple[float, float]
) -> None:
    """
    学習に使った深度の画像をそのまま渡すと, モデルに入る値が, データセットに書き出した
    値と全て同じになる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    tail: str
        ファイルの種類
    steps: list[dict[str, Any]]
        1 件ごとの前処理
    shape: list[int]
        1 件の入力の形
    most: tuple[float, float]
        一番大きい値の範囲. 手順が無ければ 0 から 1 に縮めた画素で, 印を書いてい
        ない手順では印の 65535 も数として入る

    Returns
    ----------
    None
    """
    write_depths(tmp_path / "depths", tail)
    bundle, kept = make(
        tmp_path, load_data(tmp_path / "depths", loader="image_folder"),
        steps, shape
    )
    frame = predict(bundle, tmp_path / "depths")
    assert {*frame["status"]} == {"ok"}, frame.get("reason")
    given = np.stack([*frame["output"]])
    assert np.array_equal(in_order(given), in_order(kept))
    assert most[0] < given.max() <= most[1]


@pytest.mark.parametrize("tail", ["png", "tif"])
def test_depth_with_a_photo_beside(tmp_path: Path, tail: str) -> None:
    """
    深度を件のファイルにし, 写真を組の相手にした式でも, 深度が元の数のまま入る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    tail: str
        深度のファイルの種類

    Returns
    ----------
    None
    """
    pairs = tmp_path / "pairs"
    depths = write_depths(pairs / "深度", tail)
    photos = write_photos(pairs / "写真")
    pd.DataFrame({
        "file_name": [f"深度/{place}" for place in depths],
        "写真": [f"写真/{place}" for place in photos],
    }).to_csv(pairs / "metadata.csv", index=False)
    data = load_data(pairs, loader="image_folder")
    [record] = data.source["paired_files"]
    assert record["column"] == "写真"
    bundle, kept = make(
        tmp_path, data, [METERS], [1, HIGH, WIDE],
        "one + 0 * photo[:, 0:1]", {
            "materials": [{"name": record["name"], "kind": "image",
                           "column": "写真", "item_steps": []}],
            "inputs": {"photo": {
                "shape": [2, 3, HIGH, WIDE], "dtype": "float32",
                "source": record["name"],
            }},
        }
    )
    frame = predict(bundle, pairs)
    assert {*frame["status"]} == {"ok"}, frame.get("reason")
    assert np.array_equal(
        in_order(np.stack([*frame["output"]])), in_order(kept)
    )


def test_photo_is_still_refused(tmp_path: Path) -> None:
    """
    深度を元の数で学習した推論パッケージに, 色のある写真か 8 ビットの白黒を渡すと, 今ま
    でどおり理由を付けて飛ばす

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_depths(tmp_path / "depths", "png")
    bundle, _ = make(
        tmp_path, load_data(tmp_path / "depths", loader="image_folder"),
        [METERS], [1, HIGH, WIDE]
    )
    write_depths(tmp_path / "new", "png", count=1)
    color = np.random.default_rng(0).integers(
        0, 255, (HIGH, WIDE, 3), dtype=np.uint8
    )
    Image.fromarray(color).save(tmp_path / "new" / "color.png")
    Image.fromarray(color[:, :, 0]).save(tmp_path / "new" / "gray.png")
    frame = predict(bundle, tmp_path / "new").set_index("path")
    assert frame.loc["00.png", "status"] == "ok"
    for place in ("color.png", "gray.png"):
        assert frame.loc[place, "status"] == "skipped"
        assert "1 色の 16 ビットか浮動小数の画像だけ" in (
            frame.loc[place, "reason"]
        )


def test_depth_in_other_channels(tmp_path: Path) -> None:
    """
    カラーの写真で学習した推論パッケージに深度を渡したときと, バージョン 2 のデータセッ
    トの項目では, 今までどおり 0 から 255 に縮めた画素を使う

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_depths(tmp_path / "depths", "png", count=1)
    data = load_data(tmp_path / "depths", loader="image_folder")
    image, pixels = data.load_item(0), np.asarray(data.load_item(0))
    assert match_channels(image, 1) is image
    assert np.array_equal(
        match_channels(image, 3), np.stack([pixels] * 3, axis=2)
    )
    for channels in (1, 3):
        content = ItemReader(data, {"format_version": 2, "entries": {"x": {
            "kind": "image", "shape": [HIGH, WIDE, channels],
        }}}, "x")[0]
        assert content.dtype == np.uint8
        assert np.array_equal(content, np.stack([pixels] * channels, axis=2))
