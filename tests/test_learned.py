from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import flat_spec, save_weights
from ml_eda import export_dataset, load_data, load_dataset, load_recipe
from ml_eda.pipeline import ROW_COLUMN, SPLIT_COLUMN, apply_recipe

from ml_inference import make_bundle, predict
from ml_inference.learned import (
    LEARNED_FILE, LEARNED_FORMAT_VERSION, read_learned_columns
)

# 画像の読み書き (任意の依存. 無い環境では画像のテストを飛ばす)
Image = pytest.importorskip("PIL.Image")


def write_images(root: Path) -> None:
    """
    明るい画像と暗い画像をクラスのフォルダに書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ

    Returns
    ----------
    None
    """
    # 1 枚ずつ違う画素の画像
    rng = np.random.default_rng(0)
    for label, base in (("light", 200), ("dark", 50)):
        (root / label).mkdir(parents=True)
        for index in range(10):
            pixels = np.clip(
                base + rng.normal(0, 10, (8, 8, 3)), 0, 255
            ).astype(np.uint8)
            Image.fromarray(pixels).save(root / label / f"{index}.png")


def test_learned_items(tmp_path: Path) -> None:
    """
    画像の推論パッケージが, 学習用と検証用の分割の件を learned の列で
    知らせ, テスト用と新しい件は空にすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習用, 検証用, テスト用に分けた画像のデータセット
    write_images(tmp_path / "pets")
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [{"op": "normalize"}],
        "split": {"method": "stratified", "valid": 0.2, "test": 0.2,
                  "seed": 0},
    }
    export_dataset(load_data(tmp_path / "pets"), recipe, tmp_path / "ds")
    spec = flat_spec([3, 8, 8], 2)
    weights = save_weights(spec, tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", weights)
    assert (tmp_path / "bundle" / "dataset" / "learned.npz").is_file()

    # 元のフォルダと新しい画像を推論すると, 分割ごとの件の数だけ知らせる
    fresh = tmp_path / "pets" / "light" / "new.png"
    Image.fromarray(np.full((8, 8, 3), 210, np.uint8)).save(fresh)
    result = predict(tmp_path / "bundle", tmp_path / "pets")
    counts = load_dataset(tmp_path / "ds").info["splits"]
    learned = result["learned"].value_counts().to_dict()
    assert learned["train"] == counts["train"]["rows"]
    assert learned["valid"] == counts["valid"]["rows"]
    assert learned[""] == counts["test"]["rows"] + 1
    names = result["path"].map(lambda value: Path(value).name)
    assert result.loc[names == "new.png", "learned"].iloc[0] == ""

    # 予測は変えない
    assert (result["status"] == "ok").all()


def test_learned_texts(tmp_path: Path) -> None:
    """
    文の推論パッケージが, 学習に使った文を learned の列で知らせることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習用と検証用だけに分けた文のデータセット
    texts = ["good item", "bad item", "very good", "very bad"] * 5
    labels = ["g", "b", "g", "b"] * 5
    source = tmp_path / "reviews.csv"
    pd.DataFrame({"text": texts, "label": labels}).to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [],
        "item_steps": [{"op": "vocabulary", "unit": "word", "length": 4,
                        "max_tokens": 40}],
        "split": {"method": "random", "valid": 0.2, "test": 0.0, "seed": 0},
    }
    export_dataset(load_data(source, text_column="text"), recipe,
                   tmp_path / "ds")

    # 番号の並びを埋め込んで平らにし, 2 クラスを出すモデル
    spec = {
        "format_version": 1,
        "inputs": {"ids": {"shape": [2, 4], "dtype": "int64"}},
        "nodes": {
            "emb": {"unit": "nn.Embedding",
                    "params": {"num_embeddings": 64, "embedding_dim": 2},
                    "inputs": "ids"},
            "flat": {"unit": "nn.Flatten", "inputs": "emb"},
            "head": {"unit": "nn.Linear",
                     "params": {"in_features": 8, "out_features": 2},
                     "inputs": "flat"},
        },
        "outputs": {"logits": "head"},
    }
    weights = save_weights(spec, tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", weights)

    # 学習に使った文は分割の名前, 新しい文は空
    result = predict(
        tmp_path / "bundle", pd.DataFrame({"text": ["good item", "so so"]})
    )
    assert result["learned"].iloc[0] in ("train", "valid")
    assert result["learned"].iloc[1] == ""


def test_table_learned(
    tmp_path: Path, table_dataset: Path, table_csv: Path
) -> None:
    """
    表の推論パッケージは元の行の指紋を持ち, 学習用と検証用に入った行を
    learned の列で知らせ, 比べる列の無いデータでは列を足さないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    table_dataset: Path
        表のデータセット
    table_csv: Path
        元の表

    Returns
    ----------
    None
    """
    # 表の推論パッケージを作る (比べる列は目的変数を除いた元の列)
    info = load_dataset(table_dataset).info
    spec = flat_spec([len(info["features"])], len(info["classes"]))
    weights = save_weights(spec, tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, table_dataset, weights)
    stored = tmp_path / "bundle" / "dataset" / "learned.npz"
    with np.load(stored, allow_pickle=False) as found:
        assert list(found["columns"]) == ["id", "a", "b", "color"]

    # 元の表を推論すると, 行ごとに入った分割の名前 (テスト用は空)
    data = load_data(table_csv)
    result_split, _ = apply_recipe(
        data, load_recipe(table_dataset / "recipe.yaml")
    )
    expected = [""] * len(data.frame)
    for row, split in zip(result_split[ROW_COLUMN],
                          result_split[SPLIT_COLUMN]):
        expected[int(row)] = split if split in ("train", "valid") else ""
    result = predict(tmp_path / "bundle", table_csv)
    assert result["learned"].tolist() == expected
    assert set(expected) == {"train", "valid", ""}

    # 目的変数の無いデータでも比べる. 値を 1 つ直した行は学習に使って
    # いない行になる
    frame = pd.read_csv(table_csv).drop(columns=["label"])
    frame.loc[0, "id"] = 1000
    plain = tmp_path / "plain.csv"
    frame.to_csv(plain, index=False)
    result = predict(tmp_path / "bundle", plain)
    assert result["learned"].tolist() == [""] + expected[1:]

    # 比べる列 (id) の無いデータは比べず, 列を足さない
    short = tmp_path / "short.csv"
    frame.drop(columns=["id"]).to_csv(short, index=False)
    result = predict(tmp_path / "bundle", short)
    assert "learned" not in result.columns


def test_table_learned_needs_dataset_file(
    tmp_path: Path, table_dataset: Path, table_csv: Path
) -> None:
    """
    指紋を持たないデータセット (前に書き出したものなど) と, 形の違う
    指紋のファイルからは, 推論パッケージに指紋を写さないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    table_dataset: Path
        表のデータセット
    table_csv: Path
        元の表

    Returns
    ----------
    None
    """
    info = load_dataset(table_dataset).info
    spec = flat_spec([len(info["features"])], len(info["classes"]))
    weights = save_weights(spec, tmp_path / "w.pt")

    # 比べる列の無い指紋のファイルは写さない
    stored = table_dataset / "learned.npz"
    np.savez(stored, train=np.array([b"x" * 16], dtype="S16"))
    make_bundle(tmp_path / "odd", spec, table_dataset, weights)
    assert not (tmp_path / "odd" / "dataset" / "learned.npz").exists()

    # 指紋の無いデータセットは, learned の列を足さない
    stored.unlink()
    make_bundle(tmp_path / "bundle", spec, table_dataset, weights)
    assert not (tmp_path / "bundle" / "dataset" / "learned.npz").exists()
    result = predict(tmp_path / "bundle", table_csv)
    assert "learned" not in result.columns


def test_table_learned_needs_distinct_rows(tmp_path: Path) -> None:
    """
    ID の列が無く値の種類が少ない表は, 指紋で行を見分けられないので,
    learned の列を足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 性別, 等級, 年齢の 3 列の表
    rng = np.random.default_rng(0)
    count = 400
    source = tmp_path / "few.csv"
    pd.DataFrame({
        "sex": rng.choice([0, 1], size=count),
        "grade": rng.choice([1, 2, 3], size=count),
        "age": rng.integers(1, 30, size=count),
        "label": rng.choice(["犬", "猫"], size=count),
    }).to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [], "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(load_data(source), recipe, tmp_path / "dataset")
    info = load_dataset(tmp_path / "dataset").info
    spec = flat_spec([len(info["features"])], len(info["classes"]))
    weights = save_weights(spec, tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "dataset", weights)
    assert (tmp_path / "bundle" / "dataset" / "learned.npz").exists()
    result = predict(tmp_path / "bundle", source)
    assert "learned" not in result.columns


def test_read_learned_columns_checks_version(tmp_path: Path) -> None:
    """
    推論パッケージを作った後に指紋の作り方が変わったときは, 比べる列を
    返さない (全ての行を黙って学習に使っていないとしない) ことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 知っている版なら比べる列を返し, 知らない版なら返さない
    for version, expected in ((LEARNED_FORMAT_VERSION, ["a"]), (99, None)):
        np.savez(
            tmp_path / LEARNED_FILE, columns=np.array(["a"]),
            format_version=np.array(version), rows=np.array(10),
            unique=np.array(10),
            digests=np.array([b"0" * 16] * 10, dtype="S16"),
        )
        assert read_learned_columns(tmp_path) == expected
