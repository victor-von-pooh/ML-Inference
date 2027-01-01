import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import flat_spec, save_weights
from ml_eda import export_dataset, load_data, load_dataset, model_inputs
from ml_modelcontrol import build_model
from torch import nn, optim

from ml_inference import (
    describe_bundle, explain, load_bundle, make_bundle, measure_bundle,
    predict, set_aside_rows
)

# 画像の読み書き (任意の依存. 無い環境ではこのファイルのテストを飛ばす)
Image = pytest.importorskip("PIL.Image")

# 件数, 文の長さ, 画像と文の手順
COUNT = 40
LENGTH = 5
PHOTO_STEPS = [{"op": "resize", "width": 8, "height": 8}, {"op": "normalize"}]
TEXT_STEPS = [{"op": "vocabulary", "length": LENGTH}]

# 足す入力データ
COLUMNS = {"name": "columns", "kind": "table", "columns": ["price"]}
TEXT = {"name": "text", "kind": "text", "column": "description",
        "item_steps": TEXT_STEPS}
PHOTO = {"name": "photo", "kind": "image", "column": "photo",
         "item_steps": PHOTO_STEPS}

# 入力データの組ごとの, 先頭の入力データの種類, 足す入力データ, モデルの入力ごとの出どころ
CASES = {
    "photo_columns": ("image", [COLUMNS], {
        "x": {"source": "items"}, "columns": {"source": "features"}
    }),
    "photo_text": ("image", [TEXT], {
        "x": {"source": "items"},
        "text": {"source": "items", "material": "text"}
    }),
    "text_columns": ("text", [COLUMNS], {
        "x": {"source": "items"}, "columns": {"source": "features"}
    }),
    "table_photo": ("table", [PHOTO], {
        "x": {"source": "features"},
        "photo": {"source": "items", "material": "photo"}
    }),
    "photo_columns_text": ("image", [COLUMNS, TEXT], {
        "x": {"source": "items"}, "columns": {"source": "features"},
        "text": {"source": "items", "material": "text"}
    }),
}


def write_goods(root: Path) -> Path:
    """
    商品の写真と, 説明文, 値段, 売れたか, 売れた数の表を持つフォルダを作る
    関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    folder: Path
        画像と metadata.csv (写真の場所は file_name と photo) のフォルダ
    """
    # 明るさと値段の片方だけが高い商品が売れる
    folder = root / "goods"
    folder.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for index in range(COUNT):
        bright, high = index % 2, index // 2 % 2
        name = f"item_{index:02d}.png"
        pixels = rng.integers(0, 80, size=(10, 12, 3)) + 150 * bright
        Image.fromarray(pixels.astype(np.uint8)).save(folder / name)
        rows.append({
            "file_name": name, "photo": name,
            "description": f"{['old', 'new'][high]} item number {index}",
            "price": round(float(rng.uniform(0, 100)) + 500 * high, 3),
            "sold": ["no", "yes"][bright ^ high],
            "amount": 10.0 * bright + 5.0 * high + float(rng.uniform(0, 1)),
        })
    pd.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)

    return folder


def read_goods(folder: Path, kind: str) -> Any:
    """
    商品のデータを, 先頭の入力データの種類に合わせて読む関数

    Parameters
    ----------
    folder: Path
        write_goods のフォルダ
    kind: str
        image, text, table のどれか

    Returns
    ----------
    data: Any
        読み込んだデータ
    """
    # 画像はフォルダごと, 文と表は表のファイル
    if kind == "image":
        data = load_data(folder, loader="image_folder")
    elif kind == "text":
        data = load_data(folder / "metadata.csv", text_column="description")
    else:
        data = load_data(folder / "metadata.csv")

    return data


def export_goods(
    root: Path, folder: Path, kind: str, materials: Optional[list],
    target: str = "sold"
) -> Path:
    """
    商品のデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        書き出す場所
    folder: Path
        write_goods のフォルダ
    kind: str
        先頭の入力データの種類
    materials: Optional[list]
        足す入力データ (None は入力データが 1 つ)
    target: str = "sold"
        目的の列 (sold は分類, amount は回帰)

    Returns
    ----------
    directory: Path
        データセットのディレクトリ
    """
    # 値段は標準化し, 売れた数も標準化した値で学習する. 画像のフォルダの表の
    # 値は文字で読まれるので, 先に数にする
    numbers = ["price"] + [target] * (target == "amount")
    steps = [{"op": "cast", "columns": numbers, "to": "float"},
             {"op": "standardize", "columns": numbers}]
    if kind == "table":
        others = {"file_name", "photo", "description", "sold", "amount"}
        steps.append({"op": "drop_columns",
                      "columns": sorted(others - {target})})
    recipe = {
        "target": target, "steps": steps,
        "task": "classification" if target == "sold" else "regression",
        "item_steps": {"image": PHOTO_STEPS, "text": TEXT_STEPS,
                       "table": []}[kind],
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0},
    }
    if materials is not None:
        recipe["materials"] = materials
    directory = root / "set"
    export_dataset(read_goods(folder, kind), recipe, directory)

    return directory


def joined_spec(dataset: Path, outputs: int) -> dict:
    """
    入力データごとの枝をつないで答えるモデルの定義を返す関数

    Parameters
    ----------
    dataset: Path
        入力データを 2 つ以上持つデータセット
    outputs: int
        出力の幅

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義 (入力の名前は入力データの名前)
    """
    # 画像は平らに, 文は埋め込みの平均に, 表の列はそのまま
    inputs: dict = {}
    nodes: dict = {}
    ends = []
    width = 0
    for item in model_inputs(dataset)["inputs"]:
        name, shape = item["name"], [2, *item["shape"][1:]]
        inputs[name] = {"shape": shape, "dtype": item["dtype"]}
        if len(shape) == 4:
            nodes[f"{name}_flat"] = {"unit": "nn.Flatten", "inputs": name}
            ends.append(f"{name}_flat")
            width += int(np.prod(shape[1:]))
        elif item["dtype"] == "int64":
            nodes[f"{name}_words"] = {
                "unit": "nn.Embedding", "inputs": name,
                "params": {"num_embeddings": 64, "embedding_dim": 4}
            }
            nodes[f"{name}_mean"] = {
                "unit": "op.Mean", "inputs": f"{name}_words",
                "params": {"dim": 1}
            }
            ends.append(f"{name}_mean")
            width += 4
        else:
            ends.append(name)
            width += shape[1]
    nodes["join"] = {"unit": "op.Concat", "params": {"dim": 1},
                     "inputs": {"xs": ends}}
    nodes["hidden"] = {"unit": "nn.Linear", "inputs": "join",
                       "params": {"in_features": width, "out_features": 8}}
    nodes["active"] = {"unit": "nn.ReLU", "inputs": "hidden"}
    nodes["head"] = {"unit": "nn.Linear", "inputs": "active",
                     "params": {"in_features": 8, "out_features": outputs}}
    spec = {"format_version": 1, "name": "goods", "inputs": inputs,
            "nodes": nodes, "outputs": {"logits": "head"}}

    return spec


def named_inputs(dataset: Any, split: str) -> dict:
    """
    分割の入力データを, モデルに名前で渡す形にする関数

    Parameters
    ----------
    dataset: Any
        データセット
    split: str
        分割の名前

    Returns
    ----------
    inputs: dict
        入力データの名前からテンソル
    """
    # 入力データの順は dataset.yaml の materials の順
    names = [item["name"] for item in dataset.info["materials"]]
    x, _ = dataset.tensors(split)
    inputs = dict(zip(names, x))

    return inputs


def fit(spec: dict, directory: Path, path: Path) -> nn.Module:
    """
    学習用の分割で少しだけ学習し, 重みを保存する関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    directory: Path
        データセット
    path: Path
        重みの保存先

    Returns
    ----------
    model: nn.Module
        学習したモデル (推論の状態)
    """
    # 学習用の分割の全件で 60 回更新
    dataset = load_dataset(directory)
    inputs = named_inputs(dataset, "train")
    _, y = dataset.tensors("train")
    regression = dataset.info["task"] == "regression"
    criterion = nn.MSELoss() if regression else nn.CrossEntropyLoss()
    model = build_model(spec, seed=0)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(60):
        output = model(**inputs)
        loss = criterion(output.squeeze(1) if regression else output, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 2
    torch.save(model.state_dict(), path)

    return model.eval()


def make_goods(
    root: Path, case: str, target: str = "sold"
) -> tuple[Path, Path, nn.Module]:
    """
    入力データの組のモデルを学習し, 推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        書き出す場所
    case: str
        入力データの組の名前 (CASES)
    target: str = "sold"
        目的の列

    Returns
    ----------
    made: tuple[Path, Path, nn.Module]
        元のデータのフォルダ, 推論パッケージ, 学習したモデル
    """
    # データセット, 学習, 推論パッケージの順
    kind, materials, _ = CASES[case]
    folder = write_goods(root)
    directory = export_goods(root, folder, kind, materials, target)
    spec = joined_spec(directory, 2 if target == "sold" else 1)
    model = fit(spec, directory, root / "weights.pt")
    make_bundle(root / "bundle", spec, directory, root / "weights.pt")

    return folder, root / "bundle", model


def few_goods(root: Path, folder: Path, frame: pd.DataFrame) -> Path:
    """
    表の行の写真だけを持つ, 推論に渡すフォルダを作る関数

    Parameters
    ----------
    root: Path
        書き出す場所
    folder: Path
        write_goods のフォルダ
    frame: pd.DataFrame
        書く表

    Returns
    ----------
    few: Path
        写真と metadata.csv のフォルダ
    """
    # 写真を写し, 表を書く
    few = root / "few"
    few.mkdir(exist_ok=True)
    for name in frame["file_name"]:
        shutil.copy(folder / name, few / name)
    frame.to_csv(few / "metadata.csv", index=False)

    return few


@pytest.mark.parametrize("target", ["sold", "amount"])
@pytest.mark.parametrize("case", list(CASES))
def test_same_as_training(tmp_path: Path, case: str, target: str) -> None:
    """
    元のデータから読み直した予測が, 学習のコードの中の予測と 1 件ずつ
    一致することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        入力データの組の名前
    target: str
        目的の列 (sold は分類, amount は回帰)

    Returns
    ----------
    None
    """
    folder, path, model = make_goods(tmp_path, case, target)
    kind, _, inputs = CASES[case]
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    assert info["format_version"] == 24
    assert info["inputs"] == inputs
    assert info["check"] is not None

    # 元のデータから予測
    source = folder if kind == "image" else folder / "metadata.csv"
    result = predict(path, source)
    assert (result["status"] == "ok").all()

    # 学習のコードの中の予測. 値段は 1 件ずつ違うので, 値段で件を合わせる
    dataset = load_dataset(tmp_path / "set")
    values = next(step for step in dataset.recipe["steps"]
                  if step["op"] == "standardize")["state"]["values"]
    prices = pd.to_numeric(result["price"]).to_numpy()
    checked = 0
    for split, frame in dataset.frames.items():
        with torch.no_grad():
            output = model(**named_inputs(dataset, split))
        scaled = (prices - values["price"][0]) / values["price"][1]
        places = [int(np.argmin(np.abs(scaled - value)))
                  for value in frame["price"]]
        assert len(set(places)) == len(frame)
        rows = result.iloc[places]
        if target == "sold":
            inside = output.softmax(dim=1).numpy()
            outside = rows[["p:no", "p:yes"]].to_numpy()
        else:
            inside = output[:, 0].numpy() * values["amount"][1] + (
                values["amount"][0]
            )
            outside = rows["prediction"].to_numpy()
        assert np.allclose(inside, outside, atol=1e-4)
        checked += len(frame)
    assert checked == COUNT


def test_materials_described(tmp_path: Path) -> None:
    """
    推論パッケージの説明に, 推論するデータに要る入力データと列が入ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, path, _ = make_goods(tmp_path, "photo_columns_text")
    description = describe_bundle(path)
    assert description["materials"] == [
        {"name": "x", "kind": "image"},
        {"name": "columns", "kind": "table", "columns": ["price"]},
        {"name": "text", "kind": "text", "column": "description"},
    ]
    assert description["features"] == ["price"]


def test_single_material_unchanged(tmp_path: Path) -> None:
    """
    入力データが 1 つの推論パッケージは今までのバージョンのままで, 入力データの項目を
    持たないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    dataset = export_goods(tmp_path, folder, "image", None)
    spec = flat_spec([3, 8, 8], 2)
    make_bundle(tmp_path / "bundle", spec, dataset,
                save_weights(spec, tmp_path / "w.pt"))
    text = (tmp_path / "bundle" / "inference.yaml").read_text("utf-8")
    info = yaml.safe_load(text)
    assert info["format_version"] == 3
    assert info["inputs"] == {}
    assert "material" not in text
    assert "materials" not in describe_bundle(tmp_path / "bundle")

    # 要らない列が無くても予測できる
    frame = pd.read_csv(folder / "metadata.csv")[["file_name"]]
    result = predict(tmp_path / "bundle", few_goods(tmp_path, folder, frame))
    assert (result["status"] == "ok").all()


def test_materials_learned(tmp_path: Path) -> None:
    """
    学習に使った件は, 全ての入力データが同じときだけ示すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder, path, _ = make_goods(tmp_path, "photo_columns_text")
    result = predict(path, folder)
    rows = load_dataset(tmp_path / "set").info["splits"]
    counts = result["learned"].value_counts()
    assert counts["train"] == rows["train"]["rows"]
    assert counts["valid"] == rows["valid"]["rows"]
    assert counts[""] == rows["test"]["rows"]

    # 写真が同じでも, 値段か説明文が違えば学習に使っていない件
    names = result.loc[result["learned"] == "train", "photo"].head(3)
    frame = pd.read_csv(folder / "metadata.csv")
    frame = frame[frame["photo"].isin(names)].reset_index(drop=True)
    frame.loc[1, "price"] += 100
    frame.loc[2, "description"] = "new old item"
    result = predict(path, few_goods(tmp_path, folder, frame))
    assert list(result["learned"]) == ["train", "", ""]


def test_materials_missing(tmp_path: Path) -> None:
    """
    列が無いデータは列の名前を挙げて止まり, 値が使えない件だけは理由を
    付けて飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder, path, _ = make_goods(tmp_path, "photo_columns_text")
    bundle = load_bundle(path)
    frame = pd.read_csv(folder / "metadata.csv").head(4)
    for column in ("description", "price"):
        few = few_goods(tmp_path, folder, frame.drop(columns=column))
        with pytest.raises(ValueError, match=column):
            predict(bundle, few)

    # 説明文が空, 値段が空, 写真が壊れている件と, 使える件
    frame["price"] = frame["price"].astype(object)
    frame.loc[0, "description"] = ""
    frame.loc[1, "price"] = ""
    few = few_goods(tmp_path, folder, frame)
    (few / frame["file_name"][2]).write_bytes(b"not an image")
    result = predict(bundle, few)
    assert list(result["status"]) == ["skipped"] * 3 + ["ok"]
    assert "description" in result["reason"][0]
    assert "文が空です" in result["reason"][0]
    assert "price" in result["reason"][1]
    assert "中身を読めません" in result["reason"][2]


def test_added_photo_checked(tmp_path: Path) -> None:
    """
    表の行に足した写真が, 無い件, 形が学習と違う件, フォルダの外を指す件を
    理由を付けて飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 大きさをそろえない手順の写真
    folder = write_goods(tmp_path)
    photo = {**PHOTO, "item_steps": [{"op": "normalize"}]}
    dataset = export_goods(tmp_path, folder, "table", [photo])
    spec = joined_spec(dataset, 2)
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, save_weights(spec, tmp_path / "w.pt"))
    frame = pd.read_csv(folder / "metadata.csv").head(4)
    few = few_goods(tmp_path, folder, frame)
    Image.new("RGB", (12, 9)).save(few / "low.png")
    Image.new("RGB", (12, 10)).save(tmp_path / "outside.png")
    frame["photo"] = [frame["photo"][0], "none.png", "low.png",
                      "../outside.png"]
    frame.to_csv(few / "metadata.csv", index=False)
    result = predict(path, few / "metadata.csv")
    assert list(result["status"]) == ["ok"] + ["skipped"] * 3
    assert all("photo" in reason for reason in result["reason"][1:])
    assert "形が (3, 9, 12) で、学習の (3, 10, 12) と" in result["reason"][2]


def test_material_names_checked(tmp_path: Path) -> None:
    """
    定義の入力の名前が入力データの名前と違えば, 作る前に止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    kind, materials, _ = CASES["photo_columns"]
    folder = write_goods(tmp_path)
    dataset = export_goods(tmp_path, folder, kind, materials)
    spec = joined_spec(dataset, 2)
    spec["inputs"]["price"] = spec["inputs"].pop("columns")
    spec["nodes"]["join"]["inputs"]["xs"][1] = "price"
    weights = save_weights(spec, tmp_path / "w.pt")
    with pytest.raises(ValueError, match="x、columns とそろえて"):
        make_bundle(tmp_path / "bundle", spec, dataset, weights)
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize("changes, message", [
    ({"format_version": 3}, "バージョン 24 にしてください"),
    ({"inputs": {"x": {"source": "items"},
                 "text": {"source": "items", "material": "words"}}},
     "text のどれか"),
    ({"inputs": {"x": {"source": "items"},
                 "text": {"source": "features", "material": "text"}}},
     "source が items"),
    ({"format_version": 3, "inputs": {"x": {"source": "items"},
                                      "text": {"source": "items"}}},
     "入力データを 2 つ以上持つデータセット"),
])
def test_material_bundle_checked(
    tmp_path: Path, changes: dict, message: str
) -> None:
    """
    バージョンや入力が指す入力データがデータセットと合わない推論パッケージは読む前に
    止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    changes: dict
        inference.yaml の書き換える項目
    message: str
        エラーの文に含まれる言葉

    Returns
    ----------
    None
    """
    _, path, _ = make_goods(tmp_path, "photo_text")
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    (path / "inference.yaml").write_text(
        yaml.safe_dump(info | changes, allow_unicode=True), "utf-8"
    )
    with pytest.raises(ValueError, match=message):
        load_bundle(path)


def test_single_material_refuses_version(tmp_path: Path) -> None:
    """
    入力データが 1 つのデータセットの推論パッケージは, 入力データが 2 つ以上のバージョン
    では読めないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = export_goods(tmp_path, write_goods(tmp_path), "image", None)
    spec = flat_spec([3, 8, 8], 2)
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, save_weights(spec, tmp_path / "w.pt"))
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    (path / "inference.yaml").write_text(
        yaml.safe_dump(info | {"format_version": 24}), "utf-8"
    )
    with pytest.raises(ValueError, match="入力データが 1 つ"):
        load_bundle(path)


def test_split_refused(tmp_path: Path) -> None:
    """
    表に写真を足した推論パッケージは, 書き出したデータセットの分割を受け
    付けないことを確かめる関数 (分割の表には写真の配列が無いため)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, path, _ = make_goods(tmp_path, "table_photo")
    with pytest.raises(ValueError, match="バージョン 1 のデータ"):
        predict(path, {"dataset": str(tmp_path / "set"), "split": "test"})


def test_materials_explained(tmp_path: Path) -> None:
    """
    表に写真を足した推論パッケージの列の重要度で, 写真の列の効きも求めること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder, path, _ = make_goods(tmp_path, "table_photo")
    found = {item["column"]: item for item in explain(
        path, folder / "metadata.csv"
    )["columns"]}
    assert found["price"]["effect"] > 0
    assert found["photo"]["effect"] > 0
    assert found["description"]["effect"] == 0


def test_materials_set_aside(tmp_path: Path) -> None:
    """
    文に表の列を足した推論パッケージで, 学習に使っていない行だけを評価に
    取り分けられることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder, path, _ = make_goods(tmp_path, "text_columns")
    result = set_aside_rows(path, folder / "metadata.csv", tmp_path / "apart")
    predicted = predict(path, folder / "metadata.csv")
    evaluation = pd.read_csv(result["evaluation"]["path"])
    assert sorted(evaluation["file_name"]) == sorted(
        predicted.loc[predicted["learned"] == "", "file_name"]
    )
    assert len(evaluation) + result["rest"]["rows"] == COUNT


def test_photos_not_set_aside(tmp_path: Path) -> None:
    """
    表の列に書いた場所から写真も読む推論パッケージでは, 写真を読めなくなる
    ので, 評価の行を取り分けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder, path, _ = make_goods(tmp_path, "table_photo")
    result = set_aside_rows(path, folder / "metadata.csv", tmp_path / "apart")
    assert result["evaluation"] is None and "写真" in result["reason"]


@pytest.mark.parametrize("moved", ["folder", "absolute"])
def test_table_photo_learned_moved(tmp_path: Path, moved: str) -> None:
    """
    写真の場所の書き方を変えても, 学習に使った行を同じように示し, 評価の
    点数に混ぜないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    moved: str
        folder は写真を別の名前のフォルダに写し, absolute は絶対パスを書く

    Returns
    ----------
    None
    """
    folder, path, _ = make_goods(tmp_path, "table_photo")
    base = predict(path, folder / "metadata.csv")
    rows = load_dataset(tmp_path / "set").info["splits"]
    learned = rows["train"]["rows"] + rows["valid"]["rows"]
    assert (base["learned"] != "").sum() == learned

    frame = pd.read_csv(folder / "metadata.csv")
    other = tmp_path / "other"
    (other / "new").mkdir(parents=True)
    for name in frame["photo"]:
        shutil.copy(folder / name, other / "new" / name)
    prefix = "new" if moved == "folder" else str(other / "new")
    frame["photo"] = [f"{prefix}/{name}" for name in frame["photo"]]
    frame.to_csv(other / "metadata.csv", index=False)
    result = predict(path, other / "metadata.csv")
    assert list(result["learned"]) == list(base["learned"])
    measured = measure_bundle(path, other / "metadata.csv", "accuracy")
    assert measured["left_out"]["learned"] == learned
    assert len(measured["items"]) == COUNT - learned


def test_table_photo_learned_replaced(tmp_path: Path) -> None:
    """
    学習に使った行の写真を同じ名前のまま差し替えるか消すと, 学習に使った件
    と示さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder, path, _ = make_goods(tmp_path, "table_photo")
    base = predict(path, folder / "metadata.csv")
    first, second = np.flatnonzero(base["learned"] == "train")[:2]
    Image.new("RGB", (8, 8), (1, 2, 3)).save(folder / base["photo"][first])
    (folder / base["photo"][second]).unlink()
    result = predict(path, folder / "metadata.csv")
    assert list(result["learned"][[first, second]]) == ["", ""]
    assert list(result["status"][[first, second]]) == ["ok", "skipped"]
    assert result["reason"][second].endswith(
        "写真のパスは、表のファイルのあるフォルダから書いてください。"
    )


def test_table_photo_learned_by_rows(tmp_path: Path) -> None:
    """
    元の行の指紋を持つ推論パッケージは, その指紋のまま比べることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前に作った推論パッケージと同じく, ML-EDA の指紋を写す
    folder, path, _ = make_goods(tmp_path, "table_photo")
    base = predict(path, folder / "metadata.csv")
    shutil.copy(tmp_path / "set" / "learned.npz", path / "dataset")
    result = predict(path, folder / "metadata.csv")
    assert list(result["learned"]) == list(base["learned"])


def test_photo_places_without_file(tmp_path: Path) -> None:
    """
    表を DataFrame で渡すと, 絶対パスの写真は読め, 他の写真は直し方を伝える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder, path, _ = make_goods(tmp_path, "table_photo")
    frame = pd.read_csv(folder / "metadata.csv").head(3)
    result = predict(path, frame)
    assert list(result["status"]) == ["skipped"] * 3
    assert all(reason.endswith("表のファイルの場所を渡してください。")
               for reason in result["reason"])
    frame["photo"] = [str(folder / name) for name in frame["photo"]]
    result = predict(path, frame)
    assert list(result["status"]) == ["ok"] * 3


def test_unlisted_photo_reason(tmp_path: Path) -> None:
    """
    画像のフォルダで, 表に行が無い画像は行が無いと分かる理由にすることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder, path, _ = make_goods(tmp_path, "photo_columns_text")
    frame = pd.read_csv(folder / "metadata.csv").head(4)
    few = few_goods(tmp_path, folder, frame)
    frame.drop(index=2).to_csv(few / "metadata.csv", index=False)
    result = predict(path, few)
    assert list(result["status"]) == ["ok", "ok", "skipped", "ok"]
    assert result["reason"][2] == "表の metadata.csv にこの画像の行がありません。"
