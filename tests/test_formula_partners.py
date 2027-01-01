"""
組にした 2 つのファイル (2 台のカメラの写真, 写真と深度, 混ざった音と元の音, 写真と音,
写真と点群など) で学習し, 組の相手だけを使う式の推論パッケージのテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import save_weights
from ml_eda import Data, export_dataset, load_data, load_dataset
from PIL import Image
from test_audio import write_wave
from test_formulas import RESIZE, close, formula_spec, layer, save_formula
from test_materials import joined_spec

from ml_inference import (
    describe_bundle, infer, make_bundle, predict, read_result, write_result
)

# 学習に使う組の数と, 新しいファイルの数
COUNT, FRESH = 12, 3

# 組の置き方ごとの, ファイルの場所
PLACES = {"folder": "{side}/{index:02}{tail}",
          "name": "{index:02}_{side}{tail}",
          "inside": "{index:02}/{side}{tail}",
          "plain": "shot{index:02}{tail}"}

# 種類ごとの拡張子
TAILS = {"photo": ".png", "depth": ".png", "sound": ".wav", "grid": ".npy",
         "cloud": ".xyz"}

# 種類ごとの, フォルダを読む読み込みの名前と, 文の中の呼び方
LOADERS = {"photo": "image_folder", "sound": "audio_folder",
           "cloud": "pointcloud"}
WORDS = {"photo": "画像", "sound": "音声", "cloud": "点群"}

# 相手のファイルに添える数の入力データ
ANGLES = {"name": "columns", "kind": "table", "columns": ["角度"]}


def write_side(
    folder: Path, side: str, way: str = "folder", what: str = "photo",
    count: int = COUNT, seed: int = 0, first: int = 0
) -> list[str]:
    """
    組の片方のファイルを置く関数

    Parameters
    ----------
    folder: Path
        置くフォルダ
    side: str
        片方の名前
    way: str = "folder"
        置き方 (PLACES の名前)
    what: str = "photo"
        種類 (TAILS の名前)
    count: int = COUNT
        ファイルの数
    seed: int = 0
        乱数の種
    first: int = 0
        1 つ目の番号

    Returns
    ----------
    places: list[str]
        置いたファイルの, フォルダからの場所 (番号の順)
    """
    rng = np.random.default_rng(seed)
    places = [PLACES[way].format(side=side, index=index, tail=TAILS[what])
              for index in range(first, first + count)]
    for place in places:
        path = folder / place
        path.parent.mkdir(parents=True, exist_ok=True)
        if what == "photo":
            Image.fromarray(
                rng.integers(0, 255, (10, 12, 3), dtype=np.uint8)
            ).save(path)
        elif what == "depth":
            Image.fromarray(
                rng.integers(500, 9000, (10, 12), dtype=np.uint16)
            ).save(path)
        elif what == "sound":
            write_wave(path, rng.uniform(-0.5, 0.5, (64, 1)), 8000)
        elif what == "cloud":
            np.savetxt(path, rng.random((8, 3)))
        else:
            np.save(path, rng.random((8, 8), dtype=np.float32))

    return places


def partner_bundle(
    root: Path, data: Data, formula: str = "E(one)",
    added: Optional[dict] = None, names: tuple[str, ...] = ("one",),
    made: tuple[int, ...] = (2,)
) -> tuple[Path, torch.nn.Module]:
    """
    組にして読んだデータから, 式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (dataset と bundle に書く)
    data: Data
        読んだデータ
    formula: str = "E(one)"
        式. E と D は, 1 件を made の形にするモデル
    added: Optional[dict] = None
        足す入力データと入力 (materials と inputs)
    names: tuple[str, ...] = ("one",)
        式の入力の名前. 組の相手を, 読んだ順に割り当てる (先頭に main を書けば, 件の
        ファイルも使う)
    made: tuple[int, ...] = (2,)
        モデルが出す 1 件の形

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    added = {"materials": [], "inputs": {}, **(added or {})}
    records = [*(data.source.get("paired_files") or []),
               *(data.source.get("paired_arrays") or [])]
    picture = data.kind == "image"
    materials = [{
        "name": item["name"], "kind": item.get("kind", "array"),
        "column": item["column"], "item_steps": [
            *(item.get("steps") or []),
            *([RESIZE] if item.get("kind") == "image" else [])
        ]
    } for item in records]
    export_dataset(data, {
        "format_version": 1, "task": "none",
        "item_steps": [RESIZE] if picture else [],
        "steps": [{"op": "cast", "columns": item["columns"], "to": "float"}
                  for item in added["materials"]],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
        "materials": [*materials, *added["materials"]]
    }, root / "dataset")
    split = load_dataset(root / "dataset").info["splits"]["train"]
    sources = ["x"] * ("main" in names) + [item["name"] for item in materials]
    inputs = {name: {
        "shape": [2, *(split if source == "x" else split["materials"][
            source
        ])["shape"][1:]], "dtype": "float32", "source": source
    } for name, source in zip(names, sources)}
    models = {key: {"spec": layer(tuple(inputs[name]["shape"][1:]), made),
                    "inputs": [name]} for key, name in zip("ED", names)}
    spec = formula_spec(formula, [2, *made], {**inputs, **added["inputs"]},
                        models)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")

    return root / "bundle", model


def partner_values(bundle: Path, folder: Path, places: list) -> torch.Tensor:
    """
    相手のファイルを, 学習と同じ手順をかけた配列にする関数

    Parameters
    ----------
    bundle: Path
        推論パッケージ
    folder: Path
        ファイルを置いたフォルダ
    places: list
        ファイルの場所

    Returns
    ----------
    values: torch.Tensor
        (ファイルの数, 1 件の形)
    """
    made = load_dataset(bundle.parent / "dataset")
    [material] = describe_bundle(bundle)["materials"][:1]
    values = torch.from_numpy(np.stack([
        made.transform_material(material["name"], place,
                                {"root": str(folder)}) for place in places
    ]))

    return values


@pytest.mark.parametrize("way, fresh_way, kinds", [
    ("folder", "folder", ("photo", "photo")),
    ("folder", "plain", ("photo", "photo")),
    ("name", "name", ("photo", "photo")),
    ("inside", "inside", ("photo", "photo")),
    ("folder", "plain", ("photo", "depth")),
    ("folder", "folder", ("sound", "sound")),
    ("inside", "plain", ("sound", "sound")),
    ("folder", "plain", ("photo", "grid")),
    ("folder", "folder", ("photo", "sound")),
    ("folder", "plain", ("photo", "sound")),
    ("name", "name", ("photo", "sound")),
    ("inside", "inside", ("photo", "sound")),
    ("plain", "plain", ("photo", "sound")),
    ("folder", "folder", ("sound", "photo")),
    ("plain", "folder", ("sound", "photo")),
    ("folder", "folder", ("photo", "cloud")),
    ("folder", "plain", ("photo", "cloud")),
    ("name", "name", ("photo", "cloud")),
    ("inside", "inside", ("photo", "cloud")),
    ("plain", "plain", ("photo", "cloud")),
])
def test_only_partner_given(
    tmp_path: Path, way: str, fresh_way: str, kinds: tuple[str, str]
) -> None:
    """
    組の相手だけを使う式には, 相手のファイルだけを渡せる. 結果の行には, 渡したファイル
    の名前が付く

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        学習のときの, 組の置き方
    fresh_way: str
        新しいファイルの置き方
    kinds: tuple[str, str]
        件にする側と相手の, ファイルの種類

    Returns
    ----------
    None
    """
    pairs = tmp_path / "pairs"
    write_side(pairs, "before", way, kinds[0])
    write_side(pairs, "after", way, kinds[1], seed=1)
    options = {} if kinds[1] == "grid" else {"folders": "pair"}
    data = load_data(pairs, loader=(
        "audio_folder" if kinds[0] == "sound" else "image_folder"
    ), **options)
    bundle, model = partner_bundle(tmp_path, data)
    [needed] = describe_bundle(bundle)["materials"]
    assert needed["name"] != "x"

    fresh = tmp_path / "fresh"
    places = write_side(fresh, "after", fresh_way, kinds[1], FRESH, 5, 40)
    rows = predict(bundle, fresh)
    assert [*rows["path"]] == places
    assert set(rows["status"]) == {"ok"} and set(rows["learned"]) == {""}
    assert close(np.stack([*rows["output"]]), model,
                 partner_values(bundle, fresh, places))

    # 組のままのフォルダでも, 名前が付くのは使う側 (.npy の相手は, 読み込みが件にしな
    # いので, 写真の名前)
    trained = predict(bundle, pairs)
    side = "before" if kinds[1] == "grid" else "after"
    assert [*trained["path"]] == [
        PLACES[way].format(side=side, index=index, tail=TAILS[kinds[
            side == "after"
        ]]) for index in range(COUNT)
    ]
    assert set(trained["learned"]) == {"train", "valid"}
    if kinds[1] == "grid":
        return

    # 相手のファイル 1 つでも渡せる
    [row] = predict(bundle, fresh / places[1]).to_dict("records")
    assert row["status"] == "ok"
    assert np.allclose(row["output"], rows["output"][1], atol=1e-5)


def test_one_file_or_read_data(tmp_path: Path) -> None:
    """
    1 つのファイルでも, 先に読んだデータでも渡せる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pairs, fresh = tmp_path / "pairs", tmp_path / "fresh"
    write_side(pairs, "before")
    write_side(pairs, "after", seed=1)
    bundle, model = partner_bundle(tmp_path, load_data(pairs, folders="pair"))
    places = write_side(fresh, "", "plain", count=FRESH, seed=5)
    values = partner_values(bundle, fresh, places)
    [row] = predict(bundle, fresh / places[1]).to_dict("records")
    assert row["path"] == places[1]
    assert close(row["output"][None], model, values[1:2])
    rows = predict(bundle, load_data(fresh, loader="image_folder"))
    assert [*rows["path"]] == places
    assert close(np.stack([*rows["output"]]), model, values)


@pytest.mark.parametrize("way", ["folder", "name", "inside"])
def test_only_used_side_is_read(tmp_path: Path, way: str) -> None:
    """
    組にならないファイルが混ざっていても, 使う側のファイルだけを, 全て計算する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        組の置き方

    Returns
    ----------
    None
    """
    pairs, fresh = tmp_path / "pairs", tmp_path / "fresh"
    write_side(pairs, "before", way)
    write_side(pairs, "after", way, seed=1)
    bundle, model = partner_bundle(tmp_path, load_data(
        pairs, loader="image_folder", folders="pair"
    ))

    # 番号が 1 つも重ならない 2 つの側と, 相手が 2 つ多い 2 つの側
    for name, first in (("apart", 20), ("more", 2)):
        write_side(fresh / name, "before", way, count=4, seed=3)
        places = write_side(fresh / name, "after", way, count=4, seed=4,
                            first=first)
        rows = predict(bundle, fresh / name)
        assert [*rows["path"]] == places, name
        assert close(np.stack([*rows["output"]]), model,
                     partner_values(bundle, fresh / name, places)), name


def test_wrong_side_is_told(tmp_path: Path) -> None:
    """
    使わない側だけを渡すと, 止まって, どちらを渡すかを伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pairs, fresh = tmp_path / "pairs", tmp_path / "fresh"
    write_side(pairs, "before")
    write_side(pairs, "after", seed=1)
    data = load_data(pairs, folders="pair")
    bundle, _ = partner_bundle(tmp_path, data)
    places = write_side(fresh, "before", count=FRESH)
    for place in (fresh, fresh / "before", fresh / places[0]):
        with pytest.raises(ValueError, match=(
            "この式が使うのは「after」の画像です。渡した画像は、どれも「before」の"
            "ものです。「after」の画像を渡してください。"
        )):
            predict(bundle, place)


@pytest.mark.parametrize("way, kind, told", [
    ("folder", "photo",
     "この推論パッケージは、「before」と「after」の画像を組にして使います。フォルダ"
     "「before」と「after」を作り、組にする画像を同じ名前で入れて、2 つのフォルダを入"
     "れたフォルダを渡してください。"),
    ("name", "photo",
     "この推論パッケージは、「before」と「after」の画像を組にして使います。「before」と"
     "「after」の付いた名前にし、組にする画像の番号をそろえて (001_before、"
     "001_after など)、1 つのフォルダに入れて渡してください。"),
    ("inside", "sound",
     "この推論パッケージは、「before」と「after」の音声を組にして使います。件ごとのフォ"
     "ルダに、「before」と「after」という名前の音声を入れて、それらのフォルダを入れた"
     "フォルダを渡してください。"),
])
def test_half_of_pairs_is_told(
    tmp_path: Path, way: str, kind: str, told: str
) -> None:
    """
    両方を使う式に片方だけを渡すと, 止まって, 要る 2 つの名前と置き方を伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        組の置き方
    kind: str
        ファイルの種類
    told: str
        伝える文

    Returns
    ----------
    None
    """
    pairs = tmp_path / "pairs"
    for seed, side in enumerate(("before", "after")):
        write_side(pairs, side, way, kind, seed=seed)
    bundle, _ = partner_bundle(tmp_path, load_data(
        pairs, loader="audio_folder" if kind == "sound" else "image_folder",
        folders="pair"
    ), "E(main) + D(one)", names=("main", "one"))
    # 片方の側だけのフォルダ, 側の名前の無いフォルダ, 1 つのファイル
    for side, fresh_way in (("before", way), ("after", way), ("", "plain")):
        fresh = tmp_path / f"fresh{side}"
        places = write_side(fresh, side, fresh_way, kind, FRESH, 5, 40)
        for place in (fresh, fresh / places[0]):
            with pytest.raises(ValueError) as caught:
                predict(bundle, place)
            assert str(caught.value) == told, (side, place.name)

    # 組がそろえば計算する
    whole = tmp_path / "whole"
    for seed, side in enumerate(("before", "after"), 7):
        write_side(whole, side, way, kind, FRESH, seed)
    assert set(predict(bundle, whole)["status"]) == {"ok"}


@pytest.mark.parametrize("what", ["sound", "cloud"])
@pytest.mark.parametrize("way, told", [
    ("folder",
     "この推論パッケージは、「cam」の画像と「mic」の音声を組にして使います。フォルダ「ca"
     "m」に画像、「mic」に音声を入れ、組にするファイルを同じ名前にそろえて (001.png と "
     "001.wav など)、2 つのフォルダを入れたフォルダを渡してください。"),
    ("name",
     "この推論パッケージは、「cam」の画像と「mic」の音声を組にして使います。「cam」と「m"
     "ic」の付いた名前にし、組にするファイルの番号をそろえて (001_cam.png、001_mic.wa"
     "v など)、1 つのフォルダに入れて渡してください。"),
    ("inside",
     "この推論パッケージは、「cam」の画像と「mic」の音声を組にして使います。件ごとのフォ"
     "ルダに、「cam」という名前の画像と「mic」という名前の音声を入れて、それらのフォルダ"
     "を入れたフォルダを渡してください。"),
    ("plain",
     "この推論パッケージは、画像と音声を組にして使います。組にする画像と音声を同じ名前に"
     "して (001.png と 001.wav など)、1 つのフォルダに入れて渡してください。"),
    ("table",
     "この推論パッケージは、画像と音声を組にして使います。画像と音声を入れたフォルダの直"
     "下に表 metadata.csv を置き、列 file_name に画像の場所を、列「mic」に組になる音声"
     "の場所を書いて、そのフォルダを渡してください。"),
])
def test_half_of_mixed_pairs_is_told(
    tmp_path: Path, way: str, told: str, what: str
) -> None:
    """
    写真と音声か, 写真と点群の両方を使う式に片方だけを渡すと, 止まって, それぞれの種類と
    置き方を伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        組の置き方 (table は, 表の列に相手の場所を書く)
    told: str
        伝える文 (相手が音声のときのもの)
    what: str
        相手のファイルの種類

    Returns
    ----------
    None
    """
    if what == "cloud":
        told = told.replace("音声", "点群").replace(".wav", ".ply")
    pairs, place = tmp_path / "pairs", "folder" if way == "table" else way
    photos = write_side(pairs, "cam", place)
    others = write_side(pairs, "mic", place, what, seed=1)
    if way == "table":
        pd.DataFrame({"file_name": photos, "mic": others[::-1]}).to_csv(
            pairs / "metadata.csv", index=False
        )
    bundle, _ = partner_bundle(tmp_path, load_data(
        pairs, loader="image_folder", folders="pair"
    ), "E(main) + D(one)", names=("main", "one"))
    for side, kind in (("cam", "photo"), ("mic", what)):
        fresh = tmp_path / f"fresh_{side}"
        places = write_side(fresh, side, place, kind, FRESH, 5, 40)
        for given in (fresh, fresh / places[0]):
            with pytest.raises(ValueError) as caught:
                predict(bundle, given)
            assert str(caught.value) == told, given.name

    # 組がそろえば計算する. 相手の名前がどれも合わないと, 写真どうしは組にせずに伝える
    assert set(predict(bundle, pairs)["status"]) == {"ok"}
    for index, other in enumerate(others):
        (pairs / other).rename(pairs / f"rec{chr(97 + index)}{TAILS[what]}")
    with pytest.raises(ValueError) as caught:
        predict(bundle, pairs)
    assert str(caught.value) == told


@pytest.mark.parametrize("kinds", [
    ("photo", "sound"), ("sound", "photo"), ("photo", "cloud")
])
def test_wrong_kind_is_told(tmp_path: Path, kinds: tuple[str, str]) -> None:
    """
    写真を使う式に音声か点群を渡すか, その逆を渡すと, 要る種類を伝えて止まる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kinds: tuple[str, str]
        件にする側と相手の, ファイルの種類

    Returns
    ----------
    None
    """
    pairs = tmp_path / "pairs"
    for seed, kind in enumerate(kinds):
        write_side(pairs, kind, what=kind, seed=seed)
        write_side(tmp_path / f"only_{kind}", "", "plain", kind, FRESH, 5)
    data = load_data(pairs, loader=LOADERS[kinds[0]], folders="pair")
    for name, used, other in (("main", *kinds), ("one", *kinds[::-1])):
        (tmp_path / name).mkdir()
        bundle, _ = partner_bundle(tmp_path / name, data, f"E({name})",
                                   names=(name,))
        fresh = tmp_path / f"only_{other}"
        for given in (fresh, next(fresh.iterdir()),
                      load_data(fresh, loader=LOADERS[other])):
            with pytest.raises(ValueError, match=(
                f"^この推論パッケージが使うのは{WORDS[used]}です。渡したファイルは"
                f"{WORDS[other]}です。{WORDS[used]}を渡してください。$"
            )):
                predict(bundle, given)
        rows = predict(bundle, tmp_path / f"only_{used}")
        assert set(rows["status"]) == {"ok"}


@pytest.mark.parametrize("trained, side", [
    (("photo", "sound"), "mic"), (("photo", "depth"), "range"),
    (("photo", "cloud"), "scan")
])
def test_partner_kind_follows_training(
    tmp_path: Path, trained: tuple[str, str], side: str
) -> None:
    """
    写真, 深度, 音声, 点群を一緒に置いたフォルダを渡すと, 学習のときと同じ種類の相手を
    使う

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    trained: tuple[str, str]
        学習に使った組の, ファイルの種類
    side: str
        使う相手のフォルダの名前

    Returns
    ----------
    None
    """
    sides = {"photo": "cam", "depth": "range", "sound": "mic",
             "cloud": "scan"}
    pairs, fresh = tmp_path / "pairs", tmp_path / "fresh"
    for seed, kind in enumerate(trained):
        write_side(pairs, sides[kind], what=kind, seed=seed)
    bundle, _ = partner_bundle(tmp_path, load_data(
        pairs, loader="image_folder", folders="pair"
    ), "E(main) + D(one)", names=("main", "one"))
    places = {kind: write_side(fresh, name, what=kind, count=FRESH, seed=7)
              for kind, name in sides.items()}
    rows = predict(bundle, fresh)
    assert set(rows["status"]) == {"ok"}
    assert [*rows["path"]] == places["photo"]
    assert [*rows[side]] == places[trained[1]]


@pytest.mark.parametrize("form, shape", [
    ("point_cloud", (5, 3)), ("array", (3, 3)), ("array", (5, 2))
])
def test_clouds_made_from_photos(
    tmp_path: Path, form: str, shape: tuple[int, int]
) -> None:
    """
    写真と点群の組で学習し, 写真から作った点の集まりは, 点群の結果になる. 向きを表す行列
    (3 行 3 列) や, 平面の点の集まりは, 数値の配列のまま

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    form: str
        推論パッケージの出力の形
    shape: tuple[int, int]
        モデルが作る 1 件の形

    Returns
    ----------
    None
    """
    pairs, fresh = tmp_path / "pairs", tmp_path / "fresh"
    for seed, (side, what) in enumerate((("cam", "photo"), ("scan", "cloud"))):
        write_side(pairs, side, what=what, seed=seed)
    data = load_data(pairs, loader="image_folder", folders="pair")
    bundle, _ = partner_bundle(tmp_path, data, "E(main)", names=("main",),
                               made=shape)
    assert describe_bundle(bundle)["output"]["form"] == form

    # 写真だけを渡しても, 組のまま渡しても, 写真ごとに 1 つの結果になる
    places = write_side(fresh, "", "plain", count=FRESH, seed=7)
    result = infer(bundle, fresh)
    assert set(result["frame"]["status"]) == {"ok"}
    assert [*result["frame"]["path"]] == places
    assert {value.shape for value in result["frame"]["output"]} == {shape}
    assert set(predict(bundle, pairs)["status"]) == {"ok"}

    # 書き出した結果も, 同じ形と同じ値で読み戻せる
    root = write_result(result, tmp_path / "result")
    back = read_result(root)
    assert back["form"] == form
    for place, value in zip(back["frame"]["artifact"],
                            result["frame"]["output"]):
        assert np.allclose(np.load(root / place), value)


def test_half_of_pairs_for_a_model(tmp_path: Path) -> None:
    """
    2 つの画像を受け取るモデル (式でない推論パッケージ) に片方だけを渡しても, 要る 2 つ
    の名前と置き方を伝える. 読めるファイルが 1 つも無いときの文は変えない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pairs = tmp_path / "pairs"
    for seed, place in enumerate((
        "before/cup", "before/box", "after/cup", "after/box"
    )):
        write_side(pairs, place, seed=seed)
    data = load_data(pairs, loader="image_folder", folders="pair",
                     target="label")
    [record] = data.source["paired_files"]
    export_dataset(data, {
        "format_version": 1, "task": "classification", "target": "label",
        "item_steps": [RESIZE], "steps": [],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
        "materials": [{"name": record["name"], "kind": "image",
                       "column": record["column"], "item_steps": [RESIZE]}]
    }, tmp_path / "dataset")
    spec = joined_spec(tmp_path / "dataset", 2)
    bundle = tmp_path / "bundle"
    make_bundle(bundle, spec, tmp_path / "dataset",
                save_weights(spec, tmp_path / "w.pt"))

    fresh = tmp_path / "fresh"
    write_side(fresh, "after", count=FRESH, seed=5)
    with pytest.raises(ValueError, match=(
        "^この推論パッケージは、「before」と「after」の画像を組にして使います。フォルダ"
        "「before」と「after」を作り"
    )):
        predict(bundle, fresh)

    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="^empty を読めません"):
        predict(bundle, tmp_path / "empty")


def test_partners_of_three(tmp_path: Path) -> None:
    """
    3 つで 1 組のデータで, 件のファイルを使わない式には, 使う 2 つだけを渡せる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    sides = {name: tmp_path / name for name in ("sets", "fresh", "other")}
    for seed, name in enumerate(("image", "depth", "normal")):
        write_side(sides["sets"], name, seed=seed)
    data = load_data(sides["sets"], folders="pair")
    order = [item["place"] for item in data.source["paired_files"]]
    bundle, model = partner_bundle(tmp_path, data, "E(one) + D(two)",
                                   names=("one", "two"))
    assert sorted(order) == ["depth", "normal"]
    places = {name: write_side(sides["fresh"], name, count=FRESH, seed=seed)
              for seed, name in enumerate(order, 6)}
    rows = predict(bundle, sides["fresh"])
    made = load_dataset(bundle.parent / "dataset")
    values = [torch.from_numpy(np.stack([
        made.transform_material(name, place, {"root": str(sides["fresh"])})
        for place in places[name]
    ])) for name in order]
    assert set(rows["status"]) == {"ok"}
    assert close(np.stack([*rows["output"]]), model, *values)

    # 名前の違う 2 つでは, どちらがどの相手かが分からないので, 要る名前を伝える
    for name in ("depth", "heat"):
        write_side(sides["other"], name, count=FRESH)
    with pytest.raises(ValueError, match="「depth」と「normal」の画像を組"):
        predict(bundle, sides["other"])


@pytest.mark.parametrize("way", ["folder", "name", "inside"])
def test_names_stay_on_the_used_side(tmp_path: Path, way: str) -> None:
    """
    組のままのフォルダを渡すと, 使う側に余りがあっても無くても, 欠けがあっても, 件の名
    前は使う側のファイルになり, 番号の順に並ぶ

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        組の置き方

    Returns
    ----------
    None
    """
    pairs = tmp_path / "pairs"
    write_side(pairs, "before", way)
    write_side(pairs, "after", way, seed=1)
    bundle, model = partner_bundle(tmp_path, load_data(
        pairs, loader="image_folder", folders="pair"
    ))

    # 組がそろう場所, 使う側が 2 つ多い場所, 使う側が 2 つ欠けた場所
    for name, count, first in (("same", 4, 0), ("more", 6, 0), ("less", 2, 1)):
        folder = tmp_path / name
        write_side(folder, "before", way, count=4, seed=3)
        places = write_side(folder, "after", way, count=count, seed=4,
                            first=first)
        rows = predict(bundle, folder)
        assert [*rows["path"]] == places, name
        assert set(rows["status"]) == {"ok"}, name
        assert close(np.stack([*rows["output"]]), model,
                     partner_values(bundle, folder, places)), name


@pytest.mark.parametrize("what", ["photo", "sound", "cloud"])
def test_cells_follow_the_used_side(tmp_path: Path, what: str) -> None:
    """
    件の側のファイルだけを書いた表の値は, 同じ組の使う側の件に付く. 組の無い件では欠損
    のまま

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    what: str
        使う側の, ファイルの種類

    Returns
    ----------
    None
    """
    folders = [tmp_path / "pairs", tmp_path / "fresh"]
    for seed, (folder, count) in enumerate(zip(folders, (COUNT, FRESH))):
        before = write_side(folder, "before", count=count, seed=seed)
        places = write_side(folder, "after", what=what, count=count + seed,
                            seed=5)
        pd.DataFrame({
            "file_name": before[::-1], "番号": range(count)
        }).to_csv(folder / "metadata.csv", index=False)
    bundle, _ = partner_bundle(tmp_path, load_data(
        folders[0], loader="image_folder", folders="pair"
    ))
    rows = predict(bundle, folders[1])
    assert [*rows["path"]] == places
    assert [*rows["番号"][:FRESH]] == ["2", "1", "0"]
    assert rows["番号"].isna().tolist() == [False] * FRESH + [True]


def test_table_beside_partner(tmp_path: Path) -> None:
    """
    表の列に相手の場所を書いたデータで学習した式にも, 相手のファイルと, 使う列だけを渡
    せる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pairs, fresh = tmp_path / "pairs", tmp_path / "fresh"
    before = write_side(pairs, "a", "folder")
    after = write_side(pairs, "b", "folder", seed=1)
    angles = np.random.default_rng(2).uniform(0, 1, COUNT).round(3)
    pd.DataFrame({
        "file_name": before, "次の写真": after, "角度": angles, "番号": "007"
    }).to_csv(pairs / "metadata.csv", index=False)
    data = load_data(pairs, loader="image_folder", as_written=["番号"])
    bundle, model = partner_bundle(tmp_path, data, "E(one) * angle", {
        "materials": [ANGLES],
        "inputs": {"angle": {"shape": [2, 1], "dtype": "float32",
                             "source": "columns.角度"}},
    })
    places = write_side(fresh, "", "plain", count=FRESH, seed=5)
    pd.DataFrame({
        "file_name": places, "角度": angles[:FRESH]
    }).to_csv(fresh / "metadata.csv", index=False)
    rows = predict(bundle, fresh)
    assert [*rows["path"]] == places and set(rows["status"]) == {"ok"}
    given = torch.tensor(angles[:FRESH, None], dtype=torch.float32)
    assert close(np.stack([*rows["output"]]), model,
                 partner_values(bundle, fresh, places), given)


def test_table_rows_name_the_main_side(tmp_path: Path) -> None:
    """
    フォルダで組にし, 表の列も使う式では, 列の値が件のファイルの行にあるので, 相手が多
    くても組のまま読む

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folders = [tmp_path / "pairs", tmp_path / "fresh"]
    for seed, (folder, count) in enumerate(zip(folders, (COUNT, FRESH))):
        before = write_side(folder, "before", count=count, seed=seed)
        after = write_side(folder, "after", count=count + seed, seed=seed + 5)
        angles = np.linspace(0.1, 0.9, count)
        pd.DataFrame({"file_name": before, "角度": angles}).to_csv(
            folder / "metadata.csv", index=False
        )
    bundle, model = partner_bundle(tmp_path, load_data(
        folders[0], loader="image_folder", folders="pair"
    ), "E(one) * angle", {
        "materials": [ANGLES],
        "inputs": {"angle": {"shape": [2, 1], "dtype": "float32",
                             "source": "columns.角度"}},
    })
    rows = predict(bundle, folders[1])
    assert [*rows["path"]] == before and set(rows["status"]) == {"ok"}
    given = torch.tensor(angles[:, None], dtype=torch.float32)
    assert close(np.stack([*rows["output"]]), model,
                 partner_values(bundle, folders[1], after[:FRESH]), given)


@pytest.mark.parametrize("kinds, formula, names, told", [
    # 表の列も使うと, 件の名前が使わない側になる
    (("photo", "photo"), "E(one) * angle", ("one",),
     "件の名前は「before」のファイルです。計算に使った画像は「after」で、場所は結果"
     "の表の「after」の列にあります。"),
    (("sound", "sound"), "E(one) * angle", ("one",),
     "件の名前は「before」のファイルです。計算に使った音声は「after」で、場所は結果"
     "の表の「after」の列にあります。"),
    (("photo", "sound"), "E(one) * angle", ("one",),
     "件の名前は「before」のファイルです。計算に使った音声は「after」で、場所は結果"
     "の表の「after」の列にあります。"),
    (("photo", "cloud"), "E(one) * angle", ("one",),
     "件の名前は「before」のファイルです。計算に使った点群は「after」で、場所は結果"
     "の表の「after」の列にあります。"),
    (("photo", "grid"), "E(one)", ("one",),
     "件の名前のファイルは、計算に使っていません。計算に使った配列の場所は、結果の表の"
     "「after」の列にあります。"),
    # 名前が使った側になる式, 両方を使う式, 名前の側だけを使う式
    (("photo", "photo"), "E(one)", ("one",), None),
    (("photo", "photo"), "(E(main) + D(one)) * angle", ("main", "one"),
     None),
    (("photo", "photo"), "E(main) * angle", ("main",), None),
])
def test_name_of_the_unused_side_is_told(
    tmp_path: Path, kinds: tuple[str, str], formula: str,
    names: tuple[str, ...], told: Optional[str]
) -> None:
    """
    件の名前が, 計算に使っていないファイルのものになる結果にだけ, そのことを伝える文が
    付く

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kinds: tuple[str, str]
        件にする側と相手の, ファイルの種類
    formula: str
        式 (angle は表の列)
    names: tuple[str, ...]
        式の入力の名前 (main は件のファイル)
    told: Optional[str]
        結果に付く文 (付かないなら None)

    Returns
    ----------
    None
    """
    folder = tmp_path / "pairs"
    before = write_side(folder, "before", what=kinds[0])
    write_side(folder, "after", what=kinds[1], seed=1)
    pd.DataFrame({
        "file_name": before, "角度": np.linspace(0.1, 0.9, COUNT)
    }).to_csv(folder / "metadata.csv", index=False)
    data = load_data(folder, loader=(
        "audio_folder" if kinds[0] == "sound" else "image_folder"
    ), **({} if kinds[1] == "grid" else {"folders": "pair"}))
    angle = {"angle": {"shape": [2, 1], "dtype": "float32",
                       "source": "columns.角度"}}
    bundle, _ = partner_bundle(tmp_path, data, formula, {
        "materials": [ANGLES], "inputs": angle
    } if "angle" in formula else None, names)

    result = infer(bundle, folder)
    assert set(result["frame"]["status"]) == {"ok"}
    found = [one for one in result["sentences"] if "件の名前" in one]
    assert found == ([] if told is None else [told])
    assert result["name_note"] == (told or "")
    if told is not None:
        assert [*result["frame"]["path"]] == before

    # 範囲を外れたことを伝える文とは分ける
    assert not {*found} & {*(result.get("outside_sentences") or [])}

    # 書き出した結果にも残る
    root = write_result(result, tmp_path / "result")
    assert read_result(root)["name_note"] == (told or "")
