"""
途中の名前に音や画像のファイルを渡す式 (混ざった音を分けるモデルや, 小さい画像を
大きくするモデルなど) の推論パッケージのテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import export_dataset, load_data, load_dataset
from ml_modelcontrol import measure_seen
from PIL import Image
from test_audio import write_wave
from test_formulas import (
    PICTURE, close, formula_spec, layer, picture_dataset, picture_tensor,
    save_formula, write_pictures
)
from test_materials import TEXT, export_goods, write_goods

from ml_inference import (
    describe_bundle, infer, load_bundle, make_bundle, predict, read_result,
    write_result
)

# 音の周波数と, 1 件のサンプルの数
RATE, COUNT = 8000, 80

# 混ざった 1 チャンネルの音から, 2 チャンネルの音を求める式
SPLIT = "S(混ざった音)"
SOUND = {"S": {"spec": layer((1, COUNT), (2, COUNT)),
               "inputs": ["混ざった音"]}}

# 縦と横が半分の画像から, 元の大きさの画像を求める式
HALF = (3, 4, 4)
GROW = "G(小さい画像)"


def seen_file(values: np.ndarray, source: str = "x") -> dict:
    """
    ファイルで渡す入力の, 定義の行を作る関数

    Parameters
    ----------
    values: np.ndarray
        (件数, 1 件の形) の, 学習で見た値
    source: str = "x"
        読み方を借りるデータの名前

    Returns
    ----------
    item: dict
        shape, dtype, source, seen
    """
    item = {"shape": [2, *values.shape[1:]], "dtype": "float32",
            "source": source,
            "seen": measure_seen([torch.from_numpy(values)])}

    return item


def make_sounds(count: int, channels: int, seed: int = 0) -> np.ndarray:
    """
    チャンネルごとに違う音の振幅を作る関数

    Parameters
    ----------
    count: int
        件数
    channels: int
        チャンネルの数
    seed: int = 0
        乱数の種

    Returns
    ----------
    sounds: np.ndarray
        (件数, チャンネル, サンプル) の振幅 (絶対値は 0.4 まで)
    """
    rng = np.random.default_rng(seed)
    pitch = rng.uniform(200, 1500, (count, channels, 1))
    loud = rng.uniform(0.2, 0.4, (count, channels, 1))
    times = np.arange(COUNT) / RATE
    sounds = (loud * np.sin(2 * np.pi * pitch * times)).astype(np.float32)

    return sounds


def sound_folder(
    folder: Path, sounds: np.ndarray, rate: int = RATE
) -> Path:
    """
    音のファイルを書く関数

    Parameters
    ----------
    folder: Path
        書くディレクトリ
    sounds: np.ndarray
        (件数, チャンネル, サンプル) の振幅
    rate: int = RATE
        周波数

    Returns
    ----------
    folder: Path
        書いたディレクトリ
    """
    for index, sound in enumerate(sounds):
        write_wave(folder / f"{index}.wav", sound.T, rate)

    return folder


def sound_bundle(root: Path, fixed: bool = True) -> tuple:
    """
    2 チャンネルの音のデータから, 混ざった音を渡す推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (bundle に作る)
    fixed: bool = True
        長さをそろえる手順を入れるか

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    sounds = make_sounds(12, 2)
    for name, part in (("low", sounds[:6]), ("high", sounds[6:])):
        sound_folder(root / "sounds" / name, part)
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [{"op": "resample", "rate": RATE},
                       *([{"op": "fix_length", "seconds": COUNT / RATE}]
                         if fixed else [])],
        "split": {"method": "stratified", "valid": 0.34, "seed": 0},
    }
    export_dataset(load_data(root / "sounds"), recipe, root / "dataset")
    spec = formula_spec(
        SPLIT, [2, 2, COUNT],
        {"混ざった音": seen_file(sounds.mean(axis=1, keepdims=True))}, SOUND
    )
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")

    return root / "bundle", model


def half_bundle(root: Path, steps: Optional[list] = None) -> tuple:
    """
    画像のデータから, 小さい画像を渡す推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (half に作る)
    steps: Optional[list] = None
        画像の前処理 (省くと大きさをそろえて標準化)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    dataset: Path
        データセット
    """
    dataset = picture_dataset(root, steps)
    pixels = picture_tensor(root / "pictures" / "light", dataset)
    small = torch.nn.functional.avg_pool2d(pixels, 2).numpy()
    spec = formula_spec(
        GROW, [2, *PICTURE], {"小さい画像": seen_file(small)},
        {"G": {"spec": layer(HALF, PICTURE), "inputs": ["小さい画像"]}}
    )
    model = save_formula(root, spec)
    make_bundle(root / "half", spec, dataset, root / "w.pt")

    return root / "half", model, dataset


def test_mixed_sounds(tmp_path: Path) -> None:
    """
    2 チャンネルの音で学習した後に, 混ざった 1 チャンネルの音のファイルを渡せる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = sound_bundle(tmp_path)
    assert load_bundle(bundle).info["format_version"] == 27
    assert load_bundle(bundle).form == "audio"
    mixed = make_sounds(5, 2, seed=3).mean(axis=1, keepdims=True)
    folder = sound_folder(tmp_path / "fresh", mixed)

    result = infer(bundle, folder)
    rows = result["frame"]
    assert list(rows["status"]) == ["ok"] * 5
    assert close(np.stack(list(rows["output"])), model,
                 torch.from_numpy(mixed))
    assert list(rows["outside"]) == [""] * 5
    assert result["summary"]["outside"] == 0
    assert result["sentences"][0] == (
        "渡した 混ざった音 は、全て学習で見た値の範囲の中です。"
    )
    assert "平均" not in "".join(result["sentences"])

    # 書いて読み直しても, 印と文が残る
    write_result(result, tmp_path / "result")
    back = read_result(tmp_path / "result")
    assert back["sentences"] == result["sentences"]
    assert back["summary"]["outside"] == 0


def test_channels_averaged(tmp_path: Path) -> None:
    """
    2 チャンネルの音は平均し, 左右が違ったときだけ伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = sound_bundle(tmp_path)
    told = "平均して 1 チャンネルにしました。"
    sounds = make_sounds(4, 2, seed=4)
    result = infer(bundle, sound_folder(tmp_path / "wide", sounds))
    assert close(np.stack(list(result["frame"]["output"])), model,
                 torch.from_numpy(sounds.mean(axis=1, keepdims=True)))
    assert told in "".join(result["sentences"])

    # 左右が同じ音なら, 1 チャンネルの音と同じ
    same = np.repeat(sounds[:, :1], 2, axis=1)
    result = infer(bundle, sound_folder(tmp_path / "same", same))
    assert close(np.stack(list(result["frame"]["output"])), model,
                 torch.from_numpy(sounds[:, :1]))
    assert told not in "".join(result["sentences"])


def test_sound_told(tmp_path: Path) -> None:
    """
    長さが違う音は飛ばして直し方を伝え, 学習と大きさの違う音は計算した上で伝える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = sound_bundle(tmp_path, fixed=False)
    sounds = make_sounds(3, 1, seed=5)
    folder = sound_folder(tmp_path / "fresh", sounds)
    write_wave(folder / "3.wav", np.tile(sounds[0].T, (2, 1)), RATE)
    write_wave(folder / "4.wav", sounds[1].T / 100, RATE)
    rows = predict(bundle, folder)
    assert list(rows["status"]) == ["ok"] * 3 + ["skipped", "ok"]
    assert rows["reason"][3] == (
        "混ざった音 は、1 チャンネルで 80 個の音です。渡した音は、1 チャンネルで "
        "160 個の音です。長さをそろえてから渡してください。"
    )
    assert list(rows["outside"][:4]) == [""] * 4
    assert rows["outside"][4].startswith("混ざった音 (大きさが学習の約 ")
    told = infer(bundle, folder)["outside_sentences"]
    assert len(told) == 1 and "渡した 混ざった音 のうち 1 件は" in told[0]

    # 全ての件を読めなくても止まらない
    only = tmp_path / "long"
    write_wave(only / "0.wav", np.tile(sounds[0].T, (2, 1)), RATE)
    result = infer(bundle, only)
    assert list(result["frame"]["status"]) == ["skipped"]
    assert result["summary"]["outside"] == 0


def test_small_pictures(tmp_path: Path) -> None:
    """
    大きさをそろえる手順の目標だけが, 小さい画像の大きさに替わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model, dataset = half_bundle(tmp_path)
    assert load_bundle(bundle).info["output"]["form"] == "image"

    # 小さい画像と, その縦と横を 3 倍に並べた画像を渡す
    folder = tmp_path / "fresh"
    folder.mkdir()
    pixels = np.random.default_rng(6).integers(0, 200, (4, 4, 3), np.uint8)
    wide = np.repeat(np.repeat(pixels, 3, axis=0), 3, axis=1)
    Image.fromarray(pixels).save(folder / "0.png")
    Image.fromarray(wide).save(folder / "1.png")
    rows = predict(bundle, folder)
    assert list(rows["status"]) == ["ok", "ok"]

    # 値の標準化は, 学習のデータと同じ平均とばらつき
    made = load_dataset(dataset)
    made.recipe["item_steps"][0].update(width=4, height=4)
    given = np.stack([made.transform_item(part) for part in (pixels, wide)])
    assert given.shape == (2, *HALF)
    assert close(np.stack(list(rows["output"])), model,
                 torch.from_numpy(given))


def test_picture_sizes_told(tmp_path: Path) -> None:
    """
    大きさをそろえる手順が無いデータでは, 大きさの違う画像を飛ばして直し方を伝え
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _, _ = half_bundle(tmp_path, [{"op": "normalize"}])
    folder = write_pictures(tmp_path / "fresh", 1, 7)
    rows = predict(bundle, folder)
    assert list(rows["reason"]) == [
        "小さい画像 は、3 チャンネルで縦 4、横 4 の画像です。渡した画像は、3 "
        "チャンネルで縦 8、横 8 の画像です。縦と横の大きさをそろえてから渡して"
        "ください。"
    ]


def test_gray_pictures(tmp_path: Path) -> None:
    """
    白黒の画像を渡す式で, 色のある画像を平均したときだけ伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    pixels = picture_tensor(tmp_path / "pictures" / "light", dataset)
    gray = pixels.mean(dim=1, keepdim=True)
    spec = formula_spec(
        "C(白黒)", [2, *PICTURE], {"白黒": seen_file(gray.numpy())},
        {"C": {"spec": layer((1, 8, 8), PICTURE), "inputs": ["白黒"]}}
    )
    model = save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")

    # 色のある画像
    folder = write_pictures(tmp_path / "color", 3, 8)
    result = infer(tmp_path / "bundle", folder)
    given = picture_tensor(folder, dataset).mean(dim=1, keepdim=True)
    assert close(np.stack(list(result["frame"]["output"])), model, given)
    assert "色の平均をとって白黒にしました" in "".join(result["sentences"])

    # 白黒の画像 (色ごとの標準化の後は, 色ごとに違う値になる)
    folder = tmp_path / "gray"
    folder.mkdir()
    pixels = np.random.default_rng(9).integers(0, 200, (8, 8), np.uint8)
    Image.fromarray(pixels).save(folder / "0.png")
    result = infer(tmp_path / "bundle", folder)
    assert list(result["frame"]["status"]) == ["ok"]
    assert "白黒にしました" not in "".join(result["sentences"])


def test_added_picture(tmp_path: Path) -> None:
    """
    説明文に足した写真の代わりに, 小さい写真を渡せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    photo = {"name": "image", "kind": "image", "column": "photo",
             "item_steps": [{"op": "resize", "width": 8, "height": 8}]}
    dataset = export_goods(tmp_path, folder, "text", [photo])
    table = pd.read_csv(folder / "metadata.csv")
    pixels = np.stack([
        np.asarray(Image.open(folder / name).resize((4, 4), Image.BILINEAR))
        for name in table["photo"]
    ]).transpose(0, 3, 1, 2).astype(np.float32) / 255
    spec = formula_spec(
        "E(小さい写真)", [2, 4], {"小さい写真": seen_file(pixels, "image")},
        {"E": {"spec": layer(HALF, (4,)), "inputs": ["小さい写真"]}}
    )
    model = save_formula(tmp_path, spec)
    info = make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    assert info["inputs"] == {
        "小さい写真": {"source": "items", "material": "image"}
    }
    rows = predict(tmp_path / "bundle", folder / "metadata.csv")
    assert set(rows["status"]) == {"ok"}, list(rows["reason"])[:2]
    names = [f"求めた値 {number}" for number in range(1, 5)]
    assert close(rows[names].to_numpy(), model, torch.from_numpy(pixels))
    assert set(rows["outside"]) == {""}
    found = describe_bundle(tmp_path / "bundle")["formula"]["takes"]
    assert [(one["name"], one["material"]) for one in found] == [
        ("小さい写真", "image")
    ]


def test_files_described(tmp_path: Path) -> None:
    """
    画面が使う説明に, 渡すファイルの形と範囲が入ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = sound_bundle(tmp_path)
    found = describe_bundle(bundle)
    assert found["kind"] == "audio"
    assert found["formula"]["whole"] is False
    seen = load_bundle(bundle).spec["inputs"]["混ざった音"]["seen"]
    assert found["formula"]["takes"] == [{
        "name": "混ざった音", "kind": "audio", "material": None,
        "shape": [1, COUNT], "rate": RATE,
        **{key: seen[key] for key in ("low", "high", "size_low", "size_high")}
    }]
    assert "sample" not in found["formula"]

    # 前の番号に書き換えると, 学習と同じデータを渡すものと読み違えずに止まる
    file = bundle / "inference.yaml"
    file.write_text(file.read_text(encoding="utf-8").replace(
        "format_version: 27", "format_version: 26"
    ), encoding="utf-8")
    with pytest.raises(ValueError, match="バージョン 27 にしてください"):
        load_bundle(bundle)


def test_shorter_sound_refused(tmp_path: Path) -> None:
    """
    途中の値が元の音より短い式は, ファイルから作れないので断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    sound_bundle(tmp_path)
    half = make_sounds(12, 1)[:, :, ::2]
    spec = formula_spec(
        "S(粗い音)", [2, 2, COUNT], {"粗い音": seen_file(half)},
        {"S": {"spec": layer((1, COUNT // 2), (2, COUNT)),
               "inputs": ["粗い音"]}}
    )
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError, match=(
        "粗い音 は、1 チャンネルで 40 個の音です。学習に使ったデータは 2 チャンネ"
        "ルで 80 個の音で、読み方を合わせられません。"
    )):
        make_bundle(tmp_path / "rough", spec, tmp_path / "dataset",
                    tmp_path / "w.pt")


def test_files_refused(tmp_path: Path) -> None:
    """
    ファイルで渡せない式を, 推論パッケージを作る前に断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じファイルから, 小さい画像と元の画像の両方は読めない
    dataset = picture_dataset(tmp_path)
    image = {"shape": [2, *PICTURE], "dtype": "float32", "source": "x"}
    small = np.random.default_rng(0).uniform(0, 1, (50, *HALF))
    given = seen_file(small.astype(np.float32))
    models = {"G": {"spec": layer(HALF, PICTURE), "inputs": ["小さい画像"]}}
    spec = formula_spec(f"{GROW} - image", [2, *PICTURE],
                        {"小さい画像": given, "image": image}, models)
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError, match="1 つのファイルは 1 つの値にしか"):
        make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")

    # 文のデータの読み方では, 測った値を読めない
    folder = write_goods(tmp_path)
    dataset = export_goods(tmp_path, folder, "image", [TEXT])
    flat = np.random.default_rng(0).uniform(0, 1, (50, 6))
    spec = formula_spec(
        "E(並び)", [2, 4], {"並び": seen_file(flat.astype(np.float32), "text")},
        {"E": {"spec": layer((6,), (4,)), "inputs": ["並び"]}}
    )
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError, match="並び は、ファイルで渡せません"):
        make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
