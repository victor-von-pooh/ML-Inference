import json
import shutil
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
import ml_eda
from conftest import SUBMISSIONS, add_submission
from ml_eda import (
    export_capture_clouds, export_image_masks, load_items, transform_entry
)
from ml_eda.synthetic import write_image_masks, write_shape_captures
from ml_modelcontrol import build_model

from ml_inference import (
    artifact_path, describe_bundle, infer, load_bundle, make_bundle, predict,
    read_result, write_result
)
from ml_inference.items import defined_points, match_channels, restore_size
from ml_inference.learned import (
    LEARNED_FILE, item_digest, learned_files, read_learned, write_item_learned
)
from ml_inference.predict import ItemReader, item_places

# 画像と深度の読み書き (任意の依存. 無い環境では飛ばす)
Image = pytest.importorskip("PIL.Image")


def mask_spec() -> dict:
    """
    画素ごとに 3 クラスのスコアを出す畳み込みのモデルの定義を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義
    """
    # 3x3 の畳み込み 2 段
    spec = {
        "format_version": 1,
        "name": "segment",
        "inputs": {"image": {"shape": [2, 3, 24, 32]}},
        "nodes": {
            "conv1": {"unit": "nn.Conv2d", "inputs": "image",
                      "params": {"in_channels": 3, "out_channels": 8,
                                 "kernel_size": 3, "padding": 1}},
            "act": {"unit": "nn.ReLU", "inputs": "conv1"},
            "conv2": {"unit": "nn.Conv2d", "inputs": "act",
                      "params": {"in_channels": 8, "out_channels": 3,
                                 "kernel_size": 3, "padding": 1}},
        },
        "outputs": {"logits": "conv2"},
    }

    return spec


def cloud_spec(points: int) -> dict:
    """
    点ごとの全結合と平均から決まった数の点を出すモデルの定義を返す関数

    Parameters
    ----------
    points: int
        出す点の数

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義
    """
    # 点ごとの特徴, 点の平均, 座標への戻し
    spec = {
        "format_version": 1,
        "name": "points",
        "inputs": {"x": {"shape": [2, 64, 3]}},
        "nodes": {
            "encode": {"unit": "nn.Linear", "inputs": "x",
                       "params": {"in_features": 3, "out_features": 16}},
            "act": {"unit": "nn.ReLU", "inputs": "encode"},
            "pool": {"unit": "op.Mean", "inputs": "act",
                     "params": {"dim": 1}},
            "decode": {"unit": "nn.Linear", "inputs": "pool",
                       "params": {"in_features": 16,
                                  "out_features": points * 3}},
            "shape": {"unit": "op.Reshape", "inputs": "decode",
                      "params": {"shape": [points, 3]}},
        },
        "outputs": {"points": "shape"},
    }

    return spec


def fake_run(path: Path, spec: dict, monitor: str, best: float) -> Path:
    """
    重みと run.json だけを持つ実験のディレクトリを作る関数

    Parameters
    ----------
    path: Path
        実験のディレクトリ
    spec: dict
        モデルの定義 (乱数の初期値の重みを保存)
    monitor: str
        監視した指標
    best: float
        ベストの値

    Returns
    ----------
    path: Path
        実験のディレクトリ
    """
    # 最終の重みがベストの終えた実験
    path.mkdir(parents=True, exist_ok=True)
    torch.save(build_model(spec, seed=0).state_dict(),
               path / "final_model.pt")
    state = {"format_version": 1, "status": "completed", "monitor": monitor,
             "best_value": best, "best_epoch": 1, "final_weights": "best"}
    (path / "run.json").write_text(json.dumps(state), encoding="utf-8")

    return path


def skeleton_iou(spec: dict, dataset: Path) -> float:
    """
    ML-Quest の骨組みと同じ求め方で, 検証用の分割の IoU を求める関数

    Parameters
    ----------
    spec: dict
        モデルの定義 (乱数の初期値の重み)
    dataset: Path
        バージョン 2 の画像と領域のデータセット

    Returns
    ----------
    value: float
        背景を除いたクラスの IoU の平均
    """
    # 値の小さい順の番号 (背景 0 を含む), 画素ごとの重なりと和
    model = build_model(spec, seed=0).eval()
    part = load_items(dataset).split("valid")
    counts = torch.zeros(3, 3)
    with torch.no_grad():
        for index in range(len(part)):
            item = part[index]
            image = torch.from_numpy(item["image"]).permute(2, 0, 1)
            guess = model(image[None].float() / 255.0).argmax(dim=1)[0]
            truth = torch.from_numpy(item["mask"].astype(np.int64))
            for k in range(3):
                counts[0, k] += ((guess == k) & (truth == k)).sum()
                counts[1, k] += ((guess == k) | (truth == k)).sum()
    value = float(np.mean([
        (counts[0, k] / counts[1, k]).item() if counts[1, k] > 0 else 1.0
        for k in (1, 2)
    ]))

    return value


def skeleton_chamfer(
    spec: dict, dataset: Path, counts: tuple, seed: int
) -> float:
    """
    ML-Quest の骨組みと同じ選び方と求め方で, 検証用の分割の Chamfer 距離を
    求める関数

    Parameters
    ----------
    spec: dict
        モデルの定義 (乱数の初期値の重み)
    dataset: Path
        バージョン 2 の撮影と点群のデータセット
    counts: tuple
        入力と正解から選ぶ点の数
    seed: int
        検証用の分割の点を選ぶ乱数の種

    Returns
    ----------
    value: float
        件ごとの距離の Chamfer の平均
    """
    # 深度から点に戻し, 件ごとの乱数で入力, 正解の順に選ぶ
    model = build_model(spec, seed=0).eval()
    part = load_items(dataset).split("valid")
    distances = []
    for index in range(len(part)):
        item = part[index]
        capture = item["capture"]
        intr = capture["intrinsics"]
        clouds = []
        for pose, depth in zip(capture["poses"], capture["depth"]):
            rows, columns = np.nonzero(depth > 0)
            d = depth[rows, columns].astype(np.float64)
            camera = np.stack([
                (columns + 0.5 - intr["cx"]) / intr["fl_x"] * d,
                -(rows + 0.5 - intr["cy"]) / intr["fl_y"] * d, -d,
            ], axis=1)
            clouds.append(camera @ pose[:3, :3].T + pose[:3, 3])
        points = np.concatenate(clouds)
        rng = np.random.default_rng([seed, index])
        x = points[rng.choice(len(points), counts[0],
                              replace=len(points) < counts[0])]
        cloud = item["cloud"]
        y = cloud[rng.choice(len(cloud), counts[1],
                             replace=len(cloud) < counts[1])]
        with torch.no_grad():
            guess = model(torch.from_numpy(x.astype(np.float32))[None])
        pairs = torch.cdist(guess, torch.from_numpy(y.astype(np.float32))
                            [None])
        distances.append(((pairs.min(dim=2).values.mean()
                           + pairs.min(dim=1).values.mean()) / 2).item())
    value = float(np.mean(distances))

    return value


@pytest.fixture
def masks(tmp_path: Path) -> dict:
    """
    合成の画像と領域からバージョン 2 のデータセットを書き出す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    places: dict
        raw (images と masks の場所) と dataset
    """
    # 12 組を学習用と検証用に
    raw = write_image_masks(tmp_path / "raw", count=12, seed=0)
    dataset = tmp_path / "masks"
    export_image_masks(raw["images"], raw["masks"], dataset,
                       classes=raw["classes"], origin={"type": "synthetic"})
    places = {"raw": raw, "dataset": dataset}

    return places


@pytest.fixture
def clouds(tmp_path: Path) -> dict:
    """
    合成の撮影と点群からバージョン 2 のデータセットを書き出す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    places: dict
        raw (captures と clouds の場所) と dataset
    """
    # 乱数の形 8 つ
    raw = write_shape_captures(tmp_path / "raw", count=8, seed=0,
                               points=400, views=6)
    dataset = tmp_path / "clouds"
    export_capture_clouds(raw["captures"], raw["clouds"], dataset,
                          split={"method": "random", "valid": 0.25,
                                 "test": 0.0, "seed": 0})
    places = {"raw": raw, "dataset": dataset}

    return places


def test_mask_bundle(tmp_path: Path, masks: dict) -> None:
    """
    画像と領域のバージョン 2 のデータセットから推論パッケージを作り, 記録と比べ, 新しい画像
    を領域の値で推論して書き出せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    masks: dict
        合成のデータセット

    Returns
    ----------
    None
    """
    # 骨組みと同じ求め方の IoU を記録にした実験から, 欄を省いて作る
    spec = mask_spec()
    best = skeleton_iou(spec, masks["dataset"])
    run = fake_run(tmp_path / "run", spec, "valid/iou", best)
    info = make_bundle(tmp_path / "bundle", spec, masks["dataset"], run)
    assert info["format_version"] == 4
    assert info["items"] == {
        "input": "image", "target": "mask", "prepare": "image",
        "options": {}, "values": [0, 1, 2], "restore": None,
    }
    assert info["output"] == {"form": "mask",
                              "classes": ["background", "circle", "square"]}
    assert info["target"] == {"kind": "mask",
                              "origin": {"type": "synthetic", "name": None,
                                         "settings": {}}}
    assert info["check"]["metric"] == "iou"
    assert info["check"]["matches"] is True, info["check"]
    assert info["uncertainty"] is None
    assert sorted(p.name for p in (tmp_path / "bundle" / "dataset")
                  .iterdir()) == ["dataset.yaml", "learned.npz"]

    # データセットと元の画像のディレクトリは同じ予測 (領域の値)
    bundle = load_bundle(tmp_path / "bundle")
    by_dataset = predict(bundle, masks["dataset"])
    by_files = predict(bundle, masks["raw"]["images"])
    assert (by_dataset["status"] == "ok").all() and len(by_files) == 12
    for a, b in zip(by_dataset["output"], by_files["output"]):
        assert a.dtype == np.int64 and np.array_equal(a, b)
        assert set(np.unique(a)) <= {0, 1, 2}

    # 結果は artifacts/ に配列で
    result = infer(bundle, masks["raw"]["images"])
    write_result(result, tmp_path / "result")
    back = read_result(tmp_path / "result")
    assert back["form"] == "mask" and len(back["frame"]) == 12
    described = describe_bundle(bundle)
    assert described["kind"] == "items" and described["target"] is None
    assert described["items"]["input_kind"] == "image"

    # 記録と合わなければ注意を残す (作るのは止めない)
    other = fake_run(tmp_path / "other", spec, "valid/iou", best + 0.3)
    info = make_bundle(tmp_path / "bundle", spec, masks["dataset"], other,
                       overwrite=True)
    assert info["check"]["matches"] is False
    assert any("1 件の扱い" in note for note in info["notes"])

    # mIoU (同じ値の別の名前) で監視した実験とも比べる
    named = fake_run(tmp_path / "named", spec, "valid/miou", best)
    info = make_bundle(tmp_path / "bundle", spec, masks["dataset"], named,
                       overwrite=True)
    assert info["check"]["metric"] == "iou"
    assert info["check"]["matches"] is True, info["check"]


@pytest.mark.parametrize("table", SUBMISSIONS)
def test_mask_bundle_ignores_folder_table(
    tmp_path: Path, masks: dict, table: str
) -> None:
    """
    元の画像のディレクトリに置いた表をラベルに使わず, 2 段下の画像も含めて
    全ての画像を推論することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    masks: dict
        合成のデータセット
    table: str
        置く提出の見本の表の種類

    Returns
    ----------
    None
    """
    # 元の画像のコピーに, 2 段下の画像と提出の見本の表
    spec = mask_spec()
    run = fake_run(tmp_path / "run", spec, "valid/loss", 1.0)
    make_bundle(tmp_path / "bundle", spec, masks["dataset"], run)
    images = tmp_path / "new"
    shutil.copytree(masks["raw"]["images"], images)
    first = sorted(images.glob("*.png"))[0].name
    deep = add_submission(images, table)

    # 表に無い画像も落ちず, 2 段下の画像は同じ中身の画像と同じ予測
    frame = predict(tmp_path / "bundle", images).set_index("path")
    assert len(frame) == 13 and set(frame["status"]) == {"ok"}
    assert np.array_equal(frame.loc[deep, "output"],
                          frame.loc[first, "output"])


def test_mask_bundle_learned(tmp_path: Path, masks: dict) -> None:
    """
    画像と領域の推論パッケージが, 学習に使った件を入力の元のファイルの中身で
    見分け, 予測の表の learned の列で示すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    masks: dict
        合成のデータセット

    Returns
    ----------
    None
    """
    # 件の分割 (学習用と検証用は分割の名前, テスト用と他は空)
    spec = mask_spec()
    run = fake_run(tmp_path / "run", spec, "valid/iou",
                   skeleton_iou(spec, masks["dataset"]))
    make_bundle(tmp_path / "bundle", spec, masks["dataset"], run)
    items = load_items(masks["dataset"]).items
    expected = {
        str(row["id"]): row["split"] if row["split"] in ("train", "valid")
        else "" for _, row in items.iterrows()
    }
    assert {"train", "valid"} <= set(expected.values())

    # データセットを渡しても, 元の画像のディレクトリを渡しても同じ件が分かる
    bundle = load_bundle(tmp_path / "bundle")
    by_dataset = predict(bundle, masks["dataset"])
    assert dict(zip(by_dataset["id"], by_dataset["learned"])) == expected
    by_files = predict(bundle, masks["raw"]["images"])
    names = [Path(name).stem for name in by_files["path"]]
    assert dict(zip(names, by_files["learned"])) == expected

    # 名前を変えても中身が同じなら学習に使った件. 別の画像は空
    single = tmp_path / "renamed.png"
    trained = next(i for i, split in expected.items() if split == "train")
    single.write_bytes(
        (masks["raw"]["images"] / f"{trained}.png").read_bytes()
    )
    assert list(predict(bundle, single)["learned"]) == ["train"]
    other = write_image_masks(tmp_path / "other", count=3, seed=7)
    assert list(predict(bundle, other["images"])["learned"]) == [""] * 3

    # 指紋の無い推論パッケージ (前に作ったもの) は列を足さない
    (tmp_path / "bundle" / "dataset" / "learned.npz").unlink()
    old = predict(load_bundle(tmp_path / "bundle"), masks["dataset"])
    assert "learned" not in old.columns


def test_mask_bundle_skips_and_errors(tmp_path: Path, masks: dict) -> None:
    """
    チャンネルの数の違う画像を飛ばし, 作れない組と食い違う推論パッケージで止まる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    masks: dict
        合成のデータセット

    Returns
    ----------
    None
    """
    # 学習の 3 チャンネルと違う画像 (灰色, 透明度付き, パレット) は
    # 3 チャンネルにそろえて推論する. そろえられない 4 チャンネルの学習の
    # 分は下で確認する
    spec = mask_spec()
    run = fake_run(tmp_path / "run", spec, "valid/loss", 1.0)
    make_bundle(tmp_path / "bundle", spec, masks["dataset"], run)
    images = tmp_path / "new"
    images.mkdir()
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    alpha = rng.integers(0, 256, (24, 32, 1), dtype=np.uint8)
    gray = rgb[:, :, 0]
    Image.fromarray(rgb).save(images / "color.png")
    Image.fromarray(np.concatenate([rgb, alpha], axis=2)).save(
        images / "rgba.png"
    )
    Image.fromarray(gray).save(images / "gray.png")
    Image.fromarray(np.stack([gray, alpha[:, :, 0]], axis=2)).save(
        images / "la.png"
    )
    Image.fromarray(rgb).convert("P").save(images / "palette.png")
    frame = predict(tmp_path / "bundle", images).set_index("path")
    assert set(frame["status"]) == {"ok"}, frame[["reason"]]
    # 透明度は落とすだけなので, RGBA は同じ RGB と同じ結果
    assert frame.loc["rgba.png", "output"].shape == (24, 32)
    assert np.array_equal(
        frame.loc["rgba.png", "output"], frame.loc["color.png", "output"]
    )
    # 灰色は同じ値を 3 つ重ねたものと同じ結果
    Image.fromarray(np.stack([gray] * 3, axis=2)).save(images / "rep.png")
    frame = predict(tmp_path / "bundle", images).set_index("path")
    assert np.array_equal(
        frame.loc["gray.png", "output"], frame.loc["rep.png", "output"]
    )
    assert np.array_equal(
        frame.loc["la.png", "output"], frame.loc["rep.png", "output"]
    )

    # そろえられない形 (4 チャンネルで学習した推論パッケージに 3 チャンネル)
    # は, そのまま返す
    assert match_channels(rgb, 4) is rgb

    # バージョン 2 に使えない引数と, 正解の種類と違う形
    cases = [
        ({"target_scale": "train"}, "target_scale"),
        ({"form": "point_cloud"}, "正解の種類"),
        ({"items": {"prepare": "points"}}, "扱い方"),
        ({"items": {"input": "nothing"}}, "項目にありません"),
        ({"items": {"options": {"points": 8}}}, "items.options"),
    ]
    for change, message in cases:
        with pytest.raises(ValueError, match=message):
            make_bundle(tmp_path / "again", spec, masks["dataset"], run,
                        **change)

    # 推論パッケージのバージョンと items の食い違い
    file = tmp_path / "bundle" / "inference.yaml"
    original = yaml.safe_load(file.read_text(encoding="utf-8"))
    for change, message in (
        ({"format_version": 3}, "items を持てません"),
        ({"items": None}, "items が必要です"),
        ({"items": {**original["items"], "prepare": "points",
                    "options": {"points": 8}}}, "扱い方"),
        ({"items": {**original["items"], "values": None}}, "values"),
    ):
        file.write_text(yaml.safe_dump({**original, **change},
                                       allow_unicode=True), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_bundle(tmp_path / "bundle")


def test_cloud_bundle(tmp_path: Path, clouds: dict) -> None:
    """
    撮影と点群のバージョン 2 のデータセットから推論パッケージを作り, 記録と比べ, 元の撮影を
    元の座標の点群で推論できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    clouds: dict
        合成のデータセット

    Returns
    ----------
    None
    """
    # 点の数は省けない
    spec = cloud_spec(32)
    options = {"points": 64, "target_points": 128, "seed": 1}
    best = skeleton_chamfer(spec, clouds["dataset"], (64, 128), 1)
    run = fake_run(tmp_path / "run", spec, "valid/chamfer", best)
    with pytest.raises(ValueError, match="options.points"):
        make_bundle(tmp_path / "bundle", spec, clouds["dataset"], run)

    # 骨組みと同じ選び方なので記録と合う
    info = make_bundle(tmp_path / "bundle", spec, clouds["dataset"], run,
                       items={"options": options})
    assert info["items"]["prepare"] == "capture_points"
    assert info["items"]["restore"] == "shift"
    assert info["check"]["metric"] == "chamfer"
    assert info["check"]["matches"] is True, info["check"]

    # データセット (正規化した後) と元の撮影 (推論で正規化) は, 元の座標
    # で同じ点群. 正規化した座標の出力から shift を引いたもの
    by_dataset = predict(tmp_path / "bundle", clouds["dataset"])
    # 撮影は書き出しが正規化して写すので, 元のファイルの中身で比べられず,
    # 学習に使った件の指紋を持たない (learned の列を足さない)
    assert not (tmp_path / "bundle" / "dataset" / "learned.npz").exists()
    assert "learned" not in by_dataset.columns
    by_raw = predict(tmp_path / "bundle", clouds["raw"]["captures"])
    assert (by_raw["status"] == "ok").all() and len(by_raw) == 8
    raw = by_raw.assign(id=[Path(p).name for p in by_raw["path"]])
    raw = raw.set_index("id")
    for _, row in by_dataset.iterrows():
        other = raw.loc[row["id"]]
        assert np.allclose(other["shift_x"], row["shift_x"])
        assert np.allclose(other["output"], row["output"], atol=1e-5)
        assert row["output"].shape == (32, 3)

    # 戻さない推論パッケージは正規化した座標のまま
    make_bundle(tmp_path / "plain", spec, clouds["dataset"], run,
                items={"options": options, "restore": None})
    plain = predict(tmp_path / "plain", clouds["dataset"])
    shift = by_dataset[["shift_x", "shift_y", "shift_z"]].to_numpy()
    for index, output in enumerate(plain["output"]):
        assert np.allclose(output - shift[index], by_dataset["output"][index],
                           atol=1e-5)

    # 結果の書き出し
    result = infer(tmp_path / "bundle", clouds["raw"]["captures"])
    write_result(result, tmp_path / "result")
    back = read_result(tmp_path / "result")
    assert back["form"] == "point_cloud"
    assert (tmp_path / "result" / "artifacts" / "000000.npy").is_file()


def test_cloud_points_checked(tmp_path: Path, clouds: dict) -> None:
    """
    点の数が定義の入力の形と違う推論パッケージは, 作る時点で止まることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    clouds: dict
        合成のデータセット

    Returns
    ----------
    None
    """
    # 定義は 64 個の点, 推論パッケージは 32 個の点
    spec = cloud_spec(32)
    run = fake_run(tmp_path / "run", spec, "valid/chamfer", 0.0)
    options = {"points": 32, "target_points": 128, "seed": 1}
    with pytest.raises(ValueError, match="点の数は 64 .* 32 です"):
        make_bundle(tmp_path / "bundle", spec, clouds["dataset"], run,
                    items={"options": options})
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize("shape, points", [
    ([2, 512, 3], 512),
    ([2, 3, 512], 512),
    ([2, None, 3], None),
    ([2, 3, None], None),
    ([2, 3, 3], 3),
    ([2, 1536], None),
    ([2, 512, 6], None),
    (None, None),
])
def test_defined_points(shape: list, points: int) -> None:
    """
    定義の入力の形から, 座標の軸の前後に依らず点の数を読み, 可変の軸と
    決められない形は比べないことを確かめる関数

    Parameters
    ----------
    shape: list
        定義の入力の形
    points: int
        読むはずの点の数

    Returns
    ----------
    None
    """
    # 座標の軸 (3) の他方が点の数
    assert defined_points(shape) == points


def test_resized_mask_bundle(tmp_path: Path) -> None:
    """
    大きさをそろえた画像と領域のバージョン 3 のデータセットから推論パッケージを作り, 大きさ
    の違う元の画像を, 書き出しと同じ手順をかけて推論できることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 24 x 32 と 30 x 40 の混ざった画像を 12 x 16 にそろえて書き出す
    raw = write_image_masks(tmp_path / "raw", count=12, seed=0,
                            sizes=[(24, 32), (30, 40)])
    steps = [{"op": "resize", "width": 16, "height": 12}]
    dataset = tmp_path / "small"
    export_image_masks(raw["images"], raw["masks"], dataset,
                       classes=raw["classes"], origin={"type": "synthetic"},
                       item_steps={"image": steps})
    assert load_items(dataset).info["format_version"] == 3

    # 推論パッケージのコピーに手順が残り, 記録と合う
    spec = mask_spec()
    best = skeleton_iou(spec, dataset)
    run = fake_run(tmp_path / "run", spec, "valid/iou", best)
    info = make_bundle(tmp_path / "bundle", spec, dataset, run)
    assert info["format_version"] == 4
    assert info["check"]["matches"] is True, info["check"]
    copied = yaml.safe_load((tmp_path / "bundle" / "dataset" /
                             "dataset.yaml").read_text(encoding="utf-8"))
    assert copied["format_version"] == 3
    assert copied["entries"]["image"]["steps"] == steps

    # データセットの件は 12 x 16 のまま, 大きさの違う元の画像は同じ予測
    # を元の大きさに戻したもの
    bundle = load_bundle(tmp_path / "bundle")
    by_dataset = predict(bundle, dataset)
    by_files = predict(bundle, raw["images"])
    assert (by_files["status"] == "ok").all() and len(by_files) == 12
    # 学習に使った件の指紋は, 手順の後の画素から取る
    known = read_learned(tmp_path / "bundle" / "dataset")
    written = load_items(dataset)
    for split in ("train", "valid"):
        part = written.split(split)
        names = written.items["id"][written.items["split"] == split]
        assert known[split] == {
            item_digest(part[index]["image"]) for index in range(len(part))
        } == {
            item_digest(transform_entry(
                written, "image", Path(raw["images"]) / f"{name}.png"
            )) for name in names
        }

    # 予測の表は元のファイルの中身で比べるので, learned の列は足さない
    assert "learned" not in by_dataset.columns
    assert "learned" not in by_files.columns
    for a, b, name in zip(by_dataset["output"], by_files["output"],
                          by_files["path"]):
        size = Image.open(Path(raw["images"]) / name).size[::-1]
        assert a.shape == (12, 16) and b.shape == size
        assert np.array_equal(restore_size(a, size), b)

    # 手順の違うデータセット (バージョン 2) は, 黙って読まずに止める
    export_image_masks(raw["images"], raw["masks"], tmp_path / "full",
                       classes=raw["classes"], origin={"type": "synthetic"})
    with pytest.raises(ValueError, match="1 件ごとの前処理が推論パッケージと違います"):
        predict(bundle, tmp_path / "full")


def test_mask_restored_to_original_sizes(tmp_path: Path) -> None:
    """
    大きさの混ざった元の画像 (幅 48 高さ 40 と幅 24 高さ 32) を 32 x 32
    にそろえた推論パッケージで, 元の画像の領域が元の大きさで返り, データセットの件
    は 32 x 32 のまま返ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つの大きさの画像を 32 x 32 にそろえて書き出し, 推論パッケージを作る
    raw = write_image_masks(tmp_path / "raw", count=8, seed=1,
                            sizes=[(40, 48), (32, 24)])
    steps = [{"op": "resize", "width": 32, "height": 32}]
    dataset = tmp_path / "square"
    export_image_masks(raw["images"], raw["masks"], dataset,
                       classes=raw["classes"], origin={"type": "synthetic"},
                       item_steps={"image": steps})
    spec = mask_spec()
    run = fake_run(tmp_path / "run", spec, "valid/iou",
                   skeleton_iou(spec, dataset))
    make_bundle(tmp_path / "bundle", spec, dataset, run)
    bundle = load_bundle(tmp_path / "bundle")

    # データセットのディレクトリの件はそろえた大きさのまま
    by_dataset = predict(bundle, dataset)
    assert {a.shape for a in by_dataset["output"]} == {(32, 32)}

    # 元の画像は件ごとに元の (高さ, 幅). 値は領域の値だけ
    by_files = predict(bundle, raw["images"])
    assert (by_files["status"] == "ok").all() and len(by_files) == 8
    shapes = set()
    for a, b, name in zip(by_dataset["output"], by_files["output"],
                          by_files["path"]):
        size = Image.open(Path(raw["images"]) / name).size[::-1]
        assert b.shape == size
        assert np.array_equal(restore_size(a, size), b)
        assert set(np.unique(b)) <= {0, 1, 2}
        shapes.add(b.shape)
    assert shapes == {(40, 48), (32, 24)}

    # 結果の artifacts/ にも元の大きさで書く
    write_result(infer(bundle, raw["images"]), tmp_path / "result")
    table = read_result(tmp_path / "result")["frame"]
    for output, relative in zip(by_files["output"], table["artifact"]):
        stored = np.load(artifact_path(tmp_path / "result", relative))
        assert np.array_equal(stored, output)


def test_resized_cloud_bundle(tmp_path: Path) -> None:
    """
    画像を縮めた撮影と点群のバージョン 3 のデータセットから推論パッケージを作り, 元の撮影
    を, 書き出しと同じ手順をかけて推論できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 24 x 32 の撮影を 12 x 16 に縮めて書き出す
    raw = write_shape_captures(tmp_path / "raw", count=8, seed=0,
                               points=400, views=6)
    steps = [{"op": "resize", "width": 16, "height": 12}]
    dataset = tmp_path / "small"
    export_capture_clouds(raw["captures"], raw["clouds"], dataset,
                          split={"method": "random", "valid": 0.25,
                                 "test": 0.0, "seed": 0},
                          item_steps={"capture": steps})

    # 縮めた深度から選ぶ点で記録と合う
    spec = cloud_spec(32)
    options = {"points": 64, "target_points": 128, "seed": 1}
    best = skeleton_chamfer(spec, dataset, (64, 128), 1)
    run = fake_run(tmp_path / "run", spec, "valid/chamfer", best)
    info = make_bundle(tmp_path / "bundle", spec, dataset, run,
                       items={"options": options})
    assert info["check"]["matches"] is True, info["check"]

    # 元の撮影も同じ手順で縮めるので, データセットの件と同じ点群
    by_dataset = predict(tmp_path / "bundle", dataset)
    by_raw = predict(tmp_path / "bundle", raw["captures"])
    assert (by_raw["status"] == "ok").all() and len(by_raw) == 8
    raw_rows = by_raw.assign(id=[Path(p).name for p in by_raw["path"]])
    raw_rows = raw_rows.set_index("id")
    for _, row in by_dataset.iterrows():
        other = raw_rows.loc[row["id"]]
        assert np.allclose(other["output"], row["output"], atol=1e-5)


def test_match_channels() -> None:
    """
    match_channels が各入力で ML-EDA の rgb と grayscale と同じ値を
    返すことと, ItemReader が学習のチャンネル数を取ることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 全ての (チャンネル数, 学習のチャンネル数) の組で形と値を確認
    rng = np.random.default_rng(0)
    gray_step = ml_eda.ITEM_STEPS["grayscale"].apply
    rgb_step = ml_eda.ITEM_STEPS["rgb"].apply
    full = rng.integers(0, 256, (40, 50, 4), dtype=np.uint8)
    # 灰色化の丸めの境目 (1 ずれやすい (0, 0, 250) など) も入れる
    full[0, 0] = (0, 0, 250, 255)
    for count in (1, 3, 4):
        image = full[:, :, :count]
        for channels in (1, 3):
            matched = match_channels(image, channels)
            assert matched.dtype == np.uint8
            if channels == 1:
                assert matched.shape == (40, 50)
                theirs = gray_step(image[:, :, 0] if count == 1 else image,
                                   {}, {})
            else:
                assert matched.shape == (40, 50, 3)
                theirs = rgb_step(image[:, :, 0] if count == 1 else image,
                                  {}, {})
            assert np.array_equal(matched, theirs)
    # 2 次元の灰色, 2 チャンネル (LA) からも同じ
    flat = full[:, :, 0]
    assert match_channels(flat, 1) is not None
    assert np.array_equal(match_channels(flat, 1), flat)
    assert np.array_equal(
        match_channels(flat, 3), rgb_step(flat, {}, {})
    )
    pair = full[:, :, :2]
    assert np.array_equal(match_channels(pair, 1), pair[:, :, 0])
    assert np.array_equal(
        match_channels(pair, 3), np.stack([pair[:, :, 0]] * 3, axis=2)
    )

    # そろえない入力はそのまま返す
    assert match_channels(full, None) is full
    assert match_channels(full, 4) is full
    five = rng.integers(0, 256, (4, 5, 5), dtype=np.uint8)
    assert match_channels(five, 3) is five
    vector = np.arange(5)
    assert match_channels(vector, 3) is vector

    # ItemReader は画像で shape が (高さ, 幅, チャンネル) のときだけ
    # チャンネル数を取る
    class Stub:
        def load_item(self, index):
            return full

    def reader(entry):
        return ItemReader(
            Stub(), {"format_version": 2, "entries": {"x": entry}}, "x"
        )

    assert reader({"kind": "image", "shape": [8, 8, 3]}).channels == 3
    assert reader({"kind": "image", "shape": [8, 8]}).channels is None
    assert reader({"kind": "image"}).channels is None
    assert reader({"kind": "points", "shape": [8, 8, 3]}).channels is None
    assert reader({"kind": "image", "shape": [8, 8, 3]})[0].shape == (
        40, 50, 3
    )
    assert reader({"kind": "image", "shape": [8, 8, 4]})[0] is full


def test_wide_png_channels(tmp_path: Path) -> None:
    """
    16 ビットの PNG を ML-EDA が読んだ形から, 学習のチャンネル数に
    そろえられることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 16 ビットの灰色は ML-EDA の read_image が 2 次元の uint8 にする
    values = np.linspace(0, 65535, 24 * 32).reshape(24, 32).astype(np.uint16)
    path = tmp_path / "wide.png"
    Image.fromarray(values).save(path)
    image = ml_eda.read_image(path)
    assert image.dtype == np.uint8 and image.ndim == 2
    assert np.array_equal(match_channels(image, 1), image)
    assert match_channels(image, 3).shape == (24, 32, 3)


def write_folder_dataset(path: Path, inputs: list[str]) -> Path:
    """
    入力の項目がディレクトリのバージョン 2 のデータセットを小さく作る関数

    Parameters
    ----------
    path: Path
        データセットのディレクトリ
    inputs: list[str]
        入力の項目の名前 (どれもディレクトリ. 正解は 1 つのファイル)

    Returns
    ----------
    path: Path
        データセットのディレクトリ
    """
    # 件 a と b は学習用, c は検証用, d はテスト用. e は場所が無く, f は空
    entries = {
        name: {"kind": "image", "role": "input", "placement": "directory"}
        for name in inputs
    }
    entries["label"] = {"kind": "mask", "role": "target", "placement": "file"}
    splits = {"a": "train", "b": "train", "c": "valid", "d": "test",
              "e": "train", "f": "valid"}
    rows = []
    for index, (item, split) in enumerate(splits.items()):
        row = {"id": item, "split": split}
        for name in inputs:
            place = f"items/{index:06d}/{name}"
            row[name] = place
            if item == "e":
                continue
            (path / place).mkdir(parents=True)
            if item != "f":
                (path / place / "view.bin").write_bytes(
                    f"{item}-{name}".encode()
                )
                (path / place / "sub").mkdir()
                (path / place / "sub" / "depth.bin").write_bytes(b"0")
        row["label"] = f"items/{index:06d}/label.png"
        (path / f"items/{index:06d}").mkdir(parents=True, exist_ok=True)
        (path / row["label"]).write_bytes(b"label")
        rows.append(row)
    pd.DataFrame(rows).to_csv(path / "items.csv", index=False)
    info = {"format_version": 2, "name": path.name, "role": "predict",
            "target": {"kind": "mask", "entries": ["label"]},
            "entries": entries, "items": "items.csv"}
    (path / "dataset.yaml").write_text(yaml.safe_dump(info),
                                       encoding="utf-8")

    return path


@pytest.mark.parametrize("inputs", [["capture"], ["left", "right"]])
def test_folder_inputs_learned(tmp_path: Path, inputs: list[str]) -> None:
    """
    入力がディレクトリの件と, 入力の項目が複数の件で, 書く側と読む側の指紋が
    一致し, 場所の無い件と空のディレクトリの件は空になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    inputs: list[str]
        入力の項目の名前

    Returns
    ----------
    None
    """
    # 学習用と検証用の指紋を書く (場所の無い件と空の件は書かない)
    dataset = load_items(write_folder_dataset(tmp_path / "data", inputs))
    out = tmp_path / "bundle"
    out.mkdir()
    assert write_item_learned(dataset, out)
    assert (out / LEARNED_FILE).is_file()
    known = read_learned(out)
    assert known is not None
    assert len(known["train"]) == 2 and len(known["valid"]) == 1

    # データセットを渡したときと同じ読み方で場所を求めて比べる
    bundle = types.SimpleNamespace(
        dataset=types.SimpleNamespace(info=dataset.info)
    )
    frame = dataset.items.reset_index(drop=True)
    places = item_places(bundle, tmp_path / "data", frame)
    assert places is not None
    splits = learned_files(known, places, [""] * len(frame))
    assert dict(zip(frame["id"], splits)) == {
        "a": "train", "b": "train", "c": "valid", "d": "", "e": "", "f": ""
    }

    # 中身を変えた件は学習に使っていない件
    (tmp_path / "data" / "items" / "000000" / inputs[0] / "view.bin"
     ).write_bytes(b"changed")
    splits = learned_files(known, places, [""] * len(frame))
    assert splits[0] == "" and splits[1] == "train"

