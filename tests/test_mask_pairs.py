"""
画像の領域を予測する推論パッケージを, 画像と領域のファイルの組で測り, 学習の
段階と同じ IoU の分子と分母が 1 件ごとに返ることを確認するテスト
"""

import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
from ml_eda import export_capture_clouds, export_image_masks, load_items
from ml_eda.synthetic import write_shape_captures
from ml_modelcontrol import build_model
from test_items_bundle import cloud_spec

from ml_inference import (
    NoRecentPeriod, load_bundle, make_bundle, mask_pairs, measure_bundle,
    predict
)
from ml_inference.items import mean_iou
from ml_inference.learned import LEARNED_FILE
from ml_inference.measure import measurable_metrics

# 画像の読み書き (任意の依存. 無い環境では飛ばす)
Image = pytest.importorskip("PIL.Image")

# 学習用, 検証用, テスト用に分ける割合
SPLIT = {"method": "random", "valid": 0.2, "test": 0.3, "seed": 0}

# 領域の値の名前
ONE, TWO = {1: "きず"}, {1: "きず", 2: "汚れ"}

# 塗る四角 (上, 左, 高さ, 幅)
Box = tuple[int, int, int, int]


def write_pair(
    root: Path, name: str, seen: Optional[Box], right: Optional[Box],
    value: int = 1, number: int = 0, size: tuple[int, int] = (16, 20),
    mask: str = "{}.png"
) -> None:
    """
    モデルに見える四角と, 正解の四角を決めて, 画像と領域を書く関数

    Parameters
    ----------
    root: Path
        images と masks を置くフォルダ
    name: str
        画像の名前 (拡張子を除いた場所)
    seen: Optional[Box]
        color_model が領域と予測する四角 (None なら無い)
    right: Optional[Box]
        正解の四角 (None なら背景だけ)
    value: int = 1
        領域の値
    number: int = 0
        画像を件ごとに変える乱数の種
    size: tuple[int, int] = (16, 20)
        画像の (高さ, 幅)
    mask: str = "{}.png"
        領域のファイルの名前 (空の文字なら書かない)

    Returns
    ----------
    None
    """
    # 背景は暗い色で, 四角は値ごとに決めた色だけを明るくする
    image = np.random.default_rng(number).integers(0, 60, (*size, 3))
    truth = np.zeros(size, dtype=np.uint8)
    if seen is not None:
        top, left, height, width = seen
        image[top:top + height, left:left + width, value - 1] = 255
    if right is not None:
        top, left, height, width = right
        truth[top:top + height, left:left + width] = value
    place = root / "images" / f"{name}.png"
    place.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8)).save(place)
    if mask:
        place = root / "masks" / mask.format(name)
        place.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(truth).save(place)


def write_scenes(
    root: Path, count: int = 20, classes: int = 1, start: int = 0,
    **settings: Any
) -> Path:
    """
    予測と正解が件ごとに少しずつずれる画像と領域を書く関数

    Parameters
    ----------
    root: Path
        images と masks を置くフォルダ
    count: int = 20
        件の数
    classes: int = 1
        背景のほかのクラスの数
    start: int = 0
        件の番号の始まり (名前と画像の中身が変わる)
    **settings: Any
        write_pair の size と mask

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    for number in range(start, start + count):
        write_pair(root, f"写真{number:02}", (2, 2, 6, 6),
                   (2, 2 + number % 4, 6, 6), 1 + number % classes, number,
                   **settings)

    return root


def color_model(
    path: Path, classes: int = 1, bias: float = 0.5
) -> tuple[dict, Path]:
    """
    明るい色の画素を領域と予測するモデルの定義と重みを作る関数

    Parameters
    ----------
    path: Path
        重みを書くファイル
    classes: int = 1
        背景のほかのクラスの数
    bias: float = 0.5
        背景と予測する明るさの上限 (1 を超えると, 全て背景と予測する)

    Returns
    ----------
    model: tuple[dict, Path]
        ML-ModelControl の定義と重みの場所
    """
    spec = {
        "format_version": 1, "name": "color",
        "inputs": {"image": {"shape": [2, 3, 16, 20]}},
        "nodes": {"head": {
            "unit": "nn.Conv2d", "inputs": "image",
            "params": {"in_channels": 3, "out_channels": classes + 1,
                       "kernel_size": 1}
        }},
        "outputs": {"logits": "head"},
    }
    weight = torch.zeros(classes + 1, 3, 1, 1)
    for value in range(classes):
        weight[value + 1, value] = 1.0
    state = dict(zip(build_model(spec, seed=0).state_dict(), (
        weight, torch.tensor([bias] + [0.0] * classes)
    )))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)

    return spec, path


def color_bundle(
    place: Path, raw: Path, names: Optional[dict] = None, bias: float = 0.5,
    size: Optional[tuple[int, int]] = None, **settings: Any
) -> Path:
    """
    画像と領域のフォルダから, 明るい色を予測する推論パッケージを作る関数

    Parameters
    ----------
    place: Path
        データセットと推論パッケージを置くディレクトリ
    raw: Path
        images と masks を並べたフォルダ
    names: Optional[dict] = None
        領域の値の名前 (省くと ONE)
    bias: float = 0.5
        color_model の bias
    size: Optional[tuple[int, int]] = None
        書き出しでそろえる大きさ (高さ, 幅)
    **settings: Any
        export_image_masks の split, groups, mask_suffix

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    names = names or ONE
    steps = None if size is None else {"image": [
        {"op": "resize", "width": size[1], "height": size[0]}
    ]}
    export_image_masks(
        raw / "images", raw / "masks", place / "dataset", item_steps=steps,
        classes={0: "背景", **names}, **{"split": SPLIT, **settings}
    )
    spec, weights = color_model(place / "weights.pt", len(names), bias)
    make_bundle(place / "bundle", spec, place / "dataset", weights)

    return place / "bundle"


def pixels(raw: Path, name: str, output: np.ndarray, value: int) -> list:
    """
    1 件の重なりと和の画素数を, ライブラリの関数を使わずに数える関数

    Parameters
    ----------
    raw: Path
        images と masks を並べたフォルダ
    name: str
        画像の名前 (拡張子を除いたもの)
    output: np.ndarray
        予測した領域の値
    value: int
        数えるクラスの領域の値

    Returns
    ----------
    counts: list
        重なりと和の画素数
    """
    truth = np.array(Image.open(raw / "masks" / f"{name}.png"))
    both = either = 0
    for guess, right in zip(output.ravel(), truth.ravel()):
        if right in (0, 1, 2):
            both += int(guess == value and right == value)
            either += int(guess == value or right == value)

    return [float(both), float(either)]


@pytest.mark.parametrize("size", [None, (12, 16)])
@pytest.mark.parametrize("names", [ONE, TWO])
def test_counts_match_the_training_stage(
    tmp_path: Path, names: dict, size: Optional[tuple[int, int]]
) -> None:
    """
    1 件ごとの分子と分母が, 推論した領域を元の画像の大きさで数えたものと同じで,
    分子の和を分母の和で割ると学習の段階の IoU になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: dict
        領域の値の名前
    size: Optional[tuple[int, int]]
        書き出しでそろえる大きさ

    Returns
    ----------
    None
    """
    raw = write_scenes(tmp_path / "raw", classes=len(names))
    bundle = load_bundle(color_bundle(tmp_path, raw, names, size=size))
    data = write_scenes(tmp_path / "new", 9, len(names), 100, size=(32, 26))
    table = predict(bundle, data / "images")
    outputs = dict(zip((Path(name).stem for name in table["path"]),
                       table["output"]))

    # どのクラスも, 1 件ずつ画素を数えた数と同じ
    sums = np.zeros((2, 1 + len(names)))
    for value, name in names.items():
        result = measure_bundle(bundle, data, "iou", positive=name,
                                id_column="id")
        assert result["left_out"] == {"failed": 0, "unlabeled": 0,
                                      "learned": 0}
        found = {item["id"]: item["values"]["iou"]
                 for item in result["items"]}
        assert found == {stem: pixels(data, stem, output, value)
                         for stem, output in outputs.items()}
        sums[:, value] = np.sum(list(found.values()), axis=0)
        assert 0 < sums[0, value] < sums[1, value]

    # まとめた値は, 学習の段階の IoU の求め方と同じ
    values = [0, *names]
    counts = np.zeros((3, len(values)))
    counts[:2] = sums
    ratios = [sums[0, value] / sums[1, value] for value in names]
    assert mean_iou(counts, values) == pytest.approx(np.mean(ratios))


def test_same_value_as_the_bundle_check(tmp_path: Path) -> None:
    """
    検証用の画像を測ると, 推論パッケージを作るときに実験の記録と比べる IoU と
    同じ値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    raw = write_scenes(tmp_path / "raw")
    path = color_bundle(tmp_path, raw)
    bundle = load_bundle(path)
    items = load_items(tmp_path / "dataset").items
    valid = set(items["id"][items["split"] == "valid"])
    assert len(valid) == 4

    # 検証用の画像は学習に使った件なので, 記録を消したものとして測る
    (path / "dataset" / LEARNED_FILE).unlink()
    result = measure_bundle(bundle, raw, "iou", id_column="id")
    assert not result["learned_checked"] and len(result["items"]) == 20
    pairs = [item["values"]["iou"] for item in result["items"]
             if item["id"] in valid]
    both, either = np.sum(pairs, axis=0)
    assert bundle.info["check"]["split"] == "valid"
    assert both / either == pytest.approx(bundle.info["check"]["value"])


def test_empty_images_and_unknown_values(tmp_path: Path) -> None:
    """
    予測にも正解にも無い画像は分子も分母も 0 になり, 推論パッケージの答えに
    無い正解の値の画素は数えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = color_bundle(tmp_path, write_scenes(tmp_path / "raw"))
    data, box = tmp_path / "new", (2, 2, 4, 4)
    write_pair(data, "a", None, None, number=50)
    write_pair(data, "b", box, None, number=51)
    write_pair(data, "c", None, box, number=52)
    write_pair(data, "d", box, box, number=53)

    # 見えている四角の左の半分を, 学習に無い値 255 で塗る
    truth = np.zeros((16, 20), dtype=np.uint8)
    truth[2:6, 2:6] = 1
    truth[2:6, 2:4] = 255
    write_pair(data, "e", box, None, number=54)
    Image.fromarray(truth).save(data / "masks" / "e.png")
    result = measure_bundle(path, data, ["iou", "miou"])
    assert [item["values"]["iou"] for item in result["items"]] == [
        [0.0, 0.0], [0.0, 16.0], [0.0, 16.0], [16.0, 16.0], [8.0, 8.0]
    ]
    assert result["unknown_values"] == {"255": 1}
    assert result["unknown_classes"] == {} and result["unit"] == "件"

    # クラスが 1 つなら, 平均も同じ値
    assert all(item["values"]["iou"] == item["values"]["miou"]
               for item in result["items"])


def test_class_to_measure(tmp_path: Path) -> None:
    """
    測るクラスを名前と領域の値で選べ, 選ばないか選べないクラスなら, 選べる
    クラスを並べて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    raw = write_scenes(tmp_path / "raw", classes=2)
    two = color_bundle(tmp_path / "two", raw, TWO)
    data = write_scenes(tmp_path / "new", 6, 2, 100)

    def values(positive: Any, path: Path = two) -> list:
        """
        選んだクラスの, 件ごとの分子と分母を返す関数

        Parameters
        ----------
        positive: Any
            測るクラス
        path: Path = two
            推論パッケージ

        Returns
        ----------
        values: list
            件ごとの分子と分母
        """
        items = measure_bundle(path, data, "iou", positive=positive)["items"]

        return [item["values"]["iou"] for item in items]

    assert values("汚れ") == values(2) == values("2") == values(2.0)
    assert values("きず") == values(1) != values(2)

    # 数字の名前は, 値より先に名前として見る
    digits = color_bundle(tmp_path / "digits", raw, {1: "2", 2: "1"})
    assert values("2", digits) == values(1)

    # 選ばない場合, 背景, 知らない名前, 平均
    choices = "きず \\(領域の値 1\\)、汚れ \\(領域の値 2\\)"
    for positive in (None, "", "背景", 0, "ひび", 3):
        with pytest.raises(ValueError, match=choices):
            values(positive)
    assert measurable_metrics(load_bundle(two)) == ("iou",)
    with pytest.raises(ValueError, match="miou は全ての件をまとめて.*iou を"):
        measure_bundle(two, data, "miou", positive=1)
    with pytest.raises(ValueError, match="accuracy を測れません.*iou を"):
        measure_bundle(two, data, "accuracy", positive=1)


def test_places_of_images_and_masks(tmp_path: Path) -> None:
    """
    フォルダの渡し方と, 領域の置き場所や名前が違っても, 同じ組なら同じ結果に
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = color_bundle(tmp_path, write_scenes(tmp_path / "raw"))
    data = write_scenes(tmp_path / "new", 6, start=100)
    result = measure_bundle(path, data, "iou")
    assert [item["id"] for item in result["items"]] == list("012345")
    assert measure_bundle(path, str(data / "images"), "iou") == result

    # 領域だけが別の場所にあり, 名前の終わりに文字が付く
    other = tmp_path / "other"
    write_scenes(other / "写真", 6, start=100, mask="{}_mask.png")
    (other / "写真" / "images").rename(other / "撮影")
    options = {"masks": str(other / "写真" / "masks"), "mask_suffix": "_mask"}
    assert measure_bundle(path, other / "撮影", "iou", options) == result

    # 学習のときの名前の終わりは, 渡さなくても使う
    named = write_scenes(tmp_path / "named", mask="{}_mask.png")
    suffixed = color_bundle(tmp_path / "suffixed", named, mask_suffix="_mask")
    both = write_scenes(tmp_path / "both", 6, start=100, mask="{}_mask.png")
    for place in (data, both):
        assert measure_bundle(suffixed, place, "iou") == result

    # 画像か領域の 1 画素が変われば, 違うデータ
    truth = np.array(Image.open(data / "masks" / "写真100.png"))
    truth[0, 0] = 1
    Image.fromarray(truth).save(data / "masks" / "写真100.png")
    changed = measure_bundle(path, data, "iou")
    assert changed["data_version"] != result["data_version"]


def test_same_files_as_the_export(tmp_path: Path) -> None:
    """
    組にするファイルの範囲が, ML-EDA の学習用の書き出しと同じことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = color_bundle(tmp_path, write_scenes(tmp_path / "raw"))
    data, box = tmp_path / "new", (2, 2, 4, 4)
    names = ("直下", "一段/下", "二段/下/の下", ".隠し/中", ".隠した",
             "node_modules/道具")
    for number, name in enumerate(names):
        write_pair(data, name, box, box, number=60 + number)
    write_pair(data, "領域なし", box, box, number=80, mask="")
    write_pair(data, "画像なし", box, box, number=81)
    (data / "images" / "画像なし.png").unlink()
    (data / "images" / "メモ.txt").write_text("画像ではない")

    # 別のフォルダを指すリンクは, 画像も領域も使わない
    write_pair(tmp_path / "far", "遠く", box, box, number=82)
    write_pair(tmp_path / "far", "領域だけ遠く", box, box, number=83)
    for folder, name in (("images", "遠く"), ("masks", "遠く"),
                         ("masks", "領域だけ遠く")):
        os.symlink(tmp_path / "far" / folder / f"{name}.png",
                   data / folder / f"{name}.png")
    (data / "images" / "領域だけ遠く.png").write_bytes(
        (tmp_path / "far" / "images" / "領域だけ遠く.png").read_bytes()
    )
    export_image_masks(data / "images", data / "masks", tmp_path / "check",
                       split={"method": "none"})
    exported = load_items(tmp_path / "check").items["id"].tolist()
    result = measure_bundle(path, data, "iou", id_column="id")
    assert [item["id"] for item in result["items"]] == sorted(exported)
    assert sorted(exported) == sorted(["直下", "下"])
    assert result["left_out"]["unlabeled"] == 2


def test_learned_images_are_not_counted(tmp_path: Path) -> None:
    """
    学習か検証に使った画像は, 名前が変わっていても, 大きさをそろえて学習して
    いても数えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    raw = write_scenes(tmp_path / "raw")
    for place, size in ((tmp_path / "plain", None),
                        (tmp_path / "stepped", (12, 16))):
        path = color_bundle(place, raw, size=size)
        items = load_items(place / "dataset").items
        tested = sorted(items["id"][items["split"] == "test"])
        assert len(tested) == 6
        result = measure_bundle(path, raw, "iou", id_column="id")
        assert [item["id"] for item in result["items"]] == tested
        assert result["left_out"]["learned"] == 14
        assert result["learned_checked"]

        # 学習に使った画像の名前だけを変えたもの
        used = items["id"][items["split"] == "train"].iloc[0]
        renamed = place / "renamed"
        for folder, name in (("images", used), ("masks", used),
                             ("images", tested[0]), ("masks", tested[0])):
            target = renamed / folder / f"新{name}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((raw / folder / f"{name}.png").read_bytes())
        result = measure_bundle(path, renamed, "iou", id_column="id")
        assert [item["id"] for item in result["items"]] == [f"新{tested[0]}"]

        # 記録の無い推論パッケージ
        (path / "dataset" / LEARNED_FILE).unlink()
        result = measure_bundle(path, raw, "iou")
        assert len(result["items"]) == 20 and not result["learned_checked"]


def test_columns_of_items(tmp_path: Path) -> None:
    """
    まとまりを groups で渡せ, 無い列と, 領域では使えない引数は理由を添えて断る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = color_bundle(tmp_path, write_scenes(tmp_path / "raw"))
    data = write_scenes(tmp_path / "new", 3, start=100)
    groups = {"写真100": "甲", "写真101": 7, "ほか": "乙"}
    result = measure_bundle(path, data, "iou", {"groups": groups},
                            group_column="group", target="mask")
    assert [item["groups"] for item in result["items"]] == [
        {"group": "甲"}, {"group": "7"}, {"group": None}
    ]
    with pytest.raises(ValueError, match="まとまりの列 group がありません"):
        measure_bundle(path, data, "iou", group_column="group")
    with pytest.raises(ValueError, match="時刻の列 at がありません"):
        measure_bundle(path, data, "iou", time_column="at")
    with pytest.raises(ValueError, match="正解の列 label は選べません"):
        measure_bundle(path, data, "iou", target="label")
    with pytest.raises(NoRecentPeriod):
        measure_bundle(path, data, "iou", period={"start": "", "end": ""})
    with pytest.raises(ValueError, match="使えない設定.*classes"):
        measure_bundle(path, data, "iou", {"classes": ONE})
    with pytest.raises(ValueError, match="辞書で渡してください"):
        measure_bundle(path, data, "iou", {"groups": ["甲"]})


def test_folders_not_paired(tmp_path: Path) -> None:
    """
    画像と領域を組にできないデータは, 直し方を添えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = color_bundle(tmp_path, write_scenes(tmp_path / "raw"))
    data = write_scenes(tmp_path / "new", 3, start=100)
    alone = tmp_path / "alone"
    write_pair(alone, "a", None, None, mask="")
    loose = write_scenes(tmp_path / "loose", 2, mask="{}_mask.png")
    twice = write_scenes(tmp_path / "twice", 2)
    write_pair(twice, "下/写真00", None, None)
    cases = [
        (alone, None, "画像と領域のフォルダが分かりません"),
        (data / "masks", None, "画像と領域のフォルダが分かりません"),
        (data, {"masks": str(tmp_path / "無い")}, "フォルダが分かりません"),
        (load_bundle(path).dataset.info, None, "フォルダが分かりません"),
        (tmp_path / "無い", None, "無い がありません"),
        (tmp_path / "dataset", None, "書き出した後のデータセット"),
        (loose, None, "同じ画像と領域がありません.*mask_suffix"),
        (twice, None, "写真00.*2 つあります"),
    ]
    for source, options, message in cases:
        with pytest.raises(ValueError, match=message):
            measure_bundle(path, source, "iou", options)


def test_masks_that_do_not_fit(tmp_path: Path) -> None:
    """
    画像と画素の合わない領域は, ファイルの名前と直し方を添えて断り, 読めない
    画像は予測できなかった件に数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = color_bundle(tmp_path, write_scenes(tmp_path / "raw"))
    data = write_scenes(tmp_path / "new", 3, start=100)
    image, mask = (data / folder / "写真101.png"
                   for folder in ("images", "masks"))
    drawn, truth = Image.open(image).copy(), Image.open(mask).copy()

    # カラーの領域, 大きさの違う領域, 壊れた領域
    drawn.save(mask)
    with pytest.raises(ValueError, match="写真101.png の領域は 1 チャンネル"):
        measure_bundle(path, data, "iou")
    truth.resize((10, 8)).save(mask)
    with pytest.raises(ValueError, match="写真101.png.*大きさが違います"):
        measure_bundle(path, data, "iou")
    mask.write_bytes(b"broken")
    with pytest.raises(ValueError, match="写真101.png を読めません"):
        measure_bundle(path, data, "iou")
    truth.save(mask)

    # 見るときに回す向きの付いた画像 (領域が無ければ, 正解の無い件)
    turned = Image.Exif()
    turned[0x0112] = 3
    drawn.save(image, exif=turned)
    with pytest.raises(ValueError, match="写真101.png.*EXIF"):
        measure_bundle(path, data, "iou")
    mask.rename(tmp_path / "away.png")
    assert measure_bundle(path, data, "iou")["left_out"] == {
        "failed": 0, "unlabeled": 1, "learned": 0
    }
    (tmp_path / "away.png").rename(mask)

    # 読めない画像
    image.write_bytes(b"broken")
    result = measure_bundle(path, data, "iou", id_column="id")
    assert result["left_out"] == {"failed": 1, "unlabeled": 0, "learned": 0}
    assert [item["id"] for item in result["items"]] == ["写真100", "写真102"]


def test_few_images_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画像を少しずつ推論し, 1 度に渡す件数を変えても同じ数になり, 数えない件は
    推論せず, 数にならない予測は予測できなかった件に数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論の関数の差し替え

    Returns
    ----------
    None
    """
    raw = write_scenes(tmp_path / "raw")
    path = color_bundle(tmp_path, raw)
    data = write_scenes(tmp_path / "new", 20, start=100)
    counts: list[int] = []
    infer = mask_pairs.infer_arrays

    def counted(bundle: Any, arrays: list, *rest: Any) -> tuple:
        """
        渡した画像の数を残してから推論する関数

        Parameters
        ----------
        bundle: Any
            推論パッケージ
        arrays: list
            画像
        *rest: Any
            ほかの引数

        Returns
        ----------
        outputs: tuple
            infer_arrays の結果
        """
        counts.append(len(arrays))

        return infer(bundle, arrays, *rest)

    monkeypatch.setattr(mask_pairs, "infer_arrays", counted)
    result = measure_bundle(path, data, "iou")
    assert counts == [16, 4]
    assert measure_bundle(path, data, "iou", batch_size=3) == result
    counts.clear()
    measure_bundle(path, raw, "iou")
    assert sum(counts) == 6

    # 重みが壊れていて, 出力が数にならない
    broken = color_bundle(tmp_path / "broken", raw, bias=float("nan"))
    result = measure_bundle(broken, data, "iou")
    assert result["left_out"]["failed"] == 20 and result["items"] == []


def test_point_clouds_are_not_measured(tmp_path: Path) -> None:
    """
    点群を予測する推論パッケージは, 測れる種類を添えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    raw = write_shape_captures(tmp_path / "raw", count=4, seed=0, points=80,
                               views=2)
    export_capture_clouds(raw["captures"], raw["clouds"], tmp_path / "data")
    spec = cloud_spec(8)
    torch.save(build_model(spec, seed=0).state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "data",
                tmp_path / "w.pt",
                items={"options": {"points": 64, "target_points": 16}})
    with pytest.raises(ValueError, match="まだ評価で測れません.*画像の領域"):
        measure_bundle(tmp_path / "bundle", raw["captures"], "iou")
