"""
画像と正解の領域の組のフォルダから評価に使う件を取り分け, 残りで学習した次の
モデルと同じ画像で比べられることを確認するテスト
"""

import errno
import os
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
from ml_eda import export_capture_clouds, export_image_masks, load_items
from ml_eda.synthetic import write_shape_captures
from ml_modelcontrol import build_model
from test_items_bundle import cloud_spec
from test_mask_pairs import SPLIT, color_bundle, write_pair, write_scenes

from ml_inference import (
    folder_sides, make_bundle, measure_bundle, set_aside_rows
)
from ml_inference.learned import LEARNED_FILE

# 画像の読み書き (任意の依存. 無い環境では飛ばす)
Image = pytest.importorskip("PIL.Image")


def contents(root: Path) -> dict[str, tuple[bytes, int]]:
    """
    フォルダの全てのファイルの中身と更新の時刻を返す関数

    Parameters
    ----------
    root: Path
        フォルダ

    Returns
    ----------
    found: dict[str, tuple[bytes, int]]
        フォルダからの場所から, 中身と時刻への辞書
    """
    found = {
        path.relative_to(root).as_posix(): (
            path.read_bytes(), path.stat().st_mtime_ns
        )
        for path in sorted(root.rglob("*")) if path.is_file()
    }

    return found


def stems(side: dict, folder: str = "images") -> list[str]:
    """
    取り分けた側にあるファイルの, 拡張子を除いた名前を返す関数

    Parameters
    ----------
    side: dict
        set_aside_rows の evaluation か rest
    folder: str = "images"
        images か masks

    Returns
    ----------
    names: list[str]
        名前の順の名前
    """
    names = sorted(path.stem for path in (Path(side["path"]) / folder).rglob(
        "*"
    ) if path.is_file())

    return names


def split_names(place: Path, *names: str) -> list[str]:
    """
    color_bundle が書いたデータセットの, 選んだ分割の件の名前を返す関数

    Parameters
    ----------
    place: Path
        color_bundle に渡したディレクトリ
    *names: str
        分割の名前

    Returns
    ----------
    found: list[str]
        名前の順の名前
    """
    items = load_items(place / "dataset").items
    found = sorted(items["id"][items["split"].isin(names)])

    return found


def copy_pair(raw: Path, name: str, new: str) -> None:
    """
    組の画像と領域を, 別の名前で同じフォルダに写す関数

    Parameters
    ----------
    raw: Path
        images と masks を並べたフォルダ
    name: str
        元の名前 (拡張子を除いたもの)
    new: str
        新しい名前

    Returns
    ----------
    None
    """
    for folder in ("images", "masks"):
        shutil.copy(raw / folder / f"{name}.png", raw / folder / f"{new}.png")


@pytest.mark.parametrize("size", [None, (12, 16)])
@pytest.mark.parametrize("mask", ["{}.png", "{}_mask.png"])
def test_next_model_is_compared_on_same_images(
    tmp_path: Path, size: Optional[tuple[int, int]], mask: str
) -> None:
    """
    残りの側で学習した次のモデルを, 前のモデルと同じ画像で測れ, 元のフォルダは
    変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    size: Optional[tuple[int, int]]
        書き出しでそろえる大きさ
    mask: str
        領域のファイルの名前

    Returns
    ----------
    None
    """
    # 前のモデル
    raw = write_scenes(tmp_path / "写真", mask=mask)
    suffix = mask.removeprefix("{}").removesuffix(".png")
    first = color_bundle(tmp_path / "first", raw, size=size,
                         mask_suffix=suffix)
    before = contents(raw)
    result = set_aside_rows(first, raw, tmp_path / "out")
    assert result["reason"] is None and result["unit"] == "件"
    assert contents(raw) == before

    # 評価は前のモデルのテスト用だけで, 画像と領域が同じ名前でそろう
    evaluation, rest = result["evaluation"], result["rest"]
    assert stems(evaluation) == split_names(tmp_path / "first", "test")
    assert stems(rest) == split_names(tmp_path / "first", "train", "valid")
    assert result["excluded"] == 0
    for side, name in ((evaluation, "写真_evaluation"), (rest, "写真_rest")):
        assert Path(side["path"]) == (tmp_path / "out" / name).resolve()
        assert stems(side, "masks") == stems(side)
        assert side["rows"] == len(stems(side))
        assert side["options"] == {} and side["loader"] == "image_folder"

    # 次のモデルは, 残りの側を設定を足さずに書き出して学習する
    second = color_bundle(tmp_path / "second", Path(rest["path"]), bias=2.0)
    results = [measure_bundle(path, evaluation["path"], "iou", id_column="id")
               for path in (first, second)]
    for result in results:
        assert result["left_out"] == {"failed": 0, "unlabeled": 0,
                                      "learned": 0}
        assert result["learned_checked"]
        assert [item["id"] for item in result["items"]] == stems(evaluation)
    assert results[0]["data_version"] == results[1]["data_version"]

    # 次のモデルは全て背景と予測するので, 重なりが無い
    tops = [sum(item["values"]["iou"][0] for item in result["items"])
            for result in results]
    assert tops[0] > 0 and tops[1] == 0


def test_same_images_stay_on_one_side(tmp_path: Path) -> None:
    """
    学習に使った画像と同じ中身の画像は, 名前や形式や大きさが違っても評価に
    入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習に使う 1 枚は, 大きさを変えても画素の色が変わらない 1 色の画像
    raw = write_scenes(tmp_path / "raw")
    color_bundle(tmp_path / "names", raw)
    used = split_names(tmp_path / "names", "train")[0]
    Image.new("RGB", (20, 16), (255, 9, 9)).save(
        raw / "images" / f"{used}.png"
    )
    plain = color_bundle(tmp_path / "plain", raw)
    stepped = color_bundle(tmp_path / "stepped", raw, size=(8, 10))
    tested = split_names(tmp_path / "plain", "test")
    assert used in split_names(tmp_path / "stepped", "train")

    # 名前だけ, 形式だけ, 大きさだけが違う画像
    copy_pair(raw, used, "同じ中身")
    copy_pair(raw, tested[0], "評価と同じ中身")
    image = Image.open(raw / "images" / f"{used}.png")
    image.save(raw / "images" / "別の形式.bmp")
    shutil.copy(raw / "masks" / f"{used}.png", raw / "masks" / "別の形式.png")
    image.resize((40, 32)).save(raw / "images" / "倍.png")
    Image.open(raw / "masks" / f"{used}.png").resize((40, 32)).save(
        raw / "masks" / "倍.png"
    )

    # 元の大きさのまま学習したモデルには, 大きさの違う画像は別の画像
    for path, more in ((plain, ["倍"]), (stepped, [])):
        result = set_aside_rows(path, raw, tmp_path / f"{path.parent.name}2")
        assert stems(result["evaluation"]) == sorted(
            [*tested, "評価と同じ中身", *more]
        )


def test_groups_stay_on_one_side(tmp_path: Path) -> None:
    """
    まとまりごとに分けて学習したなら, 同じまとまりの画像を同じ側に入れ, まと
    まりが分からなければ取り分けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 4 枚ずつが同じ人. 学習の後に, 学習に使った人と新しい人の画像を足す
    raw = write_scenes(tmp_path / "raw", 32)
    groups = {f"写真{number:02}": f"人{number // 4}" for number in range(32)}
    path = color_bundle(tmp_path / "first", raw, groups=groups,
                        split={**SPLIT, "method": "group"})
    write_scenes(raw, 2, start=90)
    known = groups[split_names(tmp_path / "first", "train")[0]]
    groups = {**groups, "写真90": known, "写真91": "新しい人"}
    write_pair(raw, "領域なし", (2, 2, 6, 6), None, number=70, mask="")
    groups["領域なし"] = "新しい人"
    result = set_aside_rows(path, raw, tmp_path / "out", {"groups": groups})
    evaluation, rest = result["evaluation"], result["rest"]
    assert stems(evaluation) == sorted([
        *split_names(tmp_path / "first", "test"), "写真91", "領域なし"
    ])
    assert "写真90" in stems(rest)

    # それぞれの側のまとまりだけを返すので, 測るときと次の書き出しに渡せる
    for side in (evaluation, rest):
        assert side["options"] == {"groups": {
            name: groups[name] for name in stems(side)
        }}
    assert not set(evaluation["options"]["groups"].values()) & set(
        rest["options"]["groups"].values()
    )
    measured = measure_bundle(path, evaluation["path"], "iou",
                              evaluation["options"], id_column="id",
                              group_column="group")
    assert {item["id"]: item["groups"]["group"]
            for item in measured["items"]} == {
        name: group for name, group in evaluation["options"]["groups"].items()
        if name != "領域なし"
    }
    assert measured["left_out"]["unlabeled"] == 1
    export_image_masks(
        Path(rest["path"]) / "images", Path(rest["path"]) / "masks",
        tmp_path / "again", split={"method": "group"}, **rest["options"]
    )

    # まとまりが分からない
    for options in (None, {"groups": {}}, {"groups": {"ほか": "甲"}}):
        result = set_aside_rows(path, raw, tmp_path / "none", options)
        assert "options の groups" in result["reason"]
        assert result["evaluation"] is None
    del groups["写真91"]
    with pytest.raises(ValueError, match="1 枚あります \\(例: 写真91\\)"):
        set_aside_rows(path, raw, tmp_path / "none", {"groups": groups})
    assert not (tmp_path / "none").exists()


def test_groups_not_used_in_training(tmp_path: Path) -> None:
    """
    まとまりで分けずに学習したなら, 渡されたまとまりを選び方には使わず, 測る
    ときのために返すだけなことを確かめる関数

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
    tested = split_names(tmp_path, "test")
    groups = {tested[0]: "甲", tested[1]: "甲"}
    groups[split_names(tmp_path, "train")[0]] = "甲"
    result = set_aside_rows(path, raw, tmp_path / "out", {"groups": groups})
    assert stems(result["evaluation"]) == tested
    assert result["evaluation"]["options"] == {
        "groups": {tested[0]: "甲", tested[1]: "甲"}
    }

    # 片方の側にまとまりの分かる画像が無くても, 書いた後の確かめで断らない
    result = set_aside_rows(path, raw, tmp_path / "one",
                            {"groups": {tested[0]: "甲"}})
    assert result["rest"]["options"] == {"groups": {}}


def test_images_and_masks_without_a_partner(tmp_path: Path) -> None:
    """
    領域の無い画像は残りに入れ, 画像の無い領域とフォルダの外を指すリンクは
    どちらにも入れずに数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    raw, box = write_scenes(tmp_path / "raw"), (2, 2, 6, 6)
    path = color_bundle(tmp_path, raw)
    write_pair(raw, "領域なし", box, box, number=70, mask="")
    for name in ("画像なし", "これも画像なし"):
        write_pair(raw, name, box, box, number=71)
        (raw / "images" / f"{name}.png").unlink()
    write_pair(tmp_path / "far", "遠く", box, box, number=72)
    for folder in ("images", "masks"):
        os.symlink(tmp_path / "far" / folder / "遠く.png",
                   raw / folder / "遠く.png")

    # フォルダの中を指すリンクは, 指す先の画像を組にする
    write_pair(raw, "中/元", box, box, number=73)
    (raw / "images" / "中" / "元.png").rename(raw / "images" / "元.data")
    os.symlink(raw / "images" / "元.data", raw / "images" / "中" / "元.png")
    result = set_aside_rows(path, raw, tmp_path / "out")
    evaluation = Path(result["evaluation"]["path"])
    assert stems(result["evaluation"]) == sorted([
        *split_names(tmp_path, "test"), "元"
    ])
    assert "領域なし" in stems(result["rest"])
    assert "領域なし" not in stems(result["rest"], "masks")
    assert result["excluded"] == 3

    # 画像のフォルダの並びを保ち, 領域も同じ並びに置く
    for folder in ("images", "masks"):
        place = evaluation / folder / "中" / "元.png"
        assert place.is_file() and not place.is_symlink()


def test_data_changed_after_training(tmp_path: Path) -> None:
    """
    学習の後に足した画像は評価に入り, 学習に使った画像が 1 枚でも無いか変わって
    いれば取り分けず, 領域だけを直したものは取り分けることを確かめる関数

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
    write_scenes(raw, 2, start=90)
    used = split_names(tmp_path, "valid")[0]
    write_pair(raw, "直した領域", None, (0, 0, 3, 3))
    (raw / "masks" / "直した領域.png").replace(raw / "masks" / f"{used}.png")
    (raw / "images" / "直した領域.png").unlink()
    result = set_aside_rows(path, raw, tmp_path / "out")
    assert stems(result["evaluation"]) == sorted([
        *split_names(tmp_path, "test"), "写真90", "写真91"
    ])

    # 学習に使った画像が無い場合と, 書き換えた場合
    image = raw / "images" / f"{used}.png"
    kept = image.read_bytes()
    image.unlink()
    for _ in range(2):
        result = set_aside_rows(path, raw, tmp_path / "none")
        assert "一部が、このフォルダに見つかりません" in result["reason"]
        shutil.copy(raw / "images" / "写真90.png", image)
    image.write_bytes(kept)
    assert set_aside_rows(path, raw, tmp_path / "again")["reason"] is None


def test_reasons_not_set_aside(tmp_path: Path) -> None:
    """
    取り分けられない推論パッケージとデータは, 理由の文を返し, 何も書かない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    def reason_of(path: Path, raw: Path) -> str:
        """
        取り分けられない理由を返す関数

        Parameters
        ----------
        path: Path
            推論パッケージ
        raw: Path
            元のフォルダ

        Returns
        ----------
        reason: str
            理由の文
        """
        result = set_aside_rows(path, raw, tmp_path / "out")
        assert result["evaluation"] is None and result["rest"] is None
        assert result["excluded"] == 0 and result["unit"] == "件"
        assert not [name for name in os.listdir(tmp_path) if "out" in name]

        return result["reason"]

    # 全て学習に使っている
    raw = write_scenes(tmp_path / "raw")
    every = color_bundle(tmp_path / "every", raw,
                         split={**SPLIT, "test": 0.0})
    assert "全ての件を学習か検証に使っている" in reason_of(every, raw)

    # 学習に使った画像の記録が無い (前に作った推論パッケージ)
    for size in (None, (12, 16)):
        old = color_bundle(tmp_path / f"old{size}", raw, size=size)
        (old / "dataset" / LEARNED_FILE).unlink()
        assert "作り直すと、記録が残ります" in reason_of(old, raw)

    # 学習に使っていない画像の正解が, 背景だけか, 学習に無い値だけ
    path = color_bundle(tmp_path / "first", raw)
    for name in split_names(tmp_path / "first", "test"):
        Image.fromarray(np.full((16, 20), 9, dtype=np.uint8)).save(
            raw / "masks" / f"{name}.png"
        )
    assert "どれも背景だけ" in reason_of(path, raw)

    # 学習に使っていない画像に領域が無い
    for name in split_names(tmp_path / "first", "test"):
        (raw / "masks" / f"{name}.png").unlink()
    assert "評価に使える件がありません" in reason_of(path, raw)

    # 点群を予測する推論パッケージ
    clouds = write_shape_captures(tmp_path / "clouds", count=4, seed=0,
                                  points=80, views=2)
    export_capture_clouds(clouds["captures"], clouds["clouds"],
                          tmp_path / "points")
    spec = cloud_spec(8)
    torch.save(build_model(spec, seed=0).state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "points",
                tmp_path / "w.pt",
                items={"options": {"points": 64, "target_points": 16}})
    assert "まだ評価で測れません" in reason_of(
        tmp_path / "bundle", tmp_path / "clouds"
    )


def test_names_ending_like_masks(tmp_path: Path) -> None:
    """
    画像の名前の終わりが領域の名前の終わりと同じで, 置いた後に組にできなく
    なるなら取り分けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    raw = write_scenes(tmp_path / "raw", mask="{}_mask.png")
    path = color_bundle(tmp_path, raw, mask_suffix="_mask")
    write_pair(raw, "顔_mask", None, (2, 2, 6, 6), number=70,
               mask="{}_mask.png")
    result = set_aside_rows(path, raw, tmp_path / "out")
    assert "顔_mask" in result["reason"] and "「_mask」" in result["reason"]
    assert not (tmp_path / "out").exists()

    # 渡された文字ではなく, 学習のときの文字で確かめる
    for place in sorted((raw / "masks").iterdir()):
        place.rename(place.with_name(f"{place.stem[:-5]}_label.png"))
    options = {"mask_suffix": "_label"}
    result = set_aside_rows(path, raw, tmp_path / "out", options)
    assert "顔_mask" in result["reason"] and "「_mask」" in result["reason"]

    # その画像が無ければ取り分けられる
    (raw / "images" / "顔_mask.png").unlink()
    result = set_aside_rows(path, raw, tmp_path / "out", options)
    assert result["reason"] is None and result["excluded"] == 1
    assert stems(result["evaluation"], "masks") == split_names(tmp_path,
                                                               "test")


def test_places_to_read_and_write(tmp_path: Path) -> None:
    """
    images の場所や別の場所の領域を渡しても取り分けられ, 元のデータの中には
    書かず, 画素の合わない組は書きかけを残さずに断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    raw = write_scenes(tmp_path / "raw")
    path = color_bundle(tmp_path / "first", raw)
    whole = set_aside_rows(path, raw, tmp_path / "whole")
    result = set_aside_rows(path, raw / "images", tmp_path / "inner")
    assert Path(result["evaluation"]["path"]).name == "raw_evaluation"
    assert stems(result["evaluation"]) == stems(whole["evaluation"])

    # 画像と領域が離れた場所にある
    shutil.copytree(raw / "images", tmp_path / "撮影")
    shutil.copytree(raw / "masks", tmp_path / "正解")
    options = {"masks": str(tmp_path / "正解"), "mask_suffix": ""}
    result = set_aside_rows(path, tmp_path / "撮影", tmp_path / "apart",
                            options)
    assert Path(result["rest"]["path"]).name == "撮影_rest"
    assert result["rest"]["options"] == {}
    assert stems(result["rest"], "masks") == stems(whole["rest"], "masks")

    # 残りからもう一度取り分ける (次のモデルのテスト用だけが評価に入る)
    rest = Path(result["rest"]["path"])
    second = color_bundle(tmp_path / "second", rest)
    again = set_aside_rows(second, rest, tmp_path / "twice")
    assert Path(again["evaluation"]["path"]).name == "撮影_evaluation"
    assert stems(again["evaluation"]) == split_names(tmp_path / "second",
                                                     "test")

    # 元のデータの中
    for source, place in ((raw, raw), (raw / "images", raw / "masks"),
                          (tmp_path / "撮影", tmp_path / "正解")):
        given = options if source.name == "撮影" else None
        before = contents(place)
        with pytest.raises(ValueError, match="中には書き出せません"):
            set_aside_rows(path, source, place / "out", given)
        assert contents(place) == before

    # 組にできないデータと, 画素の合わない組
    with pytest.raises(ValueError, match="フォルダが分かりません"):
        set_aside_rows(path, raw / "images" / "写真00.png", tmp_path / "none")
    Image.new("L", (3, 3)).save(raw / "masks" / "写真00.png")
    with pytest.raises(ValueError, match="写真00.png.*大きさが違います"):
        set_aside_rows(path, raw, tmp_path / "none")
    assert not [name for name in os.listdir(tmp_path) if "none" in name]


def test_files_are_copied_when_not_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ハードリンクで置き, できない場所ではコピーし, コピーの中身が違うか途中で
    書けなくなったら, 書きかけを残さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ファイルを置く関数の差し替え

    Returns
    ----------
    None
    """
    raw = write_scenes(tmp_path / "raw")
    path = color_bundle(tmp_path, raw)
    linked = set_aside_rows(path, raw, tmp_path / "linked")
    name = stems(linked["evaluation"])[0]
    for folder in ("images", "masks"):
        assert os.path.samefile(
            raw / folder / f"{name}.png",
            Path(linked["evaluation"]["path"]) / folder / f"{name}.png"
        )

    def refuse(*places: Any) -> None:
        """
        ハードリンクを断る関数

        Parameters
        ----------
        *places: Any
            元の場所と置く場所

        Returns
        ----------
        None
        """
        raise OSError(errno.EXDEV, "別のディスクです")

    monkeypatch.setattr(folder_sides.os, "link", refuse)
    copied = set_aside_rows(path, raw, tmp_path / "copied")
    for side in ("evaluation", "rest"):
        before, after = (contents(Path(result[side]["path"]))
                         for result in (linked, copied))
        assert {name: value[0] for name, value in before.items()} == {
            name: value[0] for name, value in after.items()
        }

    # 中身の違うコピーと, 途中で空きが無くなった場所
    before = contents(raw)
    copy = shutil.copyfile
    count = [0]

    def spoiled(source: Path, place: Path) -> None:
        """
        最後の画像だけ, 中身を変えて写す関数

        Parameters
        ----------
        source: Path
            元のファイル
        place: Path
            置く場所

        Returns
        ----------
        None
        """
        count[0] += 1
        copy(source, place)
        if count[0] == 40:
            place.write_bytes(place.read_bytes() + b"0")

    monkeypatch.setattr(folder_sides.shutil, "copyfile", spoiled)
    result = set_aside_rows(path, raw, tmp_path / "none")
    assert count[0] == 40 and "違う値として読まれる" in result["reason"]

    def full(source: Path, place: Path) -> None:
        """
        途中から, 空きが無くて書けない関数

        Parameters
        ----------
        source: Path
            元のファイル
        place: Path
            置く場所

        Returns
        ----------
        None
        """
        count[0] += 1
        if count[0] > 50:
            raise OSError(errno.ENOSPC, "空きがありません")
        copy(source, place)

    monkeypatch.setattr(folder_sides.shutil, "copyfile", full)
    with pytest.raises(OSError, match="空きがありません"):
        set_aside_rows(path, raw, tmp_path / "none")
    assert not [name for name in os.listdir(tmp_path) if "none" in name]
    assert contents(raw) == before
