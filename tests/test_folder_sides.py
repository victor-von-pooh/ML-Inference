"""
画像か音声のフォルダから評価に使う件を取り分け, 残りで学習した次のモデルと同じ
件で比べられることを確認するテスト
"""

import errno
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import flat_spec
from ml_eda import export_dataset, load_data, load_dataset
from ml_modelcontrol import build_model
from test_audio import RATE, write_wave
from test_audio_output import gain_spec, gain_weights, pair_dataset
from test_measure import values_of
from test_truth_metric import write_segments
from torch import nn, optim

from ml_inference import (
    folder_sides, load_bundle, make_bundle, measure_answers, measure_bundle,
    set_aside_rows
)
from ml_inference.evaluation import EvaluationRows
from ml_inference.side_rules import NotSetAside

# 画像の読み書き (任意の依存. 無い環境では画像のテストを飛ばす)
Image = pytest.importorskip("PIL.Image")

# 学習用, 検証用, テスト用に分ける割合
SPLIT = {"method": "random", "valid": 0.2, "test": 0.3, "seed": 0}

# 音声の 1 件ごとの前処理 (0.1 秒にそろえる)
SOUND_STEPS = [{"op": "resample", "rate": RATE},
               {"op": "mix_channels", "channels": 1},
               {"op": "fix_length", "seconds": 0.1}]


def write_image(path: Path, light: bool, number: int) -> None:
    """
    明るいか暗い, 番号ごとに違う 8 x 8 の画像を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    light: bool
        明るい画像か
    number: int
        乱数の種

    Returns
    ----------
    None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng([number, light]).normal(0, 20, (8, 8, 3))
    pixels = np.clip((180 if light else 70) + noise, 0, 255)
    Image.fromarray(pixels.astype(np.uint8)).save(path)


def write_sound(path: Path, light: bool, number: int) -> None:
    """
    波形が 0 より上か下に寄った, 番号ごとに違う音を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    light: bool
        上に寄った音か
    number: int
        乱数の種

    Returns
    ----------
    None
    """
    noise = np.random.default_rng([number, light]).normal(0, 0.1, (800, 1))
    write_wave(path, (0.3 if light else -0.3) + noise, RATE)


def write_folder(
    root: Path, layout: str, count: int = 20, start: int = 0
) -> None:
    """
    置き方の違う, 画像か音声の分類のフォルダを書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str
        classes (クラスのフォルダ), splits (train と test の中のクラスの
        フォルダ), csv と tsv (直下のラベルの表), metadata (直下の
        metadata.csv の kind が正解), sounds (音声のクラスのフォルダ),
        told (音声と, 正解の label を書いた metadata.csv)
    count: int = 20
        クラスごとの件の数
    start: int = 0
        件の番号の始まり (名前と中身が変わる)

    Returns
    ----------
    None
    """
    sound = layout in ("sounds", "told")
    write, end = (write_sound, "wav") if sound else (write_image, "png")
    rows = []
    for light, name in ((True, "明るい"), (False, "暗い")):
        for number in range(start, start + count):
            file = f"{name}{number:02}.{end}"
            place = {
                "classes": f"{name}/{file}", "sounds": f"{name}/{file}",
                "splits": f"{'train' if number % 4 else 'test'}/{name}/{file}"
            }.get(layout, f"files/{file}")
            write(root / place, light, number)
            rows.append((place, name, f"人{number // 4}", number))
    table = pd.DataFrame(rows, columns=["path", "label", "person", "age"])
    if layout == "csv":
        # ファイルの名前だけで画像を指す, cp932 の表
        table["path"] = table["path"].str.removeprefix("files/")
        table.to_csv(root / "labels.csv", index=False, encoding="cp932")
    elif layout == "tsv":
        table.to_csv(root / "labels.tsv", index=False, sep="\t")
    elif layout in ("metadata", "told"):
        named = {"path": "file_name"}
        if layout == "metadata":
            named["label"] = "kind"
        table.rename(columns=named).to_csv(root / "metadata.csv",
                                           index=False)


def recipe_of(layout: str, **changes: Any) -> dict:
    """
    write_folder のフォルダを学習用に書き出すレシピを返す関数

    Parameters
    ----------
    layout: str
        置き方
    **changes: Any
        変える項目

    Returns
    ----------
    recipe: dict
        レシピ
    """
    recipe = {
        "format_version": 1, "task": "classification", "split": SPLIT,
        "target": "kind" if layout == "metadata" else "label",
        "item_steps": SOUND_STEPS if layout in ("sounds", "told") else [
            {"op": "normalize"}
        ], **changes
    }

    return recipe


def trained(
    root: Path, name: str, source: Path, recipe: dict,
    options: Optional[dict] = None, steps: int = 60
) -> Path:
    """
    フォルダのデータを書き出してモデルを学習し, 推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        推論パッケージの名前
    source: Path
        学習のデータのフォルダ
    recipe: dict
        レシピ
    options: Optional[dict] = None
        読み込みの設定
    steps: int = 60
        重みを更新する回数

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    place = root / f"{name}_dataset"
    export_dataset(load_data(source, **(options or {})), recipe, place)
    dataset = load_dataset(place)
    x, y = dataset.arrays("train")
    spec = flat_spec(list(x.shape[1:]), len(dataset.info["classes"]))
    model = build_model(spec, seed=0)
    loss = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        loss(model(torch.from_numpy(np.array(x))),
             torch.from_numpy(np.array(y))).backward()
        optimizer.step()
    weights = root / f"{name}.pt"
    torch.save(model.state_dict(), weights)
    bundle = root / name
    make_bundle(bundle, spec, place, weights)

    return bundle


def used_files(root: Path, name: str, source: Path) -> set[bytes]:
    """
    学習か検証に使ったファイルの中身を返す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        trained の name
    source: Path
        学習のデータのフォルダ

    Returns
    ----------
    used: set[bytes]
        書き出したデータセットの学習用と検証用の表にあるファイルの中身
    """
    frames = load_dataset(root / f"{name}_dataset").frames
    used = {(source / path).read_bytes()
            for split in ("train", "valid") for path in frames[split]["path"]}

    return used


def items_in(folder: str) -> dict[str, bytes]:
    """
    フォルダの中の, 表を除くファイルを返す関数

    Parameters
    ----------
    folder: str
        フォルダ

    Returns
    ----------
    items: dict[str, bytes]
        フォルダからの場所から中身
    """
    items = {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(Path(folder).rglob("*"))
        if path.is_file() and path.suffix not in (".csv", ".tsv")
    }

    return items


def snapshot(folder: Path) -> dict[str, tuple]:
    """
    フォルダの全ての中身の, 種類, 更新時刻, 中身を返す関数

    Parameters
    ----------
    folder: Path
        フォルダ

    Returns
    ----------
    state: dict[str, tuple]
        場所から状態
    """
    state = {
        str(path): (path.is_symlink(), path.stat().st_mtime_ns,
                    path.read_bytes() if path.is_file() else None)
        for path in [folder, *folder.rglob("*")]
    }

    return state


@pytest.mark.parametrize("layout", [
    "classes", "splits", "csv", "tsv", "metadata", "sounds", "told"
])
def test_next_model_is_compared_on_same_items(
    tmp_path: Path, layout: str
) -> None:
    """
    取り分けた残りで学習した次のモデルと, 前のモデルを, どちらも学習に使って
    いない同じ件で測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        フォルダの置き方

    Returns
    ----------
    None
    """
    source = tmp_path / "写真.v1"
    write_folder(source, layout)
    (source / ".DS_Store").write_bytes(b"x")
    (source / "readme.txt").write_text("説明", encoding="utf-8")
    bundle = trained(tmp_path, "first", source, recipe_of(layout))
    before = snapshot(source)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["reason"] is None and result["unit"] == "件"
    assert snapshot(source) == before

    # 学習に使った件は 1 つも無く, 2 つを足すと元の件になる
    evaluation, rest = result["evaluation"], result["rest"]
    held, kept = items_in(evaluation["path"]), items_in(rest["path"])
    whole = items_in(str(source))
    for name in (".DS_Store", "readme.txt"):
        whole.pop(name)
    assert {**held, **kept} == whole and not held.keys() & kept.keys()
    assert not set(held.values()) & used_files(tmp_path, "first", source)
    assert (len(held), len(kept), result["excluded"]) == (12, 28, 0)
    assert (evaluation["rows"], rest["rows"]) == (12, 28)
    assert Path(evaluation["path"]) == tmp_path / "aside/写真.v1_evaluation"
    assert Path(rest["path"]) == tmp_path / "aside/写真.v1_rest"
    loader = "audio_folder" if layout in ("sounds", "told") else (
        "image_folder"
    )
    assert evaluation["loader"] == rest["loader"] == loader

    # ディスクを使わないように, 同じファイルを指す
    assert all(os.path.samefile(source / name, Path(side["path"]) / name)
               for side, names in ((evaluation, held), (rest, kept))
               for name in names)

    # 表には, それぞれの側の行だけを元の列のまま書く
    tables = [*source.glob("*.csv"), *source.glob("*.tsv")]
    for table in tables:
        sep = "\t" if table.suffix == ".tsv" else ","
        parts = [pd.read_csv(Path(side["path"]) / table.name, sep=sep)
                 for side in (evaluation, rest)]
        assert [len(part) for part in parts] == [12, 28]
        assert set(parts[0].columns) >= {"person", "age"}
        assert {Path(name).name for name in parts[0].iloc[:, 0]} == {
            Path(name).name for name in held
        }

    # 次のモデルは残りだけで学習し, 2 つを同じ件で測る
    split = {**SPLIT, "test": 0.0, "seed": 1}
    after = trained(tmp_path, "second", Path(rest["path"]),
                    recipe_of(layout, split=split), rest["options"])
    results = [
        measure_bundle(path, evaluation["path"], "accuracy",
                       options=evaluation["options"])
        for path in (bundle, after)
    ]
    for measured in results:
        assert measured["learned_checked"] and measured["unit"] == "件"
        assert set(measured["left_out"].values()) == {0}
        assert len(measured["items"]) == 12
        assert np.mean(
            [top for top, _ in values_of(measured, "accuracy").values()]
        ) > 0.9
    first, second = results
    assert first["data_version"] == second["data_version"]
    assert [item["id"] for item in first["items"]] == [
        item["id"] for item in second["items"]
    ]

    # 学習に使った件を含む元のフォルダなら, その件は数えない
    measured = measure_bundle(bundle, source, "accuracy")
    assert measured["left_out"]["learned"] == 28
    assert len(measured["items"]) == 12

    # 残りの側からもう一度取り分けても, 名前に _rest を重ねない
    again = set_aside_rows(
        trained(tmp_path, "third", Path(rest["path"]), recipe_of(layout),
                rest["options"], 1), rest["path"], tmp_path / "again"
    )
    assert Path(again["rest"]["path"]).name == "写真.v1_rest"
    assert not set(items_in(again["evaluation"]["path"]).values()) & (
        used_files(tmp_path, "third", Path(rest["path"]))
    )


def test_twins_stay_on_one_side(tmp_path: Path) -> None:
    """
    名前だけが違う同じ画像と, 形式が違っても同じ画素の画像が, 2 つの側に
    分かれないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "classes")
    bundle = trained(tmp_path, "first", source, recipe_of("classes"), steps=1)
    used = used_files(tmp_path, "first", source)
    names = items_in(str(source))
    learned = next(name for name, raw in names.items() if raw in used)
    fresh = [name for name, raw in names.items() if raw not in used]

    # 学習に使った画像の写しは残りに, 使っていない画像の写しは評価に入る
    shutil.copy(source / learned, source / "明るい" / "写し.png")
    Image.open(source / learned).save(source / "暗い" / "写し.bmp")
    Image.open(source / fresh[0]).save(source / "暗い" / "別の形式.bmp")
    shutil.copy(source / fresh[1], source / "明るい" / "別の名前.png")
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = items_in(result["evaluation"]["path"])
    assert set(held) == {*fresh, "暗い/別の形式.bmp", "明るい/別の名前.png"}
    assert {learned, "明るい/写し.png", "暗い/写し.bmp"} <= set(
        items_in(result["rest"]["path"])
    )


def test_unmeasured_twins_stay_on_one_side(tmp_path: Path) -> None:
    """
    正解が無いか予測できないために測らない画像も, 同じ中身の画像と別の側に
    入らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "metadata")
    split = {**SPLIT, "method": "group", "column": "person", "test": 0.4}
    bundle = trained(tmp_path, "first", source,
                     recipe_of("metadata", split=split), steps=1)
    frames = load_dataset(tmp_path / "first_dataset").frames
    fresh = frames["test"]["path"].iloc[0]
    owner = frames["test"]["person"].iloc[0]
    people = set(frames["test"]["person"])
    linked = max(people - {owner})
    learned = frames["train"]["person"].iloc[0]

    # 評価の画像を別の形式で保存した, 正解も人も分からない画像
    Image.open(source / fresh).save(source / "files/copy.bmp")

    # 大きさが違うので予測できない同じ画像を, 学習に使った人と評価の人に足す
    large = np.random.default_rng(5).integers(0, 255, (9, 9, 3), np.uint8)
    for name in ("files/large0.png", "files/large1.png"):
        Image.fromarray(large).save(source / name)
    with (source / "metadata.csv").open("a", encoding="utf-8") as table:
        table.write(f"files/large0.png,明るい,{learned},1\n"
                    f"files/large1.png,明るい,{linked},1\n")
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = items_in(result["evaluation"]["path"])
    kept = items_in(result["rest"]["path"])
    assert "files/copy.bmp" in held and fresh in held
    assert {"files/large0.png", "files/large1.png"} <= set(kept)
    assert result["excluded"] == 0

    # 学習に使った人とつながった人は, まるごと残りに入る
    written = pd.read_csv(Path(result["evaluation"]["path"]) / "metadata.csv")
    assert set(written["person"].dropna()) == people - {linked}


def test_groups_stay_on_one_side(tmp_path: Path) -> None:
    """
    人ごとに分けて学習したモデルでは, 学習に使った人の新しい画像も残りに入る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "metadata")
    split = {**SPLIT, "method": "group", "column": "person", "test": 0.4}
    bundle = trained(tmp_path, "first", source,
                     recipe_of("metadata", split=split), steps=1)
    frames = load_dataset(tmp_path / "first_dataset").frames
    held, kept = set(frames["test"]["person"]), set(frames["train"]["person"])
    assert held and not held & kept

    # 学習の後に足した画像. 学習に使った人, 評価の人, 誰か分からない画像
    people = [min(kept), min(held), ""]
    with (source / "metadata.csv").open("a", encoding="utf-8") as table:
        for number, person in enumerate(people):
            write_image(source / f"files/new{number}.png", True, 90 + number)
            table.write(f"files/new{number}.png,明るい,{person},1\n")
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    sides = {name: pd.read_csv(Path(result[name]["path"]) / "metadata.csv")
             for name in ("evaluation", "rest")}
    chosen = sides["evaluation"]
    assert set(chosen["person"].dropna()) == held
    assert not held & set(sides["rest"]["person"].dropna())
    names = set(chosen["file_name"])
    assert {"files/new1.png", "files/new2.png"} <= names
    assert "files/new0.png" in set(sides["rest"]["file_name"])


def test_folder_changed_after_training(tmp_path: Path) -> None:
    """
    学習の後にファイルを足したフォルダは取り分け, 学習に使ったファイルを
    消したか書き換えたフォルダは断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "classes")
    bundle = trained(tmp_path, "first", source, recipe_of("classes"), steps=1)
    used = used_files(tmp_path, "first", source)
    names = items_in(str(source))
    learned = next(name for name, raw in names.items() if raw in used)
    fresh = next(name for name, raw in names.items() if raw not in used)

    # 足した画像は評価に入り, 使っていない画像を消しても困らない
    write_image(source / "暗い/新しい.png", False, 99)
    (source / fresh).unlink()

    # 学習に使った画像の名前を変えて, 別のフォルダに移しても見分ける
    (source / learned).rename(source / "明るい/移した.png")
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = items_in(result["evaluation"]["path"])
    assert "暗い/新しい.png" in held and len(held) == 12
    assert "明るい/移した.png" in items_in(result["rest"]["path"])

    # 書き換えた画像は, 学習に使っていない画像に見えてしまう
    write_image(source / "明るい/移した.png", True, 98)
    changed = set_aside_rows(bundle, source, tmp_path / "changed")
    (source / "明るい/移した.png").unlink()
    removed = set_aside_rows(bundle, source, tmp_path / "removed")
    for refused in (changed, removed):
        assert "一部が、このフォルダに見つかりません" in refused["reason"]
        assert refused["evaluation"] is None and refused["unit"] == "件"
    assert not list(tmp_path.glob("*changed*"))
    assert not list(tmp_path.glob("*removed*"))


def test_files_are_copied_when_not_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ハードリンクできない場所ではコピーし, 途中で書けなくなれば書きかけを残さ
    ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の置き換え

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "classes")
    bundle = trained(tmp_path, "first", source, recipe_of("classes"), steps=1)
    before = snapshot(source)

    def refuse(*given: Any, **named: Any) -> None:
        raise OSError(errno.EXDEV, "別のディスクです")

    monkeypatch.setattr(os, "link", refuse)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = items_in(result["evaluation"]["path"])
    assert len(held) == 12 and {
        **held, **items_in(result["rest"]["path"])
    } == items_in(str(source))
    first = next(iter(held))
    assert not os.path.samefile(
        source / first, Path(result["evaluation"]["path"]) / first
    )

    # 30 個目のファイルで, ディスクの空きが無くなる
    copyfile, copied = shutil.copyfile, []

    def full(start: Path, place: Path) -> None:
        copied.append(place)
        if len(copied) == 30:
            Path(place).write_bytes(b"half")
            raise OSError(errno.ENOSPC, "空きがありません")
        copyfile(start, place)

    monkeypatch.setattr(shutil, "copyfile", full)
    with pytest.raises(OSError, match="空きがありません"):
        set_aside_rows(bundle, source, tmp_path / "full")
    assert len(copied) == 30 and not list(tmp_path.glob("*full*"))

    # コピーした中身が違えば, 大きさと画素が同じでも取り分けたことにしない
    monkeypatch.setattr(shutil, "copyfile", lambda start, place: Path(
        place
    ).write_bytes(Path(start).read_bytes()[:-1] + b"x"))
    broken = set_aside_rows(bundle, source, tmp_path / "broken")
    assert "違う値として読まれる" in broken["reason"]
    assert not list(tmp_path.glob("*broken*"))
    assert snapshot(source) == before


def test_links_and_broken_files(tmp_path: Path) -> None:
    """
    外を指すリンクは読まないリンクのまま, 中を指すリンクは中身を, 読めない
    ファイルはそのまま残りに置くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "classes")
    bundle = trained(tmp_path, "first", source, recipe_of("classes"), steps=1)
    write_image(tmp_path / "outside.png", True, 70)
    write_image(source / "明るい/inside.png", True, 71)
    (source / "明るい/outside.png").symlink_to(tmp_path / "outside.png")
    (source / "暗い/linked.png").symlink_to(source / "明るい/inside.png")
    (source / "暗い/broken.png").write_bytes(b"not an image")
    (source / "暗い/.hidden.png").write_bytes(b"x")
    (source / "暗い/lost.png").symlink_to(tmp_path / "nothing.png")
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = Path(result["evaluation"]["path"])
    rest = Path(result["rest"]["path"])
    assert result["evaluation"]["rows"] == 12 + 2
    assert not (held / "暗い/linked.png").is_symlink()
    assert (held / "暗い/linked.png").read_bytes() == (
        source / "明るい/inside.png"
    ).read_bytes()
    assert (rest / "明るい/outside.png").is_symlink()
    assert (rest / "暗い/broken.png").read_bytes() == b"not an image"
    assert not list(tmp_path.glob("aside/*/*/.hidden.png"))
    assert not list(tmp_path.glob("aside/*/*/lost.png"))
    rows = load_data(rest).frame.set_index("path")
    assert "外を指すリンク" in rows.loc["明るい/outside.png", "error"]
    assert np.isnan(rows.loc["暗い/broken.png", "width"])

    # リンクの先も読む設定なら, ほかの画像と同じように分ける
    result = set_aside_rows(bundle, source, tmp_path / "followed",
                            {"follow_links": True})
    followed = Path(result["evaluation"]["path"]) / "明るい/outside.png"
    assert followed.is_file() and not followed.is_symlink()
    assert result["evaluation"]["options"]["follow_links"] is True


def test_repeated_images_are_left_out(tmp_path: Path) -> None:
    """
    前処理が重複として落とした画像は, どちらの側にも入れずに数えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "classes")
    for number in range(20):
        shutil.copy(source / f"明るい/明るい{number:02}.png",
                    source / f"明るい/写し{number:02}.png")
    bundle = trained(tmp_path, "first", source, recipe_of("classes", steps=[
        {"op": "drop_duplicates", "columns": ["digest"]}
    ]), steps=1)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = items_in(result["evaluation"]["path"])
    kept = items_in(result["rest"]["path"])
    assert len(set(held.values())) == len(held) == 12
    assert not set(held.values()) & set(kept.values())
    assert result["excluded"] == 60 - len(held) - len(kept) > 0


def test_renamed_classes_are_written_in_the_table(tmp_path: Path) -> None:
    """
    数を 2 つに分けて学習したモデルでは, 評価の表に分けた後の値を書き, フォルダ
    の名前を変えて学習したモデルでは断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "metadata")
    recipe = recipe_of("metadata", target="age", steps=[
        {"op": "cast", "columns": ["age"], "to": "float"},
        {"op": "condition", "column": "age", "compare": ">=", "value": 10,
         "positive": "大人", "negative": "子ども"}
    ])
    bundle = trained(tmp_path, "first", source, recipe, steps=1)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["reason"] is None
    held, rest = (pd.read_csv(Path(result[name]["path"]) / "metadata.csv")
                  for name in ("evaluation", "rest"))
    ages = held["file_name"].str.extract(r"(\d+)\.png")[0].astype(int)
    assert held["age"].tolist() == [
        "大人" if age >= 10 else "子ども" for age in ages
    ]
    assert rest["age"].dtype.kind == "i"
    measured = measure_bundle(bundle, result["evaluation"]["path"],
                              "accuracy")
    assert len(measured["items"]) == 12

    # フォルダの名前は書き換えない
    write_folder(tmp_path / "named", "classes")
    (tmp_path / "named/明るい").rename(tmp_path / "named/Light")
    bundle = trained(tmp_path, "named_first", tmp_path / "named", recipe_of(
        "classes", steps=[{"op": "normalize_text", "columns": ["label"],
                           "lowercase": True}]
    ), steps=1)
    result = set_aside_rows(bundle, tmp_path / "named", tmp_path / "other")
    assert "フォルダの名前がモデルの答えの名前と違います" in result["reason"]


@pytest.mark.parametrize("target, metric", [
    ("age", "mae"), ("person", "accuracy")
])
def test_other_answers_in_the_table(
    tmp_path: Path, target: str, metric: str
) -> None:
    """
    metadata.csv の数を予測するモデルでも取り分けられ, 正解の無い件は評価に
    入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    target: str
        正解の列
    metric: str
        指標

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "metadata")
    recipe = recipe_of("metadata", target=target)
    if metric == "mae":
        recipe.update(task="regression", steps=[
            {"op": "cast", "columns": ["age"], "to": "float"}
        ])
        export_dataset(load_data(source), recipe, tmp_path / "ds")
        spec = flat_spec([3, 8, 8], 1)
        torch.save(build_model(spec, seed=0).state_dict(), tmp_path / "w.pt")
        bundle = tmp_path / "bundle"
        make_bundle(bundle, spec, tmp_path / "ds", tmp_path / "w.pt")
    else:
        bundle = trained(tmp_path, "bundle", source, recipe, steps=1)

    # 学習の後に足した, 正解の無い画像と, 表に行の無い画像
    for name in ("empty", "unlisted"):
        write_image(source / f"files/{name}.png", True, len(name) + 50)
    with (source / "metadata.csv").open("a", encoding="utf-8") as table:
        table.write("files/empty.png,明るい,,\nfiles/nothing.png,暗い,人1,3\n")
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["evaluation"]["rows"] == 12
    assert {"files/empty.png", "files/unlisted.png"} <= set(
        items_in(result["rest"]["path"])
    )
    measured = measure_bundle(bundle, result["evaluation"]["path"], metric)
    assert len(measured["items"]) == 12
    assert set(measured["left_out"].values()) == {0}


def test_label_table_with_unlisted_images(tmp_path: Path) -> None:
    """
    ラベルの表に行の無い画像は, 学習のデータと同じく件に数えず, 測るときは
    正解の無い件に数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "csv")
    write_image(source / "files/unlisted.png", True, 80)
    table = pd.read_csv(source / "labels.csv", encoding="cp932")

    # 同じ画像の行が 2 つあれば, 読み込みは先の行を使う. 名前だけではどちらの
    # 画像か決まらない行は使わない (片方だけを置くと決まってしまう)
    wrong = table.iloc[[0]].assign(label="暗い")
    twins = table["path"].iloc[1:3].tolist()
    for number, name in enumerate(twins):
        write_image(source / "files/more" / name, True, 81 + number)
    placed = table.assign(path=[
        f"files/{name}" if name in twins else name for name in table["path"]
    ])
    unclear = table.iloc[1:3].assign(label="暗い")
    pd.concat([unclear, placed, wrong]).to_csv(source / "labels.csv",
                                               index=False)
    bundle = trained(tmp_path, "first", source, recipe_of("csv"), steps=1)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["evaluation"]["rows"] + result["rest"]["rows"] == 40
    assert result["excluded"] == 0
    for side in ("evaluation", "rest"):
        folder = Path(result[side]["path"])
        assert "files/unlisted.png" not in items_in(str(folder))
        written = load_data(folder).frame.set_index("path")["label"]
        whole = load_data(source).frame.set_index("path")["label"]
        assert written.to_dict() == whole[written.index].to_dict()

    # 正解の無い 3 件. 答えの並びで測るときも, 同じ正解を読む
    measured = measure_bundle(bundle, source, "accuracy")
    assert measured["left_out"] == {"failed": 0, "unlabeled": 3,
                                    "learned": 28}
    evaluation = result["evaluation"]["path"]
    answers = load_data(evaluation).frame["label"]
    listed = measure_answers(evaluation, answers, "accuracy", "label")
    assert set(map(tuple, values_of(listed, "accuracy").values())) == {
        (1, 1)
    }


def only_class(source: Path) -> None:
    """
    評価に 1 つのクラスだけが残るように, 評価の件の片方のクラスを消す関数

    Parameters
    ----------
    source: Path
        データのフォルダ

    Returns
    ----------
    None
    """
    used = used_files(source.parent, "first", source)
    for name, raw in items_in(str(source)).items():
        if raw not in used and name.startswith("暗い"):
            (source / name).unlink()


def all_learned(source: Path) -> None:
    """
    学習にも検証にも使っていない件を消す関数

    Parameters
    ----------
    source: Path
        データのフォルダ

    Returns
    ----------
    None
    """
    used = used_files(source.parent, "first", source)
    for name, raw in items_in(str(source)).items():
        if raw not in used:
            (source / name).unlink()


def no_record(source: Path) -> None:
    """
    推論パッケージの, 学習に使った件の記録を消す関数

    Parameters
    ----------
    source: Path
        データのフォルダ

    Returns
    ----------
    None
    """
    (source.parent / "first/dataset/learned.npz").unlink()


@pytest.mark.parametrize("change, reason", [
    (only_class, "フォルダの名前からクラスを読めなくなる"),
    (all_learned, "全ての件を学習か検証に使っている"),
    (no_record, "学習に使った件の記録が無く"),
])
def test_reasons_from_the_folder(
    tmp_path: Path, change: Callable[[Path], None], reason: str
) -> None:
    """
    分けると読み方が変わるフォルダと, 学習に使っていない件の無いフォルダでは,
    理由を返して何も書かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: Callable[[Path], None]
        学習の後にフォルダか推論パッケージを変える関数
    reason: str
        理由の文の一部

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "classes")
    bundle = trained(tmp_path, "first", source, recipe_of("classes"), steps=1)
    change(source)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert reason in result["reason"]
    assert result == {"evaluation": None, "rest": None, "excluded": 0,
                      "unit": "件", "reason": result["reason"]}
    assert not list(tmp_path.glob("*aside*"))

    # 元のフォルダの中には書かない
    if change is not no_record:
        with pytest.raises(ValueError, match="元のデータのフォルダの中"):
            set_aside_rows(bundle, source, source / "aside")
        assert not list(source.glob("*aside*"))


def test_folders_not_set_aside(tmp_path: Path) -> None:
    """
    区間の表のある音声, 正解の音声を指す表のある音声, 文も合わせて使う画像,
    時間の順で分けた画像は, 理由を返して断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 区間の表と, 正解の音声を指す列を後から足したフォルダ
    source = tmp_path / "sounds"
    write_folder(source, "told")
    bundle = trained(tmp_path, "first", source, recipe_of("told"), steps=1)
    first = "files/明るい00.wav"
    write_segments(source, [(first, 0.0, 0.05, "声")])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert "区間を書いた表" in result["reason"]
    (source / "segments.csv").unlink()
    table = pd.read_csv(source / "metadata.csv")
    table["clean"] = [first] * len(table)
    table.to_csv(source / "metadata.csv", index=False)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert "別のファイルを正解や入力に使う列" in result["reason"]

    # 表の列か名前で, 数値の配列と組にしたフォルダ (名前で組にするかは
    # ML-EDA のバージョンによる)
    np.save(source / "files/明るい00.npy", np.zeros(3))
    table["clean"] = "files/明るい00.npy"
    table.to_csv(source / "metadata.csv", index=False)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert "別のファイルを正解や入力に使う列" in result["reason"]
    table.drop(columns="clean").to_csv(source / "metadata.csv", index=False)
    if "paired_arrays" in load_data(source).source:
        result = set_aside_rows(bundle, source, tmp_path / "aside")
        assert "別のファイルを正解や入力に使う列" in result["reason"]

    # 雑音を除くモデルは, 評価で測れない種類
    pairs = tmp_path / "noise"
    pairs.mkdir()
    dataset = pair_dataset(pairs)
    make_bundle(pairs / "bundle", gain_spec(), dataset,
                gain_weights(pairs / "w.pt"), form="audio")
    result = set_aside_rows(pairs / "bundle", pairs / "pairs",
                            tmp_path / "aside")
    assert "まだ評価で測れません" in result["reason"]

    # 時刻の列の順で分けた画像
    source = tmp_path / "pets"
    write_folder(source, "metadata")
    table = pd.read_csv(source / "metadata.csv")
    table["taken"] = pd.date_range("2026-01-01", periods=len(table)).strftime(
        "%Y-%m-%d"
    )
    table.to_csv(source / "metadata.csv", index=False)
    bundle = trained(tmp_path, "timed", source, recipe_of("metadata"),
                     steps=1)
    timed = load_bundle(bundle)
    timed.dataset.recipe["split"]["method"] = "time"
    result = set_aside_rows(timed, source, tmp_path / "aside")
    assert "時間の順で分けて学習した" in result["reason"]

    # 点群などのフォルダ
    other = load_bundle(bundle)
    other.dataset.info["source"]["loader"] = "pointcloud"
    result = set_aside_rows(other, source, tmp_path / "aside")
    assert "画像か音声のファイルを集めたフォルダだけ" in result["reason"]
    assert not list(tmp_path.glob("*aside*"))


@pytest.mark.parametrize("edited", [None, "folder_split", "age"])
def test_only_made_split_column_may_be_lost(
    tmp_path: Path, edited: Optional[str]
) -> None:
    """
    フォルダの名前から付いた分割の列だけは無くなってもよく, 表に元からある同じ
    名前の列か, ほかの列の値が変われば断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    edited: Optional[str]
        値を変える列の名前

    Returns
    ----------
    None
    """
    source, part = tmp_path / "音", tmp_path / "抜き出し"
    rows = []
    for number in range(12):
        place = f"{'train' if number % 3 else 'test'}/{number:02}.wav"
        write_sound(source / place, number % 2 == 0, number)
        rows.append((place, f"音{number % 2}", f"組{number % 4}", number))
    table = pd.DataFrame(
        rows, columns=["file_name", "label", "folder_split", "age"]
    )
    table.to_csv(source / "metadata.csv", index=False)
    data = load_data(source)
    made = data.source["folder_split"]["column"]
    assert made != "folder_split" and made in data.frame.columns

    # train の件だけを抜き出したフォルダ
    shutil.copytree(source / "train", part / "train")
    kept = table[table["file_name"].str.startswith("train/")].copy()
    if edited is not None:
        kept.loc[1, edited] = table.loc[2, edited]
    kept.to_csv(part / "metadata.csv", index=False)
    again = load_data(part)
    assert made not in again.frame.columns
    rows = EvaluationRows(folder_sides.named_frame(data.frame), "件")
    folder = folder_sides.ReadFolder(data, rows, [], [], [], np.array([]), 0)
    picked = np.flatnonzero(data.frame["path"].str.startswith("train/"))
    if edited is None:
        folder_sides.check_values(folder, again, picked, ())
        return
    with pytest.raises(NotSetAside, match="元のフォルダと違う値"):
        folder_sides.check_values(folder, again, picked, ())


def test_written_folders_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    選び方を間違えて学習に使った件が評価に入れば, 取り分けたことにしないのを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の置き換え

    Returns
    ----------
    None
    """
    source = tmp_path / "pets"
    write_folder(source, "csv")
    bundle = trained(tmp_path, "first", source, recipe_of("csv"), steps=1)
    monkeypatch.setattr(folder_sides, "picked_places", lambda *given: {
        "evaluation": np.arange(39), "rest": np.array([39])
    })
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert "学習に使った件が混ざりうる" in result["reason"]
    assert not list(tmp_path.glob("*aside*"))
