"""
取り分けた評価の, 画像か音声のフォルダに後から件を足す add_evaluation_items の
テスト
"""
import errno
import os
import re
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import flat_spec
from ml_eda import export_dataset, load_data, load_dataset
from ml_modelcontrol import build_model
from test_folder_sides import (
    SPLIT, items_in, recipe_of, snapshot, trained, used_files, write_folder,
    write_image, write_sound
)

from ml_inference import (
    ModelDataError, add_evaluation_items, add_folder_items, add_item_reasons,
    add_rules, folder_sides, make_bundle, measure_bundle, set_aside_rows
)
from ml_inference.learned import LEARNED_FILE

# 画像の読み書き (任意の依存. 無い環境では飛ばす)
Image = pytest.importorskip("PIL.Image")

# 足さなかった件が無いときの数
NONE = dict.fromkeys(add_rules.LEFT_OUT, 0)

# 前からある件の, 文での呼び方の始まり
REST = "学習に渡したデータ (写真.v1_rest) の "
HELD = "今の評価の "

# 人ごとに分ける分割
BY_PERSON = {**SPLIT, "method": "group", "column": "person", "test": 0.4}


@dataclass
class Case:
    # 作業のディレクトリ
    root: Path
    # 比べるモデルの推論パッケージ (1 つ目が評価を取り分けたモデル)
    bundles: list[Path]
    # set_aside_rows の evaluation と rest
    evaluation: dict
    rest: dict

    def models(self) -> list[dict]:
        """
        比べるモデルを, 渡す形で返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        models: list[dict]
            モデルの並び
        """
        models = [{"bundle": bundle, "path": self.rest["path"]}
                  for bundle in self.bundles]

        return models


def prepared(
    root: Path, layout: str, steps: int = 1, following: bool = False,
    steps_of: Sequence[dict] = (), **changes: Any
) -> Case:
    """
    フォルダを書いて 1 つ目のモデルを学習し, 評価を取り分ける関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    layout: str
        write_folder の置き方
    steps: int = 1
        重みを更新する回数
    following: bool = False
        残りで 2 つ目のモデルも学習するか
    steps_of: Sequence[dict] = ()
        レシピの前処理の手順
    **changes: Any
        レシピの変える項目

    Returns
    ----------
    case: Case
        取り分けた結果とモデル
    """
    write_folder(root / "写真.v1", layout)
    recipe = recipe_of(layout, steps=list(steps_of), **changes)
    bundles = [trained(root, "first", root / "写真.v1", recipe, steps=steps)]
    result = set_aside_rows(bundles[0], root / "写真.v1", root / "aside")
    assert result["reason"] is None
    if following:
        bundles.append(trained(root, "second", Path(result["rest"]["path"]),
                               recipe, steps=steps))
    case = Case(root, bundles, result["evaluation"], result["rest"])

    return case


def added(case: Case, name: str, path: Path, **given: Any) -> dict:
    """
    件を足し, 渡したフォルダが変わらず, 書きかけが残らず, 前の件が全て同じ場所と
    中身で残り, 数の合計が合うことを確かめる関数

    Parameters
    ----------
    case: Case
        取り分けた結果とモデル
    name: str
        書くディレクトリの名前
    path: Path
        足すデータ
    **given: Any
        models, options, key_columns

    Returns
    ----------
    result: dict
        add_evaluation_items の結果
    """
    before = snapshot(case.root)
    del before[str(case.root)]
    given = {"models": case.models(), **given}
    result = add_evaluation_items(
        case.evaluation["path"], path, case.root / name,
        evaluation_options=case.evaluation["options"], **given
    )
    after = snapshot(case.root)
    assert {place: after[place] for place in before} == before
    assert result["unit"] == "件"
    if result["evaluation"] is None:
        assert result["reason"].endswith("。") and result["added"] == 0
        assert result["reason_model"] in (None, 0, 1)
        assert "取り分けられ" not in result["reason"]
        assert after.keys() == {*before, str(case.root)}
        return result
    old = items_in(case.evaluation["path"])
    new = items_in(result["evaluation"]["path"])
    assert result["reason"] is None and result["reason_model"] is None
    assert new.items() >= old.items()
    assert result["before"] == len(old)
    assert result["evaluation"]["rows"] == len(new) == (
        result["before"] + result["added"]
    )
    assert result["given"] == result["added"] + sum(
        result["left_out"].values()
    )
    assert [place.name for place in (case.root / name).iterdir()] == [
        Path(result["evaluation"]["path"]).name
    ]

    return result


def told(name: str, count: int, example: str) -> str:
    """
    足さなかった理由を知らせる文を返す関数

    Parameters
    ----------
    name: str
        add_item_reasons.CAUSES の名前
    count: int
        件の数
    example: str
        例の文

    Returns
    ----------
    text: str
        例と直し方の入った文
    """
    cause = add_item_reasons.CAUSES[name]
    text = cause.note.format(count, example) + cause.advice

    return text


def new_places(case: Case, result: dict) -> set[str]:
    """
    足した件の場所を返す関数

    Parameters
    ----------
    case: Case
        取り分けた結果とモデル
    result: dict
        added の結果

    Returns
    ----------
    places: set[str]
        フォルダからの場所
    """
    places = items_in(result["evaluation"]["path"]).keys() - (
        items_in(case.evaluation["path"]).keys()
    )

    return places


def measured(bundle: Path, side: dict) -> dict:
    """
    評価のフォルダで正解率を測る関数

    Parameters
    ----------
    bundle: Path
        推論パッケージ
    side: dict
        evaluation の値

    Returns
    ----------
    result: dict
        measure_bundle の結果
    """
    result = measure_bundle(bundle, side["path"], "accuracy",
                            options=side["options"], id_column="path")

    return result


@pytest.mark.parametrize("layout", [
    "classes", "splits", "csv", "tsv", "metadata", "sounds", "told"
])
def test_items_are_added_in_the_same_layout(
    tmp_path: Path, layout: str
) -> None:
    """
    どの置き方でも新しい件だけが足され, 前の件は同じ値のまま, 比べる全ての
    モデルを同じ件で測れることを確かめる関数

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
    # 前の件も全て入った, 書き出し直したフォルダ
    case = prepared(tmp_path, layout, steps=60, following=True)
    write_folder(tmp_path / "全体", layout, count=24)
    result = added(case, "more", tmp_path / "全体")
    assert result["left_out"] == {**NONE, "learned": 28, "repeated": 12}
    assert result["added"] == 8 and result["unused_columns"] == []
    assert result["notes"] == []
    side = result["evaluation"]
    assert Path(side["path"]).name == "写真.v1_evaluation_added"
    assert side["loader"] == case.evaluation["loader"]

    # 前の件の値は同じで, 足した件も含めて正しく測れる
    results = [measured(bundle, side) for bundle in case.bundles]
    assert results[0]["data_version"] == results[1]["data_version"]
    for bundle, found in zip(case.bundles, results):
        assert len(found["items"]) == 20 and found["learned_checked"]
        assert set(found["left_out"].values()) == {0}
        values = {item["id"]: item["values"] for item in found["items"]}
        old = measured(bundle, case.evaluation)["items"]
        assert {item["id"]: item["values"] for item in old}.items() <= (
            values.items()
        )
        assert np.mean([one["accuracy"][0] for one in values.values()]) > 0.9

    # 足した評価にもう一度足しても 0 件で, 名前に _added を重ねない
    case.evaluation = side
    again = added(case, "again", tmp_path / "全体")
    assert again["left_out"] == {**NONE, "learned": 28, "repeated": 20}
    assert "足せる件がありません" in again["reason"]
    write_folder(tmp_path / "次", layout, count=1, start=30)
    again = added(case, "next", tmp_path / "次")
    assert again["added"] == 2
    assert Path(again["evaluation"]["path"]).name == (
        "写真.v1_evaluation_added"
    )


@pytest.mark.parametrize("layout", ["classes", "sounds"])
@pytest.mark.parametrize("tests, folders", [
    (1, {"train"}), (10, {"train", "test"})
])
def test_items_of_one_split_folder(
    tmp_path: Path, layout: str, tests: int, folders: set[str]
) -> None:
    """
    学習用とテスト用に分けたフォルダでは, 評価や足す件が片方のフォルダだけでも,
    評価を取り分けて件を足せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        train と test の中の置き方
    tests: int
        クラスごとの, test に置く件の数
    folders: set[str]
        取り分けた評価に入るフォルダ

    Returns
    ----------
    None
    """
    data = tmp_path / "写真"
    write_folder(data / "test", layout, count=tests)
    write_folder(data / "train", layout, count=20 - tests, start=tests)
    bundle = trained(tmp_path, "first", data, recipe_of(layout), steps=1)
    result = set_aside_rows(bundle, data, tmp_path / "aside")
    assert result["reason"] is None
    places = items_in(result["evaluation"]["path"])
    assert {place.split("/")[0] for place in places} == folders
    case = Case(tmp_path, [bundle], result["evaluation"], result["rest"])
    for name in ("train", "test"):
        write_folder(tmp_path / f"{name}だけ" / name, layout, count=2,
                     start=40)
        more = added(case, name, tmp_path / f"{name}だけ")
        assert more["added"] == 4


def test_every_model_is_compared(tmp_path: Path) -> None:
    """
    2 つ目のモデルだけが学習に使った件, 学習に渡したフォルダにあるだけの件と,
    そこに同じ名前で中身の違うファイルがある件も足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "classes")
    write_folder(tmp_path / "new", "classes", count=20, start=50)
    joined = tmp_path / "joined"
    shutil.copytree(case.rest["path"], joined)
    write_folder(joined, "classes", count=6, start=50)
    second = trained(tmp_path, "second", joined, recipe_of("classes"), steps=1)
    write_image(tmp_path / "new" / "明るい/明るい52.png", True, 90)
    used = used_files(tmp_path, "second", joined)
    learned = len(used & set(items_in(str(tmp_path / "new")).values()))
    assert 0 < learned < 11
    models = [*case.models(), {"bundle": second, "path": joined}]
    for name, chosen in (("one", models), ("two", models[::-1])):
        result = added(case, name, tmp_path / "new", models=chosen)
        assert result["left_out"] == {
            **NONE, "learned": learned, "rest": 11 - learned, "undecided": 1
        }
        assert result["added"] == 28
        assert result["notes"] == [told("names", 1, (
            "足すデータの 明るい/明るい52.png と、学習に渡したデータ (joined) の "
            "明るい/明るい52.png"
        ))]
    assert added(case, "alone", tmp_path / "new")["added"] == 40


def test_same_contents_under_other_names(tmp_path: Path) -> None:
    """
    名前や形式が違っても, 学習に使った画像, 評価にある画像, 足すデータの中で
    重なる画像を中身で見分けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "classes")
    new = tmp_path / "new"
    write_folder(new, "classes", count=3, start=50)
    for side, name in ((case.rest, "学習"), (case.evaluation, "評価")):
        path = Path(side["path"]) / next(iter(items_in(side["path"])))
        shutil.copy(path, new / "明るい" / f"{name}.png")
        Image.open(path).save(new / "暗い" / f"{name}.bmp")
    Image.open(new / "明るい/明るい50.png").save(new / "明るい/明るい99.bmp")
    result = added(case, "more", new)
    assert result["left_out"] == {**NONE, "learned": 2, "repeated": 3}
    assert new_places(case, result) == {
        f"{name}/{name}{number}.png" for name in ("明るい", "暗い")
        for number in (50, 51, 52)
    }


def test_same_names_with_other_contents(tmp_path: Path) -> None:
    """
    学習に渡したデータか評価にあるファイルと, 場所と名前が同じで中身の違う
    ファイルは足さず, 多ければ何も書かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "classes")
    new = tmp_path / "new"
    write_folder(new, "classes", count=2, start=50)
    places = [next(iter(items_in(side["path"])))
              for side in (case.rest, case.evaluation)]
    for number, place in enumerate(places):
        write_image(new / place, True, 90 + number)
    result = added(case, "more", new)
    assert result["left_out"] == {**NONE, "undecided": 2}
    assert result["added"] == 4
    assert result["notes"] == [told("names", 2, "と、".join([
        f"足すデータの {min(places)} ",
        f"{REST if min(places) == places[0] else HELD}{min(places)}"
    ]))]

    # 形式が変わっても, 大文字と小文字だけが違っても同じ名前. クラスが違えば別
    write_image(Path(case.rest["path"]) / "明るい/Cover.png", True, 95)
    names = ["明るい/明るい00.jpg", "明るい/cover.PNG", "暗い/明るい02.png"]
    for number, name in enumerate(names):
        write_image(new / name, True, 80 + number)
    result = added(case, "forms", new)
    assert result["left_out"] == {**NONE, "undecided": 4}
    assert names[2] in new_places(case, result)

    # 半分を超えれば, 残りが偏りうる
    write_folder(new, "classes", count=0)
    for place in list(items_in(case.rest["path"]))[1:10]:
        write_image(new / place, True, 70 + int(place[-6:-4]))
    result = added(case, "biased", new)
    assert "半分より多く" in result["reason"]
    count = result["left_out"]["undecided"]
    cause = add_item_reasons.CAUSES["names"]
    assert count > 5
    assert result["reason"] == (
        f"{add_item_reasons.BIASED}外すのは、{cause.label}件が {count} 件です。"
        f"{cause.advice}"
    )
    note, = result["notes"]
    assert note.startswith(f"{count} 件は、") and note.endswith(cause.advice)


def test_same_names_in_other_folders(tmp_path: Path) -> None:
    """
    前からある別の場所の件と名前だけが同じ件は, 月ごとのフォルダの連番かもしれ
    ないので足し, 数と例を知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "classes")
    new = tmp_path / "new"
    write_folder(new, "classes", count=2, start=50)
    places = [next(iter(items_in(side["path"])))
              for side in (case.rest, case.evaluation)]
    for number, place in enumerate(places):
        # 1 枚目は下のフォルダに JPEG で, 2 枚目は別のクラスに置く
        folder, name = place.split("/")
        write_image(new / (
            f"{folder}/2024/{name.replace('.png', '.JPG')}" if not number
            else f"{'暗い' if folder == '明るい' else '明るい'}/{name}"
        ), True, 90 + number)
    moved = sorted(set(items_in(new)) - {
        f"{name}/{name}{number}.png" for name in ("明るい", "暗い")
        for number in (50, 51)
    })
    result = added(case, "more", new)
    assert result["added"] == 6 and result["left_out"] == NONE
    known = {Path(place).stem: f"{data}{place}"
             for data, place in zip((REST, HELD), places)}
    assert result["notes"] == [add_item_reasons.KEPT_NOTES["namesakes"].format(
        2, f"足すデータの {moved[0]} と、{known[Path(moved[0]).stem]}"
    )]

    # 足さなかった件と, 何も書かなかったときは知らせない
    (new / moved[0]).write_bytes(b"broken")
    result = added(case, "broken", new)
    other, lost = result["notes"]
    assert other.startswith("足した件のうち 1 件は、")
    assert lost == told("unread", 1, moved[0])
    write_folder(new, "classes", count=0)
    for place in list(items_in(case.rest["path"]))[1:10]:
        write_image(new / place, True, 70 + int(place[-6:-4]))
    result = added(case, "biased", new)
    assert result["evaluation"] is None
    assert not any("足した件" in note for note in result["notes"])


def test_sounds_in_deep_folders(tmp_path: Path) -> None:
    """
    読み込みが探す深さより深い所にある音声も, 使わなかったファイルとして数える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case, new = prepared(tmp_path, "sounds"), tmp_path / "new"
    write_folder(new, "sounds", count=3, start=50)
    for number, name in enumerate(("a.wav", "b.WAV", ".c.wav", "d.txt")):
        write_sound(new / "明るい/2024" / name, True, 60 + number)
    write_sound(new / "明るい/.隠し/e.wav", True, 70)

    # フォルダの中を指すリンクを通して読んだ音声は, 使ったファイル
    (new / "元/実").mkdir(parents=True)
    (new / "暗い").rename(new / "元/実/暗い")
    (new / "暗い").symlink_to(new / "元/実/暗い")
    result = added(case, "more", new)
    assert result["given"] == result["added"] == 6
    assert result["notes"] == [
        add_folder_items.UNLISTED.format(2, "明るい/2024/a.wav")
    ]


def test_folders_behind_links(tmp_path: Path) -> None:
    """
    クラスのフォルダごと外を指すリンクなら, 読まずに外し, そのフォルダの名前を
    知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case, new = prepared(tmp_path, "classes"), tmp_path / "new"
    write_folder(new, "classes", count=3, start=50)
    (new / "暗い").rename(tmp_path / "外")
    (new / "暗い").symlink_to(tmp_path / "外")
    result = added(case, "more", new)
    assert result["left_out"] == {**NONE, "failed": 3}
    assert result["notes"] == [told(
        "links", 3, "フォルダ 暗い がリンクで、その中の 暗い/暗い50.png"
    )]

    # リンクの中にもリンクがあれば, 初めのフォルダ
    (tmp_path / "奥").mkdir()
    (tmp_path / "外/暗い50.png").rename(tmp_path / "奥/暗い50.png")
    (tmp_path / "外/2024").symlink_to(tmp_path / "奥")
    assert added(case, "nested", new)["notes"] == [told(
        "links", 3, "フォルダ 暗い がリンクで、その中の 暗い/2024/暗い50.png"
    )]

    # 理由が 2 つ以上なら, 多い順に並べ, 1 つ目の直し方を書く
    (new / "明るい/明るい50.png").write_bytes(b"broken")
    result = added(case, "refused", new)
    links, unread = (add_item_reasons.CAUSES[name]
                     for name in ("links", "unread"))
    assert result["reason"] == (
        f"{add_item_reasons.BIASED}外すのは、多い順に、{links.label}件が 3 件、"
        f"{unread.label}件が 1 件です。{links.advice}"
    )
    assert len(result["notes"]) == 2


def test_one_class_and_spelling_of_folders(tmp_path: Path) -> None:
    """
    1 つのクラスだけのフォルダからも足せ, 濁点の書き方だけが違うフォルダは今の
    評価のフォルダに入れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "写真.v1"
    for number in range(20):
        for name in ("いぬ", "ひばり"):
            write_image(source / name / f"{number:02}.png", name == "いぬ",
                        number)
    bundle = trained(tmp_path, "first", source, recipe_of("classes"), steps=1)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    case = Case(tmp_path, [bundle], result["evaluation"], result["rest"])
    name = unicodedata.normalize("NFD", "ひばり")
    assert name != "ひばり"
    write_image(tmp_path / "new" / name / "50.png", False, 50)
    result = added(case, "more", tmp_path / "new")
    assert new_places(case, result) == {"ひばり/50.png"}
    assert len(measured(bundle, result["evaluation"])["items"]) == 13

    # 今の評価にもモデルにも無いクラス
    write_image(tmp_path / "new" / "犬" / "51.png", True, 51)
    with pytest.raises(ValueError, match="無いクラス \\(犬\\) が、足すデータ"):
        added(case, "unknown", tmp_path / "new")

    # 評価にあるクラスなら, モデルの答えに無くてもよい
    write_image(Path(result["evaluation"]["path"]) / "犬" / "9.png", True, 60)
    before, case.evaluation = case.evaluation, result["evaluation"]
    assert added(case, "held", tmp_path / "new")["added"] == 1
    case.evaluation = before

    # 学習に使った件だけなら, 知らないクラスのフォルダがあってもよい
    used = next(iter(items_in(case.rest["path"])))
    shutil.copy(Path(case.rest["path"]) / used,
                tmp_path / "new" / "犬" / "51.png")
    assert added(case, "known", tmp_path / "new")["left_out"] == {
        **NONE, "learned": 1
    }


def test_numbered_class_folders(tmp_path: Path) -> None:
    """
    フォルダの名前は書き換えないので, 01 と 1 のように書き方の違う番号は別の
    クラスとして断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "写真.v1"
    for number in range(20):
        for name in ("1", "2"):
            write_image(source / name / f"{number}.png", name == "1", number)
    bundle = trained(tmp_path, "first", source, recipe_of("classes"), steps=1)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    case = Case(tmp_path, [bundle], result["evaluation"], result["rest"])
    write_image(tmp_path / "new" / "1" / "50.png", True, 50)
    assert added(case, "more", tmp_path / "new")["added"] == 1
    (tmp_path / "new" / "1").rename(tmp_path / "new" / "01")
    with pytest.raises(ValueError, match="無いクラス \\(01\\) が、足すデータ"):
        added(case, "other", tmp_path / "new")


@pytest.mark.parametrize("person", ["人{}", "2026-01-{:02}"])
def test_items_of_the_same_person(tmp_path: Path, person: str) -> None:
    """
    まとまりごとに分けて学習したモデルでは, 学習の側にいる人の件と, 誰か分から
    ない件を足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    person: str
        人の番号の書き方 (日付なら, 足すデータでは別の書き方にする)

    Returns
    ----------
    None
    """
    source = tmp_path / "写真.v1"
    write_folder(source, "metadata")
    table = pd.read_csv(source / "metadata.csv")
    table["person"] = [person.format(number % 20 // 4 + 1)
                       for number in range(len(table))]
    table.to_csv(source / "metadata.csv", index=False)
    bundle = trained(tmp_path, "first", source,
                     recipe_of("metadata", split=BY_PERSON), steps=1)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    case = Case(tmp_path, [bundle], result["evaluation"], result["rest"])
    held, kept = (sorted(set(load_dataset(tmp_path / "first_dataset").frames[
        name
    ]["person"])) for name in ("test", "train"))

    # 学習の側の人の別の写真と, その人の写真と同じ中身の, 新しい人の写真
    new = tmp_path / "new"
    write_folder(new, "metadata", count=4, start=50)
    table = pd.read_csv(new / "metadata.csv")
    table["person"] = [
        value.replace("-", "/").replace("人", " 人") for value in
        [kept[0], *[person.format(20)] * 3, held[0], *[person.format(21)] * 2]
    ] + [None]
    table.to_csv(new / "metadata.csv", index=False)
    shutil.copy(new / table["file_name"][0], new / table["file_name"][6])
    result = added(case, "more", new)
    assert result["left_out"] == {**NONE, "grouped": 3, "undecided": 1}
    assert new_places(case, result) == set(table["file_name"][1:5])
    written = pd.read_csv(Path(result["evaluation"]["path"]) / "metadata.csv")
    assert written["person"].tolist()[-4:] == table["person"][1:5].tolist()

    # どれかのデータにまとまりの列が無ければ, どのデータかを書いて理由を返す
    for root, data in (
        (Path(case.rest["path"]), "学習に渡したデータ (写真.v1_rest) "),
        (new, "足すデータ")
    ):
        place = root / "metadata.csv"
        raw = place.read_bytes()
        pd.read_csv(place).drop(columns="person").to_csv(place, index=False)
        result = added(case, "lost", new)
        assert f"まとまりの列 person が{data}に無く" in result["reason"]
        assert result["reason_model"] == 0
        place.write_bytes(raw)


def numbered_people(
    root: Path, layout: str, known: Sequence[str], held: Sequence[str],
    fresh: Sequence[str]
) -> tuple[Case, Path]:
    """
    人の番号の書き方を決めた, 取り分けた結果と足すデータを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    layout: str
        write_folder の置き方 (csv か metadata)
    known: Sequence[str]
        学習に渡したデータの番号 (件の順に繰り返す)
    held: Sequence[str]
        今の評価の番号
    fresh: Sequence[str]
        足すデータの番号

    Returns
    ----------
    found: tuple[Case, Path]
        取り分けた結果と, 足すデータのフォルダ
    """
    case, new = prepared(root, layout), root / "new"
    write_folder(new, layout, count=2, start=50)
    name, encoding = ("labels.csv", "cp932") if layout == "csv" else (
        "metadata.csv", "utf-8"
    )
    for path, values in ((case.rest["path"], known), (new, fresh),
                         (case.evaluation["path"], held)):
        place = Path(path) / name
        table = pd.read_csv(place, encoding=encoding if path == new
                            else "utf-8")
        table["person"] = [values[number % len(values)]
                           for number in range(len(table))]
        table.to_csv(place, index=False)

    return case, new


def test_key_columns_of_the_label_table(tmp_path: Path) -> None:
    """
    読み込みが読まない, ラベルの表の人の列でも同じ人の件を外せ, 無い列は断る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "csv")
    new = tmp_path / "new"
    write_folder(new, "csv", count=4, start=50)
    table = pd.read_csv(new / "labels.csv", encoding="cp932", dtype=str)

    # 残りにも, 誰か分からない件がある
    rest = pd.read_csv(Path(case.rest["path"]) / "labels.csv", dtype=str)
    known = rest["person"][0]
    rest.loc[1, "person"] = None
    rest.to_csv(Path(case.rest["path"]) / "labels.csv", index=False)
    table["person"] = [known, "", *["人90"] * 6]

    # 表の行の順は, ファイルの順と違ってもよい
    table[::-1].to_csv(new / "labels.csv", index=False)
    assert added(case, "all", new)["added"] == 8
    result = added(case, "more", new, key_columns=["person"])
    assert result["left_out"] == {**NONE, "grouped": 1, "undecided": 1}
    assert result["notes"] == [told(
        "keys", 1, f"files/{table['path'][1]} の列 person が空"
    )]
    assert new_places(case, result) == {
        f"files/{name}" for name in table["path"][2:]
    }

    # どのデータに無いかを書く
    held, more = (Path(case.evaluation["path"]) / "labels.csv",
                      new / "labels.csv")
    for name, data, error in (
        ("shop", "今の評価", ValueError), ("file", "足すデータ", ValueError),
        ("shop", "学習に渡したデータ (写真.v1_rest) ", ModelDataError)
    ):
        with pytest.raises(ValueError, match=re.escape(
            f"表す列 ({name}) が、{data}にありません。"
        )) as caught:
            added(case, "lost", new, key_columns=name)
        assert type(caught.value) is error
        for place in (held, more):
            pd.read_csv(place).assign(shop="店").to_csv(place, index=False)
        pd.read_csv(held).rename(columns={"path": "file"}).to_csv(
            held, index=False
        )


# 桁の揃った番号と, その 1 つ目の桁が落ちたもの
LONG = ["4901234567890", "4901234567891"]
SHORT = ["4.90123E+12", "4801234567890", "4801234567891", "4801234567892"]

# 学習に渡したデータ, 今の評価, 足すデータの人の番号 (順に繰り返す) と, 足さない
# 理由ごとの数
NUMBERS = [
    # 書き方だけが違う番号
    (["1001", "1002"], [""], ["1,001", " 1002.0", "3001", "3002"],
     {"grouped": 2}),
    # 1001 が 1001 番かを決められない. 9001 番は, 前に無い番号
    (["1001番", "1002"], [""], ["1001", "3001", "3002番", "3003"],
     {"undecided": 1}),
    (["1001", "1002"], [""], ["1001番", "3001", "9001番", "3002"],
     {"undecided": 1}),
    ([""], ["1001"], ["1001番", "1001", "3001", "3002"], {"undecided": 1}),
    # 番号の列の, 番号でない値
    (["1001", "1002"], [""], ["不明", "3001", "3002", "3003"],
     {"undecided": 1}),
    (["佐藤", "鈴木"], [""], ["佐藤", "田中", "高橋", "1001"], {"grouped": 1}),
    # 桁の落ちた番号
    (LONG, [""], SHORT, {"undecided": 1}),
    (["1001"], LONG, SHORT, {"undecided": 1}),
    # 小数で読むと下の桁が落ちる番号
    (["1234567890123456781", ""], [""],
     [f"123456789012345678{digit}" for digit in range(2, 6)], {}),
    # 前からある番号が無い
    ([""], [""], ["新しい人"], {})
]


@pytest.mark.parametrize("layout", ["csv", "metadata"])
@pytest.mark.parametrize("known, held, fresh, left_out", NUMBERS)
def test_numbers_of_people_in_other_forms(
    tmp_path: Path, layout: str, known: list[str], held: list[str],
    fresh: list[str], left_out: dict
) -> None:
    """
    人の番号の書き方が違っても同じ人の件を外し, 同じ番号かを決められない件は
    undecided に数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        write_folder の置き方
    known: list[str]
        学習に渡したデータの番号
    held: list[str]
        今の評価の番号
    fresh: list[str]
        足すデータの番号
    left_out: dict
        足さない理由ごとの数

    Returns
    ----------
    None
    """
    case, new = numbered_people(tmp_path, layout, known, held, fresh)
    result = added(case, "more", new, key_columns=["person"])
    assert result["left_out"] == {**NONE, **left_out}

    # どの理由で外れたかを, 列の名前と値の例を付けて知らせる
    assert result["notes"] == ([
        told("keys", 1, f"files/明るい50.png の列 person が「{fresh[0]}」")
    ] if "undecided" in left_out else [])


@pytest.mark.parametrize("layout", ["csv", "metadata"])
def test_same_files_with_new_numbers(tmp_path: Path, layout: str) -> None:
    """
    人の番号を振り直しても, 学習に使った件と評価にある件を中身で見分け, 番号の
    知らせは要らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        write_folder の置き方

    Returns
    ----------
    None
    """
    case, new = numbered_people(tmp_path, layout, ["1001", "1002"], ["1003"],
                                ["3001", "3002", "3003", "3004"])
    fresh = list(items_in(new))
    for side, name in ((case.rest, fresh[0]), (case.evaluation, fresh[1])):
        path = Path(side["path"])
        shutil.copy(path / next(iter(items_in(path))), new / name)
    result = added(case, "more", new, key_columns=["person"])
    assert result["left_out"] == {**NONE, "learned": 1, "repeated": 1}
    assert new_places(case, result) == set(fresh[2:])
    assert result["notes"] == []


def test_tables_are_matched_by_name(tmp_path: Path) -> None:
    """
    ラベルの表の名前, 列の並び, ファイルの指し方が違っても足せ, 要る列が無ければ
    断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "csv")
    new = tmp_path / "new"
    write_folder(new, "csv", count=2, start=50)
    table = pd.read_csv(new / "labels.csv", encoding="cp932")
    (new / "labels.csv").unlink()

    # 評価の画像と, フォルダだけが違って同じ名前の画像
    old = pd.read_csv(Path(case.evaluation["path"]) / "labels.csv")
    write_image(new / "files/other" / old["path"][0], True, 60)
    more = table.iloc[[0]].assign(path=old["path"][0], age="007")
    table = pd.concat([table, more]).rename(columns={
        "path": "写真", "label": "class"
    })[["class", "age", "写真", "person"]].assign(memo="x")
    table.to_csv(new / "答え.tsv", index=False, sep="\t")
    with (Path(case.evaluation["path"]) / "labels.csv").open("a") as held:
        held.write("nothing.png,暗い,人1,3\n")
    result = added(case, "more", new)
    assert result["added"] == 5 and result["unused_columns"] == ["memo"]
    written = pd.read_csv(Path(result["evaluation"]["path"]) / "labels.csv",
                          dtype=str)
    assert written.columns.tolist() == old.columns.tolist()
    assert written["path"].tolist()[-1] == f"files/other/{old['path'][0]}"
    assert written["age"].tolist()[-1] == "007"
    assert len(written) == 17
    assert written.iloc[:12, 1:].equals(old.iloc[:, 1:].astype(str))

    table.drop(columns="person").to_csv(new / "答え.tsv", index=False,
                                        sep="\t")
    with pytest.raises(ValueError, match="ある列 \\(person\\) がありません"):
        added(case, "lost", new)


def test_files_without_a_label(tmp_path: Path) -> None:
    """
    ラベルの表に行が無いか, ラベルが空のファイルは件に数えず, 使わなかったことを
    知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case, new = prepared(tmp_path, "csv"), tmp_path / "new"
    write_folder(new, "csv", count=3, start=50)
    table = pd.read_csv(new / "labels.csv", encoding="cp932")
    table.loc[1, "label"] = None
    table.drop(index=[0, 5]).to_csv(new / "labels.csv", index=False)
    result = added(case, "more", new)
    assert result["given"] == result["added"] == 3
    assert result["notes"] == [
        add_folder_items.UNLISTED.format(3, "files/明るい50.png")
    ]


def test_columns_of_other_types(tmp_path: Path) -> None:
    """
    数だけだった表の列に, 数でない値の件を足しても, 前からある件は同じ値のまま
    足せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case, new = prepared(tmp_path, "metadata"), tmp_path / "new"
    write_folder(new, "metadata", count=2, start=50)
    table = pd.read_csv(new / "metadata.csv")
    table["age"] = ["不明", "1.5", "", "A5"]
    table.to_csv(new / "metadata.csv", index=False)
    result = added(case, "more", new)
    assert result["added"] == 4 and result["notes"] == []


@pytest.mark.parametrize("light", ["明るい", 1])
def test_labels_and_groups_in_one_table(tmp_path: Path, light: Any) -> None:
    """
    metadata.csv にラベルと人の列の両方がある置き方でも, 使わない列を除いて
    足せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    light: Any
        明るい画像のラベル (数なら, 読み込みが数の列も作る)

    Returns
    ----------
    None
    """
    source, new = tmp_path / "写真.v1", tmp_path / "new"
    for root, count, start in ((source, 20, 0), (new, 4, 40)):
        write_folder(root, "metadata", count=count, start=start)
        table = pd.read_csv(root / "metadata.csv").rename(
            columns={"kind": "label"}
        ).replace({"label": {"明るい": light, "暗い": 0}})
        if root == new:
            table = table.assign(memo="x", width="y")
        table.to_csv(root / "metadata.csv", index=False)
    bundle = trained(tmp_path, "first", source,
                     recipe_of("csv", split=BY_PERSON), steps=1)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    case = Case(tmp_path, [bundle], result["evaluation"], result["rest"])
    result = added(case, "more", new)
    assert result["added"] == 8
    assert result["unused_columns"] == ["memo", "width"]
    written = pd.read_csv(Path(result["evaluation"]["path"]) / "metadata.csv")
    assert written.columns.tolist() == ["file_name", "label", "person", "age"]
    assert set(written["person"][-8:]) == {"人10"}


def numbered(root: Path, layout: str, target: str) -> Case:
    """
    数を予測するモデルを作り, 評価を取り分ける関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    layout: str
        write_folder の置き方 (ラベルの表なら, ラベルも数にする)
    target: str
        予測する列の名前

    Returns
    ----------
    case: Case
        取り分けた結果とモデル
    """
    source = root / "写真.v1"
    write_folder(source, layout)
    if layout == "csv":
        table = pd.read_csv(source / "labels.csv", encoding="cp932")
        table.assign(label=table["age"]).to_csv(source / "labels.csv",
                                                index=False)
    export_dataset(load_data(source), recipe_of(
        layout, target=target, task="regression",
        steps=[{"op": "cast", "columns": [target], "to": "float"}]
    ), root / "ds")
    spec = flat_spec([3, 8, 8], 1)
    torch.save(build_model(spec, seed=0).state_dict(), root / "w.pt")
    make_bundle(root / "bundle", spec, root / "ds", root / "w.pt")
    result = set_aside_rows(root / "bundle", source, root / "aside")
    case = Case(root, [root / "bundle"], result["evaluation"], result["rest"])

    return case


def test_numbers_as_answers(tmp_path: Path) -> None:
    """
    metadata.csv の数を予測するモデルでも足せ, 数の無い件は足さないことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case, new = numbered(tmp_path, "metadata", "age"), tmp_path / "new"
    write_folder(new, "metadata", count=2, start=50)
    table = pd.read_csv(new / "metadata.csv")
    table["age"] = ["1.5", "不明", "2", "3"]
    table.to_csv(new / "metadata.csv", index=False)
    result = added(case, "more", new)
    assert result["left_out"] == {**NONE, "unlabeled": 1}
    found = measure_bundle(case.bundles[0], result["evaluation"]["path"],
                           "mae")
    assert len(found["items"]) == 15

    # 今の評価に正解の列が無い
    place = Path(case.evaluation["path"]) / "metadata.csv"
    pd.read_csv(place).drop(columns="age").to_csv(place, index=False)
    with pytest.raises(ModelDataError, match=(
        "学習に渡したデータ .* にある正解の列 \\(age\\) が、今の評価に"
    )):
        added(case, "lost", new)


def test_numbers_in_a_label_table(tmp_path: Path) -> None:
    """
    ラベルの表の数を予測するモデルでも, ラベルの列の名前の違う表の件を足せる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case, new = numbered(tmp_path, "csv", "label"), tmp_path / "new"
    write_folder(new, "csv", count=2, start=50)
    table = pd.read_csv(new / "labels.csv", encoding="cp932")
    table["label"] = [1.5, 2, 3, 4]
    table.rename(columns={"label": "class"}).to_csv(new / "labels.csv",
                                                    index=False)
    result = added(case, "more", new)
    assert result["added"] == 4
    written = pd.read_csv(Path(result["evaluation"]["path"]) / "labels.csv")
    assert written["label"].tolist()[-4:] == [1.5, 2, 3, 4]


def test_layouts_that_do_not_match(tmp_path: Path) -> None:
    """
    クラスの決め方か, フォルダの段が今の評価と違うデータは足さず, 一部のファイル
    だけがクラスのフォルダの外にあれば, その名前を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "classes")
    write_folder(tmp_path / "table", "csv", count=2, start=50)
    write_folder(tmp_path / "flat", "classes", count=2, start=50)
    for number in range(2):
        write_image(tmp_path / "loose" / f"{number}.png", True, 70 + number)
    for name in ("table", "loose"):
        with pytest.raises(ValueError, match="置き方が、今の評価と違います"):
            added(case, "more", tmp_path / name)

    # クラスのフォルダの外にあるファイルは, 名前の例を書く
    for count, place in ((1, "表紙.png"), (2, "見本.png")):
        write_image(tmp_path / "flat" / place, True, 60 + count)
        with pytest.raises(ValueError, match=re.escape(
            add_folder_items.STRAY.format(count, "表紙.png")
        )):
            added(case, "more", tmp_path / "flat")
    for place in ("表紙.png", "見本.png"):
        (tmp_path / "flat" / place).unlink()
    assert added(case, "tidied", tmp_path / "flat")["added"] == 4
    write_folder(tmp_path / "deep" / "暗い", "classes", count=2, start=50)
    assert added(case, "more", tmp_path / "deep")["added"] == 4
    write_folder(tmp_path / "split", "splits", count=2, start=50)
    with pytest.raises(ValueError, match="無いクラス \\(train\\)"):
        added(case, "other", tmp_path / "split")


@pytest.mark.parametrize("layout", ["csv", "metadata", "told"])
def test_folders_that_become_classes(tmp_path: Path, layout: str) -> None:
    """
    表で正解を決める評価に, 別の名前のフォルダの件を足すと, フォルダがクラスと
    読まれるようになるので足さないことを確かめる関数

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
    case = prepared(tmp_path, layout)
    new = tmp_path / "new"
    write_folder(new, layout, count=2, start=50)
    (new / "files").rename(new / "次の回")
    for table in new.glob("m*.csv"):
        table.write_text(table.read_text(encoding="utf-8").replace(
            "files/", "次の回/"
        ), encoding="utf-8")
    result = added(case, "more", new)
    assert "同じ名前のフォルダに置いて" in result["reason"]


def test_tables_that_cannot_be_followed(tmp_path: Path) -> None:
    """
    直下の表の行と件の対応を決められないか, 足した後だけ表の値がファイルを指す
    なら, どのデータのことかを書いて理由を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case, new = prepared(tmp_path / "表", "csv"), tmp_path / "表" / "new"
    write_folder(new, "csv", count=2, start=50)
    place = new / "labels.csv"
    text = place.read_text(encoding="cp932").splitlines()
    place.write_text("\n".join([f"{text[0]}, age", *(
        f"{line},1" for line in text[1:]
    )]), encoding="utf-8")
    result = added(case, "more", new)
    assert result["reason"].startswith("足すデータのラベルの表 labels.csv の")

    case, new = prepared(tmp_path / "値", "metadata"), tmp_path / "値" / "new"
    write_folder(new, "metadata", count=2, start=50)
    place = Path(case.evaluation["path"]) / "metadata.csv"
    table = pd.read_csv(place)
    table.loc[0, "person"] = "files/明るい50.png"
    table.to_csv(place, index=False)
    result = added(case, "more", new)
    assert result["reason"].startswith("件を足した評価には、区間を書いた表か")


def test_folders_inside_the_same_folder(tmp_path: Path) -> None:
    """
    足すデータだけを読むとフォルダがクラスに見えても, 評価と一緒に置けばクラスに
    ならない件は足せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "metadata")
    new = tmp_path / "new"
    write_folder(new, "metadata", count=2, start=50)
    table = pd.read_csv(new / "metadata.csv")
    names = [f"files/{folder}/{number}.png" for number, folder in enumerate(
        "甲乙甲乙"
    )]
    for name, place in zip(table["file_name"], names):
        (new / place).parent.mkdir(exist_ok=True)
        (new / name).rename(new / place)
    table.assign(file_name=names).to_csv(new / "metadata.csv", index=False)
    assert new_places(case, added(case, "more", new)) == set(names)


def test_items_that_cannot_be_measured(tmp_path: Path) -> None:
    """
    正解の無い件, 読めない件, 大きさが違って予測できない件を, 理由ごとに数える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "metadata")
    new = tmp_path / "new"
    write_folder(new, "metadata", count=4, start=50)
    table = pd.read_csv(new / "metadata.csv")
    table.loc[0, "kind"] = None
    (new / table["file_name"][2]).write_bytes(b"broken")
    (new / "files/また.png").write_bytes(b"known")
    (Path(case.rest["path"]) / "files/壊れた.png").write_bytes(b"known")
    Image.new("RGB", (9, 9)).save(new / table["file_name"][3])

    # フォルダの外を指す, 読み込みが読まないリンクが, 残りにも足すデータにもある
    link = new / table["file_name"][4]
    link.rename(tmp_path / "外.png")
    link.symlink_to(tmp_path / "外.png")
    write_image(tmp_path / "別.png", True, 90)
    (Path(case.rest["path"]) / "files/別.png").symlink_to(tmp_path / "別.png")
    write_folder(tmp_path / "enough", "metadata", count=2, start=60)
    more = pd.read_csv(tmp_path / "enough" / "metadata.csv")
    for name in more["file_name"]:
        shutil.copy(tmp_path / "enough" / name, new / name)
    pd.concat([table.drop(index=1), more]).to_csv(new / "metadata.csv",
                                                  index=False)
    result = added(case, "more", new)
    assert result["left_out"] == {**NONE, "rest": 1, "unlabeled": 2,
                                  "failed": 3}
    assert new_places(case, result) == {*table["file_name"][5:],
                                        *more["file_name"]}
    assert result["notes"] == [told("links", 1, table["file_name"][4]),
                               told("unread", 2, table["file_name"][2])]


def test_renamed_classes_follow_the_evaluation(tmp_path: Path) -> None:
    """
    前処理でクラスの名前を変えて学習したモデルでは, 元の値で書いた正解を, 変えた
    後の名前で書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "metadata", target="age", steps_of=[
        {"op": "cast", "columns": ["age"], "to": "float"},
        {"op": "condition", "column": "age", "compare": ">=", "value": 10,
         "positive": "大人", "negative": "子ども"}
    ])
    new = tmp_path / "new"
    write_folder(new, "metadata", count=2, start=50)
    table = pd.read_csv(new / "metadata.csv")
    table["age"] = ["9", "10", "不明", "11"]
    table.to_csv(new / "metadata.csv", index=False)
    result = added(case, "more", new)
    assert result["left_out"] == {**NONE, "unlabeled": 1}
    written = pd.read_csv(Path(result["evaluation"]["path"]) / "metadata.csv")
    assert written["age"].tolist()[-3:] == ["子ども", "大人", "大人"]
    assert len(measured(case.bundles[0], result["evaluation"])["items"]) == 15


def test_duplicates_of_the_steps(tmp_path: Path) -> None:
    """
    前処理が重複とみなす件は, 学習の側, 評価, 足すデータの中のどれと重なっても
    足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "写真.v1"
    write_folder(source, "metadata")
    table = pd.read_csv(source / "metadata.csv")
    table["person"] = [f"人{number // 2}" for number in range(len(table))]
    table.loc[len(table)] = ["files/早い.png", "暗い", "早い人", None]
    write_image(source / "files/早い.png", False, 70)
    table.to_csv(source / "metadata.csv", index=False)
    bundle = trained(tmp_path, "first", source, recipe_of("metadata", steps=[
        {"op": "cast", "columns": ["age"], "to": "float"},
        {"op": "drop_missing", "columns": ["age"]},
        {"op": "drop_duplicates", "columns": ["person"]}
    ]), steps=1)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    case = Case(tmp_path, [bundle], result["evaluation"], result["rest"])
    held, kept = (
        pd.read_csv(Path(side["path"]) / "metadata.csv")["person"][0]
        for side in (case.evaluation, case.rest)
    )

    # 年齢が無いので, 重複を見る前に落ちる件
    rest = Path(case.rest["path"])
    write_image(rest / "files/残り.png", False, 71)
    with (rest / "metadata.csv").open("a", encoding="utf-8") as written:
        written.write("files/残り.png,暗い,残りの人,\n")
    new = tmp_path / "new"
    write_folder(new, "metadata", count=4, start=50)
    table = pd.read_csv(new / "metadata.csv")
    table["person"] = [held, kept, "新", "新", *"いろ", "残りの人", "早い人"]
    table.to_csv(new / "metadata.csv", index=False)

    # 残りの人の件 (1 番目) と同じ中身の, 名前の違う人の件
    shutil.copy(new / table["file_name"][1], new / table["file_name"][5])
    result = added(case, "more", new)
    assert result["left_out"] == {**NONE, "grouped": 3, "repeated": 3}
    assert new_places(case, result) == set(table["file_name"][[2, 4]])

    # 重複を落とす前の手順をかけられない件だけを外す
    ages = ["5"] * len(table)
    ages[4] = "不明"
    table.assign(age=ages).to_csv(new / "metadata.csv", index=False)
    result = added(case, "steps", new)
    assert result["left_out"] == {**NONE, "grouped": 3, "repeated": 3,
                                  "undecided": 1}
    assert new_places(case, result) == {table["file_name"][2]}
    assert result["notes"] == [told(
        "steps", 1, f"{table['file_name'][4]} の列 age が「不明」"
    )]

    # 前からある件に手順をかけられなければ, 重複する件を見分けられない
    raw = (rest / "metadata.csv").read_text(encoding="utf-8")
    (rest / "metadata.csv").write_text(
        raw.replace("残りの人,", "残りの人,不明"), encoding="utf-8"
    )
    result = added(case, "known", new)
    assert "重複した件を落とす前の前処理を" in result["reason"]
    assert result["reason_model"] == 0


@pytest.mark.parametrize("change, reason", [
    (lambda case: (case.bundles[0] / "dataset" / LEARNED_FILE).unlink(),
     "で学習した推論パッケージに、学習に使った件の記録がありません"),
    (lambda case: next(Path(case.rest["path"]).rglob("*.png")).unlink(),
     "学習のときから変わっています"),
    (lambda case: case.evaluation.update(path=case.rest["path"]),
     "で学習したモデルが学習に使った件があります"),
])
def test_reasons_not_to_add(
    tmp_path: Path, change: Any, reason: str
) -> None:
    """
    学習に使っていないと言い切れなければ, 書かずに理由を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: Any
        取り分けた後の変え方
    reason: str
        理由の文の一部

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "classes")
    write_folder(tmp_path / "new", "classes", count=2, start=50)
    change(case)
    result = added(case, "more", tmp_path / "new", models=[
        {"bundle": case.bundles[0], "path": tmp_path / "aside/写真.v1_rest"}
    ])
    assert reason in result["reason"] and result["reason_model"] == 0
    assert "学習に渡したデータ (写真.v1_rest) " in result["reason"]


def test_model_whose_data_fails(tmp_path: Path) -> None:
    """
    学習に渡したデータを読めなければ, 何番目のモデルのデータかと, 今の評価と足す
    データのどちらを読めないかを, 分かるように断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "metadata")
    new, empty = tmp_path / "new", tmp_path / "写真"
    write_folder(new, "metadata", count=2, start=50)
    empty.mkdir()
    good = case.models()[0]
    broken = {**good, "path": empty}
    said = []
    for models in ([good, broken], [broken, good], [broken]):
        with pytest.raises(ModelDataError, match=re.escape(
            "学習に渡したデータ (写真) を読めません ("
        )) as caught:
            added(case, "more", new, models=models)
        assert models[caught.value.position] is broken
        said.append(str(caught.value))
    assert len(set(said)) == 1
    broken["path"] = new / "metadata.csv"
    with pytest.raises(ModelDataError, match="種類が、今の評価と") as caught:
        added(case, "more", new, models=[good, broken])
    assert caught.value.position == 1

    # 1 つのモデルのことではない失敗
    with pytest.raises(ValueError, match="^足すデータ \\(写真\\) を読めま"
                       ) as caught:
        added(case, "more", empty)
    assert not isinstance(caught.value, ModelDataError)
    case.evaluation = {**case.evaluation, "path": str(empty)}
    with pytest.raises(ValueError, match="^今の評価 \\(写真\\) を読めま"
                       ) as caught:
        added(case, "more", new)
    assert not isinstance(caught.value, ModelDataError)


def test_reasons_name_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書かない理由が 2 番目のモデルのことなら, reason_model で分かり, 「.」で渡した
    データの名前も書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        作業のディレクトリの変更

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "classes")
    write_folder(tmp_path / "new", "classes", count=2, start=50)
    good = case.models()[0]
    shutil.copytree(case.rest["path"], tmp_path / "欠けた")
    next((tmp_path / "欠けた").rglob("*.png")).unlink()
    monkeypatch.chdir(tmp_path / "欠けた")
    result = added(case, "more", tmp_path / "new", models=[
        good, {**good, "path": "."}
    ])
    assert result["reason_model"] == 1
    assert result["reason"].startswith(
        "学習に渡したデータ (欠けた) が、学習のときから変わっています"
    )


def test_reasons_are_told_for_adding() -> None:
    """
    取り分けの部品が返す理由の文を, どのデータのことかを書いた, 足すときの言い方
    に変えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    data = "学習に渡したデータ (写真) "
    for text in (*add_rules.ITEM_REASONS, folder_sides.WITH_FILES,
                 folder_sides.NOT_LISTED.format(table="labels.csv")):
        told = add_rules.added_reason(text, data)
        assert told.startswith(data)
        assert not re.search("この(表|デ|種|フ|推)|取り分け|抜き出|\\{", told)
        assert told.endswith("評価に件を足せません。")

    # もう件を足せない理由の文なら, そのまま
    for text in (add_item_reasons.NOTHING, add_item_reasons.BIASED,
                 add_folder_items.MOVED):
        assert add_rules.added_reason(text, data) == text


def test_places_to_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    渡したフォルダの中と, 既にある場所には書かず, 「.」で渡した評価にも名前を付け
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        作業のディレクトリの変更

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "classes")
    write_folder(tmp_path / "new", "classes", count=2, start=50)
    for place in (case.evaluation["path"], case.rest["path"], "new"):
        with pytest.raises(ValueError, match="中には書き出せません"):
            added(case, str(Path(place) / "more"), tmp_path / "new")
    with pytest.raises(FileExistsError, match="既にあります"):
        added(case, "aside", tmp_path / "new")
    with pytest.raises(ValueError, match="種類が、今の評価と違います"):
        added(case, "more", tmp_path / "new" / "明るい" / "明るい50.png")
    monkeypatch.chdir(case.evaluation["path"])
    case.evaluation["path"] = "."
    side = added(case, "here", tmp_path / "new")["evaluation"]
    assert Path(side["path"]).name == "写真.v1_evaluation_added"

    # 長すぎて書けない名前は, 文字の途中で切らずに縮める
    long = tmp_path / ("あ" * 84)
    long.mkdir()
    assert add_rules.added_name(long) == "あ" * 83 + "_added"
    assert add_rules.added_name(Path("あ" * 83 + ".csv")) == (
        "あ" * 81 + "_added.csv"
    )


def test_failures_leave_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ハードリンクできない場所ではコピーし, 途中で書けなくなるか, 書いた中身が違えば
    書きかけを残さないことを確かめる関数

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
    case = prepared(tmp_path, "classes")
    new = tmp_path / "new"
    write_folder(new, "classes", count=2, start=50)
    copyfile, copied = shutil.copyfile, []

    def refuse(*given: Any, **named: Any) -> None:
        raise OSError(errno.EXDEV, "別のディスクです")

    def full(start: Path, place: Path) -> None:
        copied.append(place)
        if len(copied) == 14:
            Path(place).write_bytes(b"half")
            raise OSError(errno.ENOSPC, "空きがありません")
        copyfile(start, place)

    monkeypatch.setattr(os, "link", refuse)
    monkeypatch.setattr(shutil, "copyfile", full)
    with pytest.raises(OSError, match="空きがありません"):
        added(case, "more", new)
    assert not list(tmp_path.glob("*more*"))

    # 後ろに余分なバイトのある画像は, 画素は同じでも別のファイル
    for number in (1, 13):
        copied.clear()

        def spoiled(start: Path, place: Path) -> None:
            copyfile(start, place)
            copied.append(place)
            if len(copied) == number:
                Path(place).write_bytes(Path(start).read_bytes() + b"x")

        monkeypatch.setattr(shutil, "copyfile", spoiled)
        reason = added(case, "more", new)["reason"]
        assert "中身が元のファイルと違う" in reason
    monkeypatch.setattr(shutil, "copyfile", copyfile)
    result = added(case, "more", new)
    assert result["added"] == 4


def test_written_folder_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書いたフォルダに学習に使った件があるか, 中身, 列の値, 測るときの正解のどれか
    が違えば, 足したことにしないのを確かめる関数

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
    case = prepared(tmp_path, "metadata")
    new = tmp_path / "new"
    write_folder(new, "metadata", count=2, start=50)
    read, rows = add_folder_items.read_folder, add_folder_items.evaluation_rows

    def spoiled(change: Callable[[Any], None]) -> Callable:
        def reading(bundle: Any, loader: str, path: Path, given: dict) -> Any:
            folder = read(bundle, loader, path, given)
            if path.name.endswith("_added"):
                change(folder)
            return folder
        return reading

    def other_answers(*given: Any) -> Any:
        found = rows(*given)
        found.frame.loc[13, "kind"] = "別"
        return found

    changes = [
        (lambda folder: folder.learned.fill(True),
         "学習に使った件が見つかりました", 0),
        (lambda folder: folder.digests.reverse(), "違う値として読まれる",
         None),
        (lambda folder: folder.data.frame.update({"age": ["0"] * 16}),
         "違う値として読まれる", None)
    ]
    for change, reason, position in changes:
        monkeypatch.setattr(add_folder_items, "read_folder", spoiled(change))
        result = added(case, "more", new)
        assert reason in result["reason"]
        assert result["reason_model"] == position
    monkeypatch.setattr(add_folder_items, "read_folder", read)
    monkeypatch.setattr(add_folder_items, "evaluation_rows", other_answers)
    assert "違う値として読まれる" in added(case, "more", new)["reason"]
    monkeypatch.undo()
    assert added(case, "more", new)["added"] == 4
