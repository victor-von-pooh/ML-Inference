"""
取り分けた評価の, 画像と正解の領域の組に後から件を足す add_evaluation_items の
テスト
"""
import errno
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pytest
import torch
from ml_eda import export_capture_clouds
from ml_eda.synthetic import write_shape_captures
from ml_modelcontrol import build_model
from test_add_folder_items import told
from test_folder_sides import recipe_of, trained, write_folder
from test_items_bundle import cloud_spec
from test_mask_pairs import SPLIT, color_bundle, write_pair, write_scenes
from test_pair_sides import contents, copy_pair, split_names, stems

from ml_inference import (
    ModelDataError, add_evaluation_items, add_item_reasons, add_pair_items,
    add_rules, make_bundle, measure_bundle, set_aside_rows
)
from ml_inference.learned import LEARNED_FILE

# 画像の読み書き (任意の依存. 無い環境では飛ばす)
Image = pytest.importorskip("PIL.Image")

# 足さなかった件が無いときの数
NONE = dict.fromkeys(add_rules.LEFT_OUT, 0)

# 見える四角と正解の四角
BOX = (2, 2, 6, 6)


@dataclass
class Case:
    # 作業のディレクトリ
    root: Path
    # 比べるモデル (add_evaluation_items の models)
    models: list[dict]
    # set_aside_rows の evaluation と rest
    evaluation: dict
    rest: dict


def prepared(
    root: Path, options: Optional[dict] = None, mask: str = "{}.png",
    **settings: Any
) -> Case:
    """
    20 枚の画像と領域でモデルを作り, 評価を取り分ける関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    options: Optional[dict] = None
        取り分けるときの読み込みの設定
    mask: str = "{}.png"
        領域のファイルの名前
    **settings: Any
        color_bundle の設定

    Returns
    ----------
    case: Case
        取り分けた結果とモデル
    """
    raw = write_scenes(root / "写真", mask=mask)
    bundle = color_bundle(root / "first", raw, **settings)
    result = set_aside_rows(bundle, raw, root / "aside", options)
    assert result["reason"] is None
    rest = result["rest"]
    case = Case(root, [{"bundle": bundle, "path": rest["path"],
                        "options": rest["options"]}],
                result["evaluation"], rest)

    return case


def added(case: Case, path: Path, name: str = "more", **given: Any) -> dict:
    """
    件を足し, 渡したフォルダが変わらず, 書きかけが残らず, 前の件が全て同じ場所と
    中身で残り, 数の合計が合うことを確かめる関数

    Parameters
    ----------
    case: Case
        取り分けた結果とモデル
    path: Path
        足すデータ
    name: str = "more"
        書くディレクトリの名前
    **given: Any
        models, options, key_columns

    Returns
    ----------
    result: dict
        add_evaluation_items の結果
    """
    before = contents(case.root)
    result = add_evaluation_items(
        case.evaluation["path"], path, case.root / name,
        evaluation_options=case.evaluation["options"],
        **{"models": case.models, **given}
    )
    after = contents(case.root)
    assert {place: after[place] for place in before} == before
    if result["evaluation"] is None:
        assert result["reason"].endswith("。") and result["added"] == 0
        assert "取り分けられ" not in result["reason"]
        assert after == before and not (case.root / name).exists()
        return result
    side = result["evaluation"]
    old, new = (contents(Path(one["path"])) for one in (case.evaluation, side))
    assert new.items() >= old.items()
    assert result["reason"] is None and result["unit"] == "件"
    assert side["rows"] == len(stems(side)) == (
        result["before"] + result["added"]
    )
    assert result["given"] == result["added"] + sum(
        result["left_out"].values()
    )
    assert [place.name for place in (case.root / name).iterdir()] == [
        "写真_evaluation_added"
    ]

    return result


def new_stems(case: Case, result: dict, folder: str = "images") -> set[str]:
    """
    足した件の名前を返す関数

    Parameters
    ----------
    case: Case
        取り分けた結果とモデル
    result: dict
        added の結果
    folder: str = "images"
        images か masks

    Returns
    ----------
    names: set[str]
        拡張子を除いた名前
    """
    names = set(stems(result["evaluation"], folder)) - set(
        stems(case.evaluation, folder)
    )

    return names


def told_shared(count: int, new: str, old: str) -> str:
    """
    前からある 2 件以上と領域が同じ件を足したときの, 知らせの文を返す関数

    write_scenes の領域は 4 つの形のどれかなので, 番号を 4 で割った余りが同じ件が
    前から 2 件以上ある

    Parameters
    ----------
    count: int
        件の数
    new: str
        例に書く, 足した件の名前
    old: str
        例に書く, 学習に渡したデータの件の名前

    Returns
    ----------
    text: str
        文
    """
    text = add_item_reasons.KEPT_NOTES["shared"].format(count, (
        f"足すデータの images/{new}.png と、学習に渡したデータ (写真_rest) の "
        f"images/{old}.png"
    ))

    return text


@pytest.mark.parametrize("size", [None, (12, 16)])
@pytest.mark.parametrize("mask", ["{}.png", "{}_mask.png"])
def test_pairs_are_added(
    tmp_path: Path, size: Optional[tuple[int, int]], mask: str
) -> None:
    """
    新しい組だけが足され, 前の件は同じ値のまま, 比べる全てのモデルを同じ画像で
    測れることを確かめる関数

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
    suffix = mask.removeprefix("{}").removesuffix(".png")
    case = prepared(tmp_path, mask=mask, size=size, mask_suffix=suffix)
    rest = Path(case.rest["path"])
    second = color_bundle(tmp_path / "second", rest, bias=2.0, size=size)
    case.models.append({"bundle": second, "path": rest})
    tested = len(stems(case.evaluation))
    whole = write_scenes(tmp_path / "全体", 24, mask=mask)
    result = added(case, whole)
    assert result["left_out"] == {**NONE, "learned": 20 - tested,
                                  "repeated": tested}
    assert new_stems(case, result) == new_stems(case, result, "masks") == {
        f"写真{number}" for number in range(20, 24)
    }
    side = result["evaluation"]
    assert side["options"] == {} and side["loader"] == "image_folder"
    twin = next(name for name in stems(case.rest) if int(name[-2:]) % 4 == 0)
    assert result["notes"] == [told_shared(4, "写真20", twin)]

    # 前の件の値は変わらない
    versions = set()
    for model in case.models:
        old, new = (measure_bundle(model["bundle"], one["path"], "iou",
                                   id_column="id")
                    for one in (case.evaluation, side))
        assert set(new["left_out"].values()) == {0}
        assert len(new["items"]) == tested + 4 and new["learned_checked"]
        values = {item["id"]: item["values"] for item in new["items"]}
        assert all(values[item["id"]] == item["values"]
                   for item in old["items"])
        versions.add(new["data_version"])
    assert len(versions) == 1

    # もう一度足しても 0 件
    case.evaluation = side
    again = added(case, whole, "again")
    assert again["left_out"]["repeated"] == tested + 4
    assert "足せる件がありません" in again["reason"]
    write_scenes(tmp_path / "次", 1, start=30, mask=mask)
    assert added(case, tmp_path / "次", "next")["added"] == 1


def test_every_model_is_compared(tmp_path: Path) -> None:
    """
    2 つ目のモデルだけが学習に使った画像と, 学習に渡したフォルダにあるだけの
    画像も足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    new = write_scenes(tmp_path / "new", 20, start=50)
    joined = tmp_path / "joined"
    shutil.copytree(case.rest["path"], joined)
    write_scenes(joined, 8, start=50)
    second = color_bundle(tmp_path / "second", joined)
    learned = sum(name >= "写真50" for name in split_names(
        tmp_path / "second", "train", "valid"
    ))
    assert 0 < learned < 8
    models = [*case.models, {"bundle": second, "path": joined}]
    for name, chosen in (("one", models), ("two", models[::-1])):
        result = added(case, new, name, models=chosen)
        assert result["left_out"] == {**NONE, "learned": learned,
                                      "rest": 8 - learned}


def test_same_images_and_same_names(tmp_path: Path) -> None:
    """
    名前や形式や領域が違っても同じ画像と, 名前が同じで中身の違う画像を足さない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    new = write_scenes(tmp_path / "new", 6, start=50)
    write_pair(new, "写し", None, (0, 0, 3, 3))
    for side, name in ((case.rest, "学習"), (case.evaluation, "評価")):
        image = Path(side["path"]) / "images" / f"{stems(side)[0]}.png"
        copy_pair(new, "写し", name)
        copy_pair(new, "写し", f"{name}2")
        shutil.copy(image, new / "images" / f"{name}.png")
        (new / "images" / f"{name}2.png").unlink()
        Image.open(image).save(new / "images" / f"{name}2.bmp")
    copy_pair(new, "写真50", "写真50の写し")
    write_pair(new, f"別/{stems(case.rest)[1]}", BOX, BOX, number=80)

    # 足さない件の領域なら, 知らない値があってもよい
    write_pair(new, stems(case.evaluation)[1], BOX, BOX, number=81, value=2)
    result = added(case, new)
    assert result["left_out"] == {**NONE, "learned": 2, "repeated": 3,
                                  "undecided": 2}
    first, held = f"別/{stems(case.rest)[1]}", stems(case.evaluation)[1]
    example = min((
        Path(first).name, f"足すデータの images/{first}.png と、学習に渡したデー"
        f"タ (写真_rest) の images/{Path(first).name}.png"
    ), (held, f"足すデータの images/{held}.png と、今の評価の images/{held}.png"))
    assert result["notes"] == [told_shared(6, "写真50", "写真02"),
                               told("stems", 2, example[1])]
    assert new_stems(case, result) == {
        "写し", *(f"写真{number}" for number in range(50, 56))
    }

    # 名前の重なる画像が半分を超えれば, 残りが偏りうる
    for number, name in enumerate(stems(case.rest)[2:9]):
        write_pair(new, name, BOX, BOX, number=90 + number)
    result = added(case, new, "biased")
    assert result["reason"].startswith(add_item_reasons.BIASED)
    assert "名前が同じで中身の違う画像がある件が 9 件です。" in (
        result["reason"]
    )
    assert result["left_out"]["undecided"] == 9


def test_same_masks_under_other_names(tmp_path: Path) -> None:
    """
    前からある 1 件だけが持つ領域と同じ領域の組は, 画像と名前が違っても足さず,
    前からある 2 枚の画像が持つ領域の組は足して知らせ, 背景だけの領域は手がかり
    にしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    rest, held = Path(case.rest["path"]), Path(case.evaluation["path"])
    new = write_scenes(tmp_path / "new", 4, start=50)
    boxes = [(0, 0, 3, 3), (0, 0, 4, 4), (0, 0, 5, 5), (0, 0, 6, 6)]

    # 残りに 1 件, 評価に 1 件, 両方に同じ画像, 残りに 2 件ある領域と, 背景だけ
    write_pair(rest, "残り", BOX, boxes[0], number=60)
    write_pair(held, "評価", BOX, boxes[1], number=61)
    for root, name in ((rest, "両方"), (held, "写し")):
        write_pair(root, name, BOX, boxes[2], number=62)
    for number in (63, 64):
        write_pair(rest, f"共通{number}", BOX, boxes[3], number=number)
    write_pair(rest, "背景", BOX, None, number=65)

    # 足すデータの 2 件が同じ領域でも, どちらも外す
    for name, box, number in (
        ("い", boxes[0], 70), ("ろ", boxes[0], 71), ("は", boxes[1], 72),
        ("に", boxes[2], 73), ("ほ", boxes[3], 74), ("へ", None, 75),
        ("と", (0, 0, 7, 7), 76), ("ち", (0, 0, 7, 7), 77)
    ):
        write_pair(new, name, BOX, box, number=number)
    result = added(case, new)
    assert result["left_out"] == {**NONE, "undecided": 4}
    assert new_stems(case, result) == {
        *"ほへとち", *(f"写真{number}" for number in range(50, 54))
    }
    assert result["notes"] == [
        told_shared(5, "ほ", "共通63"),
        told("masks", 4, (
            "足すデータの images/い.png と、学習に渡したデータ (写真_rest) の "
            "images/残り.png"
        ))
    ]

    # 半分を超えれば, 多い理由と直し方を書いて断る
    for number in range(80, 86):
        write_pair(new, f"明るさ{number}", BOX, boxes[0], number=number)
    result = added(case, new, "biased")
    cause = add_item_reasons.CAUSES["masks"]
    assert result["reason"] == (
        f"{add_item_reasons.BIASED}外すのは、{cause.label}件が 10 件です。"
        f"{cause.advice}"
    )


def test_pairs_in_deep_folders(tmp_path: Path) -> None:
    """
    深い所のフォルダにある画像と領域と, フォルダの外を指すリンクを, 使わなかった
    ファイルとして数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    new = write_scenes(tmp_path / "new", 3, start=50)
    write_pair(new, "人/2024/写真60", BOX, BOX, number=60)
    write_pair(new, "人/写真61", BOX, BOX, number=61)
    result = added(case, new)
    assert result["given"] == result["added"] == 4
    assert result["notes"] == [
        told_shared(4, "写真50", "写真02"),
        add_pair_items.UNPAIRED.format(2, "images/人/2024/写真60.png")
    ]

    # 名前が同じ画像と領域は 1 つに数える
    write_pair(tmp_path / "外", "外", BOX, BOX, number=62)
    for place in ("images/別.png", "masks/別.png", "masks/外.png"):
        (new / place).symlink_to(tmp_path / "外" / "masks/外.png")
    assert added(case, new, "links")["notes"][1:] == [
        add_pair_items.UNPAIRED.format(4, "images/別.png")
    ]


def test_groups_are_kept_apart(tmp_path: Path) -> None:
    """
    まとまりごとに分けて学習したなら, 学習の側にあるまとまりの画像と, まとまりの
    分からない画像を足さず, 対応が無ければ書かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    groups = {f"写真{number:02}": f"人{number // 2}" for number in range(20)}
    case = prepared(tmp_path, {"groups": groups}, groups=groups,
                    split={**SPLIT, "method": "group"})
    kept, held = (groups[stems(side)[0]]
                  for side in (case.rest, case.evaluation))
    new = write_scenes(tmp_path / "new", 7, start=50)
    named = {"写真50": f" {kept}", "写真51": held, "写真52": "人90",
             "写真53": "人91", "写真54": "人91", "写真55": f"{held}番"}
    shutil.copy(new / "images/写真50.png", new / "images/写真54.png")
    result = added(case, new, options={"groups": named})
    assert result["left_out"] == {**NONE, "grouped": 3, "undecided": 2}
    side = result["evaluation"]
    assert side["options"] == {"groups": {
        **case.evaluation["options"]["groups"], "写真51": held,
        "写真52": "人90"
    }}
    found = measure_bundle(case.models[0]["bundle"], side["path"], "iou",
                           options=side["options"], group_column="group")
    assert len(found["items"]) == side["rows"]

    # 足すデータか学習に渡したデータの, まとまりが分からない
    result = added(case, new, "lost")
    assert "足すデータのどの画像がどのまとまりかが" in result["reason"]
    assert result["reason_model"] == 0
    case.models[0]["options"] = {}
    result = added(case, new, "lost", options={"groups": named})
    data = "学習に渡したデータ \\(写真_rest\\) "
    assert re.search(f"{data}のどの画像がどのまと", result["reason"])
    case.models[0]["options"] = {"groups": {stems(case.rest)[0]: kept}}
    with pytest.raises(ModelDataError, match=(
        f"^{data}に、まとまり .* の分からない画像が .* 枚あります"
    )):
        added(case, new, "lost", options={"groups": named})
    case.models[0]["options"] = {"groups": groups}
    case.evaluation["options"] = {"groups": {stems(case.evaluation)[0]: held}}
    with pytest.raises(ValueError, match="^今の評価に、まとまり .* の分から"):
        added(case, new, "lost", options={"groups": named})


def test_groups_not_used_in_training(tmp_path: Path) -> None:
    """
    まとまりで分けずに学習したモデルでは, 渡せば同じ人の画像を外せ, 渡さなければ
    測るときのためにまとまりを引き継ぐだけなことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    groups = {f"写真{number:02}": f"人{number}" for number in range(20)}
    case = prepared(tmp_path, {"groups": groups})
    new = write_scenes(tmp_path / "new", 3, start=50)
    named = {"写真50": groups[stems(case.rest)[0]], "写真51": "人90"}
    result = added(case, new, options={"groups": named})
    assert result["added"] == 3 and result["unused_columns"] == []
    assert result["evaluation"]["options"]["groups"] == {
        **case.evaluation["options"]["groups"], **named
    }
    result = added(case, new, "keys", options={"groups": named},
                   key_columns="group")
    assert result["left_out"] == {**NONE, "grouped": 1, "undecided": 1}
    assert result["notes"] == [
        told_shared(1, "写真51", "写真03"),
        told("keys", 1, "images/写真52.png のまとまりが空")
    ]
    with pytest.raises(ValueError, match="まとまり.*が、足すデータにありま"):
        added(case, new, "lost")
    with pytest.raises(ValueError, match="表す列 \\(person\\) がありません"):
        added(case, new, "lost", key_columns=["person"])
    with pytest.raises(ValueError, match="列 \\(group\\) が、足すデータに"):
        added(case, new, "lost", key_columns=["group"])
    with pytest.raises(ModelDataError, match=(
        "列 \\(group\\) が、学習に渡したデータ \\(写真_rest\\) に"
    )):
        added(case, new, "lost", options={"groups": named},
              key_columns=["group"], models=[{**case.models[0],
                                              "options": {}}])

    # 今の評価にまとまりが無ければ使わない
    case.evaluation["options"] = {}
    result = added(case, new, "plain", options={"groups": named})
    assert result["unused_columns"] == ["group"]
    assert result["evaluation"]["options"] == {}


def test_pairs_that_cannot_be_measured(tmp_path: Path) -> None:
    """
    領域の無い画像と読めない画像を理由ごとに数え, 値か大きさの合わない領域は断る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    new = write_scenes(tmp_path / "new", 4, start=50)
    write_pair(new, "領域なし", BOX, None, number=60, mask="")
    write_pair(new, "背景だけ", BOX, None, number=61)
    write_pair(new, "画像なし", BOX, BOX, number=62)
    (new / "images/画像なし.png").unlink()
    (new / "images/写真50.png").write_bytes(b"broken")

    # 残りの側にある, 読めない画像と, 値の違う領域
    rest = Path(case.rest["path"])
    for root, name in ((new, "また"), (rest, "壊れた")):
        write_pair(root, name, BOX, BOX)
        (root / f"images/{name}.png").write_bytes(b"known")
    write_pair(rest, "あとから", BOX, BOX, value=2, number=63)
    write_pair(new, "写真52", BOX, (1, 1, 6, 6), value=2, number=64)
    result = added(case, new)
    assert result["left_out"] == {**NONE, "rest": 1, "unlabeled": 1,
                                  "failed": 1}
    assert result["notes"] == [
        told_shared(2, "写真51", "写真03"),
        told("unread", 1, "images/写真50.png"),
        add_pair_items.UNPAIRED.format(1, "masks/画像なし.png")
    ]
    assert new_stems(case, result) == {"写真51", "写真52", "写真53",
                                       "背景だけ"}

    # 1 の代わりに 255 で書いた領域
    write_pair(new, "写真51", BOX, BOX, value=1, number=51)
    truth = np.array(Image.open(new / "masks/写真51.png"))
    Image.fromarray(truth * 255).save(new / "masks/写真51.png")
    with pytest.raises(ValueError, match="無い領域の値 \\(255\\) が、足す"):
        added(case, new, "values")
    Image.fromarray(truth[:4]).save(new / "masks/写真51.png")
    with pytest.raises(ValueError, match=(
        "^足すデータの画像と領域を読めません。.*写真51.png.*大きさが違います"
    )):
        added(case, new, "sizes")


def test_model_whose_data_fails(tmp_path: Path) -> None:
    """
    学習に渡した画像と領域を読めなければ, 何番目のモデルのデータかが分かり, 今の
    評価と足すデータなら, どちらかを文に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    new = write_scenes(tmp_path / "new", 2, start=50)
    good = case.models[0]
    broken = {**good, "path": tmp_path / "別の組"}
    shutil.copytree(good["path"], broken["path"])
    mask = next((broken["path"] / "masks").iterdir())
    words = {"大きさが違います": lambda: Image.new("L", (3, 3)).save(mask),
             "が同じ画像と領域がありません": lambda: [
                 place.rename(place.with_stem(f"{place.stem}_x"))
                 for place in list((broken["path"] / "masks").iterdir())
             ],
             "フォルダが分かりません": lambda: shutil.rmtree(
                 broken["path"] / "masks"
             )}
    for word, spoil in words.items():
        spoil()
        for models in ([good, broken], [broken, good]):
            with pytest.raises(ModelDataError, match=(
                "^学習に渡したデータ \\(別の組\\) の画像と領域を読めません。"
                f".*{word}"
            )) as caught:
                added(case, new, models=models)
            assert models[caught.value.position] is broken

    # 1 つのモデルのことではない失敗
    with pytest.raises(ValueError, match="^足すデータの画像と領域を") as caught:
        added(case, broken["path"])
    assert not isinstance(caught.value, ModelDataError)
    side = {**case.evaluation, "path": str(broken["path"])}
    case.evaluation = side
    with pytest.raises(ValueError, match="^今の評価の画像と領域を") as caught:
        added(case, new)
    assert not isinstance(caught.value, ModelDataError)


def without_record(case: Case) -> None:
    """
    学習に使った画像の記録を消す関数

    Parameters
    ----------
    case: Case
        取り分けた結果とモデル

    Returns
    ----------
    None
    """
    (case.models[0]["bundle"] / "dataset" / LEARNED_FILE).unlink()


def without_image(case: Case) -> None:
    """
    学習に渡したデータの画像を 1 枚消す関数

    Parameters
    ----------
    case: Case
        取り分けた結果とモデル

    Returns
    ----------
    None
    """
    next(Path(case.rest["path"]).glob("images/*.png")).unlink()


def with_learned(case: Case) -> None:
    """
    今の評価を, 学習に使った画像のフォルダにする関数

    Parameters
    ----------
    case: Case
        取り分けた結果とモデル

    Returns
    ----------
    None
    """
    case.evaluation["path"] = case.rest["path"]


@pytest.mark.parametrize("change, reason", [
    (without_record, "作り直すと、記録が残ります"),
    (without_image, "学習のときから変わっています"),
    (with_learned, "で学習したモデルが学習に使った件があります"),
])
def test_reasons_not_to_add(
    tmp_path: Path, change: Callable[[Case], None], reason: str
) -> None:
    """
    学習に使っていないと言い切れなければ, 書かずに理由を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: Callable[[Case], None]
        取り分けた後の変え方
    reason: str
        理由の文の一部

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    new = write_scenes(tmp_path / "new", 2, start=50)
    change(case)
    result = added(case, new)
    assert reason in result["reason"] and result["reason_model"] == 0
    assert "学習に渡したデータ (写真_rest) " in result["reason"]


def test_names_and_kinds(tmp_path: Path) -> None:
    """
    領域の名前の終わりと同じ名前の画像と, 評価で測れないモデルと, 種類の違う
    モデルの組み合わせを断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, mask="{}_mask.png", mask_suffix="_mask")
    new = write_scenes(tmp_path / "new", 2, start=50, mask="{}_mask.png")
    write_pair(new, "写真_mask", BOX, BOX, number=60, mask="{}_mask.png")
    assert "写真_mask の終わりが" in added(case, new)["reason"]

    # 点群を予測するモデルと, 画像の領域のモデル
    clouds = write_shape_captures(tmp_path / "clouds", count=4, seed=0,
                                  points=80, views=2)
    export_capture_clouds(clouds["captures"], clouds["clouds"],
                          tmp_path / "points")
    spec = cloud_spec(8)
    torch.save(build_model(spec, seed=0).state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "points",
                tmp_path / "w.pt",
                items={"options": {"points": 64, "target_points": 16}})
    other = {"bundle": tmp_path / "bundle", "path": tmp_path / "clouds"}
    result = added(case, new, models=[other])
    assert "まだ評価で測れません" in result["reason"]
    assert result["reason_model"] == 0 and result["reason"].startswith(
        "学習に渡したデータ (clouds) で学習した推論パッケージは"
    )

    # 画像を分類するモデルと, 画像の領域のモデル
    write_folder(tmp_path / "分類", "classes")
    other = {"bundle": trained(tmp_path, "second", tmp_path / "分類",
                               recipe_of("classes"), steps=1),
             "path": tmp_path / "分類"}
    with pytest.raises(ValueError, match="測れるモデルだけを選んで"):
        added(case, new, models=[*case.models, other])


def test_places_to_read_and_write(tmp_path: Path) -> None:
    """
    images の場所を渡しても足せ, 渡したフォルダの中には書かないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    new = write_scenes(tmp_path / "new", 2, start=50)
    (new / "masks").rename(tmp_path / "領域")
    given = {"masks": str(tmp_path / "領域")}
    for place in (tmp_path / "領域", new / "images", case.rest["path"]):
        with pytest.raises(ValueError, match="中には書き出せません"):
            added(case, new, str(Path(place) / "more"), options=given)
    side = case.evaluation
    images = str(Path(side["path"]) / "images")
    result = add_evaluation_items(images, new / "images", tmp_path / "more",
                                  case.models, side["options"], given)
    assert result["added"] == 2
    assert Path(result["evaluation"]["path"]).name == "写真_evaluation_added"


def test_failures_leave_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中で書けなくなるか, 書いた中身が違うか, 組が欠ければ, 書きかけを残さない
    ことを確かめる関数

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
    case = prepared(tmp_path)
    new = write_scenes(tmp_path / "new", 2, start=50)
    count = 2 * (len(stems(case.evaluation)) + 2)
    copyfile, copied = shutil.copyfile, []

    def refuse(*given: Any) -> None:
        raise OSError(errno.EXDEV, "別のディスクです")

    def full(start: Path, place: Path) -> None:
        copied.append(place)
        if len(copied) == count:
            raise OSError(errno.ENOSPC, "空きがありません")
        copyfile(start, place)

    monkeypatch.setattr(os, "link", refuse)
    monkeypatch.setattr(shutil, "copyfile", full)
    with pytest.raises(OSError, match="空きがありません"):
        added(case, new)
    assert not list(tmp_path.glob("*more*"))

    # 前からある件と足した件の, 片方だけの中身が違う場合
    for number in (1, count):
        copied.clear()

        def spoiled(start: Path, place: Path) -> None:
            copied.append(place)
            extra = b"x" if len(copied) == number else b""
            Path(place).write_bytes(Path(start).read_bytes() + extra)

        monkeypatch.setattr(shutil, "copyfile", spoiled)
        assert "違う組として読まれる" in added(case, new)["reason"]
    monkeypatch.setattr(shutil, "copyfile", copyfile)

    # 足す件を置き忘れるか, 画像の名前が違うか, 領域が 2 つある場合
    place_pair = add_pair_items.place_pair

    def renamed(pairs: Any, target: Path, index: int, suffix: str) -> None:
        place_pair(pairs, target, index, suffix)
        image = target / "images" / pairs.rows.frame["path"].iloc[index]
        image.rename(image.with_suffix(".bmp"))

    def doubled(pairs: Any, target: Path, index: int, suffix: str) -> None:
        place_pair(pairs, target, index, suffix)
        mask = target / "masks" / pairs.rows.frame["path"].iloc[index]
        shutil.copy(mask, mask.with_suffix(".bmp"))

    for place in (lambda *given: None, renamed, doubled):
        monkeypatch.setattr(add_pair_items, "place_pair", place)
        assert "違う組として読まれる" in added(case, new)["reason"]
    monkeypatch.undo()
    assert added(case, new)["added"] == 2
