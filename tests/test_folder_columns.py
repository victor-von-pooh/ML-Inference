"""
画像や音声のほかに metadata.csv の列も使うモデルで, 評価に使う件を取り分け, 後から
集めた件を足せることのテスト
"""
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import (
    export_dataset, load_data, load_dataset, model_inputs, textunits
)
from ml_modelcontrol import build_model
from test_folder_sides import (
    SOUND_STEPS, SPLIT, items_in, snapshot, trained, used_files, write_image,
    write_sound
)
from torch import nn, optim

from ml_inference import (
    ModelDataError, add_evaluation_items, add_folder_items, add_item_columns,
    add_item_reasons, add_rules, folder_sides, load_bundle, make_bundle,
    measure_bundle, predict, set_aside_rows
)

# 画像の読み書き (任意の依存. 無い環境では飛ばす)
Image = pytest.importorskip("PIL.Image")

# 正解の列, 数の列, 文の列, 人の列
ANSWER, PITCH, WORDS, PERSON = "話し方", "声の高さ", "説明", "人"

# 数の列と文の列の入力データ
NUMBER = {"name": "pitch", "kind": "table", "columns": [PITCH]}
TEXT = {"name": "words", "kind": "text", "column": WORDS,
        "item_steps": [{"op": "vocabulary", "length": 4}]}

# 数の列にかける前処理
STANDARD = [{"op": "cast", "columns": [PITCH], "to": "float"},
            {"op": "standardize", "columns": [PITCH]}]
FILLED = [STANDARD[0], {"op": "impute", "columns": [PITCH],
                        "strategy": "mean"}, STANDARD[1]]

# 入力データの組ごとの, 音声か, 足す入力データ
CASES = {"sound_number": (True, [NUMBER]), "image_number": (False, [NUMBER]),
         "image_text": (False, [TEXT]),
         "image_both": (False, [NUMBER, TEXT])}

# 学習に値の空の件が入る形ごとの, 空にする列, 数の列の前処理, 後から足す空の件の
# 理由 (足せる形なら空の文字)
BLANKS = {
    "words": (WORDS, [], "columns"), "tokenizer": (WORDS, [], "columns"),
    "filled": (PITCH, FILLED, ""), "unfilled": (PITCH, STANDARD, "dropped")
}


@dataclass
class Case:
    # 作業のディレクトリと, 問題の元のフォルダ
    root: Path
    source: Path
    # 音声か
    sound: bool
    # 推論パッケージと, その学習に渡したフォルダ
    models: list[dict]
    # set_aside_rows の evaluation
    evaluation: dict


def write_items(
    root: Path, sound: bool, count: int = 20, start: int = 0,
    encoding: str = "utf-8", **columns: Any
) -> pd.DataFrame:
    """
    画像か音声と, 件ごとの列を書いた metadata.csv のフォルダを書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    sound: bool
        音声か (偽なら画像)
    count: int = 20
        正解ごとの件の数
    start: int = 0
        件の番号の始まり (名前と中身が変わる)
    encoding: str = "utf-8"
        表の文字コード
    **columns: Any
        変える列の値 (件の順の並びか, 1 つの値)

    Returns
    ----------
    table: pd.DataFrame
        書いた表 (値は全て文字)
    """
    write, end = (write_sound, "wav") if sound else (write_image, "png")
    rows = []
    for number in range(start, start + count):
        for light, answer in ((True, "質問"), (False, "平叙")):
            place = f"files/{answer}{number:03}.{end}"
            write(root / place, light, number)
            # 同じ数でも書き方の違う値と, 引用符の要る文
            pitch = 100 + 7 * (number % 9) + 40 * light + number / 8
            rows.append({
                "file_name": place, ANSWER: answer,
                PITCH: f"{pitch:07.3f}" if number % 2 else f"{pitch:.4f}0",
                WORDS: f'{"上がる, 声" if light else "下がる 声"} "{number}"',
                PERSON: f"人{number // 2}"
            })
    table = pd.DataFrame(rows).assign(**columns)
    table.to_csv(root / "metadata.csv", index=False, encoding=encoding)

    return table


def joined_spec(dataset: Path) -> dict:
    """
    入力データをつないで 2 つのクラスを答えるモデルの定義を返す関数

    Parameters
    ----------
    dataset: Path
        書き出したデータセット

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義
    """
    inputs: dict = {}
    nodes: dict = {}
    ends, width = [], 0
    for item in model_inputs(dataset)["inputs"]:
        name, shape = item["name"], [2, *item["shape"][1:]]
        inputs[name] = {"shape": shape, "dtype": item["dtype"]}
        size = int(np.prod(shape[1:]))
        source = name
        if item["dtype"] == "int64":
            source = f"{name}_values"
            nodes[source] = {"unit": "nn.Embedding", "inputs": name,
                             "params": {"num_embeddings": 128,
                                        "embedding_dim": 2}}
            size *= 2
        nodes[f"{name}_flat"] = {"unit": "nn.Flatten", "inputs": source}
        ends.append(f"{name}_flat")
        width += size
    nodes["join"] = {"unit": "op.Concat", "params": {"dim": 1},
                     "inputs": {"xs": ends}}
    nodes["head"] = {"unit": "nn.Linear", "inputs": "join",
                     "params": {"in_features": width, "out_features": 2}}
    spec = {"format_version": 1, "name": "voices", "inputs": inputs,
            "nodes": nodes, "outputs": {"logits": "head"}}

    return spec


def fitted(
    root: Path, name: str, source: Path, materials: Sequence[dict],
    steps: Optional[list] = None, updates: int = 2, **changes: Any
) -> Path:
    """
    フォルダと列でモデルを学習し, 推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        推論パッケージの名前
    source: Path
        学習のデータのフォルダ
    materials: Sequence[dict]
        足す入力データ (空なら, 列を使わないモデル)
    steps: Optional[list] = None
        表の列にかける前処理 (省くと, 数の列を使うときだけ標準化する)
    updates: int = 2
        重みを更新する回数
    **changes: Any
        レシピの変える項目

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    if steps is None:
        steps = STANDARD if NUMBER in materials else []
    data = load_data(source)
    recipe = {
        "format_version": 1, "task": "classification", "target": ANSWER,
        "split": SPLIT, "steps": steps, "item_steps": (
            SOUND_STEPS if data.kind == "audio" else [{"op": "normalize"}]
        ), **({"materials": list(materials)} if materials else {}), **changes
    }
    if not materials:
        return trained(root, name, source, recipe, steps=updates)
    place = root / f"{name}_dataset"
    export_dataset(data, recipe, place)
    dataset, spec = load_dataset(place), joined_spec(place)
    x, y = dataset.tensors("train")

    # 学習済みのモデルの tokenizer の文は, 1 つの入力データを 2 つの入力に分ける
    plan = model_inputs(place)["inputs"]
    parts = dict(zip(dict.fromkeys(item["material"] for item in plan), x))
    given = {
        item["name"]: parts[item["material"]] if item.get("row") is None
        else parts[item["material"]][:, item["row"]] for item in plan
    }
    model = build_model(spec, seed=0)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    for _ in range(updates):
        optimizer.zero_grad()
        nn.CrossEntropyLoss()(model(**given), y).backward()
        optimizer.step()
    torch.save(model.state_dict(), root / f"{name}.pt")
    make_bundle(root / name, spec, place, root / f"{name}.pt")

    return root / name


def prepared(
    root: Path, case: str = "sound_number", following: bool = False,
    steps: Optional[list] = None, updates: int = 2, **columns: Any
) -> Case:
    """
    フォルダを書いてモデルを学習し, 評価を取り分ける関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    case: str = "sound_number"
        CASES の名前
    following: bool = False
        残りで, 列を使わない 2 つ目のモデルも学習するか
    steps: Optional[list] = None
        表の列にかける前処理
    updates: int = 2
        重みを更新する回数
    **columns: Any
        write_items の encoding と, 変える列の値

    Returns
    ----------
    found: Case
        取り分けた結果とモデル
    """
    sound, materials = CASES[case]
    write_items(root / "声", sound, **columns)
    bundle = fitted(root, "first", root / "声", materials, steps, updates)
    result = set_aside_rows(bundle, root / "声", root / "aside")
    assert result["reason"] is None and result["excluded"] == 0
    rest = result["rest"]["path"]
    models = [{"bundle": bundle, "path": rest}]
    if following:
        models.append({"bundle": fitted(root, "second", Path(rest), [],
                                        updates=updates), "path": rest})
    found = Case(root, root / "声", sound, models, result["evaluation"])

    return found


def added(case: Case, path: Path, name: str = "more", **given: Any) -> dict:
    """
    件を足し, 渡したフォルダが変わらず, 数の合計が合うことを確かめる関数

    Parameters
    ----------
    case: Case
        取り分けた結果とモデル
    path: Path
        足すデータ
    name: str = "more"
        書くディレクトリの名前
    **given: Any
        add_evaluation_items に渡すほかの引数

    Returns
    ----------
    result: dict
        add_evaluation_items の結果
    """
    before = snapshot(case.root)
    del before[str(case.root)]
    result = add_evaluation_items(
        case.evaluation["path"], path, case.root / name,
        **{"models": case.models,
           "evaluation_options": case.evaluation["options"], **given}
    )
    after = snapshot(case.root)
    assert {place: after[place] for place in before} == before
    if result["evaluation"] is None:
        assert result["reason"].endswith("。") and not result["added"]
        assert after.keys() == {*before, str(case.root)}
    else:
        assert result["given"] == result["added"] + sum(
            result["left_out"].values()
        )

    return result


def table_of(folder: Any) -> dict[str, dict]:
    """
    フォルダの metadata.csv に書いてある文字を, 件ごとに返す関数

    Parameters
    ----------
    folder: Any
        フォルダ

    Returns
    ----------
    rows: dict[str, dict]
        件の場所から, 列の名前と文字
    """
    table = pd.read_csv(Path(folder) / "metadata.csv", dtype=str,
                        keep_default_na=False)
    rows = {row["file_name"]: row for row in table.to_dict("records")}
    assert len(rows) == len(table)

    return rows


def answers(bundle: Path, folder: Any) -> pd.DataFrame:
    """
    フォルダの件ごとの, 予測の値を返す関数

    Parameters
    ----------
    bundle: Path
        推論パッケージ
    folder: Any
        フォルダ

    Returns
    ----------
    values: pd.DataFrame
        場所を行の名前にした, クラスごとの確率
    """
    result = predict(bundle, folder)
    assert set(result["status"]) == {"ok"}
    values = result.set_index("path").filter(like="p:")
    assert values.shape[1] == 2

    return values


def check_answers(bundle: Path, before: Any, after: Any, names: set) -> None:
    """
    2 つのフォルダで, 同じ件の予測の値が同じことを確かめる関数

    Parameters
    ----------
    bundle: Path
        推論パッケージ
    before: Any
        前のフォルダ
    after: Any
        後のフォルダ
    names: set
        件の場所

    Returns
    ----------
    None
    """
    old, new = (answers(bundle, folder).loc[sorted(names)]
                for folder in (before, after))
    assert len(old) == len(names) and old.nunique().min() > 1

    # 1 度に渡す件が変わると, 足す順で最後の桁が変わる
    np.testing.assert_allclose(new, old, rtol=1e-4)


@pytest.mark.parametrize("case", CASES)
def test_columns_follow_items_through_the_research(
    tmp_path: Path, case: str
) -> None:
    """
    取り分け, 学習, 測る, 足す, 測り直すを続けて, 件と列の値の組と, 前からある件の
    予測の値が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        入力データの組

    Returns
    ----------
    None
    """
    found = prepared(tmp_path, case, following=True, updates=40,
                     encoding="cp932")
    written = {row["file_name"]: row for row in pd.read_csv(
        found.source / "metadata.csv", dtype=str, encoding="cp932"
    ).to_dict("records")}
    first, second = (model["bundle"] for model in found.models)
    held, rest = found.evaluation["path"], found.models[0]["path"]

    # 2 つに分けた後も, 件と列の値は, 書いてある文字のまま
    old, kept = table_of(held), table_of(rest)
    assert {**old, **kept} == written and len(old) == 12 and len(kept) == 28
    assert old.keys() == items_in(held).keys()
    assert kept.keys() == items_in(rest).keys()
    assert not set(items_in(held).values()) & used_files(
        tmp_path, "first", found.source
    )
    check_answers(first, found.source, held, {*old})
    check_answers(first, found.source, rest, {*kept})

    # 列を使うモデルと使わないモデルを, 同じ件と同じデータの印で測れる
    before = [measure_bundle(bundle, held, "accuracy", id_column="path")
              for bundle in (first, second)]
    assert before[0]["data_version"] == before[1]["data_version"]
    for result in before:
        assert {item["id"] for item in result["items"]} == old.keys()
        assert result["learned_checked"]

    # 前の件も全て入った, 新しい件のフォルダ
    fresh = write_items(tmp_path / "新しい声", found.sound, count=26)
    result = added(found, tmp_path / "新しい声")
    longer = result["evaluation"]["path"]
    assert result["added"] == 12 and result["reason"] is None
    assert result["left_out"] == {
        **dict.fromkeys(add_rules.LEFT_OUT, 0), "learned": 28, "repeated": 12
    }
    more = table_of(longer)
    texts = {row["file_name"]: row for row in fresh.to_dict("records")}
    new = more.keys() - old.keys()
    assert {name: more[name] for name in old} == old and len(new) == 12
    assert {name: more[name] for name in new} == {
        name: texts[name] for name in new
    }
    assert min(new) >= "files/平叙020"
    check_answers(first, held, longer, {*old})
    check_answers(first, tmp_path / "新しい声", longer, new)
    after = [measure_bundle(bundle, longer, "accuracy", id_column="path")
             for bundle in (first, second)]
    for result, past in zip(after, before):
        values = {item["id"]: item["values"] for item in result["items"]}
        assert values.keys() == more.keys()
        assert {name: values[name] for name in old} == {
            item["id"]: item["values"] for item in past["items"]
        }
        assert result["left_out"]["learned"] == 0


def test_same_content_with_other_values_stays_on_one_side(
    tmp_path: Path
) -> None:
    """
    中身が同じで列の値だけが違うか空の件は, 学習に使った件と同じ側に入り, 後から
    も足されないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "声"
    table = write_items(source, True)
    bundle = fitted(tmp_path, "first", source, [NUMBER])
    frames = load_dataset(tmp_path / "first_dataset").frames
    learned, held = frames["train"]["path"][0], frames["test"]["path"][0]
    rows = table.set_index("file_name")

    def twin(folder: Path, place: str, name: str, pitch: str) -> dict:
        (folder / "files").mkdir(parents=True, exist_ok=True)
        shutil.copy(source / place, folder / f"files/{name}.wav")
        return {**rows.loc[place], "file_name": f"files/{name}.wav",
                PITCH: pitch}

    # 学習の後に入った, 値だけが違う件と, 値が空の件. z は中身も新しいが, 予測
    # できないので測れない
    more = [twin(source, learned, "a", "333"), twin(source, learned, "b", ""),
            twin(source, held, "c", "333"), twin(source, held, "d", "")]
    write_sound(source / "files/z.wav", True, 99)
    more.append({**more[0], "file_name": "files/z.wav", PITCH: ""})
    pd.concat([table, pd.DataFrame(more)]).to_csv(
        source / "metadata.csv", index=False
    )
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    old = table_of(result["evaluation"]["path"])
    kept = table_of(result["rest"]["path"])
    assert {"files/a.wav", "files/b.wav", learned} <= kept.keys()
    assert "files/z.wav" in kept
    assert {"files/c.wav", "files/d.wav", held} <= old.keys()
    assert old["files/c.wav"][PITCH] == "333"
    assert old["files/d.wav"][PITCH] == ""
    contents = [set(items_in(result[side]["path"]).values())
                for side in ("evaluation", "rest")]
    assert not contents[0] & contents[1]

    # 後から集めたデータでも, 列の値では見分けない
    models = [{"bundle": bundle, "path": result["rest"]["path"]}]
    case = Case(tmp_path, source, True, models, result["evaluation"])
    write_items(tmp_path / "new", True, count=4, start=50)
    fresh = pd.read_csv(tmp_path / "new/metadata.csv", dtype=str)
    more = [twin(tmp_path / "new", learned, "e", "444"),
            twin(tmp_path / "new", learned, "f", ""),
            twin(tmp_path / "new", held, "g", "444"),
            twin(tmp_path / "new", held, "h", "")]
    pd.concat([fresh, pd.DataFrame(more)]).to_csv(
        tmp_path / "new/metadata.csv", index=False
    )
    result = added(case, tmp_path / "new")
    assert result["added"] == 8 and result["left_out"] == {
        **dict.fromkeys(add_rules.LEFT_OUT, 0), "learned": 2, "repeated": 2
    }


def test_selection_is_checked_by_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    選び方を間違えて, 学習に使った件と中身が同じで列の値だけが違う件が評価に入れ
    ば, 取り分けたことにしないのを確かめる関数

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
    source = tmp_path / "声"
    table = write_items(source, True)
    bundle = fitted(tmp_path, "first", source, [NUMBER])
    learned = load_dataset(tmp_path / "first_dataset").frames["train"]
    shutil.copy(source / learned["path"][0], source / "files/a.wav")
    twin = {**table.iloc[0], "file_name": "files/a.wav", PITCH: "333"}
    pd.concat([table, pd.DataFrame([twin])]).to_csv(
        source / "metadata.csv", index=False
    )
    place = load_data(source).frame["path"].tolist().index("files/a.wav")
    monkeypatch.setattr(folder_sides, "picked_places", lambda *given: {
        "evaluation": np.array([place]),
        "rest": np.delete(np.arange(41), place)
    })
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert "学習に使った件が混ざりうる" in result["reason"]


def test_written_values_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書いた表の列の値が別の件のものになれば, 取り分けたことにも足したことにもしな
    いのを確かめる関数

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
    monkeypatch.setattr(folder_sides, "check_values", lambda *given: None)
    monkeypatch.setattr(add_folder_items, "check_values", lambda *given: None)
    write = pd.DataFrame.to_csv

    def shifted(table: pd.DataFrame, *given: Any, **options: Any) -> Any:
        moved = table.assign(**{PITCH: np.roll(table[PITCH], 1)})
        return write(moved, *given, **options)

    write_items(tmp_path / "new", True, count=6, start=50)
    monkeypatch.setattr(pd.DataFrame, "to_csv", shifted)
    result = set_aside_rows(case.models[0]["bundle"], case.source,
                            tmp_path / "again")
    assert result["reason"] == folder_sides.CHANGED
    result = added(case, tmp_path / "new")
    assert result["reason"] == add_folder_items.MOVED


@pytest.mark.parametrize("steps", [STANDARD, FILLED])
def test_unusable_values_are_told_by_column(
    tmp_path: Path, steps: list
) -> None:
    """
    列の値が空か, 数の列に数でない値がある件は, 空を平均で埋めるモデルでも足さず,
    列ごとの数を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: list
        表の列にかける前処理

    Returns
    ----------
    None
    """
    # 列を使わないモデルと比べても, 足す件は同じ
    case = prepared(tmp_path, "image_both", True, steps)
    new = tmp_path / "new"
    table = write_items(new, False, count=10, start=50)
    table.loc[:4, PITCH] = ["", "220Hz", "不明", " ", "inf"]
    table.loc[[0, 5], WORDS] = ""
    table.to_csv(new / "metadata.csv", index=False)
    result = added(case, new)
    assert result["added"] == 14 and result["left_out"] == {
        **dict.fromkeys(add_rules.LEFT_OUT, 0), "failed": 6
    }
    cause = add_item_reasons.CAUSES["columns"]
    places = load_data(new).frame["path"]
    bad = {*table["file_name"][:6]}
    first = next(place for place in places if place in bad)
    row = table.set_index("file_name").loc[first]
    value = f"が「{row[PITCH]}」" if row[PITCH].strip() else "が空"
    example = f"{first} の列 {PITCH} {value}"
    assert result["notes"] == [
        cause.note.format(6, example)
        + f"列ごとの数は、「{PITCH}」が空の件が 2 件、「{PITCH}」が数でない件が"
        f" 3 件、「{WORDS}」が空の件が 2 件です。" + cause.advice
    ]
    held = table_of(result["evaluation"]["path"])
    assert not held.keys() & bad

    # 半分より多いと足さず, 理由にも列ごとの数を書く
    table[PITCH] = ["高い"] * 11 + ["220"] * 9
    table[WORDS] = "声"
    table.to_csv(new / "metadata.csv", index=False)
    result = added(case, new, "most")
    assert f"件が 11 件です。列ごとの数は、「{PITCH}」が数でない件が 11 件です。" in (
        result["reason"]
    )
    assert result["reason"].startswith(add_item_reasons.BIASED)
    assert result["reason"].endswith(cause.advice)


def test_values_like_the_learned_ones_are_added(tmp_path: Path) -> None:
    """
    学習した値にも空があるモデルには, 値が空の件も足し, 前処理で除かれる件は, その
    理由を伝えて外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = [f"{100 + number}" if number % 3 else "" for number in range(40)]
    ranged = [*FILLED[:2], {"op": "filter_rows", "column": PITCH,
                            "compare": "<", "value": 1000}, FILLED[2]]
    case = prepared(tmp_path, steps=ranged, **{PITCH: values})
    pitch = ["", "120", "5000", *["130"] * 9]
    write_items(tmp_path / "new", True, count=6, start=50, **{PITCH: pitch})
    result = added(case, tmp_path / "new")
    assert result["added"] == 11 and result["left_out"]["failed"] == 1
    cause = add_item_reasons.CAUSES["dropped"]
    [note] = result["notes"]
    start, end = cause.note.format(1, "|").split("|")
    assert note.startswith(f"{start}files/質問051.wav。理由は「")
    assert note.endswith(f"」{end}{cause.advice}") and "。」" not in note


def test_numbers_as_kinds_and_dates(tmp_path: Path) -> None:
    """
    知らない種類としてそのまま予測できてしまう値も, 学習した値の全てが数か日付なら,
    数や日付でないと分かることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    kinds = [{"op": "one_hot", "columns": [PITCH]}]
    codes = [str(number % 3) for number in range(40)]
    case = prepared(tmp_path, steps=kinds, **{PITCH: codes})
    pitch = ["不明", "7", *["1"] * 10]
    write_items(tmp_path / "new", True, count=6, start=50, **{PITCH: pitch})
    assert set(predict(case.models[0]["bundle"],
                       tmp_path / "new")["status"]) == {"ok"}
    result = added(case, tmp_path / "new")
    assert result["added"] == 11 and result["left_out"]["failed"] == 1
    assert f"「{PITCH}」が数でない件が 1 件です" in result["notes"][0]

    known = pd.Series(["2026-01-05", "2026-02-14", None, "2026-03-01"])
    fresh = pd.Series(["2026-04-01", "来週", None])
    found = add_item_columns.value_faults(known, fresh)
    assert {name: items.tolist() for name, items in found.items()} == {
        "日付でない": [False, True, False]
    }
    found = add_item_columns.value_faults(pd.Series(["晴れ", "雨"]), fresh)
    assert {name: items.tolist() for name, items in found.items()} == {
        "空の": [False, False, True]
    }
    found = add_item_columns.value_faults(pd.Series([None, ""]), fresh)
    assert found == {}
    found = add_item_columns.value_faults(pd.Series(["雨", ""]), fresh, True)
    assert found["空の"].tolist() == [False, False, True]


def test_lacking_columns_and_changed_values(tmp_path: Path) -> None:
    """
    列か表が無いデータは, 列の名前と件の数を伝えて足さず, 学習の後に列の値を書き換
    えたデータからは取り分けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    new = tmp_path / "new"
    table = write_items(new, True, count=3, start=50)
    table.drop(columns=PITCH).to_csv(new / "metadata.csv", index=False)
    wanted = f"^足すデータの 6 件の全てに、.*列 \\({PITCH}\\) の値がありません"
    with pytest.raises(ValueError, match=wanted):
        added(case, new)
    (new / "metadata.csv").unlink()
    with pytest.raises(ValueError, match=wanted):
        added(case, new)
    assert not (tmp_path / "more").exists()

    # 表を読めなかった理由も書く
    data = load_data(new)
    data.source["unread_metadata"] = "表を読めません。"
    with pytest.raises(ValueError, match="がありません。表を読めません。フォル"):
        folder_sides.check_columns(load_bundle(case.models[0]["bundle"]),
                                   data)

    # 学習に渡したデータの表が変わったモデル
    place = Path(case.models[0]["path"]) / "metadata.csv"
    learned = load_dataset(tmp_path / "first_dataset").frames["train"]
    texts = pd.read_csv(place, dtype=str)
    changed = texts.assign(**{PITCH: texts[PITCH].mask(
        texts["file_name"] == learned["path"][0], "999"
    )})
    write_items(new, True, count=3, start=50)
    place.unlink()
    changed.to_csv(place, index=False)
    result = added(case, new)
    assert result["reason_model"] == 0
    assert "が、学習のときから変わっています" in result["reason"]
    place.unlink()
    texts.drop(columns=PITCH).to_csv(place, index=False)
    with pytest.raises(ModelDataError, match=f"\\({PITCH}\\) の値がありません"):
        added(case, new)
    texts.to_csv(place, index=False)
    assert added(case, new)["added"] == 6

    source = case.source / "metadata.csv"
    texts = pd.read_csv(source, dtype=str)
    texts[PITCH] = texts[PITCH].mask(
        texts["file_name"] == learned["path"][0], "999"
    )
    texts.to_csv(source, index=False)
    result = set_aside_rows(case.models[0]["bundle"], case.source,
                            tmp_path / "again")
    assert result["reason"] == folder_sides.EDITED_COLUMNS.format(PITCH)


def test_values_are_kept_as_written(tmp_path: Path) -> None:
    """
    数の書き方, 空の値, NA などの文字, 日本語の文字コードが違っても, 取り分けと追加
    の後に, 書いてある文字も予測に使う値も変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pitch = [["007", "1.50", "1e2", "+3", "0.1234567890123456789", "-0"][
        number % 6
    ] for number in range(40)]
    words = [["NA", "null", "001", "改行\nの声", " 前の空白", "None"][
        number % 6
    ] for number in range(40)]
    given = {PITCH: pitch, WORDS: words, "メモ": ["", " ", "x", "nan"] * 10}
    case = prepared(tmp_path, "image_both", encoding="cp932", **given)
    source = pd.read_csv(case.source / "metadata.csv", dtype=str,
                         encoding="cp932", keep_default_na=False)
    rows = {row["file_name"]: row for row in source.to_dict("records")}
    held, rest = (table_of(place) for place in (
        case.evaluation["path"], case.models[0]["path"]
    ))
    assert {**held, **rest} == rows

    # 文字コードと区切りの前後の並びが違う, 足すデータ
    new = tmp_path / "new"
    table = write_items(new, False, count=20, start=50, **given)
    table[[*table.columns[::-1]]].to_csv(new / "metadata.csv", index=False,
                                         encoding="utf-8-sig")
    result = added(case, new)
    longer = table_of(result["evaluation"]["path"])
    assert result["added"] == 40 and result["notes"] == []
    assert longer == {**held, **{
        row["file_name"]: row for row in table.to_dict("records")
    }}
    check_answers(case.models[0]["bundle"], case.source,
                  result["evaluation"]["path"], {*held})


def test_labels_in_the_same_table(tmp_path: Path) -> None:
    """
    metadata.csv がラベルの表でもあり, ファイルの名前だけで画像を指しても, 列の値と
    変えた後のクラスの名前が件と一緒に分かれることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source, new = tmp_path / "絵", tmp_path / "new"
    for folder, start in ((source, 0), (new, 50)):
        table = write_items(folder, False, start=start)
        table["file_name"] = table["file_name"].str.removeprefix("files/")
        table["label"] = table.pop(ANSWER).map({"質問": "Ask", "平叙": "Tell"})
        table["width"] = "狭い"
        table.to_csv(folder / "metadata.csv", index=False)
    renamed = {"op": "normalize_text", "columns": ["label"],
               "lowercase": True}
    bundle = fitted(tmp_path, "first", source, [NUMBER], [renamed, *STANDARD],
                    target="label")
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["reason"] is None
    held = table_of(result["evaluation"]["path"])
    assert len(held) == 12
    assert {row["label"] for row in held.values()} == {"ask", "tell"}
    rest = table_of(result["rest"]["path"])
    assert {row["label"] for row in rest.values()} == {"Ask", "Tell"}
    case = Case(tmp_path, source, False,
                [{"bundle": bundle, "path": result["rest"]["path"]}],
                result["evaluation"])
    result = added(case, new)
    longer = table_of(result["evaluation"]["path"])
    assert result["added"] == 40 and len(longer) == 52
    assert {row["label"] for row in longer.values()} == {"ask", "tell"}
    assert {row["width"] for row in longer.values()} == {"狭い"}
    measured = measure_bundle(bundle, result["evaluation"]["path"],
                              "accuracy", id_column="path")
    assert len(measured["items"]) == 52 and not measured["unknown_classes"]


def test_links_are_not_blamed_on_columns(tmp_path: Path) -> None:
    """
    フォルダの外を指すリンクで, 列の値も空の件は, リンクの件として数えることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    write_items(tmp_path / "apart", True, count=1, start=90)
    new = tmp_path / "new"
    table = write_items(new, True, count=4, start=50)
    (new / "files/x.wav").symlink_to(tmp_path / "apart/files/質問090.wav")
    more = {**table.iloc[0], "file_name": "files/x.wav", PITCH: ""}
    pd.concat([table, pd.DataFrame([more])]).to_csv(new / "metadata.csv",
                                                    index=False)
    result = added(case, new)
    assert result["added"] == 8 and result["left_out"]["failed"] == 1
    [note] = result["notes"]
    assert "リンク" in note and "列ごとの数" not in note

    # 外も読む設定なら, 値だけが空の件
    result = added(case, new, "linked", options={"follow_links": True})
    assert result["added"] == 8 and result["left_out"]["failed"] == 1
    [note] = result["notes"]
    assert "リンク" not in note and f"「{PITCH}」が空の件が 1 件" in note


def test_other_forms_are_refused(tmp_path: Path) -> None:
    """
    別のファイルか読み込みが作る列も使うモデル, 時間の順で分けたモデル, 前後の件を
    使うモデルは, 取り分けも追加も断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    write_items(tmp_path / "new", True, count=3, start=50)
    bundle = case.models[0]["bundle"]

    def refused(change: Any) -> list[str]:
        other = load_bundle(bundle)
        change(other.dataset)
        aside = set_aside_rows(other, case.source, tmp_path / "again")
        more = added(case, tmp_path / "new",
                     models=[{**case.models[0], "bundle": other}])
        assert aside["evaluation"] is None and more["evaluation"] is None
        assert more["reason_model"] == 0
        return [aside["reason"], more["reason"]]

    for kind in ("image", "audio", "array"):
        for text in refused(lambda dataset: dataset.info["materials"].append(
            {"name": "more", "kind": kind, "column": WORDS}
        )):
            assert "1 件に 2 つ以上のファイルを合わせて" in text
    for text in refused(lambda dataset: dataset.info["materials"][1].update(
        columns=[PITCH, "duration"]
    )):
        assert "読み込みが作る列も予測に使います" in text
    for text in refused(lambda dataset: dataset.recipe["split"].update(
        method="time"
    )):
        assert "時間の順で分けて学習し" in text
    for text in refused(lambda dataset: dataset.recipe["steps"].append(
        {"op": "lag", "columns": [PITCH], "lags": [1]}
    )):
        assert "前後の件の値も使って予測します" in text


def test_groups_with_columns(tmp_path: Path) -> None:
    """
    人ごとに分けて学習した, 列も使うモデルで, 同じ人の件が別の側に入らないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "声"
    write_items(source, True)
    bundle = fitted(tmp_path, "first", source, [NUMBER], split={
        **SPLIT, "method": "group", "column": PERSON, "test": 0.4
    })
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held, rest = (table_of(result[side]["path"])
                  for side in ("evaluation", "rest"))
    people = {row[PERSON] for row in rest.values()}
    assert held and not {row[PERSON] for row in held.values()} & people
    case = Case(tmp_path, source, True,
                [{"bundle": bundle, "path": result["rest"]["path"]}],
                result["evaluation"])
    others = [f"人{number}" for number in range(500, 510)]
    write_items(tmp_path / "new", True, count=6, start=50,
                **{PERSON: [min(people)] * 2 + others})
    result = added(case, tmp_path / "new")
    assert result["added"] == 10 and result["left_out"]["grouped"] == 2


def test_column_model_follows_a_plain_one(tmp_path: Path) -> None:
    """
    音声だけのモデルで取り分けた評価で, 残りで学習した列も使うモデルを測り, 後から
    集めた件を足しても, 2 つのモデルを同じ件で比べられることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "声"
    write_items(source, True)
    plain = fitted(tmp_path, "plain", source, [])
    aside = set_aside_rows(plain, source, tmp_path / "aside")
    rest = aside["rest"]["path"]
    pitched = fitted(tmp_path, "pitched", Path(rest), [NUMBER])
    models = [{"bundle": bundle, "path": rest} for bundle in (plain, pitched)]
    case = Case(tmp_path, source, True, models, aside["evaluation"])

    # 高さを測れなかった声は, 音声だけのモデルでも足さない
    new = tmp_path / "new"
    table = write_items(new, True, count=5, start=50)
    table.loc[3, PITCH] = ""
    table.to_csv(new / "metadata.csv", index=False)
    result = added(case, new)
    assert result["added"] == 9 and result["left_out"]["failed"] == 1
    wanted = {*table_of(aside["evaluation"]["path"]),
              *table["file_name"]} - {table["file_name"][3]}
    found = [measure_bundle(bundle, result["evaluation"]["path"], "accuracy",
                            id_column="path") for bundle in (plain, pitched)]
    for measured in found:
        assert {item["id"] for item in measured["items"]} == wanted
        assert measured["left_out"] == {"failed": 0, "unlabeled": 0,
                                        "learned": 0}
    assert found[0]["data_version"] == found[1]["data_version"]

    # 音声だけのモデルと比べないなら, 列の値を見ない
    alone = added(case, new, "alone", models=models[:1])
    assert alone["added"] == 10 and alone["notes"] == []


def test_broken_files_are_not_blamed_on_columns(tmp_path: Path) -> None:
    """
    中身を読めない件はファイルの理由に数え, 値が空の件は, その列の名前を例に書くこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, "image_both")
    new = tmp_path / "new"
    table = write_items(new, False, count=5, start=50)
    broken, blank = table["file_name"][:2]
    (new / broken).write_bytes(b"x")
    table.loc[1, WORDS] = ""
    table.loc[2, PITCH] = ""
    table.to_csv(new / "metadata.csv", index=False)
    result = added(case, new)
    assert result["added"] == 7 and result["left_out"]["failed"] == 3
    columns, unread = (add_item_reasons.CAUSES[name]
                       for name in ("columns", "unread"))
    assert result["notes"] == [
        columns.note.format(2, f"{blank} の列 {WORDS} が空")
        + f"列ごとの数は、「{PITCH}」が空の件が 1 件、「{WORDS}」が空の件が 1 件"
        "です。" + columns.advice,
        unread.note.format(1, broken) + unread.advice
    ]


def save_tokenizer(root: Path) -> Path:
    """
    前後に始まりと終わりの番号を足す小さな tokenizer を保存する関数 (transformers
    が無ければ飛ばす. ネットワークを使わない)

    Parameters
    ----------
    root: Path
        保存先の親のディレクトリ

    Returns
    ----------
    saved: Path
        保存したディレクトリ
    """
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    words = ["<s>", "<pad>", "</s>", "<unk>", "声", "上がる", "下がる"]
    core = Tokenizer(models.WordLevel(
        {word: number for number, word in enumerate(words)}, unk_token="<unk>"
    ))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    core.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    saved = root / "tokenizer"
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, bos_token="<s>", pad_token="<pad>",
        eos_token="</s>", unk_token="<unk>", model_max_length=16
    ).save_pretrained(saved)

    return saved


@pytest.mark.parametrize("form", BLANKS)
def test_learned_items_with_blank_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """
    値の空の件も学習に入ったモデルで, その件を学習に使ったと見分け, 予測できない件
    は評価に入れずに取り分け, 後から件を足せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    form: str
        BLANKS の名前

    Returns
    ----------
    None
    """
    monkeypatch.setattr(folder_sides, "READ_ITEMS", 7)
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    column, steps, cause = BLANKS[form]
    material = NUMBER if column == PITCH else TEXT
    if form == "tokenizer":
        material = {**TEXT, "item_steps": [{
            "op": "pretrained_tokenizer", "length": 6, "prefix": "声 ",
            "model": str(save_tokenizer(tmp_path))
        }]}
    source = tmp_path / "絵"
    values = write_items(source, False)[column]
    values = ["" if number % 3 == 0 else value
              for number, value in enumerate(values)]
    table = write_items(source, False, **{column: values})
    blank = {*table["file_name"][::3]}
    bundle = fitted(tmp_path, "first", source, [material], steps)
    used = used_files(tmp_path, "first", source)
    learned = {place for place, content in items_in(source).items()
               if content in used}
    assert blank & learned and blank - learned

    # 学習に入った件の記録と, 1 件も違わない
    folder = folder_sides.read_folder(load_bundle(bundle), "image_folder",
                                      source, {})
    assert folder.missing == 0 and learned == {
        place for place, used in zip(folder.paths, folder.learned) if used
    }

    # 中身が同じで文を書いた件も, 学習に使った件の側に入る
    first = min(blank & learned)
    shutil.copy(source / first, source / "files/a.png")
    twin = {**table.iloc[1], "file_name": "files/a.png"}
    pd.concat([table, pd.DataFrame([twin])]).to_csv(
        source / "metadata.csv", index=False
    )
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["reason"] is None
    unusable = blank if cause else set()
    held = {*table["file_name"]} - learned - unusable
    assert items_in(result["evaluation"]["path"]).keys() == held
    assert items_in(result["rest"]["path"]).keys() == {
        *table["file_name"], "files/a.png"
    } - held

    # 前からある件も全て入った, 新しい件のフォルダ
    models = [{"bundle": bundle, "path": result["rest"]["path"]}]
    case = Case(tmp_path, source, False, models, result["evaluation"])
    fresh = write_items(tmp_path / "new", False, count=24)
    fresh.loc[:39, column] = values
    fresh.loc[41, column] = ""
    fresh.to_csv(tmp_path / "new/metadata.csv", index=False)
    result = added(case, tmp_path / "new")

    # 空のために残りに置いた, 学習に使っていない件も足さない
    assert result["left_out"] == {
        **dict.fromkeys(add_rules.LEFT_OUT, 0), "learned": len(learned),
        "repeated": len(held), "failed": int(bool(cause)),
        "rest": len(unusable - learned)
    }
    assert result["added"] == 8 - bool(cause)
    if cause == "columns":
        [note] = result["notes"]
        assert f"列ごとの数は、「{column}」が空の件が 1 件です。" in note
    elif cause:
        [note] = result["notes"]
        assert "理由は「前処理の後に欠損" in note
    if form == "tokenizer":
        # 文を番号にできなければ, 列の値を書き換えたとは言わない
        shutil.rmtree(tmp_path / "tokenizer")
        textunits.PRETRAINED_CACHE.clear()
        with pytest.raises(ValueError, match="tokenizer を読めませんでした"):
            set_aside_rows(bundle, source, tmp_path / "again")
        assert not (tmp_path / "again").exists()
