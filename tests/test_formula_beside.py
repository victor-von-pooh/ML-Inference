"""
写真などのファイルと, 一緒に置いた表 (metadata.csv) の列のうち, 式が使うものだけを渡
す推論パッケージのテスト
"""
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import export_dataset, load_data, load_dataset
from PIL import Image
from test_actions import write_records
from test_formula_bundles import write_run
from test_formulas import RESIZE, close, formula_spec, layer, save_formula

from ml_inference import (
    describe_bundle, infer, load_bundle, make_bundle, make_formula_bundles,
    predict, write_result
)
from ml_inference.learned import write_learned

# 写真の 1 件の形と, 写真の数
PICTURE = (3, 8, 8)
COUNT = 24

# 写真ごとの角度と明るさの列
COLUMNS = {"name": "columns", "kind": "table", "columns": ["角度", "明るさ"]}
STEPS = [{"op": "cast", "columns": ["角度", "明るさ"], "to": "float"}]

# 天気の文を, 4 つの番号の並びにする入力データ
WORDS = {"name": "text", "kind": "text", "column": "天気",
         "item_steps": [{"op": "vocabulary", "length": 4}]}

# 式の入力 (件数は仮の 2)
IMAGE = {"image": {"shape": [2, *PICTURE], "dtype": "float32", "source": "x"}}
ANGLE = {"angle": {"shape": [2, 1], "dtype": "float32",
                   "source": "columns.角度"}}
LIGHT = {"light": {"shape": [2, 1], "dtype": "float32",
                   "source": "columns.明るさ"}}
MEMO = {"memo": {"shape": [2, 4], "dtype": "int64", "source": "text"}}

# 写真と角度から数を求めるモデルと, 数から写真を作るモデル
MODELS = {
    "E": {"spec": layer(PICTURE, (2,)), "inputs": ["image"]},
    "F": {"spec": layer((1,), (2,)), "inputs": ["angle"]},
    "G": {"spec": layer((1,), PICTURE), "inputs": ["light"]},
    "W": {"spec": {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 4], "dtype": "int64"}},
        "nodes": {
            "words": {"unit": "nn.Embedding", "inputs": "x",
                      "params": {"num_embeddings": 32, "embedding_dim": 1}},
            "mean": {"unit": "op.Mean", "inputs": "words",
                     "params": {"dim": 1}},
        },
        "outputs": {"out": "mean"},
    }, "inputs": ["memo"]},
}


def write_photos(folder: Path, count: int, seed: int) -> Path:
    """
    写真だけをフォルダに置く関数

    Parameters
    ----------
    folder: Path
        作るフォルダ
    count: int
        写真の数
    seed: int
        乱数の種

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    for index in range(count):
        pixels = rng.integers(0, 255, (10, 12, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / f"{index:02}.png")

    return folder


def write_shots(folder: Path, count: int = COUNT, seed: int = 0) -> Path:
    """
    写真と, 写真ごとの数を書いた表をフォルダに置く関数

    Parameters
    ----------
    folder: Path
        作るフォルダ
    count: int = COUNT
        写真の数
    seed: int = 0
        乱数の種

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    rng = np.random.default_rng(seed)
    write_photos(folder, count, seed)
    pd.DataFrame({
        "file_name": [f"{index:02}.png" for index in range(count)],
        "角度": rng.uniform(0, 180, count).round(2),
        "明るさ": rng.uniform(0, 1, count).round(3),
        "天気": rng.choice(["晴れ", "雨"], count),
    }).to_csv(folder / "metadata.csv", index=False)

    return folder


def shots_dataset(
    root: Path, steps: Optional[list] = None, columns: dict = COLUMNS,
    texts: Optional[list] = None
) -> Path:
    """
    写真と表のデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (写真は shots に置く)
    steps: Optional[list] = None
        表の列の手順 (省くと数にするだけ)
    columns: dict = COLUMNS
        表の列の入力データ
    texts: Optional[list] = None
        文の列の入力データ (省くと無し)

    Returns
    ----------
    dataset: Path
        データセット
    """
    data = load_data(write_shots(root / "shots"), loader="image_folder")
    export_dataset(data, {
        "format_version": 1, "task": "none",
        "materials": [columns, *(texts or [])],
        "steps": STEPS if steps is None else steps, "item_steps": [RESIZE],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }, root / "dataset")

    return root / "dataset"


def shots_bundle(
    root: Path, formula: str, shape: list, inputs: dict,
    steps: Optional[list] = None, texts: Optional[list] = None
) -> tuple[Path, torch.nn.Module]:
    """
    写真と表のデータセットから, 式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (bundle に作る)
    formula: str
        式
    shape: list
        式の値の 1 件の形
    inputs: dict
        式の入力
    steps: Optional[list] = None
        表の列の手順
    texts: Optional[list] = None
        文の列の入力データ (省くと無し)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    dataset = shots_dataset(root, steps, texts=texts)
    spec = formula_spec(formula, [2, *shape], inputs, MODELS)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, dataset, root / "w.pt")

    return root / "bundle", model


def pixels_of(folder: Path, dataset: Path) -> torch.Tensor:
    """
    フォルダの写真を, 学習と同じ手順をかけた配列にする関数

    Parameters
    ----------
    folder: Path
        写真のフォルダ
    dataset: Path
        データセット

    Returns
    ----------
    pixels: torch.Tensor
        (写真の数, 1 件の形)
    """
    made = load_dataset(dataset)
    pixels = torch.from_numpy(np.stack([
        made.transform_item(np.asarray(Image.open(path)))
        for path in sorted(folder.glob("*.png"))
    ]))

    return pixels


def column_of(folder: Path, name: str) -> torch.Tensor:
    """
    表の列を, 1 件に 1 つの数の配列にする関数

    Parameters
    ----------
    folder: Path
        表を置いたフォルダ
    name: str
        列の名前

    Returns
    ----------
    values: torch.Tensor
        (行の数, 1)
    """
    table = pd.read_csv(folder / "metadata.csv")
    values = torch.tensor(table[[name]].to_numpy(dtype=np.float32))

    return values


def test_photo_and_columns(tmp_path: Path) -> None:
    """
    写真と角度の両方を使う式に, 新しい写真と, その写真の行の角度が渡る. 学習に使っ
    た件には印が付く

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = shots_bundle(
        tmp_path, "E(image) * F(angle / 100)", [2], {**IMAGE, **ANGLE}
    )
    told = describe_bundle(bundle)
    assert told["kind"] == "image" and told["features"] == ["角度"]
    assert told["materials"] == [
        {"name": "x", "kind": "image"}, {**COLUMNS, "columns": ["角度"]}
    ]

    # 表の行の順が写真の順と違っても, 名前で組にする
    fresh = write_shots(tmp_path / "fresh", 5, 7)
    angles = column_of(fresh, "角度")
    table = pd.read_csv(fresh / "metadata.csv")
    table[["file_name", "角度"]][::-1].to_csv(
        fresh / "metadata.csv", index=False
    )
    rows = predict(bundle, fresh)
    assert set(rows["status"]) == {"ok"} and set(rows["learned"]) == {""}
    assert close(np.stack([*rows["output"]]), model,
                 pixels_of(fresh, tmp_path / "dataset"), angles)
    found = predict(bundle, tmp_path / "shots")["learned"]
    assert found.value_counts().to_dict() == {"train": 18, "valid": 6}

    # 値の無い写真と, 行の無い写真は, 理由を伝えて飛ばす
    table["角度"] = [None, *table["角度"][1:]]
    table[:-1].to_csv(fresh / "metadata.csv", index=False)
    reasons = [*predict(bundle, fresh)["reason"]]
    assert "欠損: 角度" in reasons[0] and reasons[1:4] == [""] * 3
    assert reasons[4] == "表の metadata.csv にこの画像の行がありません。"


def test_columns_under_one_name(tmp_path: Path) -> None:
    """
    何本かの列をまとめて 1 つの名前で受け取る式には, 書いた順に並べた値が渡る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = shots_bundle(
        tmp_path, "E(image) * both", [2], {**IMAGE, "both": {
            "shape": [2, 2], "dtype": "float32",
            "source": ["columns.明るさ", "columns.角度"]
        }}
    )
    assert describe_bundle(bundle)["features"] == ["明るさ", "角度"]
    fresh = write_shots(tmp_path / "fresh", 5, 7)
    rows = predict(bundle, fresh)
    assert set(rows["status"]) == {"ok"}
    both = torch.cat([column_of(fresh, "明るさ"), column_of(fresh, "角度")], 1)
    assert close(np.stack([*rows["output"]]), model,
                 pixels_of(fresh, tmp_path / "dataset"), both)


def test_robot_records_or_photos(tmp_path: Path) -> None:
    """
    カメラのある実演の記録で学んだ式は, 新しい記録のフォルダでも, 写真のフォルダに
    状態の表を置いたものでも, 同じ答えを出す

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    record = write_records(tmp_path / "robot", "top")
    data = load_data(record, chunk=2)
    state = [f"state_{name}" for name in ("x", "y")]
    export_dataset(data, {
        "format_version": 1, "task": "none", "steps": [], "materials": [{
            "name": "columns", "kind": "table",
            "columns": [*state, "action_0_dx"]
        }], "item_steps": [RESIZE],
        "split": {"method": "group", "column": "episode", "valid": 0.2,
                  "seed": 0}
    }, tmp_path / "dataset")
    spec = formula_spec("E(image) * now", [2, 2], {**IMAGE, "now": {
        "shape": [2, 2], "dtype": "float32",
        "source": [f"columns.{name}" for name in state]
    }}, MODELS)
    save_formula(tmp_path, spec)
    bundle = tmp_path / "bundle"
    make_bundle(bundle, spec, tmp_path / "dataset", tmp_path / "w.pt")
    told = describe_bundle(bundle)["materials"]
    assert told[1] == {"name": "columns", "kind": "table", "columns": state}

    # 記録の画像と状態を, 写真のフォルダと表に書き直しても同じ
    whole = predict(bundle, record)
    assert set(whole["status"]) == {"ok"} and len(whole) == len(data.frame)
    table = pd.read_parquet(next(record.rglob("file-*.parquet")))[:6]
    shots = tmp_path / "shots"
    shots.mkdir()
    for number, shot in enumerate(table["observation.images.top"]):
        (shots / f"{number}.png").write_bytes(shot["bytes"])
    pd.DataFrame(
        [*table["observation.state"]], columns=state
    ).assign(file_name=[f"{number}.png" for number in range(6)]).to_csv(
        shots / "metadata.csv", index=False
    )
    rows = predict(bundle, shots)
    assert set(rows["status"]) == {"ok"}
    np.testing.assert_allclose(
        np.stack([*rows["output"]]), np.stack([*whole["output"][:6]]),
        rtol=1e-5, atol=1e-6
    )

    # 状態の無い写真だけでは, 足りない列を伝える
    (shots / "metadata.csv").unlink()
    with pytest.raises(ValueError, match="state_x、state_y も使います"):
        predict(bundle, shots)


def test_photo_of_the_goal(tmp_path: Path) -> None:
    """
    実演の最後の写真を目標の写真として学んだ式は, 目標の写真に何の写真を渡すかを, 結
    果に添える文と, その列が無いときの文で伝える. 目標の写真を使わない式では, 伝えない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    record = write_records(tmp_path / "robot", "top")
    data = load_data(record, goal="camera_top")
    [(goal, camera)] = data.source["demonstrations"]["goals"].items()
    export_dataset(data, {
        "format_version": 1, "task": "none", "steps": [], "materials": [{
            "name": "goal", "kind": "image", "column": goal,
            "item_steps": [RESIZE]
        }], "item_steps": [RESIZE],
        "split": {"method": "group", "column": "episode", "valid": 0.2,
                  "seed": 0}
    }, tmp_path / "dataset")
    told = f"「{goal}」には、ロボットが目標の動作を終えた姿の写真を渡してくださ" \
        f"い。学習では、1 回の実演の最後の「{camera}」の写真を使いました。"
    bundles = {}
    for name, formula, inputs in (
        ("both", "E(image) - E(aim)", {
            **IMAGE, "aim": {**IMAGE["image"], "source": "goal"}
        }), ("now", "E(image)", IMAGE)
    ):
        (tmp_path / name).mkdir()
        spec = formula_spec(formula, [2, 2], inputs, MODELS)
        save_formula(tmp_path / name, spec)
        bundles[name] = tmp_path / name / "bundle"
        make_bundle(bundles[name], spec, tmp_path / "dataset",
                    tmp_path / name / "w.pt")
        sentences = describe_bundle(bundles[name])["formula"]["sentences"]
        assert sentences.count(told) == (name == "both"), sentences

    # 記録のフォルダをそのまま渡すと, 学習と同じ設定で, 最後の写真を目標にする
    whole = predict(bundles["both"], record)
    assert set(whole["status"]) == {"ok"} and len(whole) == len(data.frame)

    # 今の写真だけでは, 何の写真を足すかを伝える
    shots = write_photos(tmp_path / "shots", 3, 0)
    assert set(predict(bundles["now"], shots)["status"]) == {"ok"}
    with pytest.raises(
        ValueError, match=f"「{goal}」の列を足して.*動作を終えた姿の写真"
    ):
        predict(bundles["both"], shots)

    # 目標の写真の場所の列を足すと計算でき, 記録の最後の行では差が 0 になる
    names = [f"{number:02}.png" for number in range(3)]
    pd.DataFrame({"file_name": names, goal: names[-1:] * 3}).to_csv(
        shots / "metadata.csv", index=False
    )
    rows = predict(bundles["both"], shots)
    assert set(rows["status"]) == {"ok"}
    apart = np.abs(np.stack([*rows["output"]])).max(1)
    assert apart[-1] < 1e-6 < apart[0]


def test_kind_of_a_photo(tmp_path: Path) -> None:
    """
    写真ごとの種類の名前を番号にして使う式で, 学習に無い種類の写真だけを, 理由を伝え
    て飛ばす. 写真の値から決まる番号は調べない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    columns = {**COLUMNS, "columns": ["天気"]}
    dataset = shots_dataset(tmp_path, [
        {"op": "label_encode", "columns": ["天気"]}
    ], columns)
    kind = {"kind": {**ANGLE["angle"], "source": "columns.天気"}}
    spec = formula_spec(
        "E(image) * (arange(2) + 1)[kind] "
        "+ arange(9)[round(image[:, 0, 0, :2])]",
        [2, 2], {**IMAGE, **kind}, MODELS
    )
    model = save_formula(tmp_path, spec)
    bundle = tmp_path / "bundle"
    make_bundle(bundle, spec, dataset, tmp_path / "w.pt")
    assert load_bundle(bundle).info["model"]["numbers"] == [
        {"formula": "kind", "size": 2}
    ]

    fresh = write_shots(tmp_path / "fresh", 4, 5)
    table = pd.read_csv(fresh / "metadata.csv")
    table["天気"] = ["雨", "雪", "晴れ", "雨"]
    table.to_csv(fresh / "metadata.csv", index=False)
    rows = predict(bundle, fresh)
    assert [*rows["status"]] == ["ok", "skipped", "ok", "ok"]
    assert rows["reason"][1] == (
        "列「天気」の値が、学習のデータに無い種類か、空です。"
    )
    # 文字の順に, 晴れが 0, 雨が 1
    assert close(np.stack([*rows["output"].dropna()]), model,
                 pixels_of(fresh, dataset)[[0, 2, 3]],
                 torch.tensor([[1.0], [0.0], [1.0]]))


@pytest.mark.parametrize("given, told", [
    (None, "この式は、画像のほかに、表の列 角度 も使います。渡すファイルをフォル"
           "ダに入れ、その直下に表 metadata.csv を置いてください。"),
    (["file_name", "明るさ"], "フォルダの表 metadata.csv に、式で使う列 角度 が"
                              "ありません。今の列は 明るさ です。"),
])
def test_column_missing_is_told(
    tmp_path: Path, given: Optional[list], told: str
) -> None:
    """
    表が無いか, 列が足りないときは, 何を足せばよいかを伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    given: Optional[list]
        新しい表の列 (None なら表を置かない)
    told: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    bundle, _ = shots_bundle(
        tmp_path, "E(image) * F(angle)", [2], {**IMAGE, **ANGLE}
    )
    fresh = write_shots(tmp_path / "fresh", 3)
    table = pd.read_csv(fresh / "metadata.csv")
    (fresh / "metadata.csv").unlink()
    if given:
        table[given].to_csv(fresh / "metadata.csv", index=False)
    with pytest.raises(ValueError, match=told):
        predict(bundle, fresh)


@pytest.mark.parametrize("steps", [
    STEPS,
    # 使わない列で行を絞る手順と, 写真の中身の指紋を読む手順は, 数だけの表に要らない
    [{"op": "drop_duplicates", "columns": ["digest"]},
     {"op": "filter_rows", "column": "角度", "compare": "notna"}, *STEPS],
])
def test_columns_without_photo(tmp_path: Path, steps: list) -> None:
    """
    表の列だけを使う式は, 写真が無くても, 数の表だけから計算でき, 答えは写真になる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: list
        表の列の手順

    Returns
    ----------
    None
    """
    bundle, model = shots_bundle(tmp_path, "G(light)", [*PICTURE], LIGHT,
                                 steps=steps)
    told = describe_bundle(bundle)
    assert told["kind"] == "table" and told["features"] == ["明るさ"]
    assert "materials" not in told
    assert told["output"] == {"form": "image", "shape": [*PICTURE]}

    fresh = pd.DataFrame({"明るさ": [0.25, None, 0.75]})
    fresh.to_csv(tmp_path / "fresh.csv", index=False)
    lights = torch.tensor([[0.25], [0.75]])
    for source in (fresh, tmp_path / "fresh.csv"):
        rows = predict(bundle, source)
        assert [*rows["status"]] == ["ok", "skipped", "ok"]
        assert "欠損: 明るさ" in rows["reason"][1]
        assert close(np.stack([*rows["output"].dropna()]), model, lights)
    result = infer(bundle, fresh)
    assert result["summary"]["predicted"] == 2
    write_result(result, tmp_path / "out")
    assert len([*(tmp_path / "out").rglob("*.npy")]) == 2

    # 学習に使ったフォルダなら, 直下の表を読む. 学習に使った値には印が付く
    rows = predict(bundle, tmp_path / "shots")
    assert close(np.stack([*rows["output"]]), model,
                 column_of(tmp_path / "shots", "明るさ"))
    assert set(rows["learned"]) == {"train", "valid"}

    (tmp_path / "empty").mkdir()
    for source, message in (
        (tmp_path / "empty", "表 metadata.csv の無いフォルダです。"),
        (tmp_path / "shots/00.png", "は表のファイルではありません。"),
        (pd.DataFrame({"角度": [1.0]}), "式で使う列 明るさ がありません。"),
    ):
        with pytest.raises(ValueError, match=message):
            predict(bundle, source)


def test_texts_without_photo(tmp_path: Path) -> None:
    """
    写真に付けた文だけを使う式は, 写真が無くても, 文の列だけの表から計算できる. 写真
    も使う式では, 文の列は写真と一緒に要る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = shots_bundle(tmp_path, "W(memo)", [1], MEMO, texts=[WORDS])
    told = describe_bundle(bundle)
    assert told["kind"] == "table" and told["features"] == ["天気"]
    assert "materials" not in told and told["output"]["form"] == "table"
    dataset = load_dataset(tmp_path / "dataset")

    fresh = pd.DataFrame({"天気": ["雨", None, "晴れ"]})
    fresh.to_csv(tmp_path / "fresh.csv", index=False)
    tokens = torch.from_numpy(np.stack([
        dataset.transform_material("text", word, {}) for word in ("雨", "晴れ")
    ]))
    for source in (fresh, tmp_path / "fresh.csv"):
        rows = predict(bundle, source)
        assert [*rows["status"]] == ["ok", "skipped", "ok"]
        assert "文が空です" in rows["reason"][1]
        assert close(rows["求めた値"].dropna().to_numpy()[:, None], model,
                     tokens)
    assert set(predict(bundle, tmp_path / "shots")["status"]) == {"ok"}
    with pytest.raises(ValueError, match="「天気」の列も使います"):
        predict(bundle, pd.DataFrame({"明るさ": [0.5]}))

    # 写真も使う式
    spec = formula_spec("E(image) * W(memo)", [2, 2], {**IMAGE, **MEMO},
                        MODELS)
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "both", spec, tmp_path / "dataset",
                tmp_path / "w.pt")
    told = describe_bundle(tmp_path / "both")
    assert told["kind"] == "image" and told["features"] == []
    assert [item["name"] for item in told["materials"]] == ["x", "text"]
    assert set(predict(tmp_path / "both", tmp_path / "shots")["status"]) == {
        "ok"
    }


@pytest.mark.parametrize("formula, inputs, needed", [
    ("W(memo) * light", {**MEMO, **LIGHT}, ["明るさ", "天気"]),
    ("W(memo)", MEMO, ["天気"]),
])
def test_texts_in_a_table(
    tmp_path: Path, formula: str, inputs: dict, needed: list
) -> None:
    """
    写真の無い表でも, 文の列と数の列を使う式を計算できる. 使わない列は要らない. 学習
    に使った行には印が付く

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    inputs: dict
        式の入力
    needed: list
        新しい表に要る列

    Returns
    ----------
    None
    """
    table = pd.read_csv(write_shots(tmp_path / "shots") / "metadata.csv")
    table.to_csv(tmp_path / "table.csv", index=False)
    export_dataset(load_data(tmp_path / "table.csv"), {
        "format_version": 1, "task": "none", "materials": [WORDS],
        "steps": [{"op": "drop_columns", "columns": ["file_name", "天気"]},
                  {"op": "standardize", "columns": ["明るさ"]}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }, tmp_path / "dataset")

    # 表の列は, 入力データの名前を付けずに書く
    spec = formula_spec(formula, [2, 1], {
        name: {**item, "source": item["source"].split(".")[-1]}
        for name, item in inputs.items()
    }, MODELS)
    model = save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, tmp_path / "dataset",
                tmp_path / "w.pt")
    told = describe_bundle(tmp_path / "bundle")
    assert told["kind"] == "table" and told["features"] == needed

    rows = predict(tmp_path / "bundle", table[needed])
    dataset = load_dataset(tmp_path / "dataset")
    lights = torch.tensor(dataset.transform(table)[
        ["明るさ"]
    ].to_numpy(dtype=np.float32))
    tokens = torch.from_numpy(np.stack([
        dataset.transform_material("text", word, {}) for word in table["天気"]
    ]))
    given = [lights if name == "light" else tokens for name in inputs]
    assert close(rows["求めた値"].to_numpy()[:, None], model, *given)
    assert set(rows["learned"]) <= {"train", "valid"}
    pd.testing.assert_series_equal(rows["求めた値"], predict(
        tmp_path / "bundle", tmp_path / "table.csv"
    )["求めた値"])


def test_unused_material_not_needed(tmp_path: Path) -> None:
    """
    loss だけで使った深度の写真は, 新しい写真に無くてよく, 学習に使った写真には印が
    付く

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pairs = tmp_path / "pairs"
    for seed, name in enumerate(("depth", "photo")):
        write_photos(pairs / name, COUNT, seed)
    data = load_data(pairs, loader="image_folder", folders="pair")
    [pair] = data.source["paired_files"]
    main, column = {"photo", "depth"} - {pair["column"]}, pair["column"]
    dataset = tmp_path / "dataset"
    export_dataset(data, {
        "format_version": 1, "task": "none", "item_steps": [RESIZE],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
        "materials": [{"name": column, "kind": "image", "column": column,
                       "item_steps": [RESIZE]}]
    }, dataset)
    spec = formula_spec("E(image)", [2, 2], IMAGE, MODELS)
    model = save_formula(tmp_path, spec)
    bundle = tmp_path / "bundle"
    make_bundle(bundle, spec, dataset, tmp_path / "w.pt")
    assert describe_bundle(bundle)["materials"] == [
        {"name": "x", "kind": "image"}
    ]

    # 写真だけのフォルダと, 学習に使った組のフォルダ
    fresh = write_photos(tmp_path / "fresh", 4, 3)
    rows = predict(bundle, fresh)
    assert set(rows["status"]) == {"ok"} and set(rows["learned"]) == {""}
    assert close(np.stack([*rows["output"]]), model,
                 pixels_of(fresh, dataset))

    # 写真のフォルダを 1 つだけ残した形でも, 1 枚を 1 件として読む
    moved = tmp_path / "moved" / "photo"
    moved.parent.mkdir()
    fresh.rename(moved)
    again = predict(bundle, moved.parent)
    assert close(np.stack([*again["output"]]), model,
                 pixels_of(moved, dataset))
    for place in (pairs, pairs / main.pop()):
        assert set(predict(bundle, place)["learned"]) == {"train", "valid"}

    # 使わない写真も混ぜた指紋では見分けられないので, 使っていない件とは言わない
    write_learned(load_dataset(dataset), bundle / "dataset")
    assert "learned" not in predict(bundle, pairs)


def test_names_stay_apart(tmp_path: Path) -> None:
    """
    表の列を受け取る入力の名前が items でも, 写真と取り違えない. 表の入力データの名前を書
    いた入力には, 学習に使う列が全て渡る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    inputs = {**IMAGE, "items": {**ANGLE["angle"]},
              "both": {**ANGLE["angle"], "shape": [2, 2],
                       "source": "columns"}}
    bundle, model = shots_bundle(
        tmp_path, "E(image) * items + both", [2], inputs
    )
    shots = tmp_path / "shots"
    angles, lights = (column_of(shots, name) for name in ("角度", "明るさ"))
    values = np.stack([*predict(bundle, shots)["output"]])
    assert close(values, model, pixels_of(shots, tmp_path / "dataset"),
                 angles, torch.cat([angles, lights], dim=1))


@pytest.mark.parametrize("source, told", [
    ("columns.高さ", r"angle \(高さ\) の列が、データセットにありません。"),
    ("columns", "受け取る数と表の列の数が合いません。"),
    (["columns.角度", "columns.高さ"], r"angle \(高さ\) の列が"),
    (["columns.角度", "x"], "angle が、データセットのどの値かが分かりません。"),
])
def test_wrong_columns_refused(
    tmp_path: Path, source: Union[str, list], told: str
) -> None:
    """
    データセットに無い列と, 数の合わない列を使う式は, 理由を伝えて断る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    source: Union[str, list]
        入力の出どころ (何本かの列をまとめるなら, その並び)
    told: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=told):
        shots_bundle(tmp_path, "E(image) * angle", [2], {
            **IMAGE, "angle": {**ANGLE["angle"], "source": source}
        })


def test_list_of_a_run(tmp_path: Path) -> None:
    """
    実験の使う値ごとに作る一覧でも, 写真と表の列の式に推論パッケージができる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = shots_dataset(tmp_path)
    spec = formula_spec("E(image) * F(angle)", [2, 2], {**IMAGE, **ANGLE},
                        MODELS)
    save_formula(tmp_path, spec)
    run = write_run(tmp_path, [spec])
    [row] = make_formula_bundles(tmp_path / "bundles", run, dataset)
    assert row["reason"] is None
    rows = predict(tmp_path / "bundles" / row["bundle"], tmp_path / "shots")
    assert set(rows["status"]) == {"ok"}
