"""
数値の配列の推論で, 渡したファイルやフォルダの置き方が学習と違っても, 同じ
件として読めることのテスト

読むのは ML-EDA の本物の読み込み (数値の配列を読めない ML-EDA では飛ばす)
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import yaml
from ml_eda import OPTION_NAMES, export_dataset, load_data

from ml_inference import infer, make_bundle, predict
from ml_inference.arrayinput import READS_PACKS, read_arrays

eda_arrays = pytest.importorskip("ml_eda.arrays")

# 数値の配列の標準化と, 正解をそろえる手順だけのレシピ
RECIPE = {
    "task": "regression", "target": "target",
    "item_steps": [{"op": "standardize_array"}],
    "target_steps": [{"op": "align_array"}],
    "split": {"method": "random", "valid": 0.25, "seed": 0},
}

# 1 件の形 (チャンネルの軸は無い)
SHAPE = (6, 5)

# 複素数の配列を書き出せない ML-EDA では飛ばすテストの目印
complex_eda = pytest.mark.skipif(
    not hasattr(eda_arrays, "COMPLEX_DTYPE"),
    reason="複素数の配列のデータセットを書き出せない ML-EDA"
)


# 1 件を 1 つの .npz に入れたデータを読めない ML-EDA では飛ばすテストの目印
packs_eda = pytest.mark.skipif(
    not READS_PACKS, reason="1 件の .npz を読めない ML-EDA"
)


def make_items(count: int, seed: int, shape: tuple = SHAPE) -> np.ndarray:
    """
    乱数の場の見本を返す関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        乱数の種
    shape: tuple = SHAPE
        1 件の形

    Returns
    ----------
    items: np.ndarray
        (件数, 1 件の形) の float64
    """
    items = np.random.default_rng(seed).normal(10.0, 2.0, (count, *shape))

    return items


def save_folder(
    root: Path, inputs: Any, targets: Optional[Any] = None
) -> Path:
    """
    1 件 1 ファイルの .npy を, inputs と targets のフォルダに書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    inputs: Any
        入力の件の並び
    targets: Optional[Any] = None
        正解の件の並び (無ければ書かない)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    for name, items in (("inputs", inputs), ("targets", targets)):
        if items is None:
            continue
        (root / name).mkdir(parents=True)
        for index, item in enumerate(items):
            np.save(root / name / f"{index:03d}.npy", item)

    return root


def save_npz(path: Path, **arrays: np.ndarray) -> Path:
    """
    名前を付けた配列を 1 つの .npz に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    **arrays: np.ndarray
        名前ごとの配列

    Returns
    ----------
    path: Path
        書いたファイル
    """
    np.savez(path, **arrays)

    return path


def train_bundle(root: Path, source: Path, **options: str) -> Path:
    """
    学習のデータを読んで書き出し, 乱数の重みの転置畳み込み 1 つの推論
    パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    source: Path
        学習のデータ (.npz か, inputs と targets のフォルダ)
    **options: str
        load_data に渡す読み込みの名前と設定

    Returns
    ----------
    path: Path
        推論パッケージ
    """
    # カーネルの大きさで, 出力の空間を正解の空間にそろえる (同じなら 1)
    dataset = root / "dataset"
    export_dataset(load_data(source, **options), RECIPE, dataset)
    info = yaml.safe_load((dataset / "dataset.yaml").read_text("utf-8"))
    given, wanted = (info["arrays"][name]["shape"]
                     for name in ("input", "target"))
    kernel = [last - first + 1
              for first, last in zip(given[1:], wanted[1:])]
    spec = {
        "format_version": 1, "inputs": {"x": {"shape": [2, *given]}},
        "nodes": {"mix": {
            "unit": f"nn.ConvTranspose{len(kernel)}d", "inputs": "x",
            "params": {"in_channels": given[0], "out_channels": wanted[0],
                       "kernel_size": kernel},
        }},
        "outputs": {"y": "mix"},
    }
    weight = torch.randn(given[0], wanted[0], *kernel,
                         generator=torch.Generator().manual_seed(0))
    torch.save({"nodes.mix.weight": weight,
                "nodes.mix.bias": torch.zeros(wanted[0])}, root / "w.pt")
    path = root / "bundle"
    make_bundle(path, spec, dataset, root / "w.pt", form="array",
                target_scale="train")

    return path


@pytest.fixture(params=["file", "folder"])
def bundle(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """
    1 つの .npz か, 1 件 1 ファイルのフォルダで学習した推論パッケージの
    フィクスチャ

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    request: pytest.FixtureRequest
        学習のデータの置き方 (file か folder)

    Returns
    ----------
    path: Path
        推論パッケージ
    """
    inputs, targets = make_items(8, 0), make_items(8, 1)
    source = (
        save_npz(tmp_path / "train.npz", x=inputs, y=targets)
        if request.param == "file"
        else save_folder(tmp_path / "train", inputs, targets)
    )
    path = train_bundle(tmp_path, source)

    return path


def test_places_give_same_output(tmp_path: Path, bundle: Path) -> None:
    """
    学習の置き方によらず, .npz, フォルダ, 件を並べた .npy, 1 件だけの .npy
    のどれでも同じ予測になり, 正解があれば比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    bundle: Path
        推論パッケージ

    Returns
    ----------
    None
    """
    inputs, targets = make_items(6, 2), make_items(6, 3)
    np.save(tmp_path / "many.npy", inputs)
    np.save(tmp_path / "one.npy", inputs[0])
    np.save(tmp_path / "added.npy", inputs[:1])
    results = [
        infer(bundle, source) for source in (
            save_npz(tmp_path / "new.npz", x=inputs, y=targets),
            save_folder(tmp_path / "new", inputs, targets),
            tmp_path / "many.npy", tmp_path / "one.npy",
            tmp_path / "added.npy",
        )
    ]
    outputs = results[0]["frame"]["output"]
    assert [len(result["frame"]) for result in results] == [6, 6, 6, 1, 1]
    for result in results:
        for first, other in zip(outputs, result["frame"]["output"]):
            assert first.shape == SHAPE
            assert other == pytest.approx(first, rel=1e-4, abs=1e-4)

    # 正解の配列の名前は学習と違ってよい (y と targets)
    file, folder = (result["truth_metric"] for result in results[:2])
    assert file["reason"] is None and folder["reason"] is None
    assert file["value"] == pytest.approx(folder["value"], rel=1e-6)
    assert file["rows"] == 6


@pytest.mark.parametrize("shape, space, options", [
    (SHAPE, SHAPE, {"input_axis": "none", "target_axis": "none"}),
    ((1, *SHAPE), SHAPE, {"input_axis": "first", "target_axis": "none"}),
    ((), (5,), {"loader": "array_file"}),
])
def test_stacked_npy(
    tmp_path: Path, shape: tuple, space: tuple, options: dict
) -> None:
    """
    チャンネルの軸を選んだ 1 チャンネルの学習と, 1 件に 1 つの値の入力の
    学習の後で, 件を並べた .npy も 1 件だけの .npy も読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    shape: tuple
        入力の 1 件の形
    space: tuple
        正解の 1 件の形
    options: dict
        学習の読み込みの名前と設定

    Returns
    ----------
    None
    """
    path = train_bundle(tmp_path, save_npz(
        tmp_path / "train.npz", x=make_items(8, 0, shape),
        y=make_items(8, 1, space)
    ), **options)
    inputs = make_items(6, 2, shape)
    outputs = predict(path, save_npz(tmp_path / "x.npz", x=inputs))["output"]
    for given, count in ((inputs, 6), (inputs[:1], 1), (inputs[0], 1)):
        np.save(tmp_path / "given.npy", given)
        table = predict(path, tmp_path / "given.npy")
        assert len(table) == count
        for first, other in zip(outputs, table["output"]):
            assert first.shape == space
            assert other == pytest.approx(first, rel=1e-4, abs=1e-4)


def test_unknown_input_name(tmp_path: Path) -> None:
    """
    フォルダで学習した後の .npz で, 並びの順だけで選んだ配列を入力にせずに
    止まり, 設定で選べば推論することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解にあたる truth が先に並ぶファイル
    inputs, targets = make_items(8, 0), make_items(8, 1)
    path = train_bundle(
        tmp_path, save_folder(tmp_path / "train", inputs, targets)
    )
    fresh = save_npz(tmp_path / "new.npz", truth=targets, first=inputs + 1)
    with pytest.raises(ValueError, match=(
        "入力を x、正解を y という名前で保存し直すか、読み込みの設定の"
        f"「{OPTION_NAMES['input']}」で選んでください .*truth、first"
    )):
        predict(path, fresh)
    chosen = infer(path, fresh, options={"input": "first"})
    known = predict(path, save_npz(tmp_path / "x.npz", x=inputs + 1))
    assert chosen["frame"]["output"][3] == pytest.approx(
        known["output"][3], rel=1e-4, abs=1e-4
    )
    assert chosen["truth_metric"]["reason"] is None


def test_input_left_by_target(tmp_path: Path) -> None:
    """
    フォルダで学習した後の .npz で, 正解が名前か設定で決まり, 残りの配列が
    1 つだけならそれを入力にし, 2 つ以上なら止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "train", make_items(8, 0), make_items(8, 1)
    ))
    inputs, targets = make_items(3, 2), make_items(3, 3)
    known = predict(path, save_npz(tmp_path / "x.npz", x=inputs))["output"]
    for name, options in (("y", {}), ("target", {}),
                          ("heat", {"target": "heat"})):
        fresh = save_npz(tmp_path / "new.npz",
                         **{name: targets, "temp": inputs})
        result = infer(path, fresh, options=options)
        assert result["truth_metric"]["rows"] == 3
        for first, other in zip(known, result["frame"]["output"]):
            assert other == pytest.approx(first, rel=1e-4, abs=1e-4)

    # 正解の名前が分からないものと, 件数の違う配列を添えたもの. 1 件の形と同じ
    # 形の配列は ML-EDA が座標とみなして入力の候補から外すので, 違う形にする
    other = make_items(SHAPE[0] + 1, 4, SHAPE[1:])
    for arrays, names in (
        ({"temp": inputs, "truth": targets}, "temp、truth"),
        ({"temp": inputs, "other": other}, "temp、other"),
        ({"temp": inputs, "y": targets, "other": other}, "temp、other"),
    ):
        fresh = save_npz(tmp_path / "new.npz", **arrays)
        with pytest.raises(ValueError, match=(
            f"どの配列が入力かを決められません。.*選べる配列: {names}"
        )):
            predict(path, fresh)


@pytest.mark.parametrize("shape, space", [
    ((12, 32), (32,)), ((32, 12), (32,)), ((9, 7, 8), (7, 8)),
    ((7, 8, 9), (7, 8)),
])
def test_channels_without_target(
    tmp_path: Path, shape: tuple, space: tuple
) -> None:
    """
    正解の形からチャンネルの軸を決めた学習の後で, 入力だけのデータも同じ軸で
    読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    shape: tuple
        入力の 1 件の元の形 (12 誘導の心電図の形など)
    space: tuple
        正解の 1 件の形

    Returns
    ----------
    None
    """
    path = train_bundle(tmp_path, save_npz(
        tmp_path / "train.npz", x=make_items(8, 0, shape),
        y=make_items(8, 1, space)
    ))
    inputs = make_items(3, 2, shape)
    both = save_npz(tmp_path / "both.npz", x=inputs,
                    y=make_items(3, 3, space))
    alone = save_npz(tmp_path / "alone.npz", x=inputs)
    np.save(tmp_path / "one.npy", inputs[0])
    outputs = predict(path, both)["output"]
    tables = [predict(path, source) for source in (
        alone, load_data(alone), tmp_path / "one.npy"
    )]
    assert [len(table) for table in tables] == [3, 3, 1]
    for table in tables:
        for first, other in zip(outputs, table["output"]):
            assert first.shape == space
            assert other == pytest.approx(first, rel=1e-4, abs=1e-4)


def test_reading_problems(tmp_path: Path, bundle: Path) -> None:
    """
    読めないデータと形の違うデータで, 学習の置き方によらず, 本当の理由と
    直し方を述べて止まることを確かめる関数

    正解に数でない値があるときと件数が違うときも, ML-EDA の読み込みが推論の
    前に止める

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    bundle: Path
        推論パッケージ

    Returns
    ----------
    None
    """
    inputs, targets = make_items(3, 2), make_items(3, 3)
    broken = inputs.copy()
    broken[1, 0, 0] = np.nan
    (tmp_path / "table.csv").write_text("a,b\n1,2\n3,4\n", "utf-8")
    np.save(tmp_path / "turned.npy", inputs[0].T)
    cases = [
        (save_folder(tmp_path / "odd", [inputs[0], inputs[1][:4], inputs[2]]),
         r"odd を読めません。件ごとに大きさが違います。.*001\.npy"),
        (save_folder(tmp_path / "blank", broken, targets),
         r"NaN.*inputs/001\.npy"),
        (save_folder(tmp_path / "hole", inputs, broken),
         r"NaN.*targets/001\.npy"),
        (save_npz(tmp_path / "hole.npz", x=inputs, y=broken), r"NaN.*y\[1\]"),
        (save_npz(tmp_path / "short.npz", x=inputs, y=targets[:2]),
         "3 件、正解の配列 y は 2 件で、件数が違います"),
        (tmp_path / "table.csv", "数値の配列のファイルではありません。.*npy"),
        (save_npz(tmp_path / "small.npz", x=inputs[:, :4]),
         r"長さが 4 \(学習は 6\)です。.*\(件数, 6, 5\) の配列で.*"
         r"1 件だけなら \(1, 6, 5\) です。"),
        (tmp_path / "turned.npy",
         r"1 番目の軸の長さが 5 \(学習は 6\).*1 件の .npy を、学習と同じ "
         r"\(6, 5\) の形で"),
        (save_folder(tmp_path / "small", inputs[:, :4]),
         r"長さが 4 \(学習は 6\)です。1 件の .npy を"),
    ]
    for source, message in cases:
        with pytest.raises(ValueError, match=message) as error:
            predict(bundle, source)
        assert "読み方を" not in str(error.value)


@packs_eda
def test_npz_of_one_item(tmp_path: Path, bundle: Path) -> None:
    """
    1 件だけを入れた .npz と, それを並べたフォルダと, 何件かずつに分けて入れた .npz
    のフォルダでも, 学習の置き方によらず同じ予測になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    bundle: Path
        推論パッケージ

    Returns
    ----------
    None
    """
    inputs = make_items(4, 2)
    known = predict(bundle, save_npz(tmp_path / "all.npz", x=inputs))["output"]
    for name, items in (("runs", inputs), ("shards", inputs.reshape(
        2, 2, *SHAPE
    ))):
        (tmp_path / name).mkdir()
        for index, item in enumerate(items):
            save_npz(tmp_path / name / f"{index}.npz", x=item)
        found = predict(bundle, tmp_path / name)["output"]
        assert len(found) == 4, name
        for first, other in zip(known, found):
            assert other == pytest.approx(first, rel=1e-4, abs=1e-4)
    [alone] = predict(bundle, tmp_path / "runs/2.npz")["output"]
    assert alone == pytest.approx(known[2], rel=1e-4, abs=1e-4)


def test_missing_target_reason(tmp_path: Path, bundle: Path) -> None:
    """
    正解の無いデータでは, 表の列の名前を出さずに, 渡した置き方に合う
    比べ方を述べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    bundle: Path
        推論パッケージ

    Returns
    ----------
    None
    """
    inputs, targets = make_items(3, 2), make_items(3, 3)
    np.save(tmp_path / "many.npy", inputs)
    alone = save_npz(tmp_path / "alone.npz", x=inputs)
    option = ("見つからないので、正解と比べていません。比べるときは、入力を x、"
              "正解を y という名前で保存し直すか、読み込みの設定の"
              f"「{OPTION_NAMES['target']}」で選んでください。")
    cases = [
        (alone, option), (load_data(alone), option),
        (tmp_path / "many.npy", "1 つの .npz に入れて"),
        (save_folder(tmp_path / "new", inputs), "正解の .npy を targets"),
    ]
    for source, advice in cases:
        reason = infer(bundle, source)["truth_metric"]["reason"]
        assert advice in reason and "正解と比べていません。" in reason
        assert "の列" not in reason

    # 選んだ名前が無ければその名前, あれば比べる
    other = save_npz(tmp_path / "other.npz", x=inputs, truth=targets,
                     extra=targets)
    wrong = infer(bundle, other, options={"target": "answer"})
    assert "正解の配列「answer」が見つからない" in (
        wrong["truth_metric"]["reason"]
    )
    chosen = infer(bundle, other, options={"target": "truth"})
    assert chosen["truth_metric"]["rows"] == 3


def test_names_of_training(tmp_path: Path) -> None:
    """
    .npz で学習した後の .npz に入力か正解が無いときは, 学習で使った配列の
    名前で保存し直す案内をすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    inputs, targets = make_items(8, 0), make_items(8, 1)
    path = train_bundle(tmp_path, save_npz(
        tmp_path / "train.npz", x=inputs, field=targets
    ))
    names = "入力を x、正解を field という名前で保存し直"
    fresh = save_npz(tmp_path / "new.npz", x=inputs + 1)
    assert infer(path, fresh)["truth_metric"]["reason"].startswith(
        "渡したデータに正解の配列「field」が見つからないので、正解と比べて"
        f"いません。比べるときは、{names}すか、"
    )
    other = save_npz(tmp_path / "other.npz", temp=inputs, truth=targets)
    with pytest.raises(ValueError, match=(
        f"「{OPTION_NAMES['input']}」で、ある配列 .*temp、truth.*"
        f"{names}しても読めます。$"
    )):
        predict(path, other)


def test_missing_target_column(tmp_path: Path) -> None:
    """
    正解の場所を表の列に書いたフォルダで学習した後のフォルダに, その列が
    無いときは, 列の名前を案内することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    inputs = make_items(8, 0)
    folder = save_folder(tmp_path / "train", inputs)
    (folder / "masks").mkdir()
    rows = ["file_name,mask"]
    for index, item in enumerate(make_items(8, 1)):
        np.save(folder / "masks" / f"{index:03d}.npy", item)
        rows.append(f"inputs/{index:03d}.npy,masks/{index:03d}.npy")
    (folder / "metadata.csv").write_text("\n".join(rows) + "\n", "utf-8")
    path = train_bundle(tmp_path, folder)
    fresh = save_folder(tmp_path / "new", inputs)
    reason = infer(path, fresh)["truth_metric"]["reason"]
    assert "正解の配列「mask」が見つからないので" in reason
    assert "場所を書いた列の名前を mask にするか、" in reason
    assert "保存し直す" not in reason


@pytest.mark.parametrize(("loader", "message"), [
    ("array_file", (
        "ある配列 .*temp、flow.*入力を field という名前で保存し直しても"
        "読めます。$"
    )),
    ("array_folder", (
        "決められません。入力を x という名前で保存し直すか、.*選べる配列: "
        "temp、flow"
    )),
])
def test_advice_without_target_array(
    tmp_path: Path, loader: str, message: str
) -> None:
    """
    値やクラスを予測する推論パッケージ (正解の配列が無い) でも, 入力の配列を
    決められない .npz では, 入力の名前だけを案内して止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    loader: str
        学習のデータの読み込みの名前
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    # 正解が 1 件に 1 つの値のデータセットの説明 (arrays の target は null)
    options = {"input": "field"} if loader == "array_file" else {}
    info = {
        "arrays": {
            "input": {"name": "field", "shape": [1, *SHAPE],
                      "channel_axis": None, "channels": ["field"]},
            "target": None,
        },
        "source": {"loader": loader, "options": options},
    }
    items = make_items(3, 0)
    fresh = save_npz(tmp_path / "new.npz", temp=items, flow=items)
    with pytest.raises(ValueError, match=message) as error:
        read_arrays(fresh, info, {})
    assert "正解を" not in str(error.value)

    # 案内のとおり, 名前を直すか, 設定で選べば読める
    name = options.get("input", "x")
    renamed = save_npz(tmp_path / "named.npz", **{name: items, "flow": items})
    assert len(read_arrays(renamed, info, {}).frame) == 3
    assert len(read_arrays(fresh, info, {"input": "temp"}).frame) == 3


@pytest.mark.skipif(
    not hasattr(eda_arrays, "value_columns"),
    reason="数値の配列から値を予測するデータセットを書き出せない ML-EDA"
)
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_value_bundle_places(tmp_path: Path, task: str) -> None:
    """
    場から値かクラスを予測する推論パッケージが, 入力の置き方によらず同じ予測を
    返し, 入力の配列を決められないファイルでは案内を出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    task: str
        学習したタスク

    Returns
    ----------
    None
    """
    # 場の平均と, その大きさで分けた 2 つのクラス
    items = make_items(12, 0)
    level = items.mean(axis=(1, 2))
    answers, form, count = (
        (level, "value", 1) if task == "regression"
        else (np.where(level > np.median(level), "high", "low"), "class", 2)
    )
    source = save_npz(tmp_path / "train.npz", x=items, state=answers)
    recipe = {
        "task": task, "target": "state", "item_steps": RECIPE["item_steps"],
        "split": RECIPE["split"],
    }
    export_dataset(load_data(source), recipe, tmp_path / "dataset")
    size = SHAPE[0] * SHAPE[1]
    spec = {
        "format_version": 1, "inputs": {"x": {"shape": [2, 1, *SHAPE]}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "x"},
            "head": {"unit": "nn.Linear", "inputs": "flat",
                     "params": {"in_features": size, "out_features": count}},
        },
        "outputs": {"y": "head"},
    }
    weight = torch.randn(count, size,
                         generator=torch.Generator().manual_seed(0))
    torch.save({"nodes.head.weight": weight,
                "nodes.head.bias": torch.zeros(count)}, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(path, spec, tmp_path / "dataset", tmp_path / "w.pt",
                form=form)

    # 正解付き, 入力だけ, フォルダ, 件を並べた .npy
    np.save(tmp_path / "many.npy", items)
    tables = [predict(path, place)["prediction"].tolist() for place in (
        source, save_npz(tmp_path / "alone.npz", x=items),
        save_folder(tmp_path / "folder", items), tmp_path / "many.npy"
    )]
    assert len(tables[0]) == 12
    for table in tables[1:]:
        assert table == (pytest.approx(tables[0], rel=1e-4, abs=1e-4)
                         if form == "value" else tables[0])

    # 入力の配列を決められないファイル
    fresh = save_npz(tmp_path / "new.npz", temp=items, flow=items)
    with pytest.raises(ValueError, match="入力を x という名前で保存し直して"):
        predict(path, fresh)


def make_waves(count: int, seed: int) -> np.ndarray:
    """
    複素数の波の見本を返す関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        乱数の種

    Returns
    ----------
    waves: np.ndarray
        (件数, 1 件の形) の complex128
    """
    rng = np.random.default_rng(seed)
    waves = rng.normal(size=(count, *SHAPE)) + 1j * rng.normal(
        size=(count, *SHAPE)
    )

    return waves


@complex_eda
@pytest.mark.filterwarnings("error:.*discards the imaginary")
def test_complex_places(tmp_path: Path) -> None:
    """
    複素数の波を返す推論パッケージが, 入力の置き方によらず虚部の残る同じ予測を
    返し, 複素数の正解と比べられることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解は, 入力の位相を 90 度回して 2 倍にした波. 入力をそのまま返すモデルの
    # 予測は, 標準化が大きさだけを直すので, 入力の 2 倍になる
    waves = make_waves(8, 0)
    source = save_npz(tmp_path / "train.npz", x=waves, y=waves * 2j)
    export_dataset(load_data(source), RECIPE, tmp_path / "dataset")
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 1, *SHAPE], "dtype": "complex64"}},
        "nodes": {"same": {"unit": "nn.Identity", "inputs": "x"}},
        "outputs": {"y": "same"},
    }
    path = tmp_path / "bundle"
    torch.save({}, tmp_path / "w.pt")
    make_bundle(path, spec, tmp_path / "dataset", tmp_path / "w.pt",
                form="array", target_scale="train")
    fresh = make_waves(3, 1)
    np.save(tmp_path / "many.npy", fresh)
    for place in (
        save_npz(tmp_path / "alone.npz", x=fresh), tmp_path / "many.npy",
        save_folder(tmp_path / "folder", fresh)
    ):
        outputs = np.stack(predict(path, place)["output"])
        assert outputs.dtype == np.complex64
        assert outputs == pytest.approx(fresh * 2, rel=1e-5)

    # 誤差は差の大きさ (|2 - 2j| 倍)
    pair = save_npz(tmp_path / "pair.npz", x=fresh, y=fresh * 2j)
    metric = infer(path, pair)["truth_metric"]
    assert metric["values"]["relative_l2"] == pytest.approx(
        np.sqrt(2), rel=1e-5
    )

    # 実数の入力は, 位相の無い予測を返さずに止まる
    with pytest.raises(ValueError, match="入力の配列が実数で、学習の複素数"):
        predict(path, save_npz(tmp_path / "real.npz", x=np.abs(fresh)))


@complex_eda
@pytest.mark.filterwarnings("error:.*discards the imaginary")
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_complex_value_bundle(tmp_path: Path, task: str) -> None:
    """
    複素数の波から値かクラスを予測する推論パッケージに, 虚部まで渡ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    task: str
        学習したタスク

    Returns
    ----------
    None
    """
    # 正解は虚部の平均と, その正負. 虚部を捨てると全て同じ予測になる
    waves = make_waves(12, 0)
    level = waves.imag.mean(axis=(1, 2))
    answers = level if task == "regression" else np.where(
        level > 0, "high", "low"
    )
    source = save_npz(tmp_path / "train.npz", x=waves, state=answers)
    recipe = {"task": task, "target": "state", "item_steps": [],
              "split": RECIPE["split"]}
    export_dataset(load_data(source), recipe, tmp_path / "dataset")
    size = SHAPE[0] * SHAPE[1]
    signs = [[1.0]] if task == "regression" else [[1.0], [-1.0]]
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 1, *SHAPE], "dtype": "complex64"}},
        "nodes": {
            "parts": {"unit": "complex.ToRealImag", "inputs": "x"},
            "flat": {"unit": "nn.Flatten", "inputs": "parts:imag"},
            "head": {"unit": "nn.Linear", "inputs": "flat",
                     "params": {"in_features": size,
                                "out_features": len(signs)}},
        },
        "outputs": {"y": "head"},
    }
    torch.save({
        "nodes.head.weight": torch.tensor(signs).expand(-1, size) / size,
        "nodes.head.bias": torch.zeros(len(signs))
    }, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(path, spec, tmp_path / "dataset", tmp_path / "w.pt",
                form="value" if task == "regression" else "class")
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    assert info["format_version"] == 25
    found = predict(path, source)["prediction"].tolist()
    assert found == (pytest.approx(level.tolist(), abs=1e-5)
                     if task == "regression" else answers.tolist())
