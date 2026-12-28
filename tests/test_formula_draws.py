"""
乱数から新しい値を作る式 (乱数を画像に変えるモデルなど) の推論パッケージのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import yaml
from ml_eda import STEP_NAMES
from test_formula_bundles import write_run
from test_formulas import (
    PICTURE, SMALL, formula_spec, layer, picture_dataset, save_formula
)

from ml_inference import (
    describe_bundle, infer, load_bundle, make_bundle, make_formula_bundles,
    predict, read_result, write_result
)
from ml_inference.formula_draws import DRAWN_NOTE
from ml_inference.procedures import make_generator

# 乱数 4 つを, 3 つの数に変えるモデルと, 画像に変えるモデル
SPOT = {"P": {"spec": layer((SMALL,), (3,))}}
MAKER = {"G": {"spec": layer((SMALL,), PICTURE)}}

# 乱数を引いて, 新しい場所と画像を作る式
SPOTS, PICTURES = "P(normal(件数, 4))", "G(normal(件数, 4))"


def draws_bundle(
    root: Path, formula: str = SPOTS, shape: Optional[list] = None,
    dataset: Optional[Path] = None, dtype: str = "float32", **more: Any
) -> tuple[Path, torch.nn.Module]:
    """
    入力の無い式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    formula: str = SPOTS
        式
    shape: Optional[list] = None
        式の値の形 (省くと 3 つの数)
    dataset: Optional[Path] = None
        学習に使ったデータセット
    dtype: str = "float32"
        式の値の型
    **more: Any
        定義に足す項目

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    spec = drawn_spec(formula, shape or [2, 3], dtype, **more)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, dataset, root / "w.pt",
                overwrite=True)

    return root / "bundle", model


def drawn_spec(
    formula: str, shape: list, dtype: str = "float32", **more: Any
) -> dict:
    """
    入力の無い式の定義を返す関数

    Parameters
    ----------
    formula: str
        式
    shape: list
        式の値の形
    dtype: str = "float32"
        式の値の型
    **more: Any
        定義に足す項目

    Returns
    ----------
    spec: dict
        定義
    """
    spec = formula_spec(formula, shape, None, {**SPOT, **MAKER}, dtype)
    spec.update(inputs={}, name="作った値", **more)

    return spec


def made_alone(model: torch.nn.Module, count: int, seed: int) -> np.ndarray:
    """
    1 つの乱数の列から, 1 件ずつ直接計算した値を返す関数

    Parameters
    ----------
    model: torch.nn.Module
        式のモデル
    count: int
        件数
    seed: int
        乱数の種

    Returns
    ----------
    values: np.ndarray
        件を先頭に並べた値
    """
    generator = make_generator(seed)
    with torch.no_grad():
        values = torch.cat([
            model(generator=generator, count=1) for _ in range(count)
        ]).numpy()

    return values


def test_draws(tmp_path: Path) -> None:
    """
    件数と種から作った値が直接の計算と同じで, 件数を増やしても前の件の値が
    変わらず, 種を変えると変わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = draws_bundle(tmp_path)
    info = load_bundle(bundle).info
    assert info["dataset"] is None and info["inputs"] == {}
    assert info["model"]["whole"] is False and info["model"]["seed"] == 0
    names = ["作った値 1", "作った値 2", "作った値 3"]

    # 省いた種は推論パッケージの種
    for given, seed in (({"count": 5}, 0), ({"count": 5, "seed": 7}, 7)):
        rows = predict(bundle, given)
        assert list(rows["sample"]) == [*range(5)]
        assert set(rows["seed"]) == {seed} and set(rows["status"]) == {"ok"}
        values = rows[names].to_numpy(dtype=float)
        assert np.allclose(values, made_alone(model, 5, seed), atol=1e-6)
        fewer = predict(bundle, {**given, "count": 2}, batch_size=1)
        assert np.array_equal(fewer[names].to_numpy(float), values[:2])


def test_draws_result(tmp_path: Path) -> None:
    """
    結果に件数と種と, 乱数から作った値であることの文が付き, 書いて読み直せる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = draws_bundle(tmp_path)
    result = infer(bundle, {"count": 3, "seed": 8})
    text = "".join(result["sentences"])
    assert result["source"] == "件数 3、種 8"
    assert "乱数を引いて新しく作ります。乱数の種が同じなら、同じ答え" in text
    assert "作る件数を増やしても、前の件の答えは変わりません。" in text
    assert "乱数の種は 0" not in text and "渡したデータ" not in text
    back = read_result(write_result(result, tmp_path / "result"))
    assert list(back["frame"]["作った値 1"]) == list(
        result["frame"]["作った値 1"]
    )

    described = describe_bundle(bundle)
    assert described["kind"] == "noise" and described["role"] == "generate"
    assert described["formula"]["seed"] == 0
    assert "points" not in described["formula"]
    assert [item["name"] for item in described["output"]["columns"]] == [
        "作った値 1", "作った値 2", "作った値 3"
    ]


def test_drawn_pictures(tmp_path: Path) -> None:
    """
    画像で学習した式は, 作った値を画像として書き, 前処理の後の値であることを
    伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    bundle, model = draws_bundle(tmp_path, PICTURES, [2, *PICTURE], dataset)
    info = load_bundle(bundle).info
    assert info["output"] == {"form": "image", "shape": [*PICTURE]}
    assert info["dataset"] == "dataset"
    result = infer(bundle, {"count": 3, "seed": 2})
    values = np.stack(list(result["frame"]["output"]))
    assert np.allclose(values, made_alone(model, 3, 2), atol=1e-6)
    text = "".join(result["sentences"])
    assert f"前処理 ({STEP_NAMES['normalize']}) で変えたもの" in text
    assert describe_bundle(bundle)["kind"] == "noise"

    # データセットが無ければ, 何の値かが分からないので数値の配列
    bundle, _ = draws_bundle(tmp_path, PICTURES, [2, *PICTURE])
    assert load_bundle(bundle).form == "array"
    values = np.stack(list(predict(bundle, {"count": 3, "seed": 2})["output"]))
    assert np.allclose(values.reshape(3, *PICTURE), made_alone(model, 3, 2),
                       atol=1e-6)

    # 画像を渡されたら, 渡せるものを伝える
    with pytest.raises(ValueError, match="件数と種の辞書"):
        predict(bundle, tmp_path / "pictures")


@pytest.mark.parametrize("formula, values", [
    ("w - mean(w, dim=0)", {"w": SPOTS}),
    ("w / max(1, max(abs(w)))", {"w": "10 * normal(件数, 3)"}),
    ("P(normal(件数, 4)) * normal(1, 3)", {}),
    # 引く整数の範囲が件数で変わる
    ("P(normal(件数, 4)) + randint(件数, 件数, 1)", {}),
])
def test_draws_together(tmp_path: Path, formula: str, values: dict) -> None:
    """
    一緒に作る件どうしで計算する式は, 全ての件を一度に作り, 件数で答えが変わる
    ことを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    values: dict
        途中の量

    Returns
    ----------
    None
    """
    models = SPOT if "P(" in formula + "".join(values.values()) else {}
    bundle, model = draws_bundle(tmp_path, formula, values=values,
                                 models=models)
    info = load_bundle(bundle).info
    assert info["model"]["whole"] is True and DRAWN_NOTE in info["notes"]
    result = infer(bundle, {"count": 6, "seed": 1}, batch_size=2)
    with torch.no_grad():
        expected = model(generator=make_generator(1), count=6).numpy()
    got = result["frame"][[f"作った値 {n}" for n in (1, 2, 3)]]
    assert np.allclose(got.to_numpy(float), expected, atol=1e-6)
    assert DRAWN_NOTE in result["sentences"]
    assert "前の件の答えは変わりません" not in "".join(result["sentences"])


@pytest.mark.parametrize("formula, shape, message", [
    ("P(z)", [2, 3], "データも乱数も使わないので、いつも同じ答えになります"),
    ("P(normal(2, 4))", [2, 3], "作る件数を選べません"),
    ("mean(P(normal(件数, 4)))", [], "値の先頭に、作る件が並びません"),
    ("mean(P(normal(件数, 4)), dim=0)", [3],
     "値の先頭に、作る件が並びません"),
])
def test_draws_refused(
    tmp_path: Path, formula: str, shape: list, message: str
) -> None:
    """
    新しい値を件数だけ作れない式を, 理由を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    shape: list
        式の値の形
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    fixed = {"z": {"shape": [2, SMALL], "dtype": "float32"}}
    spec = drawn_spec(formula, shape,
                      **({"fixed": fixed} if "z" in formula else {}))
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError) as caught:
        make_bundle(tmp_path / "bundle", spec, None, tmp_path / "w.pt")
    assert message in str(caught.value)
    assert not (tmp_path / "bundle").exists()


def test_dataset_still_needed(tmp_path: Path) -> None:
    """
    データを受け取る式の dataset を null に書き換えたら, 読むときに断ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    spec = formula_spec("G(E(image))", [2, *PICTURE])
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    file = tmp_path / "bundle" / "inference.yaml"
    info = yaml.safe_load(file.read_text("utf-8"))
    info.update(dataset=None, inputs={})
    file.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
    with pytest.raises(ValueError, match="dataset が、式の定義と合いません"):
        load_bundle(tmp_path / "bundle")


def test_draws_of_run(tmp_path: Path) -> None:
    """
    実験からまとめて作るときも, データセットの有る無しに関わらず作れることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spec = drawn_spec(SPOTS, [2, 3])
    save_formula(tmp_path, spec)
    run = write_run(tmp_path, [spec])
    for number, dataset in enumerate((None, picture_dataset(tmp_path))):
        rows = make_formula_bundles(tmp_path / f"made{number}", run, dataset)
        assert [row["reason"] for row in rows] == [None]
        place = tmp_path / f"made{number}" / rows[0]["bundle"]
        assert len(predict(place, {"count": 4})) == 4
