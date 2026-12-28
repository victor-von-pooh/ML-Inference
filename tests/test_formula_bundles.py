"""
書いた式で学習した実験から, 使う値ごとの推論パッケージをまとめて作るテスト
"""
import json
from pathlib import Path
from typing import Optional

import pytest
import yaml
from test_formulas import (
    RESTORE, SMALL, close, formula_spec, picture_dataset,
    picture_tensor, save_formula, values_of, write_pictures
)

from ml_inference import (
    load_bundle, make_bundle, make_formula_bundles, read_formula_bundles
)

# ML-Found が, 新しいデータで計算できない値に書く理由
LEFT_OUT = "新しいデータや座標から計算する値ではありません。"


def write_run(
    root: Path, specs: list[Optional[dict]], weights: bool = True
) -> Path:
    """
    ML-Found の実験の形で, 使う値の定義と重みと一覧を書く関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (w.pt を重みにする)
    specs: list[Optional[dict]]
        使う値の定義 (残せなかった値は None)
    weights: bool = True
        重みの要る値があるか

    Returns
    ----------
    run: Path
        実験のディレクトリ
    """
    run = root / "run"
    (run / "formulas").mkdir(parents=True)
    rows = []
    for number, spec in enumerate(specs, 1):
        row = {"name": f"値 {number}", "formula": "p", "spec": None,
               "reason": LEFT_OUT}
        if spec is not None:
            row.update(formula=spec["formula"], spec=f"{number}.yaml",
                       reason=None)
            (run / "formulas" / row["spec"]).write_text(yaml.safe_dump(
                spec, allow_unicode=True, sort_keys=False
            ), "utf-8")
        rows.append(row)
    if weights:
        (root / "w.pt").rename(run / "formulas" / "weights.pt")
    write_index(run, {"format_version": 1, "formulas": rows,
                      "weights": "weights.pt" if weights else None})
    (run / "run.json").write_text(json.dumps({"status": "completed"}))

    return run


def write_index(run: Path, index: dict) -> None:
    """
    実験の一覧を書く関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    index: dict
        一覧の中身

    Returns
    ----------
    None
    """
    (run / "formulas" / "index.json").write_text(
        json.dumps(index, ensure_ascii=False), "utf-8"
    )


def test_bundles_of_run(tmp_path: Path) -> None:
    """
    1 つの実験から, 使う値ごとの推論パッケージができて, 使えない値は理由が
    残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    restore, small = formula_spec(*RESTORE), formula_spec(
        "E(image)", [2, SMALL]
    )
    wide = formula_spec("E(image)", [2, SMALL], {
        "image": {"shape": [2, 3, 8, 8], "dtype": "float32", "source": "絵"}
    })
    model = save_formula(tmp_path, restore)
    run = write_run(tmp_path, [restore, None, small, wide])
    rows = make_formula_bundles(tmp_path / "made", run, dataset)
    assert [row["name"] for row in rows] == ["値 1", "値 2", "値 3", "値 4"]
    assert [row["bundle"] for row in rows] == ["1", None, "3", None]
    assert rows[0]["reason"] is None and rows[1]["reason"] == LEFT_OUT
    assert "どの値かが分かりません" in rows[3]["reason"]
    assert sorted(path.name for path in (tmp_path / "made").iterdir()) == [
        "1", "3", "formulas.json"
    ]

    # 名前と, 学習の実験の状態を持つ
    bundle = load_bundle(tmp_path / "made" / "1")
    assert bundle.info["name"] == "値 1"
    assert bundle.info["run"]["status"] == "completed"
    fresh = write_pictures(tmp_path / "fresh", 3, 7)
    assert close(values_of(tmp_path / "made" / "1", fresh), model,
                 picture_tensor(fresh, dataset))

    # 移した後も, 一覧から推論パッケージの場所が分かる
    (tmp_path / "made").rename(tmp_path / "moved")
    found = read_formula_bundles(tmp_path / "moved")
    assert found[2] == {**rows[2],
                        "bundle": str((tmp_path / "moved" / "3").resolve())}
    assert found[1] == rows[1]
    assert values_of(found[2]["bundle"], fresh).shape == (3, SMALL)


def test_bundles_made_again(tmp_path: Path) -> None:
    """
    前に作ったものは, 頼まれたときだけ全て作り直し, 関係の無いディレクトリは
    消さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    small = formula_spec("E(image)", [2, SMALL])
    save_formula(tmp_path, small)
    run = write_run(tmp_path, [small, small])
    made = tmp_path / "made"
    make_formula_bundles(made, run, dataset)
    with pytest.raises(FileExistsError, match="既にあります"):
        make_formula_bundles(made, run, dataset)

    # 使う値が減ったら, 前の推論パッケージも残さない
    index = json.loads((run / "formulas" / "index.json").read_text("utf-8"))
    write_index(run, {**index, "formulas": index["formulas"][:1]})
    make_formula_bundles(made, run, dataset, overwrite=True)
    assert not (made / "2").exists() and (made / "1").is_dir()

    # 自分の作ったものではないディレクトリ
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "note.txt").touch()
    with pytest.raises(FileExistsError, match="上書きしません"):
        make_formula_bundles(tmp_path / "mine", run, dataset, overwrite=True)
    assert (tmp_path / "mine" / "note.txt").exists()


@pytest.mark.parametrize("copy_weights", [True, False])
def test_formula_without_weights(tmp_path: Path, copy_weights: bool) -> None:
    """
    測った値から見つけた式のように, 学習した重みの無い式も使えることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    copy_weights: bool
        重みを推論パッケージに写すか

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    spec = formula_spec("2.5 * mean(mean(image, dim=3), dim=2) + 1", [2, 3],
                        models={})
    model = save_formula(tmp_path, spec)
    assert not model.state_dict()
    run = write_run(tmp_path, [spec], weights=False)
    [row] = make_formula_bundles(tmp_path / "made", run, dataset,
                                 copy_weights=copy_weights)
    assert row["reason"] is None
    fresh = write_pictures(tmp_path / "fresh", 3, 7)
    assert close(values_of(tmp_path / "made" / "1", fresh), model,
                 picture_tensor(fresh, dataset))


@pytest.mark.parametrize("change, message", [
    (None, "式で求める値の一覧 (formulas/index.json) がありません"),
    ({"format_version": 2}, "のバージョン 2 は読めません"),
    ({"formulas": [{"name": "値"}]}, "name と formula を持つ値の並びでは"),
    ({"weights": "../w.pt"}, "同じディレクトリのファイルの名前ではありません"),
])
def test_run_checked(
    tmp_path: Path, change: Optional[dict], message: str
) -> None:
    """
    式の一覧の無い実験と, 読めない一覧を, 理由を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: Optional[dict]
        一覧で書き替える項目 (None は一覧の無い実験)
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    dataset = picture_dataset(tmp_path)
    small = formula_spec("E(image)", [2, SMALL])
    save_formula(tmp_path, small)
    run = write_run(tmp_path, [small])
    file = run / "formulas" / "index.json"
    if change is None:
        file.unlink()
    else:
        write_index(run, {**json.loads(file.read_text("utf-8")), **change})
    with pytest.raises(ValueError) as caught:
        make_formula_bundles(tmp_path / "made", run, dataset)
    assert message in str(caught.value)
    assert not (tmp_path / "made").exists()

    # 値 1 つだけを作るときも同じ
    with pytest.raises(ValueError) as caught:
        make_bundle(tmp_path / "one", small, dataset, run)
    assert message in str(caught.value)
