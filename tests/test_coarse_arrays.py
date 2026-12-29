"""
格子を粗くして学習した数値の配列の推論パッケージに, 元の細かい格子のファイルを渡せる
ことのテスト
"""
from pathlib import Path

import numpy as np
import pytest
import torch

import test_array_reading
from ml_inference import infer, load_bundle, predict, truth_metric
from ml_inference.arrays import coarse_sentence
from ml_inference.runs import RUNS_KEY
from test_array_reading import (
    make_items, save_folder, save_npz, train_bundle
)

pytest.importorskip("ml_eda.coarsen")

# 元の格子と, 1 点にまとめる点の数と, 粗くした格子
FINE, CELLS, COARSE = (8, 6), [2, 3], (4, 2)


def coarse(items: np.ndarray) -> np.ndarray:
    """
    隣り合う点を CELLS ずつ平均する関数

    Parameters
    ----------
    items: np.ndarray
        (件数, 8, 6) の配列

    Returns
    ----------
    means: np.ndarray
        (件数, 4, 2) の配列
    """
    means = items.reshape(len(items), 4, 2, 2, 3).mean(axis=(2, 4))

    return means


def expected(path: Path, items: np.ndarray) -> np.ndarray:
    """
    推論パッケージの式を手で計算した答えを返す関数

    Parameters
    ----------
    path: Path
        train_bundle の推論パッケージ (カーネルの大きさが 1 の畳み込み)
    items: np.ndarray
        (件数, 8, 6) の元の格子の入力

    Returns
    ----------
    answers: np.ndarray
        (件数, 4, 2) の答え
    """
    bundle = load_bundle(path)
    state = bundle.dataset.recipe["item_steps"][-1]["state"]
    scale = bundle.info["model"]["target_scale"]
    weight = torch.randn(
        1, generator=torch.Generator().manual_seed(0)
    ).item()
    moved = (coarse(items) - state["center"][0]) / state["scale"][0]
    answers = moved * weight * scale["scale"][0] + scale["center"][0]

    return answers


@pytest.fixture(autouse=True)
def coarse_recipe(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    学習のレシピに, 格子を粗くする手順を足す関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えを終わりに戻すもの

    Returns
    ----------
    None
    """
    monkeypatch.setitem(test_array_reading.RECIPE, "item_steps", [
        {"op": "coarsen_array", "cells": CELLS}, {"op": "standardize_array"}
    ])


def test_fine_files_are_taken(tmp_path: Path) -> None:
    """
    元の格子の件を, 1 つのファイルでも, 1 件 1 ファイルのフォルダでも, 1 件だけの
    ファイルでも渡せて, 答えが粗い格子で出ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = save_npz(tmp_path / "a.npz", x=make_items(8, 0, FINE),
                      y=make_items(8, 1, FINE))
    path = train_bundle(tmp_path, source)
    new = make_items(3, 2, FINE)
    answers = expected(path, new)
    one = tmp_path / "one.npy"
    np.save(one, new[0])
    places = (
        (save_npz(tmp_path / "new.npz", x=new), answers),
        (save_folder(tmp_path / "new", new) / "inputs", answers),
        (one, answers[:1]),
    )
    for place, wanted in places:
        frame = predict(path, place)
        assert frame["output"].iloc[0].shape == COARSE
        np.testing.assert_allclose(
            np.stack(frame["output"]), wanted, rtol=1e-5
        )

    # 結果の文で, 答えの格子を伝える
    result = infer(path, places[0][0])
    assert (
        "学習で格子を粗くしたので、答えは (4, 2) の格子で出ます。元の (8, 6) の格子"
        "の、軸ごとに 2、3 点ずつが答えの 1 点です。"
    ) in result["sentences"]


def test_truth_becomes_coarse_too(tmp_path: Path) -> None:
    """
    元の格子の正解を, 学習と同じ割合で粗くして比べることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = save_npz(tmp_path / "a.npz", x=make_items(8, 0, FINE),
                      y=make_items(8, 1, FINE))
    path = train_bundle(tmp_path, source)
    new, right = make_items(3, 2, FINE), make_items(3, 3, FINE)
    place = save_npz(tmp_path / "new.npz", x=new, y=right)
    found = truth_metric(path, predict(path, place), place)
    gap = expected(path, new) - coarse(right)
    assert found["value"] == pytest.approx(
        np.sqrt((gap ** 2).mean()), rel=1e-5
    )
    assert "同じ割合で格子を粗くしてから比べています" in found["note"]

    # 形の違う正解の直し方は, 元の格子の形で伝える
    wrong = save_npz(tmp_path / "wrong.npz", x=new, y=coarse(right))
    reason = truth_metric(path, predict(path, wrong), wrong)["reason"]
    assert "学習と同じ (8, 6) の形で保存し直して" in reason


def test_other_grids_are_told_in_the_original_shape(tmp_path: Path) -> None:
    """
    自分で粗くした件を渡すと, 元の格子の形で直し方を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = save_npz(tmp_path / "a.npz", x=make_items(8, 0, FINE),
                      y=make_items(8, 1, FINE))
    path = train_bundle(tmp_path, source)
    place = save_npz(tmp_path / "new.npz", x=coarse(make_items(3, 2, FINE)))
    with pytest.raises(ValueError, match=r"\(件数, 8, 6\) の配列で"):
        predict(path, place)


def test_every_moment_of_a_run_becomes_coarse(tmp_path: Path) -> None:
    """
    計算の全ての時刻を並べた元の格子の .npy も, 時刻ごとに分けて粗くすることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = save_folder(tmp_path / "learned", make_items(8, 0, FINE),
                         make_items(8, 1, FINE))
    path = train_bundle(tmp_path, source)
    runs = tmp_path / "runs"
    runs.mkdir()
    steps = make_items(5, 2, FINE)
    np.save(runs / "計算.npy", steps)
    result = infer(path, runs)
    assert result[RUNS_KEY] == [{"name": "計算", "steps": 5, "empty": 0}]
    np.testing.assert_allclose(
        np.stack(result["frame"]["output"]), expected(path, steps), rtol=1e-5
    )


def test_no_sentence_without_the_step() -> None:
    """
    格子を粗くしていない配列には, 答えの格子の文を付けないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    side = {"shape": [1, 4, 2]}
    info = {"arrays": {"input": side, "target": side}}
    assert coarse_sentence(info, {"target_shape": [1, 4, 2]}) is None
    assert coarse_sentence({}, {"target_shape": [1, 4, 2]}) is None
