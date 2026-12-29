"""
1 回の計算の全ての時刻を 1 つの .npy に並べたデータの推論で, 時刻ごとの答えを, 計算
ごとの 1 つの .npy に戻せることのテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from ml_inference import infer, read_result, write_result, write_run
from ml_inference.runs import RUNS_KEY
from test_array_reading import SHAPE, make_items, save_folder, train_bundle

OPTION = "split_frames"


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    時刻ごとに分けた配列で学習した推論パッケージを作る関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        pytest の作業のディレクトリを作るもの

    Returns
    ----------
    path: Path
        推論パッケージ
    """
    root = tmp_path_factory.mktemp("runs")
    source = save_folder(root / "learned", make_items(4, 0, (6, *SHAPE)),
                         make_items(4, 1, (6, *SHAPE)))
    path = train_bundle(root, source, **{OPTION: True})

    return path


def save_runs(root: Path, *counts: Optional[int]) -> Path:
    """
    時刻の数の違う計算の .npy を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    *counts: Optional[int]
        計算ごとの時刻の数 (None なら, 時刻の軸の無い 1 件)

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    root.mkdir()
    for index, count in enumerate(counts):
        items = make_items(count or 1, 10 + index)
        np.save(root / f"計算{index}.npy", items if count else items[0])

    return root


def test_each_run_becomes_one_file(bundle: Path, tmp_path: Path) -> None:
    """
    計算ごとの時刻の数を結果に残し, 時刻を先頭の軸に並べた 1 つの .npy に戻せる. 答
    えの無い時刻は NaN になる
    """
    source = save_runs(tmp_path / "new", 5, 3)
    result = infer(bundle, source)
    assert result[RUNS_KEY] == [
        {"name": "計算0", "steps": 5, "empty": 0},
        {"name": "計算1", "steps": 3, "empty": 0},
    ]
    answers = np.stack(result["frame"]["output"])
    result["frame"].at[6, "output"] = None
    write_result(result, tmp_path / "out")
    kept = read_result(tmp_path / "out")
    assert kept[RUNS_KEY] == result[RUNS_KEY]

    # 表の並びを変えても, 時刻の順に並べる
    kept["frame"] = kept["frame"].iloc[::-1]
    held = [np.load(write_run(kept, f"計算{run}", tmp_path / f"{run}.npy"))
            for run in range(2)]
    assert np.array_equal(held[0], answers[:5])
    assert np.isnan(held[1][1]).all()
    assert np.array_equal(held[1][[0, 2]], answers[[5, 7]])
    with pytest.raises(ValueError, match="「計算9」が、この結果にありません"):
        write_run(kept, "計算9", tmp_path / "9.npy")


def test_whole_numbers_can_lack_answers(bundle: Path, tmp_path: Path) -> None:
    """
    整数の答えでも, 答えの無い時刻は NaN になる. 答えが 1 つも無ければ伝える
    """
    result = infer(bundle, save_runs(tmp_path / "new", 3, 2))
    counts = [np.full(SHAPE, step) for step in range(3)]
    result["frame"]["output"] = [counts[0], None, counts[2], None, None]
    write_result(result, tmp_path / "out")
    kept = read_result(tmp_path / "out")
    held = np.load(write_run(kept, "計算0", tmp_path / "0.npy"))
    assert held.shape == (3, *SHAPE) and np.isnan(held[1]).all()
    assert held[2].min() == 2
    with pytest.raises(ValueError, match="答えのある時刻がありません"):
        write_run(kept, "計算1", tmp_path / "1.npy")


def test_one_run_or_one_moment_is_read(bundle: Path, tmp_path: Path) -> None:
    """
    計算の .npy を 1 つだけ渡しても時刻ごとに分け, 今の時刻だけの .npy を渡せば 1 件
    ずつ読む
    """
    source = save_runs(tmp_path / "new", 4)
    result = infer(bundle, source / "計算0.npy")
    assert result[RUNS_KEY] == [{"name": "計算0", "steps": 4, "empty": 0}]
    now = save_runs(tmp_path / "now", None, None)
    for place in (now, now / "計算0.npy"):
        result = infer(bundle, place)
        assert RUNS_KEY not in result
        assert result["frame"]["output"].notna().all()


def test_runs_are_read_after_single_moments(tmp_path: Path) -> None:
    """
    時刻ごとのファイルで学習した後に, 計算の全ての時刻を並べた .npy を渡しても読める
    """
    source = save_folder(tmp_path / "learned", make_items(8, 0),
                         make_items(8, 1))
    path = train_bundle(tmp_path, source)
    result = infer(path, save_runs(tmp_path / "new", 4, 2))
    assert [run["steps"] for run in result[RUNS_KEY]] == [4, 2]
