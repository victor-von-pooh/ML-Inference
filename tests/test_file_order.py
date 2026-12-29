"""
続けて撮った写真を, 名前の順のまま違う時刻の組にして計算しないかのテスト
"""
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pytest
from test_formula_beside import IMAGE, pixels_of
from test_formula_near import (
    AFTER, LENGTH, MODELS, answers, runs_bundle, runs_dataset, write_runs
)
from test_formulas import close, formula_spec, save_formula

from ml_inference import infer, make_bundle, predict
from ml_inference.file_order import is_numbered, number_jump

# 1 回が 5 枚なので, 7 から始めると 11 までになり, 桁が増える所をまたぐ
FIRST = 7


def renamed(folder: Path, name: Callable[[int, int], str],
            by_name: bool = False) -> Path:
    """
    続けて撮った 2 回の写真を, 名前を付け替えて置く関数

    Parameters
    ----------
    folder: Path
        作るフォルダ
    name: Callable[[int, int], str]
        回の番号と, 回の中の何枚目かから, 拡張子を除いた名前を返す関数
    by_name: bool = False
        表の行も, フォルダの一覧と同じ名前の順に書くか (省くと撮った順)

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    write_runs(folder, 2, 7)
    table = pd.read_csv(folder / "metadata.csv")
    names = [f"{name(int(run), int(at))}.png"
             for run, at in zip(table["回"], table["時刻"])]
    for old, new in zip(table["file_name"], names):
        (folder / old).rename(folder / f"new_{new}")
    for new in names:
        (folder / f"new_{new}").rename(folder / new)
    table["file_name"] = names
    if by_name:
        table = table.sort_values("file_name")
    table.to_csv(folder / "metadata.csv", index=False)

    return folder


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple:
    """
    次の写真を使う式の推論パッケージを作るフィクスチャ

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        一時ディレクトリを作るもの

    Returns
    ----------
    trained: tuple
        推論パッケージ, 同じ重みのモデル, データセット
    """
    root = tmp_path_factory.mktemp("order")
    bundle, model = runs_bundle(root, "E(image) - E(after)",
                                {**IMAGE, **AFTER}, False)

    return bundle, model, root / "dataset"


@pytest.mark.parametrize("by_name", [False, True])
def test_uneven_digits_refused(
    trained: tuple, tmp_path: Path, by_name: bool
) -> None:
    """
    名前の数字の桁がそろわず, 同じ回の写真を撮った順に読めないときは, 表がどの順でも
    計算しないで, 名前の付け方を伝える

    Parameters
    ----------
    trained: tuple
        推論パッケージ, モデル, データセット
    tmp_path: Path
        一時ディレクトリ
    by_name: bool
        表の行も名前の順に書いてあるか

    Returns
    ----------
    None
    """
    fresh = renamed(tmp_path / "fresh",
                    lambda run, at: f"{run}_{at + FIRST}", by_name)
    with pytest.raises(ValueError) as found:
        predict(trained[0], fresh)
    assert str(found.value) == (
        "フォルダのファイルは名前の順に読むので、0_11.png の次の行は 0_7.png で"
        "す。名前の数字の大きさの順ではありません。名前の数字の桁をそろえて (00"
        "02、0010) 渡し直してください。"
    )


@pytest.mark.parametrize("name", [
    lambda run, at: f"{run}_{at + FIRST:02}",
    # 回の番号の桁は, そろっていなくてもよい (回の順は答えに影響しない)
    lambda run, at: f"{run + 9}_{at + FIRST:02}",
    lambda run, at: f"{run}_{at / 4}"
])
def test_even_digits_computed(
    trained: tuple, tmp_path: Path, name: Callable[[int, int], str]
) -> None:
    """
    撮った順に並ぶ名前では, 次の写真と組にして計算し, 注意も出さない

    Parameters
    ----------
    trained: tuple
        推論パッケージ, モデル, データセット
    tmp_path: Path
        一時ディレクトリ
    name: Callable[[int, int], str]
        名前の付け方

    Returns
    ----------
    None
    """
    bundle, model, dataset = trained
    fresh = renamed(tmp_path / "fresh", name)
    result = infer(bundle, fresh)
    now = np.flatnonzero(np.arange(2 * LENGTH) % LENGTH < LENGTH - 1)
    rows = result["frame"]
    assert np.flatnonzero(rows["status"] == "ok").tolist() == now.tolist()
    pixels = pixels_of(fresh, dataset)
    assert close(answers(rows), model, pixels[now], pixels[now + 1])
    assert result["outside_sentences"] == []


def test_unclear_names_are_told(trained: tuple, tmp_path: Path) -> None:
    """
    名前の数字だけでは順が決まらない写真を, 表とは違う順に読んだときは, 計算したう
    えで, 結果に注意を残す. 表と同じ順なら何も言わない

    Parameters
    ----------
    trained: tuple
        推論パッケージ, モデル, データセット
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分けて書いた日と月が, どちらも変わる名前と, 数字の無い名前
    for place, name in enumerate((
        lambda run, at: f"{run}_{5 - at:02}-{at + 1:02}",
        lambda run, at: f"{run}_{'edcba'[at]}"
    )):
        fresh = renamed(tmp_path / f"fresh{place}", name)
        result = infer(trained[0], fresh)
        assert result["summary"]["predicted"] == 2 * (LENGTH - 1)
        told = result["outside_sentences"]
        assert len(told) == 1 and told[0] in result["sentences"]
        assert "表 (metadata.csv) の順とは違います。" in told[0]
        assert "違う時刻の行を組にして計算しています。" in told[0]

        table = pd.read_csv(fresh / "metadata.csv")
        table.sort_values("file_name").to_csv(
            fresh / "metadata.csv", index=False
        )
        result = infer(trained[0], fresh)
        assert result["outside_sentences"] == []


def test_order_is_not_asked(tmp_path: Path) -> None:
    """
    時刻の列でも回を区切る式と, 前後の行を使わない式では, 名前の順を確かめない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = runs_dataset(tmp_path, clock=True)
    fresh = renamed(tmp_path / "fresh", lambda run, at: f"{run}_{at + FIRST}")

    # 名前の順では時刻が 3, 4, 0, 1, 2 と並ぶので, 4 の行を次の 0 の行と組にしない
    for formula, inputs, count in (
        ("E(after)", AFTER, 6), ("E(image)", IMAGE, 10)
    ):
        spec = formula_spec(formula, [2, 2], inputs, MODELS)
        model = save_formula(tmp_path, spec)
        bundle = tmp_path / next(iter(inputs))
        make_bundle(bundle, spec, dataset, tmp_path / "w.pt")
        result = infer(bundle, fresh)
        assert result["summary"]["predicted"] == count
        assert result["outside_sentences"] == []
        rows, pixels = result["frame"], pixels_of(fresh, dataset)
        now = np.flatnonzero(rows["status"] == "ok")
        assert close(answers(rows), model, pixels[now + (count == 6)])


@pytest.mark.parametrize("names, jump", [
    (["2.png", "10.png"], None),
    (["10.png", "2.png"], ("10.png", "2.png")),
    (["07.png", "7.png", "8.png"], None),
    (["a/10.png", "a/2.png"], ("a/10.png", "a/2.png")),
    # 小数は 1 つの数とみなす
    (["0.25.png", "0.5.png"], None),
    # 数字のほかの部分が違う名前は比べない
    (["left_10.png", "right_2.png"], None),
    (["a_10.png", "a_9x.png", "a_9.png"], ("a_9x.png", "a_9.png")),
    # float では同じ値になる桁の時刻
    (["1798529133532296702.png", "1798529133532296701.png"],
     ("1798529133532296702.png", "1798529133532296701.png")),
    (["12-29_10-00.png", "12-29_9-05.png"],
     ("12-29_10-00.png", "12-29_9-05.png"))
])
def test_jumps_of_numbers(names: list, jump: tuple) -> None:
    """
    名前の数字のほかの部分が同じ件だけで, 前の件より数が小さくなる所を見つける

    Parameters
    ----------
    names: list
        読んだ順のファイルの場所
    jump: tuple
        見つける 2 つの場所 (無ければ None)

    Returns
    ----------
    None
    """
    assert number_jump(names) == jump


@pytest.mark.parametrize("names, numbered", [
    (["0_07.png", "0_08.png"], True),
    (["0_07.png", "1_08.png"], False),
    (["0.12.png", "0.7.png"], False),
    (["a.png", "b.png"], False),
    (["a_1.png", "b_2.png"], False)
])
def test_names_with_one_number(names: list, numbered: bool) -> None:
    """
    名前の 1 か所の整数だけが違うときに限り, 数字で順が決まるとみなす

    Parameters
    ----------
    names: list
        ファイルの場所
    numbered: bool
        数字で順が決まるか

    Returns
    ----------
    None
    """
    assert is_numbered(names) == numbered
