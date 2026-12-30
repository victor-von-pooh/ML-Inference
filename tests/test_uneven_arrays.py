"""
長さの違う配列をそろえて学習した推論パッケージが, 答えを渡した件の長さで出し, 一部だ
けに答えた件を伝えることのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
from ml_eda import load_data

import test_array_reading
from ml_inference import infer, load_bundle, predict, truth_metric
from ml_inference.uneven import fit_length, same_lengths
from test_array_reading import save_folder, save_npz, train_bundle
from test_formula_partners import partner_bundle

lengths = pytest.importorskip("ml_eda.lengths")
arrayprep = pytest.importorskip("ml_eda.arrayprep")

# 時刻でない軸の長さと, 学習に使う件の長さ (一番長い 10 にそろう) と, 新しい件の長さ
ROWS, TIMES, FRESH = 4, (6, 10, 8, 7, 9, 10, 8, 6), (5, 10, 17)

# 学習でそろえた長さ
LENGTH = 10

# 同じ答えとみなす幅. 小数の丸めは, まとめて計算するか 1 件ずつ計算するかと, 計算す
# る機器で変わる. 0 に近い答えでは割合だけで比べると細かすぎるので, 差でも見る
CLOSE = {"rtol": 1e-4, "atol": 1e-4}


def waves(
    times: tuple[int, ...], seed: int, last: bool = True, rows: int = ROWS
) -> list[np.ndarray]:
    """
    長さの違う乱数の配列を返す関数

    Parameters
    ----------
    times: tuple[int, ...]
        件ごとの長さ
    seed: int
        乱数の種
    last: bool = True
        時刻の軸を最後に置くか (False なら先頭)
    rows: int = ROWS
        時刻でない軸の長さ

    Returns
    ----------
    items: list[np.ndarray]
        件の並び (値は 0 から遠い. 埋めた 0 と区別するため)
    """
    random = np.random.default_rng(seed)
    items = [random.normal(10.0, 2.0, (rows, time)) for time in times]

    return items if last else [item.T for item in items]


def expected(path: Path, item: np.ndarray, last: bool = True) -> np.ndarray:
    """
    推論パッケージの式を手で計算した答えを返す関数

    Parameters
    ----------
    path: Path
        train_bundle の推論パッケージ (カーネルの大きさが 1 の畳み込み)
    item: np.ndarray
        元の長さの 1 件
    last: bool = True
        時刻の軸が最後か (False なら先頭)

    Returns
    ----------
    answer: np.ndarray
        1 件と同じ形の答え
    """
    bundle = load_bundle(path)
    state = bundle.dataset.recipe["item_steps"][-1]["state"]
    scale = bundle.info["model"]["target_scale"]
    values = item if last else item.T
    center, spread = (
        np.reshape(state[name], (-1, 1)) for name in ("center", "scale")
    )
    weight = torch.load(path.parent / "w.pt")["nodes.mix.weight"][..., 0]
    moved = weight.numpy().T @ ((values - center) / spread)
    answer = moved * np.reshape(scale["scale"], (-1, 1)) + np.reshape(
        scale["center"], (-1, 1)
    )

    return answer if last else answer.T


@pytest.mark.parametrize("last", [True, False])
def test_answers_have_the_given_length(tmp_path: Path, last: bool) -> None:
    """
    短い件の答えは渡した長さになり, 学習より長い件は, 答えた部分を件の理由と結果の文
    で伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    last: bool
        時刻の軸が最後か

    Returns
    ----------
    None
    """
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "learned", waves(TIMES, 0, last), waves(TIMES, 1, last)
    ))
    items = waves(FRESH, 2, last)
    result = infer(path, save_folder(tmp_path / "new", items))
    frame, axis = result["frame"], 1 if last else 0
    assert [answer.shape[axis] for answer in frame["output"]] == [5, 10, 10]
    for item, answer in zip(items, frame["output"]):
        part = item[:, :LENGTH] if last else item[:LENGTH]
        np.testing.assert_allclose(
            answer, expected(path, part, last), **CLOSE
        )
    assert [*frame["length"]] == [*FRESH]
    assert [*frame["status"]] == ["ok"] * 3
    assert [*frame["reason"]] == ["", "", (
        "入力の配列の長さは 17 ですが、先頭の 10 だけから答えを出しています。"
    )]
    assert result["sentences"][1] == (
        "1 件の入力の配列は、学習でそろえた長さの 10 より長いので、先頭の 10 だけ"
        "から答えを出しています。残りの部分は使っていないので、全体の答えが要るとき"
        "は、10 ごとのファイルに分けて渡してください。"
    )


@pytest.mark.parametrize("fill", [*lengths.FILLS])
@pytest.mark.parametrize("cut", [*lengths.CUTS])
def test_lengths_are_fitted_as_learned(
    tmp_path: Path, fill: str, cut: str
) -> None:
    """
    並べたファイルの件も, 1 件だけのファイルも, 学習で選べる埋め方と残す所の全てで,
    モデルに渡す値が学習のときと同じことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fill: str
        短い件の埋め方
    cut: str
        長い件の残す所

    Returns
    ----------
    None
    """
    items = waves(TIMES, 0)
    learned = load_data(save_folder(tmp_path / "learned", items), folders=(
        "class"
    ), item_length=LENGTH - 1, length_fill=fill, length_cut=cut)
    info = {"arrays": learned.source["arrays"], "source": learned.source}
    side = info["arrays"]["input"]
    for row, item in enumerate(items):
        np.save(tmp_path / "many.npy", np.stack([item] * 3))
        np.save(tmp_path / "one.npy", item)
        many = same_lengths(load_data(tmp_path / "many.npy"), info)
        for given in (
            many.item_loader(2),
            arrayprep.array_item(tmp_path / "one.npy", side)
        ):
            assert given.shape == (ROWS, LENGTH - 1)
            np.testing.assert_array_equal(given, learned.item_loader(row))


@pytest.mark.parametrize("fill", [*lengths.FILLS])
def test_odd_values_are_filled_as_learned(fill: str) -> None:
    """
    値の無い位置か無限大のある件と, 複素数の件も, ML-EDA と同じ値で埋めることと, 知ら
    ない埋め方では止まることを確認する関数

    Parameters
    ----------
    fill: str
        短い件の埋め方

    Returns
    ----------
    None
    """
    fitted = {"axis": 1, "length": 5, "fill": fill, "cut": "start"}
    for item in (
        np.array([[1, 2, 6], [np.nan, 4, 8], [np.inf, 1, 1], [np.nan] * 3]),
        np.array([[1 + 1j, 3 - 5j], [2j, 4]], dtype="complex64")
    ):
        even = fit_length(item, fitted)
        known = arrayprep.fit_length(item, fitted)
        assert even.dtype == known.dtype
        np.testing.assert_array_equal(even, known)
    with pytest.raises(ValueError, match="「median」で学習した"):
        fit_length(item, {**fitted, "fill": "median"})


def test_center_is_told(tmp_path: Path) -> None:
    """
    真ん中を残して学習したときは, 答えた部分も真ん中だと伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "learned", waves(TIMES, 0), waves(TIMES, 1)
    ), item_length=8, length_cut="center")
    [item] = waves((14,), 2)
    frame = predict(path, save_folder(tmp_path / "new", [item]))
    np.testing.assert_allclose(
        frame["output"].iloc[0], expected(path, item[:, 3:11]), **CLOSE
    )
    assert "の長さは 14 ですが、真ん中の 8 だけから" in frame["reason"].iloc[0]


def test_filled_part_is_not_compared(tmp_path: Path) -> None:
    """
    正解との比べに, 埋めた所を数えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "learned", waves(TIMES, 0), waves(TIMES, 1)
    ))
    items, right = waves(FRESH, 2), waves(FRESH, 3)
    place = save_folder(tmp_path / "new", items, right)
    found = truth_metric(path, predict(path, place), place)
    errors = [np.sqrt(np.mean((
        expected(path, item[:, :LENGTH]) - target[:, :LENGTH]
    ) ** 2)) for item, target in zip(items, right)]
    assert found["rows"] == 3
    frame = infer(path, place)["frame"]
    np.testing.assert_allclose(frame["rmse"], errors, **CLOSE)


@pytest.mark.parametrize("time", [5, 10, 17])
def test_stacked_items_are_fitted_too(tmp_path: Path, time: int) -> None:
    """
    全ての件を並べたファイルと 1 件だけのファイルも, 学習と違う長さで渡せて, 同じ答
    えになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    time: int
        新しい件の長さ

    Returns
    ----------
    None
    """
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "learned", waves(TIMES, 0), waves(TIMES, 1)
    ))
    items, right = (np.stack(waves((time,) * 3, seed)) for seed in (2, 3))
    np.save(tmp_path / "many.npy", items)
    np.save(tmp_path / "one.npy", items[0])
    runs = save_folder(tmp_path / "runs", [items])
    known = infer(path, save_folder(tmp_path / "known", items, right))
    pack = infer(path, save_npz(tmp_path / "new.npz", x=items, y=right))
    assert pack["truth_metric"]["value"] == pytest.approx(
        known["truth_metric"]["value"], rel=1e-4
    )
    for frame in (pack["frame"], *(predict(path, place) for place in (
        tmp_path / "many.npy", tmp_path / "one.npy", runs,
        load_data(tmp_path / "new.npz")
    ))):
        assert len(frame) in (1, 3) and set(frame["length"]) == {time}
        for row, wanted in zip(
            frame.itertuples(), known["frame"].itertuples()
        ):
            assert row.output.shape == (ROWS, min(time, LENGTH))
            np.testing.assert_allclose(row.output, wanted.output, **CLOSE)
            assert row.reason == wanted.reason
            assert ("だけから" in row.reason) == (time > LENGTH)


def test_free_axis_is_told(tmp_path: Path) -> None:
    """
    時刻でない軸の長さが違うときは, 直し方と一緒に, 長さが違ってよい軸を伝えることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "learned", waves(TIMES, 0), waves(TIMES, 1)
    ))
    items = waves((8,) * 2, 2, rows=3)
    places = {2: save_folder(tmp_path / "new", items),
              3: save_npz(tmp_path / "new.npz", x=np.stack(items))}
    for axis, place in places.items():
        with pytest.raises(ValueError) as found:
            predict(path, place)
        assert "チャンネルの数が 3 (学習は 4)" in str(found.value)
        assert f"。{axis} 番目の軸の長さは、学習と違っていてもかまいません。" in (
            str(found.value)
        )


def test_axis_of_length_one_is_not_filled(tmp_path: Path) -> None:
    """
    1 件に足した長さ 1 の軸を, 長さが 1 の件の並びとみなして埋めないことを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    items = [item[0] for item in waves(TIMES, 0)]
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "learned", items, [item[0] for item in waves(TIMES, 1)]
    ))
    np.save(tmp_path / "row.npy", items[0][None])
    np.save(tmp_path / "column.npy", items[0][:, None])
    [answer] = predict(path, tmp_path / "row.npy")["output"]
    assert answer.shape == (6,)
    with pytest.raises(ValueError, match="形が、学習と違います"):
        predict(path, tmp_path / "column.npy")


@pytest.mark.parametrize("method, points", [("mean", 3), ("point", 2)])
def test_coarse_answers_are_cut_by_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, points: int
) -> None:
    """
    格子も粗くして学習したときは, 元の値を使った点までの答えを残し, 正解も同じ点で比
    べることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        レシピの差し替えを終わりに戻すもの
    method: str
        粗くするときのまとめ方
    points: int
        長さ 5 の件の答えに残る点の数

    Returns
    ----------
    None
    """
    monkeypatch.setitem(test_array_reading.RECIPE, "item_steps", [
        {"op": "coarsen_array", "cells": [2], "method": method},
        {"op": "standardize_array"}
    ])
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "learned", waves(TIMES, 0), waves(TIMES, 1)
    ))
    items, right = waves(FRESH, 2), waves(FRESH, 3)
    result = infer(path, save_folder(tmp_path / "new", items, right))
    answers, errors = result["frame"]["output"], result["frame"]["rmse"]
    assert [answer.shape for answer in answers] == [
        (ROWS, points), (ROWS, 5), (ROWS, 5)
    ]
    fitted = load_bundle(path).dataset.info["arrays"]["target"]["fitted"]
    for answer, target, error in zip(answers, right, errors):
        cells = arrayprep.fit_length(target, fitted).reshape(ROWS, 5, 2)
        coarse = cells.mean(axis=2) if method == "mean" else cells[..., 1]
        gap = answer - coarse[:, :answer.shape[1]]
        assert error == pytest.approx(np.sqrt((gap ** 2).mean()), rel=1e-4)


def test_unknown_length_of_answers_is_told(tmp_path: Path) -> None:
    """
    入力と正解の長さが別々のときは, 正解を渡せば答えを正解の長さにし, 渡さなければ長
    さが分からないと伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    longer = tuple(time * 2 + index % 3 for index, time in enumerate(TIMES))
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "learned", waves(TIMES, 0), waves(longer, 1)
    ))
    items, size = waves((5, 10), 2), max(longer)
    told = "答えの元の長さは、渡したデータからは分かりません。"
    alone = infer(path, save_folder(tmp_path / "alone", items))
    assert [answer.shape for answer in alone["frame"]["output"]] == (
        [(ROWS, size)] * 2
    )
    assert alone["sentences"][1] == (
        f"{told}どの件の答えも、学習でそろえた長さの {size} のままです。短い件の答"
        "えの後ろには、埋めた所への答えも入っています。"
    )
    both = infer(path, save_folder(
        tmp_path / "both", items, waves((11, 21), 3)
    ))
    assert [answer.shape for answer in both["frame"]["output"]] == [
        (ROWS, 11), (ROWS, 21)
    ]
    assert not any(told in sentence for sentence in both["sentences"])

    # 短い件が無ければ, 埋めた所への答えも無い
    full = infer(path, save_folder(tmp_path / "full", waves((10,), 2)))
    assert not any(told in sentence for sentence in full["sentences"])


def write_kinds(
    root: Path, way: str, times: tuple[int, ...], seed: int
) -> Path:
    """
    同じ長さの force と speed と moved を, 決めた置き方で置く関数

    Parameters
    ----------
    root: Path
        置くフォルダ
    way: str
        folder (1 件 1 ファイル), stacked (種類ごとに 1 つのファイル), npz のどれか
    times: tuple[int, ...]
        件ごとの長さ
    seed: int
        乱数の種

    Returns
    ----------
    place: Path
        推論に渡す場所
    """
    root.mkdir(parents=True)
    kinds: dict[str, Any] = {"force": waves(times, seed),
                             "speed": waves(times, seed + 1, rows=2),
                             "moved": waves(times, seed + 2)}
    if way == "npz":
        place = save_npz(root / "sets.npz", **kinds)
        return place
    for name, items in kinds.items():
        if way == "stacked":
            np.save(root / f"{name}.npy", np.stack(items))
            continue
        (root / name).mkdir()
        for index, item in enumerate(items):
            np.save(root / name / f"{index:03d}.npy", item)

    return root


@pytest.mark.parametrize("formula, names, label", [
    ("E(main) + D(one)", ("main", "one"), "入力の配列"),
    ("E(one)", ("one",), "「speed」の配列")
])
def test_kinds_are_told_once(
    tmp_path: Path, formula: str, names: tuple[str, ...], label: str
) -> None:
    """
    同じ長さの種類の配列を組にしたときは, 切ったことを 1 度だけ伝え, どの置き方でも同
    じ値になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    names: tuple[str, ...]
        式の入力の名前
    label: str
        切ったことを伝える配列の呼び方

    Returns
    ----------
    None
    """
    bundle, _ = partner_bundle(tmp_path, load_data(
        write_kinds(tmp_path / "learned", "folder", TIMES, 0),
        loader="array_folder", folders="pair", input="force", target="moved"
    ), formula, names=names)
    results = [infer(bundle, write_kinds(tmp_path / way, way, (17,) * 3, 5))
               for way in ("folder", "stacked", "npz")]
    told = f"{label}の長さは 17 ですが、先頭の 10 だけから答えを出しています。"
    for result in results:
        assert [*result["frame"]["reason"]] == [told] * 3
        assert sum(
            "そろえた長さ" in sentence for sentence in result["sentences"]
        ) == 1
        np.testing.assert_allclose(
            np.stack([*result["frame"]["output"]]),
            np.stack([*results[0]["frame"]["output"]]), **CLOSE
        )


@pytest.mark.parametrize("column", [None, "length"])
def test_other_bundles_are_left(
    tmp_path: Path, column: Optional[str]
) -> None:
    """
    長さをそろえずに学習した推論パッケージでは, 渡したデータを変えず, 今までどおり形の
    違いを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    column: Optional[str]
        渡したデータに足す列 (None なら足さない)

    Returns
    ----------
    None
    """
    path = train_bundle(tmp_path, save_folder(
        tmp_path / "learned", waves((8,) * 8, 0), waves((8,) * 8, 1)
    ))
    items = np.stack(waves((8,) * 3, 2))
    data = load_data(save_npz(tmp_path / "new.npz", x=items))
    if column is not None:
        data.frame[column] = 99
    assert same_lengths(data, load_bundle(path).dataset.info) is data
    [answer, *_] = predict(path, tmp_path / "new.npz")["output"]
    assert answer.shape == (ROWS, 8)
    with pytest.raises(ValueError, match="形が、学習と違います"):
        predict(path, save_npz(tmp_path / "long.npz", x=np.stack(
            waves((9,) * 3, 2)
        )))
