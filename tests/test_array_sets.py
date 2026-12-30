"""
1 件に何種類かの数値の配列を使う推論パッケージに, 学習と違う置き方のデータを渡すテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from ml_eda import load_data
from test_formula_partners import partner_bundle

from ml_inference import describe_bundle, load_bundle, predict
from ml_inference.array_sets import held_names, lacking_advice
from ml_inference.arrayinput import READS_PACKS, missing_target
from ml_inference.predict import read_source

# 学習に使う件の数と, 新しい件の数
COUNT, FRESH = 12, 3

# 1 つずつの配列を置く場所. npz は全ての種類を 1 つのファイルに入れ, stacked は種類
# ごとに 1 つのファイル (force.npy) に全ての件を入れ, packs は計算ごとに 1 つの .npz
# に入れる (読めない ML-EDA では確かめない)
PLACES = {
    "folder": "{kind}/{index:03}.npy", "runs": "run_{index:03}/{kind}.npy",
    "name": "{index:03}_{kind}.npy"
}

# 置き方の全て
WAYS = ("npz", "stacked", *PLACES, *(["packs"] if READS_PACKS else []))

# 学習のときの読み込みの設定
NAMES = {"input": "force", "target": "moved"}

# 件の配列, 形の配列, 温度の配列を全て使う式
FORMULA = "E(main) + D(one) + two[:, 0, :2]"


def write_sets(
    root: Path, way: str, kinds: tuple[str, ...], count: int = FRESH,
    seed: int = 1, names: Optional[dict] = None
) -> Path:
    """
    種類ごとの配列を, 決めた置き方で置く関数

    Parameters
    ----------
    root: Path
        置くフォルダ
    way: str
        置き方 (WAYS のどれか)
    kinds: tuple[str, ...]
        置く種類 (同じ種類と種なら, 置き方が違っても同じ値)
    count: int = FRESH
        件の数
    seed: int = 1
        乱数の種
    names: Optional[dict] = None
        種類の名前を変えて置くときの, 新しい名前

    Returns
    ----------
    place: Path
        推論に渡す場所
    """
    values = {(names or {}).get(kind, kind): np.random.default_rng(
        [seed, sum(kind.encode())]
    ).random((count, 8, 8), dtype=np.float32) for kind in kinds}
    root.mkdir(parents=True, exist_ok=True)
    if way == "npz":
        place = root / "sets.npz"
        np.savez(place, **values)
        return place
    for index in range(count if way == "packs" else 0):
        np.savez(root / f"run_{index:03}.npz", **{
            kind: items[index] for kind, items in values.items()
        })
    for kind, items in values.items():
        if way == "stacked":
            np.save(root / f"{kind}.npy", items)
        for index, item in enumerate(items if way in PLACES else []):
            path = root / PLACES[way].format(kind=kind, index=index)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, item)

    return root


def sets_bundle(
    root: Path, way: str, folders: str = "pair", formula: str = FORMULA,
    kinds: tuple[str, ...] = ("force", "shape", "heat", "moved")
) -> Path:
    """
    決めた置き方の配列で学習した, 式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    way: str
        置き方
    folders: str = "pair"
        フォルダを読むときの, 読み込みの設定 folders (まとめた配列では使わない)
    formula: str = FORMULA
        式
    kinds: tuple[str, ...] = ("force", "shape", "heat", "moved")
        置く種類

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    place = write_sets(root / "train", way, kinds, COUNT, 0)
    options: dict[str, Any] = {"extra_arrays": True} if way == "npz" else {
        "folders": way if way == "stacked" else folders
    }
    data = load_data(
        place, loader="array_file" if way == "npz" else "array_folder",
        **NAMES, **options
    )

    # 組の配列は読んだ順に並ぶので, 式の名前を種類で決める
    order = {"shape": "one", "heat": "two"}
    names = ("main", *(order[item["place"]]
                       for item in data.source["paired_arrays"]))
    bundle, _ = partner_bundle(root, data, formula, names=names)

    return bundle


@pytest.mark.parametrize("trained", WAYS)
def test_same_values_in_every_layout(tmp_path: Path, trained: str) -> None:
    """
    どの置き方で学習しても, どの置き方の新しいデータでも, 同じ件の数と同じ値になる.
    正解の配列と, 学習に無かった配列が混ざっていてもよい

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    trained: str
        学習のときの置き方

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, trained)
    used = ("force", "shape", "heat")
    known = predict(bundle, write_sets(tmp_path / "known", trained, used))
    assert [*known["status"]] == ["ok"] * FRESH
    for way in WAYS:
        for extra in ((), ("moved",), ("memo",), ("moved", "memo")):
            place = tmp_path / "-".join((way, *extra))
            rows = predict(bundle, write_sets(place, way, (*used, *extra)))
            assert [*rows["status"]] == ["ok"] * FRESH, (way, extra)
            assert np.array_equal(np.stack([*rows["output"]]),
                                  np.stack([*known["output"]])), (way, extra)


@pytest.mark.parametrize("folders, trained, fresh", [
    ("pair_folder", "folder", "runs"), ("pair_file", "runs", "folder"),
    ("pair_file", "name", "npz")
])
def test_way_chosen_for_training(
    tmp_path: Path, folders: str, trained: str, fresh: str
) -> None:
    """
    学習のときに組にする所を決めていても, 違う置き方の新しいデータを読める. 推論のと
    きに決めた設定は替えない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    folders: str
        学習のときの, 読み込みの設定 folders
    trained: str
        学習のときの置き方
    fresh: str
        新しいデータの置き方

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, trained, folders)
    used = ("force", "shape", "heat")
    known = predict(bundle, write_sets(tmp_path / "known", trained, used))
    place = write_sets(tmp_path / "fresh", fresh, used)
    rows = predict(bundle, place)
    assert np.array_equal(np.stack([*rows["output"]]),
                          np.stack([*known["output"]]))
    if fresh != "npz":
        with pytest.raises(ValueError):
            predict(bundle, place, options={"folders": folders})


@pytest.mark.skipif(not READS_PACKS, reason="1 件の .npz を読めない ML-EDA")
@pytest.mark.parametrize("trained", WAYS)
def test_npz_of_one_run(tmp_path: Path, trained: str) -> None:
    """
    計算 1 回の配列を入れた .npz は, どの置き方で学習していても 1 件として読む. 使う
    配列が無い .npz のフォルダでは, .npz への足し方を伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    trained: str
        学習のときの置き方

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, trained)
    used = ("force", "shape", "heat")
    known = predict(bundle, write_sets(tmp_path / "known", trained, used))
    place = write_sets(tmp_path / "runs", "packs", (*used, "moved"))
    [output] = predict(bundle, place / "run_001.npz")["output"]
    assert np.allclose(output, known["output"].iloc[1], atol=1e-6)

    place = write_sets(tmp_path / "lost", "packs", ("force", "heat"))
    for spot in (place, place / "run_001.npz"):
        with pytest.raises(ValueError) as found:
            predict(bundle, spot)
        text = str(found.value)
        assert f"{spot.name} に、この推論パッケージが使う配列 shape が" in text
        assert "のフォルダに" not in text


def test_advice_for_single_values(tmp_path: Path) -> None:
    """
    配列のはずの名前に 1 つの値か文字が入っている .npz では, 数値でないとは言わず, 違
    いに合った直し方を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    info = {"source": {"paired_arrays": [
        {"main": "force", "place": "shape", "column": "shape",
         "shape": [8, 8]}
    ]}}
    pack = tmp_path / "run_000.npz"
    single = "学習のときの (8, 8) の配列と違います。"
    broken = "数値の配列として読めません (型 <U5)。"
    for value, one, many in (
        (np.array(3.0), f" 1 つだけの値で、{single}",
         f" 1 件に 1 つの値で、{single}"),
        (np.array("steel"), broken, broken)
    ):
        np.savez(pack, force=np.ones((8, 8)), shape=value)
        for place, told in ((pack, f"shape は{one}"),
                            (tmp_path, f"run_000.npz/shape は{many}")):
            advice = lacking_advice(place, info, ["force", "shape"], ["shape"])
            assert advice.startswith(told), advice


@pytest.mark.parametrize("trained", ["npz", "stacked", "folder"])
def test_file_is_all_items_or_one(tmp_path: Path, trained: str) -> None:
    """
    種類ごとに 1 つのファイルは, 先頭の軸があれば全ての件, 無ければ 1 件として読む.
    名前の順で先に来る, 軸の数の違う配列では決めない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    trained: str
        学習のときの置き方

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, trained)
    used = ("force", "shape", "heat")
    known = predict(bundle, write_sets(tmp_path / "known", trained, used))
    place = write_sets(tmp_path / "all", "stacked", used)
    np.save(place / "area.npy", np.ones((FRESH, 5), dtype=np.float32))
    rows = predict(bundle, place)
    assert np.array_equal(np.stack([*rows["output"]]),
                          np.stack([*known["output"]]))
    (tmp_path / "one").mkdir()
    for kind in used:
        np.save(tmp_path / "one" / f"{kind}.npy",
                np.load(place / f"{kind}.npy")[1])
    [output] = predict(bundle, tmp_path / "one")["output"]
    assert np.allclose(output, known["output"].iloc[1], atol=1e-6)


def test_chosen_options_are_kept(tmp_path: Path) -> None:
    """
    推論のときに選んだ読み込みの設定を, 学習のときの名前や設定で替えないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = load_bundle(sets_bundle(tmp_path, "folder"))
    used = ("force", "shape", "heat")
    place = write_sets(tmp_path / "fresh", "npz", used)
    with pytest.raises(ValueError, match="どの配列が入力かを決められません"):
        read_source(bundle, place, {"extra_arrays": False})

    # 名前を変えて保存した入力の配列は, 選べる配列を伝え, 選べば読める
    place = write_sets(tmp_path / "renamed", "npz", used,
                       names={"force": "load"})
    with pytest.raises(ValueError) as found:
        read_source(bundle, place)
    text = str(found.value)
    assert "ある配列 (load、shape、heat) から選び直してください" in text
    assert text.endswith("入力を force という名前で保存し直しても読めます。")
    data = read_source(bundle, place, {"input": "load"})
    assert len(data.frame) == FRESH and {"shape", "heat"} <= {*data.frame}


@pytest.mark.parametrize("trained", ["npz", "folder"])
@pytest.mark.parametrize("way, kinds, lacking", [
    ("npz", ("force", "heat"), "shape"), ("npz", ("force",), "shape、heat"),
    ("npz", ("heat",), "force、shape"), ("npz", ("moved",), "force、shape、heat"),
    ("npz", ("shape", "heat"), "force"),
    ("folder", ("force", "heat"), "shape"),
    ("folder", ("force",), "shape、heat"), ("folder", ("heat",), "force、shape"),
    ("folder", ("shape", "heat"), "force"),
    ("runs", ("force", "heat"), "shape"), ("runs", ("force",), "shape、heat"),
    ("name", ("force",), "shape、heat"),
    ("stacked", ("force", "heat"), "shape"),
    ("stacked", ("force",), "shape、heat"),
    ("stacked", ("moved",), "force、shape、heat"),
])
def test_lacking_arrays_are_named(
    tmp_path: Path, trained: str, way: str, kinds: tuple, lacking: str
) -> None:
    """
    使う配列が足りないときは, 名前を全て並べ, 渡された置き方での足し方を伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    trained: str
        学習のときの置き方
    way: str
        新しいデータの置き方
    kinds: tuple
        新しいデータにある配列
    lacking: str
        足りない配列の名前

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, trained)
    order = [item["column"]
             for item in describe_bundle(bundle)["materials"][1:]]
    named = sorted(lacking.split("、"), key=["force", *order].index)
    place = write_sets(tmp_path / "fresh", way, kinds)
    with pytest.raises(ValueError) as found:
        predict(bundle, place)
    text = str(found.value)
    assert text.startswith(
        f"{place.name} に、この推論パッケージが使う配列 {'、'.join(named)} "
        "がありません。"
    ), text
    listed = "、".join(["force", *order])
    assert {"npz": f"{listed} の配列を、件の順をそろえて 1 つの .npz に",
            "folder": f"{listed} の 3 つのフォルダに",
            "name": f"{listed} の 3 つのフォルダに",
            "runs": f"計算ごとのフォルダに、{listed} という名前の .npy",
            "stacked": f"{listed} という名前の .npy を、全てこのフォルダに"}[
        way
    ] in text


def new_arrays(root: Path, way: str, **changed: Any) -> Path:
    """
    3 種類の配列の一部を替えて, まとめた配列か .npz に置く関数

    Parameters
    ----------
    root: Path
        置くフォルダ
    way: str
        置き方 (stacked か npz)
    **changed: Any
        替える配列 (None なら置かない)

    Returns
    ----------
    place: Path
        推論に渡す場所
    """
    held = {name: np.ones((FRESH, 8, 8), dtype=np.float32)
            for name in ("force", "shape", "heat")}
    held = {name: value for name, value in {**held, **changed}.items()
            if value is not None}
    root.mkdir()
    if way == "npz":
        np.savez(root / "sets.npz", **held)
        return root / "sets.npz"
    for name, value in held.items():
        np.save(root / f"{name}.npy", value)

    return root


@pytest.mark.parametrize("way, ending", [("stacked", ".npy"), ("npz", "")])
@pytest.mark.parametrize("changed, told", [
    ({"heat": np.ones((2, 8, 8))}, (
        "heat{0} は 2 件で、force{0} の 3 件とそろっていません。先頭の軸に同じ件を"
        "同じ順に並べて、保存し直してください。"
    )),
    ({"heat": np.ones(FRESH)}, (
        "heat{0} は 1 件に 1 つの値で、学習のときの (8, 8) の配列と違います。同じ形"
        "の配列にして、保存し直してください。"
    )),
    ({"heat": np.full((FRESH, 8, 8), "a")}, (
        "heat{0} は数値の配列として読めません (型 <U1)。数値の型にして、保存し直し"
        "てください。"
    )),
    ({"shape": None, "Shape": np.ones((FRESH, 8, 8))}, (
        "{1} に、この推論パッケージが使う配列 shape がありません。Shape ならありま"
        "す。shape という名前にしてください。"
    )),
])
def test_unfit_arrays_are_explained(
    tmp_path: Path, way: str, ending: str, changed: dict, told: str
) -> None:
    """
    名前の配列があるのに使えないときは, 無いと言わず, 理由と直し方を伝える. 大文字と
    小文字だけの違いも伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        新しいデータの置き方
    ending: str
        文の中の, 配列の名前の後ろ
    changed: dict
        替える配列
    told: str
        伝える文

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, "npz")
    place = new_arrays(tmp_path / "fresh", way, **changed)
    with pytest.raises(ValueError) as found:
        predict(bundle, place)
    assert str(found.value) == told.format(ending, place.name)


def test_uneven_and_lacking_arrays(tmp_path: Path) -> None:
    """
    件数の違う配列と, 無い配列の両方があれば, どちらも伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, "stacked")
    place = new_arrays(tmp_path / "fresh", "stacked", shape=None,
                       heat=np.ones((2, 8, 8)))
    with pytest.raises(ValueError) as found:
        predict(bundle, place)
    text = str(found.value)
    assert text.startswith("heat.npy は 2 件で、force.npy の 3 件とそろって")
    assert "使う配列 shape がありません。force、heat、shape という名前の" in text


def test_names_with_breaks(tmp_path: Path) -> None:
    """
    区切りの入った名前の配列も, ファイルの名前の一部から見つけ, 足りない配列だけを伝え
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in ("000_heat_map.npy", "run-1/force.npy"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        np.save(path, np.zeros((8, 8)))
    held = held_names(tmp_path)
    assert {"000_heat_map", "heat_map", "heat", "run-1", "force"} <= held
    assert "shape" not in held


def test_one_kind_of_folder_given(tmp_path: Path) -> None:
    """
    種類ごとのフォルダの 1 つだけを渡したときは, 分類のフォルダの話をせず, 要る配列の
    名前を全て伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, "folder")
    root = write_sets(tmp_path / "fresh", "folder", ("force", "shape", "heat"))
    with pytest.raises(ValueError) as found:
        predict(bundle, root / "force")
    text = str(found.value)
    assert text.startswith("force に、この推論パッケージが使う配列 ")
    assert "の 3 つのフォルダに" in text and "クラス" not in text

    # 1 つの .npy も, 使う配列の 1 つだけ
    with pytest.raises(ValueError, match="の 3 つのフォルダに"):
        predict(bundle, root / "force" / "000.npy")

    # 読んであるデータでも, 列の話にしない
    data = load_data(root / "force", loader="array_folder")
    with pytest.raises(ValueError, match="使う配列 .*がありません"):
        predict(bundle, data)


def test_two_kinds_are_read_as_before(tmp_path: Path) -> None:
    """
    入力と正解の 2 種類だけで学習した推論パッケージでは, 置き方が違うときの読み方が変わ
    らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, "folder", formula="E(main)",
                         kinds=("force", "moved"))
    alone = predict(bundle, write_sets(tmp_path / "one", "npz", ("force",)))
    assert [*alone["status"]] == ["ok"] * FRESH
    place = write_sets(tmp_path / "two", "npz", ("force", "moved"))
    with pytest.raises(ValueError, match="どの配列が入力かを決められません"):
        predict(bundle, place)


@pytest.mark.parametrize("trained, fresh, fix", [
    ("npz", "folder", "入力の配列と同じ置き方で、正解の配列を moved という名前で置く"),
    ("folder", "runs", "入力の配列と同じ置き方で、正解の配列を moved という名前で置く"),
    ("folder", "npz", "入力を force、正解を moved という名前で保存し直す"),
])
def test_truth_is_asked_by_name(
    tmp_path: Path, trained: str, fresh: str, fix: str
) -> None:
    """
    正解の配列が無いときの直し方も, 学習のときの名前と, 渡された置き方で伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    trained: str
        学習のときの置き方
    fresh: str
        新しいデータの置き方
    fix: str
        直し方

    Returns
    ----------
    None
    """
    bundle = load_bundle(sets_bundle(tmp_path, trained))
    info = {**bundle.dataset.info, "arrays": {
        **bundle.dataset.info["arrays"], "target": {"name": "moved"}
    }}
    place = write_sets(tmp_path / "fresh", fresh, ("force", "shape", "heat"))
    text = missing_target(place, info, {})
    assert text.startswith("渡したデータに正解の配列「moved」が見つからないので")
    assert fix in text


def test_truth_of_two_kinds_is_asked_by_name(tmp_path: Path) -> None:
    """
    入力と正解の 2 種類だけを組にして学習したときも, 正解の配列を同じ置き方で置くよ
    うに伝える. metadata.csv は無いので, その列の話にしない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = load_bundle(sets_bundle(
        tmp_path, "folder", formula="E(main)", kinds=("force", "moved")
    ))
    info = {**bundle.dataset.info, "arrays": {
        **bundle.dataset.info["arrays"], "target": {"name": "moved"}
    }}
    place = write_sets(tmp_path / "fresh", "folder", ("force",))
    text = missing_target(place, info, {})
    assert "入力の配列と同じ置き方で、正解の配列を moved という名前で置く" in text
    assert "metadata.csv" not in text
