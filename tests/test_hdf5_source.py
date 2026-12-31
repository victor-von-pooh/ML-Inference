"""
HDF5 に入れた新しいデータを, 同じ中身の .npz と同じに推論するテスト
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from test_array_sets import FRESH, sets_bundle, write_sets
from test_value_files import field_bundle, make_values, save, told_fields

from ml_inference import predict
from ml_inference.arrayinput import missing_target
from ml_inference.bundle import load_bundle
from ml_inference.hdf5_place import READS_HDF5

pytestmark = pytest.mark.skipif(not READS_HDF5, reason="HDF5 を広げない ML-EDA")

# 式が使う配列
USED = ("force", "shape", "heat")

# HDF5 の置き方. 1 つのファイルに何回分もの記録, 1 回を 1 つのファイルにしたフォルダ,
# 記録に分かれていない 1 つのファイル
WAYS = ("groups", "files", "whole")


@pytest.fixture(autouse=True)
def own_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    HDF5 を広げる一時フォルダを, テストごとに分ける関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        一時フォルダの場所を差し替える

    Returns
    ----------
    root: Path
        一時フォルダ
    """
    root = tmp_path / "temp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))

    return root


def write_hdf5(
    root: Path, way: str, kinds: tuple[str, ...] = USED, count: int = FRESH
) -> Path:
    """
    write_sets と同じ値の配列を, HDF5 で置く関数

    Parameters
    ----------
    root: Path
        置くフォルダ
    way: str
        WAYS の置き方
    kinds: tuple[str, ...] = USED
        置く種類
    count: int = FRESH
        件の数

    Returns
    ----------
    place: Path
        推論に渡す場所
    """
    h5py = pytest.importorskip("h5py")
    values = dict(np.load(write_sets(root / "same", "npz", kinds, count)))
    if way == "files":
        place = root / "runs"
        place.mkdir()
        for index in range(count):
            with h5py.File(place / f"run_{index}.hdf5", "w") as file:
                for kind, items in values.items():
                    file[kind] = items[index]
        return place
    place = root / "new.h5"
    with h5py.File(place, "w") as file:
        for kind, items in values.items():
            if way == "whole":
                file[kind] = items
            for index, item in enumerate(items if way == "groups" else []):
                file[f"data/demo_{index}/{kind}"] = item

    return place


@pytest.mark.parametrize("trained", ["npz", "packs", "folder"])
def test_same_values_as_npz(tmp_path: Path, trained: str) -> None:
    """
    どの置き方の HDF5 でも, 同じ中身の .npz と同じ値になる. 記録は番号の順に並ぶ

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
    known = predict(bundle, write_sets(tmp_path / "known", trained, USED))
    for way in WAYS:
        rows = predict(bundle, write_hdf5(tmp_path / way, way))
        assert [*rows["status"]] == ["ok"] * FRESH, way
        assert np.array_equal(np.stack([*rows["output"]]),
                              np.stack([*known["output"]])), way

    # 新しい 1 回だけの記録
    place = write_hdf5(tmp_path / "one", "groups", count=1)
    [output] = predict(bundle, place)["output"]
    [same] = predict(bundle, write_sets(
        tmp_path / "first", "npz", USED, count=1
    ))["output"]
    assert np.array_equal(output, same)


def test_order_of_many(tmp_path: Path) -> None:
    """
    番号の桁が変わる数の記録でも, 番号の順に並び, どの記録の値かが分かる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, "packs")
    rows = predict(bundle, write_hdf5(tmp_path / "many", "groups", count=12))
    known = predict(bundle, write_sets(tmp_path / "known", "npz", USED, 12))
    assert np.array_equal(np.stack([*rows["output"]]),
                          np.stack([*known["output"]]))
    names = [str(place).split(".npz")[0] for place in rows["path"]]
    assert names == [f"demo_{index:02}" for index in range(12)]


@pytest.mark.parametrize("way", WAYS)
def test_lacking_array(tmp_path: Path, own_temp: Path, way: str) -> None:
    """
    使う配列が無いときは, 渡した HDF5 の名前と, 広げて読んだことを伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    own_temp: Path
        一時フォルダ
    way: str
        HDF5 の置き方

    Returns
    ----------
    None
    """
    bundle = sets_bundle(tmp_path, "packs")
    place = write_hdf5(tmp_path / "lost", way, ("force", "heat"))
    with pytest.raises(ValueError) as found:
        predict(bundle, place)
    text = str(found.value)
    assert text.startswith(
        f"{place.name} は、中の配列を .npz に広げて読んでいます。"
    )
    assert "この推論パッケージが使う配列 shape が" in text
    assert str(own_temp) not in text


def test_truth_is_asked(tmp_path: Path) -> None:
    """
    正解の配列が無いときの文は, 同じ中身の .npz と同じになる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    held = load_bundle(sets_bundle(tmp_path, "packs")).dataset.info
    info = {**held, "arrays": {**held["arrays"],
                               "target": {"name": "moved"}}}
    told = [missing_target(place, info, {}) for place in (
        write_hdf5(tmp_path / "hdf5", "groups"),
        write_sets(tmp_path / "npz", "packs", USED)
    )]
    assert told[0] == told[1] and "正解の配列「moved」" in told[0]


def test_values_alone(tmp_path: Path) -> None:
    """
    条件の値から場を求める推論パッケージにも, 条件だけの HDF5 を渡せる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    h5py = pytest.importorskip("h5py")
    bundle, _ = field_bundle(tmp_path)
    values = make_values(12, 5)
    known = told_fields(predict(bundle, save(
        tmp_path / "known", "packed", values
    )))
    places = [tmp_path / f"{way}.h5" for way in ("whole", "groups")]
    with h5py.File(places[0], "w") as file:
        for name, items in values.items():
            file[name] = items
    with h5py.File(places[1], "w") as file:
        for name, items in values.items():
            for index, item in enumerate(items):
                file[f"run_{index}/{name}"] = item
    for place in places:
        assert np.array_equal(told_fields(predict(bundle, place)), known)


def test_without_h5py(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    h5py が無ければ, 入れ方を伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        h5py を無いことにする

    Returns
    ----------
    None
    """
    monkeypatch.setitem(sys.modules, "h5py", None)
    place = tmp_path / "new.h5"
    place.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(100))
    bundle = sets_bundle(tmp_path, "packs")
    with pytest.raises(ValueError, match=r"h5py が必要です \(pip install"):
        predict(bundle, place)
