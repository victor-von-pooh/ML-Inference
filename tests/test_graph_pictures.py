"""
グラフごとの答えの図 (頂点の置き場所と辺の両端) のテスト
"""
import json
from pathlib import Path
import time
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from test_formula_tables import make_bridges, table_bundle, write_tables

from ml_inference import (
    infer, predict, read_graph_pictures, read_result, write_result
)
from ml_inference.graph_pictures import MOST_EDGES, MOST_NODES, place_nodes


def chain(count: int) -> np.ndarray:
    """
    1 列につながった辺を作る関数

    Parameters
    ----------
    count: int
        頂点の数

    Returns
    ----------
    ends: np.ndarray
        辺の両端の番号
    """
    ends = np.array([np.arange(count - 1), np.arange(1, count)])

    return ends


def lengths(places: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """
    図の上の, 辺の長さを求める関数

    Parameters
    ----------
    places: np.ndarray
        頂点の置き場所
    ends: np.ndarray
        辺の両端の番号

    Returns
    ----------
    found: np.ndarray
        辺ごとの長さ
    """
    found = np.sqrt(((places[ends[0]] - places[ends[1]]) ** 2).sum(axis=1))

    return found


def gaps_between(places: np.ndarray) -> np.ndarray:
    """
    図の上の, 頂点の全ての組の間の長さを求める関数

    Parameters
    ----------
    places: np.ndarray
        頂点の置き場所

    Returns
    ----------
    gaps: np.ndarray
        組ごとの長さ
    """
    far = np.sqrt(((places[:, None] - places[None]) ** 2).sum(axis=-1))
    gaps = far[np.triu_indices(len(places), 1)]

    return gaps


def test_pictures_match_tables(tmp_path: Path) -> None:
    """
    図の頂点と辺をたどると, 渡した表の行に戻り, 書き出しても残ることを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 橋の行が飛び飛びに混ざった表
    bundle, _ = table_bundle(tmp_path)
    tables = {name: table.sample(frac=1.0, random_state=1)
              for name, table in make_bridges(5, 3).items()}
    result = infer(bundle, tables)
    folder = write_result(result, tmp_path / "result")
    pictures = read_graph_pictures(folder)
    assert pictures == result["graph_pictures"]
    assert (pictures["table"], pictures["count"]) == ("nodes", 5)
    for graph in pictures["graphs"]:
        held = tables["nodes"][tables["nodes"]["橋"] == graph["name"]]
        links = tables["edges"][tables["edges"]["橋"] == graph["name"]]
        rows, picture = result["frame"].iloc[graph["rows"]], graph["picture"]
        assert [*rows["節点"]] == [*held["節点"]]
        assert picture["names"] == [*held["節点"].astype(str)]
        for end, column in (("from", "始点"), ("to", "終点")):
            assert [picture["names"][spot] for spot in picture[end]] == [
                *links[column].astype(str)
            ]
        assert (graph["nodes"], graph["edges"]) == (len(held), len(links))
        assert graph["reason"] == ""

    # 説明には, ファイルの名前と枚数だけを書く
    kept = read_result(folder)
    assert kept["graphs"] == {"file": "graphs.json", "count": 5}
    assert "graph_pictures" not in kept
    assert kept["format_version"] == read_result(
        write_result({**result, "graph_pictures": None}, tmp_path / "bare")
    )["format_version"]

    # 読んだ結果を書き直しても, 別の場所に写しても残る
    assert read_graph_pictures(write_result(kept, folder)) == pictures
    moved = write_result(kept, tmp_path / "moved")
    assert read_graph_pictures(moved) == pictures


def test_picture_does_not_depend_on_row_order(tmp_path: Path) -> None:
    """
    同じ網は, 行の順, 辺の向き, 値が違っても, 同じ置き場所になることを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    tables = make_bridges(4, 6, (12, 20))
    nodes = tables["nodes"].sample(frac=1.0, random_state=2)
    edges = tables["edges"].sample(frac=1.0, random_state=2).rename(
        columns={"始点": "終点", "終点": "始点"}
    )
    nodes["荷重"] = 0.5
    places = [
        {graph["name"]: dict(zip(graph["picture"]["names"], zip(
            graph["picture"]["x"], graph["picture"]["y"]
        ))) for graph in infer(bundle, given)["graph_pictures"]["graphs"]}
        for given in (tables, {"nodes": nodes, "edges": edges})
    ]
    assert places[0] == places[1]


def test_numbered_names(tmp_path: Path) -> None:
    """
    頂点の番号が片方の表だけ 10.0 のような小数で書いてあっても, 辺を結べることを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    tables = make_bridges(3, 9)
    expected = infer(bundle, tables)["graph_pictures"]
    tables["edges"] = tables["edges"].astype({"始点": float, "終点": float})
    for given in (tables, write_tables(tmp_path / "new", tables)):
        assert infer(bundle, given)["graph_pictures"] == expected


def test_skipped_and_large_graphs(tmp_path: Path) -> None:
    """
    計算しなかったグラフにも理由と図が付き, 大きいグラフと 21 枚目からは図にしな
    いことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    tables = make_bridges(22, 8, (3, 5))
    edges = tables["edges"]
    edges.loc[edges.index[edges["橋"] == "橋1"][0], "終点"] = 999
    big = pd.DataFrame({
        "橋": "橋2", "節点": range(1000, 1000 + MOST_NODES), "荷重": 0.1
    })
    pictures = infer(bundle, {
        "nodes": pd.concat([tables["nodes"], big]), "edges": edges
    })["graph_pictures"]
    assert (pictures["count"], len(pictures["graphs"])) == (22, 20)
    skipped, large = pictures["graphs"][1:3]
    assert "「999」" in skipped["reason"]
    assert skipped["picture"]["to"].count(None) == 1
    assert "picture" not in large and large["nodes"] > MOST_NODES
    assert "rows" not in large
    assert all("picture" in graph for graph in pictures["graphs"][3:])


@pytest.mark.parametrize("table", ["edges", "graphs"])
def test_rows_of_answers(tmp_path: Path, table: str) -> None:
    """
    辺ごと, グラフごとの答えでも, 図から答えの行に戻れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    table: str
        答えの表の名前

    Returns
    ----------
    None
    """
    owner = {"組": {"shape": [2], "dtype": "int64", "source": "graph",
                   "table": "nodes", "points_to": "graphs"},
             "個数": {"shape": [2, 1], "source": "nodes", "table": "graphs"},
             "荷重": {"shape": [2, 1], "source": "荷重", "table": "nodes"}}
    given: tuple[str, str, Optional[dict]] = (
        "(荷重[始点] - 荷重[終点]) * 太さ", "edges", None
    ) if table == "edges" else (
        "sum_at(荷重 ^ 2, 組, 個数) / 個数", "graphs", owner
    )
    bundle, _ = table_bundle(tmp_path, *given)
    result = infer(bundle, make_bridges(4, 2))
    pictures = result["graph_pictures"]
    assert pictures["table"] == table
    for graph in pictures["graphs"]:
        rows = result["frame"].iloc[graph["rows"]]
        assert {*rows["橋"]} == {graph["name"]}
        assert len(rows) == (graph["edges"] if table == "edges" else 1)


def test_other_results_have_no_pictures(tmp_path: Path) -> None:
    """
    図の無い結果のフォルダに前の図のファイルがあっても使わず, 知らないバージョン
    の図も読まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    folder = write_tables(tmp_path / "new", make_bridges(3, 4))
    result = infer(bundle, folder)
    assert predict(bundle, folder).attrs["graph_pictures"] == (
        result["graph_pictures"]
    )
    place = write_result(result, tmp_path / "result")
    file = place / "graphs.json"
    file.write_text(json.dumps({"format_version": 2}), encoding="utf-8")
    assert read_graph_pictures(place) is None
    result.pop("graph_pictures")
    write_result(result, place)
    assert file.is_file() and read_graph_pictures(place) is None
    assert read_graph_pictures(tmp_path) is None


def test_places_show_links() -> None:
    """
    つながりの形が図に出て, 頂点が重ならないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 列の網は横にまっすぐ
    places = place_nodes(30, chain(30))
    assert np.ptp(places[:, 0]) == pytest.approx(1.0)
    assert np.ptp(places[:, 1]) < 0.02
    assert np.ptp(lengths(places, chain(30))) < 0.01

    # 輪はどの辺も同じ長さで, 縦と横が同じ
    ends = np.array([np.arange(24), np.roll(np.arange(24), -1)])
    places = place_nodes(24, ends)
    assert np.ptp(lengths(places, ends)) < 0.02
    assert np.ptp(places[:, 1]) == pytest.approx(1.0, abs=0.05)

    # 真ん中の 1 つだけにつながる頂点も, 同じ所に重ならない
    star = np.array([np.zeros(40, dtype=int), np.arange(1, 41)])
    assert gaps_between(place_nodes(41, star)).min() > 0.03

    # つながっていない部分どうしは重ならず, 1 つだけの頂点も置ける
    places = place_nodes(14, np.hstack([chain(6), chain(5) + 6]))
    assert gaps_between(places).min() > 0.05
    assert places.min() == 0.0 and places.max() == 1.0
    assert place_nodes(1, np.zeros((2, 0), dtype=int)).tolist() == [[0, 0]]


def test_largest_graph_is_quick() -> None:
    """
    図にする中で一番大きいグラフでも, 推論を待たせない時間で置けることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    ends = np.random.default_rng(0).integers(0, MOST_NODES, (2, MOST_EDGES))
    started = time.perf_counter()
    places = place_nodes(MOST_NODES, ends)
    assert time.perf_counter() - started < 5.0
    assert np.isfinite(places).all()
