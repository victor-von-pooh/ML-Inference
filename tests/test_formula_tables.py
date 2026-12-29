"""
1 件が表の何行かになる値を渡す式 (1 枚のグラフを 1 件とし, 頂点と辺の値から求める
もの) の推論パッケージのテスト
"""
from pathlib import Path
import re
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_eda import NewGraphs, export_dataset, graph_recipe, load_data
from test_formula_bundles import write_run
from test_formulas import formula_spec, layer, save_formula

from ml_inference import (
    describe_bundle, infer, load_bundle, make_bundle, make_formula_bundles,
    predict, read_result, write_result
)
from ml_inference import formulas
from ml_inference.bundle import (
    FORMULA_BUNDLE_VERSION, TABLES_BUNDLE_VERSION
)
from ml_inference.formula_tables import skipped_sentences

# 橋ごとの骨組みの, 頂点 (節点) の表と辺 (部材) の表の列の名前
OPTIONS = {"graph_column": "橋", "node_column": "節点"}

# 頂点ごとの荷重と, 辺ごとの太さと, 辺の両端の番号
LOAD = {"荷重": {"shape": [2, 1], "source": "荷重", "table": "nodes"}}
WIDTH = {"太さ": {"shape": [2, 1], "source": "太さ", "table": "edges"}}
ENDS = {name: {"shape": [2], "dtype": "int64", "source": source,
               "table": "edges", "points_to": "nodes"}
        for name, source in (("始点", "src"), ("終点", "dst"))}
BRIDGE = {**LOAD, **WIDTH, **ENDS}

# 頂点が何番のグラフにあるか
OWNER = {"組": {"shape": [2], "dtype": "int64", "source": "graph",
               "table": "nodes", "points_to": "graphs"}}

# 両端の節点から届く力を集めて, 節点ごとの値を求めるモデルと式
MODEL = {"A": {"spec": layer((3,), (1,)), "inputs": ["x"]}}
BENT = ("tanh(A(cat(荷重, sum_at(荷重[始点] * 太さ, 終点, 荷重), "
        "sum_at(荷重[終点] * 太さ, 始点, 荷重), dim=1)))")


def make_bridges(
    count: int, seed: int = 0, sizes: tuple[int, int] = (2, 7)
) -> dict[str, pd.DataFrame]:
    """
    骨組みの違う橋の, 節点の表と部材の表を作る関数

    Parameters
    ----------
    count: int
        橋の数
    seed: int = 0
        乱数の種
    sizes: tuple[int, int] = (2, 7)
        1 つの橋の節点の数の, 一番少ない数と多い数

    Returns
    ----------
    tables: dict[str, pd.DataFrame]
        nodes と edges の表. 節点の名前は 0 から始まらない, 飛び飛びの数
    """
    rng = np.random.default_rng(seed)
    nodes, edges = [], []
    for number in range(count):
        size = int(rng.integers(sizes[0], sizes[1] + 1))
        labels = 10 * rng.permutation(np.arange(3, 3 + size))
        nodes += [(f"橋{number}", label, round(float(load), 3))
                  for label, load in zip(labels, rng.normal(size=size))]
        ends = [(int(rng.integers(0, place)), place)
                for place in range(1, size)]
        edges += [(f"橋{number}", labels[start], labels[end],
                   round(float(rng.uniform(0.5, 2.0)), 3))
                  for start, end in ends]
    tables = {
        "nodes": pd.DataFrame(nodes, columns=["橋", "節点", "荷重"]),
        "edges": pd.DataFrame(edges,
                              columns=["橋", "始点", "終点", "太さ"]),
    }

    return tables


def write_tables(root: Path, tables: dict[str, pd.DataFrame]) -> Path:
    """
    表をフォルダに書く関数

    Parameters
    ----------
    root: Path
        作るフォルダ
    tables: dict[str, pd.DataFrame]
        ファイルの名前から表

    Returns
    ----------
    root: Path
        作ったフォルダ
    """
    root.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(root / f"{name}.csv", index=False)

    return root


def bridge_dataset(
    root: Path, tables: Optional[dict[str, pd.DataFrame]] = None
) -> Path:
    """
    橋の骨組みを 1 枚ずつのグラフとして, 学習用に書き出す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    tables: Optional[dict[str, pd.DataFrame]] = None
        表 (省くと 30 の橋)

    Returns
    ----------
    dataset: Path
        グラフのデータセット
    """
    folder = write_tables(root / "bridges", tables or make_bridges(30))
    data = load_data(folder, loader="graph", **OPTIONS)
    export_dataset(data, graph_recipe(data), root / "dataset")

    return root / "dataset"


def table_bundle(
    root: Path, formula: str = BENT, table: str = "nodes",
    inputs: Optional[dict] = None, shape: Optional[list] = None,
    dtype: str = "float32", dataset: Optional[Path] = None
) -> tuple[Path, torch.nn.Module]:
    """
    頂点と辺の値を渡す式の推論パッケージを, 実験から作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (made/1 に作る)
    formula: str = BENT
        式
    table: str = "nodes"
        式の値が, 何の表の 1 行ごとか
    inputs: Optional[dict] = None
        定義の入力 (省くと BRIDGE)
    shape: Optional[list] = None
        式の値の形 (省くと 1 行に 1 つの数)
    dtype: str = "float32"
        式の値の型
    dataset: Optional[Path] = None
        データセット (省くと作る)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    spec = formula_spec(formula, shape or [2, 1], inputs or BRIDGE, MODEL,
                        dtype)
    spec["outputs"]["value"]["table"] = table
    model = save_formula(root, spec)
    run = write_run(root, [spec])
    dataset = dataset or bridge_dataset(root)
    rows = make_formula_bundles(root / "made", run, dataset)
    assert rows[0]["bundle"] == "1", rows[0]["reason"]

    return root / "made" / "1", model


def bent_by_hand(
    model: torch.nn.Module, tables: dict[str, pd.DataFrame]
) -> dict[tuple, float]:
    """
    BENT の値を, 橋を 1 つずつ, 表を 1 行ずつたどって求める関数

    Parameters
    ----------
    model: torch.nn.Module
        同じ重みのモデル
    tables: dict[str, pd.DataFrame]
        節点の表と部材の表

    Returns
    ----------
    values: dict[tuple, float]
        橋の名前と節点の名前から, 値
    """
    loads = {(row.橋, row.節点): row.荷重
             for row in tables["nodes"].itertuples()}
    into, back = dict.fromkeys(loads, 0.0), dict.fromkeys(loads, 0.0)
    for row in tables["edges"].itertuples():
        start, end = (row.橋, row.始点), (row.橋, row.終点)
        into[end] += loads[start] * row.太さ
        back[start] += loads[end] * row.太さ
    line = {name.rsplit(".", 1)[1]: value.numpy()
            for name, value in model.state_dict().items()}
    values = {
        key: float(np.tanh(line["weight"][0] @ [
            loads[key], into[key], back[key]
        ] + line["bias"][0])) for key in loads
    }

    return values


def test_node_values(tmp_path: Path) -> None:
    """
    節点ごとの値が, 1 行ずつたどって求めた値と同じで, 渡した行の順のまま返ること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = table_bundle(tmp_path)
    tables = make_bridges(9, 5)

    # 橋の行が飛び飛びに混ざった表
    tables = {name: table.sample(frac=1.0, random_state=3)
              for name, table in tables.items()}
    expected = bent_by_hand(model, tables)
    folder = write_tables(tmp_path / "new", tables)
    for source in (folder, str(folder), tables):
        rows = predict(bundle, source)
        assert [*rows.columns] == ["橋", "節点", "荷重", "status", "reason",
                                   "求めた値"]
        assert [*rows["status"]] == ["ok"] * len(tables["nodes"])
        for name in ("橋", "節点", "荷重"):
            assert [*rows[name]] == [*tables["nodes"][name]]
        assert np.allclose(rows["求めた値"], [
            expected[key] for key in zip(rows["橋"], rows["節点"])
        ], atol=1e-5)


def test_one_by_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    橋を 1 つずつ渡した答え, 何枚かずつに分けた答え, 一度に計算した答えが同じこと
    と, 分ける枚数が途中の値の大きさで決まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えの道具

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    assert load_bundle(bundle).info["model"]["whole"] is False
    tables = make_bridges(40, 6)
    once = predict(bundle, tables)
    alone = pd.concat([predict(bundle, {
        name: table[table["橋"] == bridge] for name, table in tables.items()
    }) for bridge in tables["nodes"]["橋"].unique()])
    assert np.allclose(once["求めた値"], alone["求めた値"], atol=1e-6)

    # 途中の値の大きさの上限を小さくすると, 渡す枚数が減る
    given, value_of = [], formulas.formula_value
    monkeypatch.setattr(
        formulas, "formula_value", lambda model, batch, *more: (
            given.append(len(batch[0])), value_of(model, batch, *more)
        )[1]
    )
    for limit, fewest in ((40, 15), (10 ** 9, 2)):
        given.clear()
        monkeypatch.setattr(formulas, "MADE_VALUES", limit)
        split = predict(bundle, tables)
        assert np.allclose(split["求めた値"], once["求めた値"], atol=1e-6)
        assert len(given) >= fewest and sum(given) == len(split)
        assert max(given) * 3 <= max(limit, 21)
    assert len(given) <= 8


def test_names_and_bare_graphs(tmp_path: Path) -> None:
    """
    節点の名前が文字でも同じ値が返り, 辺の無いグラフと, 節点が 1 つのグラフも計算
    できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = table_bundle(tmp_path)
    tables = {
        "nodes": pd.DataFrame({
            "橋": ["東", "東", "東", "北", "南", "南"],
            "節点": ["端", "中", "柱 1", "端", "端", "中"],
            "荷重": [0.5, -1.0, 2.0, 0.25, 1.0, 3.0],
        }),
        "edges": pd.DataFrame({
            "橋": ["東", "東"], "始点": ["柱 1", "端"], "終点": ["中", "中"],
            "太さ": [2.0, 1.5],
        }),
    }
    expected = bent_by_hand(model, tables)
    rows = predict(bundle, tables)
    assert [*rows["status"]] == ["ok"] * 6, [*rows["reason"]]
    assert np.allclose(rows["求めた値"], [*expected.values()], atol=1e-6)

    # 辺が 1 本も無い表と, 節点が 1 つだけの表
    for nodes in (tables["nodes"], tables["nodes"].iloc[3:4]):
        rows = predict(bundle, {"nodes": nodes,
                                "edges": tables["edges"].iloc[:0]})
        assert [*rows["status"]] == ["ok"] * len(nodes), [*rows["reason"]]
        line = [*model.state_dict().values()]
        assert np.allclose(rows["求めた値"], np.tanh(
            float(line[0][0, 0]) * nodes["荷重"] + float(line[1][0])
        ), atol=1e-6)


def test_node_order(tmp_path: Path) -> None:
    """
    節点の表の行の順を入れ替えても, 節点ごとの答えが変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    tables = make_bridges(6, 7)
    first = predict(bundle, tables).set_index(["橋", "節点"])["求めた値"]
    for seed in range(3):
        mixed = {**tables, "nodes": tables["nodes"].sample(
            frac=1.0, random_state=seed
        )}
        rows = predict(bundle, mixed).set_index(["橋", "節点"])["求めた値"]
        assert [*rows.index] != [*first.index]
        assert np.allclose(rows[first.index], first, atol=1e-6)


@pytest.mark.parametrize("formula, table, inputs, shape", [
    ("(荷重[始点] - 荷重[終点]) * 太さ", "edges", BRIDGE, [2, 1]),
    ("sum_at(荷重 ^ 2, 組, 個数) / 個数", "graphs", {
        **LOAD, **OWNER, "個数": {
            "shape": [2, 1], "source": "nodes", "table": "graphs"
        }
    }, [2, 1]),
])
def test_edge_and_graph_values(
    tmp_path: Path, formula: str, table: str, inputs: dict, shape: list
) -> None:
    """
    辺ごとの値は辺の表の行の順に, グラフごとの値はグラフ 1 枚に 1 行で返ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    table: str
        何の表の 1 行ごとの値か
    inputs: dict
        定義の入力
    shape: list
        式の値の形

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path, formula, table, inputs, shape)
    tables = make_bridges(5, 8)
    tables["edges"] = tables["edges"].sample(frac=1.0, random_state=1)
    rows = predict(bundle, tables)
    nodes = tables["nodes"].set_index(["橋", "節点"])["荷重"]
    if table == "edges":
        edges = tables["edges"]
        expected = [
            (nodes[row.橋, row.始点] - nodes[row.橋, row.終点]) * row.太さ
            for row in edges.itertuples()
        ]
        assert [*rows["太さ"]] == [*edges["太さ"]]
    else:
        expected = (nodes ** 2).groupby(level="橋", sort=False).mean()
        assert [*rows["橋"]] == [*expected.index]
    assert np.allclose(rows["求めた値"], expected, atol=1e-6)


@pytest.mark.parametrize("formula, inputs", [
    ("荷重 / max(abs(荷重))", LOAD),
    ("荷重 - mean(荷重)", LOAD),
    ("荷重 + 太さ[0]", {**LOAD, **WIDTH}),
    ("cumsum(荷重, dim=0)", LOAD),
])
def test_mixed_graphs(tmp_path: Path, formula: str, inputs: dict) -> None:
    """
    一緒に渡したグラフで答えが変わる式は, 渡した分を一度に計算し, そのことを結果
    で伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        グラフどうしで計算する式
    inputs: dict
        定義の入力

    Returns
    ----------
    None
    """
    bundle, model = table_bundle(tmp_path, formula, inputs=inputs)
    assert load_bundle(bundle).info["model"]["whole"] is True
    tables = make_bridges(8, 9)
    rows = predict(bundle, tables)
    given = {name: torch.tensor(
        tables[item["table"]][name].to_numpy(np.float32)
    )[:, None] for name, item in inputs.items()}
    with torch.no_grad():
        expected = model(*given.values())[:, 0]
    assert np.allclose(rows["求めた値"], expected, atol=1e-6)
    told = " ".join(infer(bundle, tables)["sentences"])
    assert "一緒に渡した" in told, told


@pytest.mark.parametrize("formula, shared", [
    ("mean(tanh(荷重 * normal(1, 5)), dim=1, keepdim=True)", True),
    ("荷重 + 0.1 * noise(荷重)", False),
])
def test_drawn_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, formula: str,
    shared: bool
) -> None:
    """
    乱数を引く式は, 件数によらない乱数なら使い回して分け, 節点ごとに引く乱数なら
    一度に計算して, どちらも何度計算しても同じ答えになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えの道具
    formula: str
        乱数を引く式
    shared: bool
        引いた乱数を使い回せるか

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path, formula, inputs=LOAD)
    assert load_bundle(bundle).info["model"].get(
        "shared_draws", False
    ) is shared
    tables = make_bridges(20, 10)
    first = predict(bundle, tables)["求めた値"]
    monkeypatch.setattr(formulas, "MADE_VALUES", 30)
    assert np.allclose(predict(bundle, tables)["求めた値"], first, atol=1e-6)
    if shared:
        one = {name: table[table["橋"] == "橋7"]
               for name, table in tables.items()}
        alone = predict(bundle, one)["求めた値"]
        assert np.allclose(first[tables["nodes"]["橋"] == "橋7"], alone,
                           atol=1e-6)


def test_skipped_graphs(tmp_path: Path) -> None:
    """
    直す所のあるグラフだけを飛ばして理由を伝え, ほかのグラフは計算することを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    tables = make_bridges(4, 11)
    whole = predict(bundle, tables)
    nodes, edges = tables["nodes"].copy(), tables["edges"].copy()
    nodes["荷重"] = nodes["荷重"].astype(object)
    nodes.loc[nodes["橋"] == "橋1", "荷重"] = None
    edges.loc[edges.index[edges["橋"] == "橋2"][0], "終点"] = 999
    rows = predict(bundle, {"nodes": nodes, "edges": edges})
    bad = nodes["橋"].isin(["橋1", "橋2"])
    assert [*rows["status"]] == [*np.where(bad, "skipped", "ok")]
    assert rows["求めた値"][bad].isna().all() and rows["reason"][bad].all()
    assert np.allclose(rows["求めた値"][~bad].astype(float),
                       whole["求めた値"][~bad], atol=1e-6)

    # 全てのグラフに直す所があっても, 理由の付いた表が返る
    nodes["荷重"] = None
    rows = predict(bundle, {"nodes": nodes, "edges": edges})
    assert [*rows["status"]] == ["skipped"] * len(nodes)


def test_unseen_graphs_are_told(tmp_path: Path) -> None:
    """
    辺ごとの答えの表に行の無い, 計算しなかったグラフの理由を, 結果の文の先頭で伝
    えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path, "(荷重[始点] - 荷重[終点]) * 太さ",
                             "edges")
    tables = make_bridges(3, 12)
    tables["nodes"] = pd.concat([tables["nodes"], pd.DataFrame({
        "橋": ["離れ"], "節点": [1], "荷重": [np.nan]
    })])
    result = infer(bundle, tables)
    told, = result["skipped_sentences"]
    assert result["sentences"][0] == told and re.fullmatch(
        "グラフ 離れ は計算しませんでした。.*荷重.+", told
    )
    folder = write_result(result, tmp_path / "result")
    assert read_result(folder)["skipped_sentences"] == [told]

    # 計算しなかったグラフが無ければ空
    given = {**tables, "nodes": tables["nodes"].dropna()}
    assert infer(bundle, given)["skipped_sentences"] == []


def test_same_reasons_are_told_together(tmp_path: Path) -> None:
    """
    同じ理由で計算しなかったグラフは 1 つの文にまとめ, 名前は始めの何枚かと枚数だ
    けを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = [f"離れ{number}" for number in range(40)]
    owners = {"nodes": np.array([0]), "graphs": np.arange(41)}
    frames = {name: pd.DataFrame() for name in owners}
    given = NewGraphs({}, ["橋0", *names], [
        "", *["荷重が空です。"] * 7, *["辺の両端がありません。"] * 2,
        "高さが空です。", *[f"節点 {number} が 2 つあります。"
                      for number in range(30)]
    ], frames, owners, {})
    told = skipped_sentences(given, "nodes")
    assert told == [
        "グラフ 離れ0、離れ1、離れ2、離れ3、離れ4 など 7 枚は計算しませんでし"
        "た。荷重が空です。",
        "グラフ 離れ7、離れ8 は計算しませんでした。辺の両端がありません。",
        "グラフ 離れ9 は計算しませんでした。高さが空です。",
        "ほかの 30 枚も、同じように渡した表に直す所があるので、計算しませんでし"
        "た。"
    ]

    # 答えの表がグラフの表なら, 理由は表の行にある
    assert skipped_sentences(given, "graphs") == []


def test_described_and_written(tmp_path: Path) -> None:
    """
    推論パッケージの説明から渡す表と列が分かり, 結果を書いて読み直せることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    info = load_bundle(bundle).info
    assert info["format_version"] == TABLES_BUNDLE_VERSION
    assert info["tables"] == {
        "nodes": {"item": "橋", "key": "節点", "links": {}},
        "edges": {"item": "橋", "key": None,
                  "links": {"始点": "nodes", "終点": "nodes"}},
        "graphs": {"item": "橋", "key": "橋", "links": {}},
    }
    assert info["output"]["table"] == "nodes"
    told = describe_bundle(bundle)
    assert told["formula"]["tables"] == [
        {"name": "nodes", "label": "頂点", "item": "橋", "key": "節点",
         "links": [], "values": ["荷重"], "needed": True, "answer": True},
        {"name": "edges", "label": "辺", "item": "橋", "key": None,
         "links": ["始点", "終点"], "values": ["太さ"], "needed": True,
         "answer": False},
        {"name": "graphs", "label": "グラフ", "item": "橋", "key": "橋",
         "links": [], "values": [], "needed": False, "answer": False},
    ]
    assert ("答えは、頂点ごとに 1 行です。行の順は、渡した表のままです。"
            in told["formula"]["sentences"])

    # 学習で見た値の範囲とは比べないので, 範囲の外の行の数も文も出さない
    tables = make_bridges(3, 13)
    tables["nodes"]["荷重"] *= 100
    result = infer(bundle, tables)
    assert result["outside_sentences"] == []
    assert "outside" not in result["summary"]

    folder = write_result(result, tmp_path / "result")
    read = read_result(folder)
    assert read["sentences"] == result["sentences"]


@pytest.mark.parametrize("change, message", [
    ({"format_version": FORMULA_BUNDLE_VERSION}, "tables"),
    ({"tables": None}, "tables"),
    ({"tables": {"nodes": {"key": "節点"}}}, "tables"),
    ({"tables": {"nodes": {"item": "町", "key": "節点", "links": {}}}},
     "tables"),
    ({"output": {"table": "edges"}}, "output"),
    ({"inputs": {"荷重": {"value": "太さ"}}}, "inputs"),
])
def test_changed_bundle(tmp_path: Path, change: dict, message: str) -> None:
    """
    渡す表の説明が式の定義やデータセットと合わない推論パッケージを, 読むときに断
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        inference.yaml の変える項目
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    file = bundle / "inference.yaml"
    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    for name, value in change.items():
        if name == "inputs":
            info[name]["荷重"].update(value["荷重"])
        elif name == "output":
            info[name].update(value)
        else:
            info[name] = value
    file.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
    with pytest.raises(ValueError, match=message):
        load_bundle(bundle)


def test_refused_datasets(tmp_path: Path) -> None:
    """
    グラフのデータでないデータセット, 1 枚のグラフを分けずに使うデータセット, 入力
    の値が無いデータセットでは, 理由を伝えて作らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spec = formula_spec(BENT, [2, 1], BRIDGE, MODEL)
    spec["outputs"]["value"]["table"] = "nodes"
    save_formula(tmp_path, spec)
    tables = make_bridges(1, 14, (6, 6))
    single = {name: table.drop(columns="橋")
              for name, table in tables.items()}
    data = load_data(write_tables(tmp_path / "one", single), loader="graph",
                     node_column="節点")
    export_dataset(data, graph_recipe(data), tmp_path / "single")
    table = load_data(tmp_path / "one" / "nodes.csv")
    export_dataset(table, {"task": "none"}, tmp_path / "table")
    other = bridge_dataset(tmp_path, {
        name: part.rename(columns={"太さ": "長さ"})
        for name, part in make_bridges(20).items()
    })
    for dataset, message in (
        (tmp_path / "single", "1 枚のグラフを分けずに使います"),
        (tmp_path / "table", "グラフのデータではない"),
        (other, "入力 太さ が、データセットのどの値かが分かりません"),
        (None, "データセット"),
    ):
        with pytest.raises(ValueError, match=message):
            make_bundle(tmp_path / "made", spec, dataset,
                        weights=tmp_path / "w.pt")
        assert not (tmp_path / "made").exists()

    # 頂点や辺の値を渡す式でないモデルと, 何の表の値かを書いていない式
    model = layer((3,), (1,))
    plain = formula_spec("tanh(荷重)", [2, 1], {
        "荷重": {"shape": [2, 1], "source": "荷重"}
    }, MODEL)
    graphs = tmp_path / "dataset"
    for spec, more in ((model, {"form": "vector"}), (plain, {})):
        with pytest.raises(ValueError, match="グラフの 1 枚を 1 件とします"):
            make_bundle(tmp_path / "made", spec, graphs, tmp_path / "w.pt",
                        **more)


@pytest.mark.parametrize("change, message", [
    (lambda tables: tables["nodes"]["荷重"].to_numpy(), "頂点の表と辺の表を渡"),
    (lambda tables: {"nodes": tables["nodes"]}, "辺の表"),
    (lambda tables: {**tables, "edges": tables["edges"].drop(
        columns="太さ"
    )}, "太さ"),
])
def test_wrong_tables(tmp_path: Path, change: Any, message: str) -> None:
    """
    要る表か列が無いときに, 何が無いかを伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: Any
        正しい表から, 渡すものを作る関数
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    bundle, _ = table_bundle(tmp_path)
    with pytest.raises(ValueError, match=message):
        predict(bundle, change(make_bridges(3, 15)))
