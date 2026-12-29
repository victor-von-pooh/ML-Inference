"""
グラフごとの答えを図で見るための, 頂点の置き場所と辺のつながり

答えの表だけでは, どの頂点とどの頂点がつながっているかが分からない. 始めの何枚か
のグラフについて, 頂点の置き場所と辺の両端を, 結果のフォルダに残す. 置き場所を推
論のときに決めておくのは, いつ開いても同じ図にするため
"""
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Union

import numpy as np
import pandas as pd
import yaml
from ml_eda import NewGraphs

# 図の中身を入れる, 予測の表の attrs と結果の辞書の鍵. 結果の説明 (result.yaml) に
# ファイルの名前と枚数を書く項目と, ファイルの名前と, 形のバージョン
PICTURES = "graph_pictures"
RECORD = "graphs"
FILE = "graphs.json"
FORMAT_VERSION = 1

# 図を残すグラフの枚数と, 1 枚の頂点と辺の数の上限 (これより多いと, 丸と線が重なっ
# て読めない)
MOST_GRAPHS, MOST_NODES, MOST_EDGES = 20, 300, 3_000

# 読み込みの設定の名前から, 学習したデータセットの列の役割
OPTION_ROLES = {"from_column": "from", "to_column": "to",
                "node_column": "node"}

# 1 枚のグラフが 1 行の表
ITEMS = "graphs"

# 頂点の表の無いデータで, 頂点の名前が入る列
FOUND_NODE = "node"

# 整数の後ろの .0 (欠けた値のある列を書き出すと付く)
WHOLE = re.compile(r"(-?\d+)\.0+")

# 置き場所を直す回数の上限と, やめてよい動きの大きさ (辺 1 本の長さを 1 とする)
STEPS, SETTLED = 60, 1e-3

# 初めの置き場所で, 同じ所に重なった頂点を離す幅と, 離す向きを変えていく角度 (同じ
# 向きが続かない黄金角)
APART, TURN = 0.02, np.pi * (3 - 5 ** 0.5)

# つながっていない部分を並べるときの, 間の幅と, 全体の縦に対する横の長さ
SPACE, WIDE = 1.0, 1.8


def node_names(values: pd.Series) -> list[Optional[str]]:
    """
    頂点の名前の列を, 両端の名前と比べられる文字にする関数

    Parameters
    ----------
    values: pd.Series
        頂点の名前か, 辺の両端の名前

    Returns
    ----------
    names: list[Optional[str]]
        文字の名前 (空の値は None. 1 と 1.0 は同じ名前)
    """
    names = [
        None if pd.isna(value) else WHOLE.sub(r"\1", str(value))
        if WHOLE.fullmatch(str(value)) else str(value) for value in values
    ]

    return names


def hop_counts(count: int, ends: np.ndarray) -> np.ndarray:
    """
    頂点の組ごとに, 間の辺の数を求める関数

    Parameters
    ----------
    count: int
        頂点の数
    ends: np.ndarray
        辺の両端の頂点の番号 (2 行)

    Returns
    ----------
    hops: np.ndarray
        一番短い道の辺の数 (つながっていない組は -1)
    """
    joined = np.zeros((count, count), dtype=np.float32)
    joined[ends[0], ends[1]] = joined[ends[1], ends[0]] = 1
    reached, step = np.eye(count, dtype=np.float32), 0
    hops = np.where(reached > 0, 0, -1)
    while reached.any():
        step += 1
        reached = ((reached @ joined > 0) & (hops < 0)).astype(np.float32)
        hops[reached > 0] = step

    return hops


def first_places(hops: np.ndarray) -> np.ndarray:
    """
    間の辺の数にできるだけ合う, 初めの置き場所を決める関数

    Parameters
    ----------
    hops: np.ndarray
        頂点の組ごとの, 間の辺の数 (全てつながっているもの)

    Returns
    ----------
    places: np.ndarray
        頂点ごとの横と縦
    """
    # 距離の表に一番近い 2 つの軸 (古典的な多次元尺度法)
    squares = hops.astype(np.float64) ** 2
    centred = (squares - squares.mean(axis=0)
               - squares.mean(axis=1, keepdims=True) + squares.mean())
    sizes, axes = np.linalg.eigh(-centred / 2)
    places = axes[:, [-1, -2]] * np.sqrt(np.maximum(sizes[[-1, -2]], 0))

    # 同じ所に重なると離れる向きが決まらないので, 番号ごとに違う向きへずらす
    number = np.arange(len(hops))
    turns, far = TURN * number, np.sqrt((number + 1) / len(hops))
    places += APART * far[:, None] * np.stack(
        [np.cos(turns), np.sin(turns)], axis=1
    )

    return places


def settled_places(hops: np.ndarray) -> np.ndarray:
    """
    図の上の距離が, 間の辺の数に近くなるように, 頂点を置く関数

    Parameters
    ----------
    hops: np.ndarray
        頂点の組ごとの, 間の辺の数 (全てつながっているもの)

    Returns
    ----------
    places: np.ndarray
        頂点ごとの横と縦 (辺 1 本の長さがおよそ 1. 一番長い向きが横)
    """
    count = len(hops)
    if count == 1:
        places = np.zeros((1, 2))
        return places

    # 近い組ほど重く見て, 距離のずれの 2 乗の合計が増えない所へ動かす
    weights = 1.0 / np.maximum(hops, 1) ** 2
    np.fill_diagonal(weights, 0.0)
    spring = np.diag(weights.sum(axis=1)) - weights
    inverse = np.linalg.inv(spring + 1.0 / count)
    places = first_places(hops)
    for _ in range(STEPS):
        gaps = places[:, None] - places[None]
        far = np.maximum(np.sqrt((gaps ** 2).sum(axis=-1)), 1e-9)
        pull = weights * hops / far
        moved = inverse @ (
            pull.sum(axis=1, keepdims=True) * places - pull @ places
        )
        change = np.abs(moved - places).max()
        places = moved
        if change < SETTLED:
            break

    # 一番長い向きを横にし, 遠い頂点が右と下に来る向きにそろえる
    places = places - places.mean(axis=0)
    axes = np.linalg.eigh(places.T @ places)[1][:, ::-1]
    places = places @ axes
    furthest = places[np.abs(places).argmax(axis=0), [0, 1]]
    places = places * np.where(furthest < 0, -1.0, 1.0)

    return places


def place_nodes(count: int, ends: np.ndarray) -> np.ndarray:
    """
    頂点の置き場所を, つながりだけから決める関数

    Parameters
    ----------
    count: int
        頂点の数 (1 以上)
    ends: np.ndarray
        辺の両端の頂点の番号 (2 行)

    Returns
    ----------
    places: np.ndarray
        頂点ごとの横と縦 (0 から 1. 縦と横の縮め方は同じ)
    """
    # つながっている部分ごとに置く
    hops, left = hop_counts(count, ends), np.ones(count, dtype=bool)
    parts = []
    while left.any():
        held = np.flatnonzero(hops[left.argmax()] >= 0)
        left[held] = False
        shape = settled_places(hops[np.ix_(held, held)])
        parts.append((held, shape - shape.min(axis=0)))

    # 大きい部分から左上に並べ, 横に長くなったら次の段へ移る
    sizes = [shape.max(axis=0) + SPACE for _, shape in parts]
    width = max(max(size[0] for size in sizes), float(np.sqrt(
        WIDE * sum(size[0] * size[1] for size in sizes)
    )))
    places, corner, tall = np.zeros((count, 2)), np.zeros(2), 0.0
    for number in sorted(range(len(parts)), key=[
        -len(held) for held, _ in parts
    ].__getitem__):
        (held, shape), size = parts[number], sizes[number]
        if corner[0] and corner[0] + size[0] > width:
            corner, tall = np.array([0.0, corner[1] + tall]), 0.0
        places[held] = shape + corner
        corner, tall = corner + [size[0], 0.0], max(tall, size[1])
    places = places / max(float(places.max()), 1e-9)

    return places


def picture_of(
    names: list[Optional[str]], ends: list[list[Optional[str]]]
) -> dict[str, Any]:
    """
    1 枚のグラフの, 頂点の置き場所と辺の両端を求める関数

    Parameters
    ----------
    names: list[Optional[str]]
        頂点の名前 (1 つ以上)
    ends: list[list[Optional[str]]]
        辺の始まりと終わりの, 頂点の名前

    Returns
    ----------
    picture: dict[str, Any]
        names, x, y (頂点の順), from と to (辺の順の, 頂点の番号. 頂点の表に無い
        頂点を指す辺は None)
    """
    spots: dict[Optional[str], int] = {}
    for number, name in enumerate(names):
        spots.setdefault(name, number)
    spots.pop(None, None)
    links = [[spots.get(name) for name in side] for side in ends]

    # 表の行の順が違っても同じ図になるように, 名前の順で置く
    order = sorted(range(len(names)), key=[
        (name or "", number) for number, name in enumerate(names)
    ].__getitem__)
    rank = np.argsort(order)
    pairs = sorted({
        (min(pair), max(pair)) for pair in (
            (int(rank[start]), int(rank[end])) for start, end in zip(*links)
            if start is not None and end is not None and start != end
        )
    })
    places = place_nodes(
        len(names), np.array(pairs, dtype=np.int64).reshape(-1, 2).T
    )[rank].round(4)
    picture = {
        "names": names, "x": places[:, 0].tolist(), "y": places[:, 1].tolist(),
        "from": links[0], "to": links[1]
    }

    return picture


def graph_pictures(
    given: NewGraphs, table: str, info: dict, options: Mapping[str, Any]
) -> dict[str, Any]:
    """
    渡した始めの何枚かのグラフの図を作る関数

    Parameters
    ----------
    given: NewGraphs
        読んだ表
    table: str
        答えの表の名前
    info: dict
        学習したグラフのデータセットの dataset.yaml の中身
    options: Mapping[str, Any]
        学習のときと違う列の名前

    Returns
    ----------
    pictures: dict[str, Any]
        format_version, table (答えの表), count (渡したグラフの枚数), graphs (グ
        ラフごとの name, 計算しなかった理由 reason, 頂点と辺の数 nodes と edges.
        図にできる大きさなら, 答えの表の行の番号 rows と, picture_of の結果
        picture も. グラフ 1 枚ごとの答えなら, rows は大きさによらず入れる)
    """
    columns = {"node": FOUND_NODE, **info["source"]["name_columns"]}
    columns.update({role: options[name] for name, role in OPTION_ROLES.items()
                    if options.get(name)})
    frames, graphs = given.tables, []
    for index, name in enumerate(given.names[:MOST_GRAPHS]):
        rows = {part: np.flatnonzero(owner == index)
                for part, owner in given.owners.items()}
        nodes, edges = len(rows["nodes"]), len(rows["edges"])
        graph = {"name": name, "reason": given.reasons[index],
                 "nodes": nodes, "edges": edges}
        drawn = 0 < nodes <= MOST_NODES and edges <= MOST_EDGES
        if drawn or table == ITEMS:
            graph["rows"] = rows[table].tolist()
        if drawn:
            held = frames["edges"].iloc[rows["edges"]]
            graph["picture"] = picture_of(
                node_names(frames["nodes"][columns["node"]].iloc[
                    rows["nodes"]
                ]), [node_names(held[columns[end]]) for end in ("from", "to")]
            )
        graphs.append(graph)
    pictures = {"format_version": FORMAT_VERSION, "table": table,
                "count": len(given.names), "graphs": graphs}

    return pictures


def write_pictures(pictures: dict[str, Any], root: Path) -> dict[str, Any]:
    """
    図を結果のフォルダに書く関数

    Parameters
    ----------
    pictures: dict[str, Any]
        graph_pictures の結果
    root: Path
        結果のフォルダ

    Returns
    ----------
    record: dict[str, Any]
        結果の説明に書く, ファイルの名前と, 図のあるグラフの枚数
    """
    (root / FILE).write_text(
        json.dumps(pictures, ensure_ascii=False), encoding="utf-8"
    )
    record = {"file": FILE, "count": len(pictures["graphs"])}

    return record


def kept_pictures(result: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """
    書き出す図を返す関数

    Parameters
    ----------
    result: Mapping[str, Any]
        推論したばかりの結果か, 結果のフォルダから読んだもの

    Returns
    ----------
    pictures: Optional[dict[str, Any]]
        graph_pictures の結果 (無ければ None. 読んだ結果は, 読んだフォルダの図)
    """
    pictures = result.get(PICTURES)
    if pictures is None and result.get(RECORD) and result.get("directory"):
        pictures = read_graph_pictures(result["directory"])

    return pictures


def read_graph_pictures(path: Union[str, Path]) -> Optional[dict[str, Any]]:
    """
    結果のフォルダに残した, グラフの図を読む関数

    Parameters
    ----------
    path: Union[str, Path]
        結果のディレクトリ

    Returns
    ----------
    pictures: Optional[dict[str, Any]]
        graph_pictures の結果 (図の無い結果と, 新しいバージョンの図は None)
    """
    # 前の結果の図が残っていても使わないように, 結果の説明に書いたものだけを読む
    root = Path(path).expanduser()
    note, file = root / "result.yaml", root / FILE
    if not note.is_file() or not file.is_file():
        return None
    if not (yaml.safe_load(note.read_text(encoding="utf-8")) or {}).get(
        RECORD
    ):
        return None
    pictures = json.loads(file.read_text(encoding="utf-8"))
    if pictures.get("format_version") != FORMAT_VERSION:
        return None

    return pictures
