"""
1 件が表の何行かになる値を渡す式の推論パッケージ

グラフの 1 枚を 1 件とする課題では, 1 件が頂点の表と辺の表の何行かになり, 件に
よって行の数が違う. 何の表の 1 行ごとの値か (table) と, 番号がどの表の行を指すか
(points_to) は式の定義にある
"""
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple, Optional

import numpy as np
import pandas as pd
import torch
from ml_eda import NewGraphs, read_new_graphs

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 入力の出どころと, 表の説明の項目
TABLES = "tables"

# グラフの表の名前から, 値の説明で使う呼び名と, 画面の呼び名
PARTS = {"nodes": "node", "edges": "edge", "graphs": "graph"}
PART_LABELS = {"nodes": "頂点", "edges": "辺", "graphs": "グラフ"}

# 1 件が 1 行の表
ITEMS = "graphs"

# 式を確かめるときに値へ掛ける数の下限
SMALLEST = 0.25

# 答えの表に行の無い件の理由を入れる結果の項目と, 出す理由と名前の数の上限
SKIPPED_TOLD = "skipped_sentences"
SHOWN_REASONS, SHOWN_NAMES = 3, 5


class Value(NamedTuple):
    # 何の表の 1 行ごとの値か
    table: str
    # 番号が行を指す表 (番号でなければ None)
    points_to: Optional[str]


# ML-EDA がグラフのデータセットに足す値
ADDED = {"node": Value("nodes", None), "graph": Value("nodes", "graphs"),
         "nodes": Value("graphs", None), "edges": Value("graphs", None)}


class TableRows:
    # 式の入力 1 つの何件分かの値. 範囲で選ぶと, その件の行をつなげて返す
    def __init__(
        self, values: Any, sizes: torch.Tensor, item: Mapping,
        count: Optional[int] = None
    ):
        # 件の番号で選べる値と, 件ごとの行の数を保存
        self.values, self.sizes = values, sizes

        # 何の表の値かと 1 行の形と型を保存
        self.table = item["table"]
        self.shape = item["shape"][1:]
        self.dtype = getattr(torch, item.get("dtype", "float32"))

        # 使う件数 (省くと全て) を保存
        self.count = len(sizes) if count is None else min(count, len(sizes))

    def __len__(self) -> int:
        """
        件数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        count: int
            件数
        """
        return self.count

    def __getitem__(self, index: slice) -> torch.Tensor:
        """
        選んだ件の行を 1 つにつなげて, 式の入力の形と型で返す関数

        Parameters
        ----------
        index: slice
            件の範囲

        Returns
        ----------
        rows: torch.Tensor
            つなげた値. 番号はつなげた後の行の位置を指す
        """
        start, stop, _ = index.indices(self.count)
        rows = self.values[start:stop].to(self.dtype)
        rows = rows.reshape(len(rows), *self.shape)

        return rows

    def lines(self, start: int, stop: int) -> int:
        """
        範囲の件の, 行の数の合計を返す関数

        Parameters
        ----------
        start: int
            始まりの件
        stop: int
            終わりの件 (含まない)

        Returns
        ----------
        lines: int
            行の数
        """
        lines = int(self.sizes[start:stop].sum())

        return lines


def is_tabled(spec: dict) -> bool:
    """
    1 件が表の何行かになる値を受け取る式かを返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    tabled: bool
        何の表の値か (table) を書いた入力があれば True
    """
    tabled = any(
        "table" in item for item in (spec.get("inputs") or {}).values()
    )

    return tabled


def known_values(info: dict) -> dict[str, Value]:
    """
    グラフのデータセットの値の名前から, 何の表の値かを返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    known: dict[str, Value]
        書き出した値と, ML-EDA が足す値
    """
    names = {part: name for name, part in PARTS.items()}
    known = {**ADDED, **{
        item["name"]: Value(names[item["per"]], names.get(item["points_to"]))
        for item in info["arrays"]
    }}

    return known


def table_inputs(spec: dict, info: dict) -> dict:
    """
    式の入力ごとに, どの表のどの値を渡すかを決める関数

    Parameters
    ----------
    spec: dict
        式の定義
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    inputs: dict
        入力の名前から, source, table, value

    Raises
    ----------
    ValueError
        グラフのデータセットでない場合と, 入力がどの値かが分からない場合
    """
    text = f"式「{spec['formula']}」"
    if info.get("kind") != "graph":
        raise ValueError(
            f"{text}は頂点の表と辺の表から計算します。渡したデータセットはグラ"
            "フのデータではないので、学習に使ったデータセットを選んでください。"
        )
    if info.get("unit") != "graph":
        raise ValueError(
            f"{text}は 1 枚のグラフを分けずに使います。この形の式の推論パッケー"
            "ジはまだ作れません。"
        )
    known = known_values(info)
    unknown = [
        name for name, item in spec["inputs"].items()
        if not isinstance(item.get("source"), str)
        or known.get(item["source"]) != Value(
            item.get("table"), item.get("points_to")
        )
    ]
    if unknown:
        raise ValueError(
            f"{text}の入力 {'、'.join(unknown)} が、データセットのどの値かが分か"
            "りません。学習に使ったデータセットを選んでください。"
        )
    inputs = {
        name: {"source": TABLES, "table": item["table"],
               "value": item["source"]}
        for name, item in spec["inputs"].items()
    }

    return inputs


def answered_table(spec: dict) -> str:
    """
    式の値の行が, 何の表の行かを返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    table: str
        表の名前

    Raises
    ----------
    ValueError
        定義に無い場合と, 知らない表の場合
    """
    item = next(iter((spec.get("outputs") or {}).values()), {})
    table = item.get("table")
    if table not in PARTS:
        raise ValueError(
            f"式「{spec['formula']}」の値が、どの表の 1 行ごとの値かが分かりませ"
            f"ん。定義の outputs の table を {'、'.join(PARTS)} のどれかにしてく"
            "ださい。"
        )

    return table


def tables_of(info: dict) -> dict:
    """
    渡す表ごとに, 行を見分ける列を返す関数

    画像の点や時刻など, 1 件が表の何行かになるデータも同じ形で書ける

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    tables: dict
        表の名前から, item (同じ値の行が 1 件になる列), key (行の名前の列),
        links (列が指す表)
    """
    columns = info["source"]["name_columns"]
    owner = columns.get("node_graph", columns.get("edge_graph"))
    tables = {
        "nodes": {"item": columns.get("node_graph"),
                  "key": columns.get("node"), "links": {}},
        "edges": {"item": columns.get("edge_graph"), "key": None, "links": {
            columns[end]: "nodes" for end in ("from", "to")
        }},
        "graphs": {"item": owner, "key": owner, "links": {}},
    }

    return tables


def check_tables(info: dict, tabled: bool) -> list[str]:
    """
    表の説明 (tables) の有る無しと形を確かめる関数

    Parameters
    ----------
    info: dict
        inference.yaml の中身
    tabled: bool
        1 件が表の何行かになる値を渡す式か

    Returns
    ----------
    errors: list[str]
        エラーの一覧
    """
    tables, errors = info.get(TABLES), []
    if not tabled:
        if tables is not None:
            errors.append(
                f"{TABLES} は 1 件が表の何行かになる値を渡す式の推論パッケージだ"
                "けに書けます。"
            )
        return errors
    if not isinstance(tables, dict) or not tables or not all(
        isinstance(item, dict) and "item" in item for item in tables.values()
    ):
        errors.append(
            f"{TABLES} は渡す表の名前から、同じ 1 件かを見分ける列 (item) を持"
            "つ辞書にしてください。"
        )

    return errors


def read_tables(
    bundle: "Bundle", source: Any, options: Optional[dict]
) -> NewGraphs:
    """
    渡した表を, 学習と同じ列の名前と種類の番号で読む関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    source: Any
        頂点の表と辺の表のフォルダ, 表のファイル, 名前から表の辞書のどれか
    options: Optional[dict]
        学習のときと違う列の名前 (from_column, to_column, node_column,
        graph_column)

    Returns
    ----------
    given: NewGraphs
        計算する件の値, 結果を並べる表, 計算しない理由

    Raises
    ----------
    ValueError
        読めない場合
    """
    if isinstance(source, pd.DataFrame):
        source = {"渡した表": source}
    if not isinstance(source, (str, Path)) and not (
        isinstance(source, Mapping) and source and all(
            isinstance(frame, pd.DataFrame) for frame in source.values()
        )
    ):
        raise ValueError(
            "この推論パッケージには、頂点の表と辺の表を渡します。表のファイル "
            "(CSV など) を入れたフォルダを選んでください。"
        )
    if isinstance(source, (str, Path)):
        source = Path(source).expanduser()
    names = [item["value"] for item in bundle.info["inputs"].values()]
    given = read_new_graphs(source, bundle.dataset.info, names,
                            **(options or {}))

    return given


def table_rows(
    spec: dict, inputs: Mapping[str, Mapping], values: Mapping[str, Any],
    count: Optional[int] = None
) -> list[TableRows]:
    """
    ML-EDA が読んだ値を, 式の入力の順に並べる関数

    Parameters
    ----------
    spec: dict
        式の定義
    inputs: Mapping[str, Mapping]
        推論パッケージの inputs
    values: Mapping[str, Any]
        値の名前から, 件の番号で選べる値
    count: Optional[int] = None
        使う件数 (省くと全て)

    Returns
    ----------
    tensors: list[TableRows]
        定義の順の入力
    """
    sizes = {name: torch.as_tensor(values[name][:])
             for name in ("nodes", "edges")}
    sizes[ITEMS] = torch.ones_like(sizes["nodes"])
    tensors = [
        TableRows(values[inputs[name]["value"]], sizes[item["table"]], item,
                  count)
        for name, item in spec["inputs"].items()
    ]

    return tensors


def sample_tables(
    bundle: "Bundle", dataset: Any, count: int
) -> list[TableRows]:
    """
    学習用の最初の何件かを, 式の入力の順に並べる関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: Any
        値まで読んだグラフのデータセット
    count: int
        件数

    Returns
    ----------
    tensors: list[TableRows]
        定義の順の入力
    """
    splits = dataset.info["splits"]
    split = "train" if "train" in splits else next(iter(splits))
    tensors = table_rows(bundle.spec, bundle.info["inputs"],
                         dataset.joined(split), count)

    return tensors


def answer_lines(
    spec: dict, tensors: list, start: int, stop: int
) -> Optional[int]:
    """
    範囲の件の答えが, 何行になるはずかを返す関数

    Parameters
    ----------
    spec: dict
        式の定義
    tensors: list
        定義の順の入力
    start: int
        始まりの件
    stop: int
        終わりの件 (含まない)

    Returns
    ----------
    lines: Optional[int]
        行の数 (分からなければ None)
    """
    if not is_tabled(spec):
        return stop - start
    table = answered_table(spec)
    if table == ITEMS:
        return stop - start
    lines = next((part.lines(start, stop) for part in tensors
                  if part.table == table), None)

    return lines


def fitting_items(
    tensors: list[TableRows], start: int, stop: int, largest: int,
    limit: int, most: int
) -> int:
    """
    次に一度に計算する件数を, 前の途中の値の大きさから決める関数

    途中の値の数は行の数に比例するとみなす. 頂点の全ての組の表を作る式では 2 乗
    で増えるので, 行の数は前の 2 倍までにする

    Parameters
    ----------
    tensors: list[TableRows]
        定義の順の入力
    start: int
        前に計算した始まりの件
    stop: int
        前に計算した終わりの件 (含まない)
    largest: int
        前に計算した中で一番大きい途中の値の数
    limit: int
        途中の値の数の上限
    most: int
        件数の上限

    Returns
    ----------
    size: int
        件数 (1 以上)
    """
    lines = max(part.lines(start, stop) for part in tensors)
    room = min(2 * lines, limit * lines // max(largest, 1))
    sizes = torch.stack([
        part.sizes[stop:stop + most] for part in tensors
    ]).amax(dim=0)
    size = max(1, int((sizes.cumsum(0) <= room).sum()))

    return size


def stretched_items(
    tensors: list[TableRows], whole: bool
) -> list[list[torch.Tensor]]:
    """
    件ごとに, 小数の値の大きさを変えた入力を作る関数

    値がそろっていると, 全ての件の最大値で割る式などで件どうしの計算が見えない
    ため

    Parameters
    ----------
    tensors: list[TableRows]
        定義の順の入力
    whole: bool
        もとが整数だけの列は大きさを変えた値も整数にするか

    Returns
    ----------
    singles: list[list[torch.Tensor]]
        件ごとの, 定義の順の入力
    """
    # 読む側にある関数なので, 使うときに読み込む
    from ml_inference.formulas import whole_items

    count = len(tensors[0])
    scales = torch.linspace(SMALLEST, 1.0, count)
    columns = []
    for part in tensors:
        values = [part[index:index + 1] for index in range(count)]
        if values[0].is_floating_point() or values[0].is_complex():
            old, lines = torch.cat(values), [len(value) for value in values]
            new = torch.cat([value * scale
                             for value, scale in zip(values, scales)])
            values = (
                whole_items(new, old) if whole and len(old) else new
            ).split(lines)
        columns.append(values)
    singles = [list(rows) for rows in zip(*columns)]

    return singles


def joined_items(
    tensors: list[TableRows], singles: list[list[torch.Tensor]]
) -> list[torch.Tensor]:
    """
    件ごとの入力を, 1 つにつなげる関数

    Parameters
    ----------
    tensors: list[TableRows]
        定義の順の入力 (番号はつなげた後の位置)
    singles: list[list[torch.Tensor]]
        件ごとの, 定義の順の入力

    Returns
    ----------
    joined: list[torch.Tensor]
        定義の順の, つなげた入力
    """
    joined = [
        torch.cat(values) if values[0].is_floating_point() or (
            values[0].is_complex()
        ) else part[:]
        for part, values in zip(tensors, zip(*singles))
    ]

    return joined


def mixes_tables(
    bundle: "Bundle", tensors: list[TableRows], shared: bool = False
) -> bool:
    """
    一緒に渡した件で答えが変わる式かを, 1 件ずつ計算して確かめる関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    tensors: list[TableRows]
        定義の順の, 何件かの見本の入力
    shared: bool = False
        引いた乱数を全ての件で使い回すか

    Returns
    ----------
    mixed: bool
        変わるなら True
    """
    count = len(tensors[0])
    if count < 2:
        return True
    singles = [[part[index:index + 1] for part in tensors]
               for index in range(count)]
    if differs_alone(bundle, tensors, singles, shared):
        return True

    # 整数の列は小数にすると計算できない. いつも整数に直すと件どうしの計算を
    # 見落とすので, 失敗したときだけ整数にする
    try:
        mixed = differs_alone(bundle, tensors,
                              stretched_items(tensors, False), shared)
    except Exception:
        mixed = differs_alone(bundle, tensors,
                              stretched_items(tensors, True), shared)

    return mixed


def differs_alone(
    bundle: "Bundle", tensors: list[TableRows],
    singles: list[list[torch.Tensor]], shared: bool
) -> bool:
    """
    1 件ずつ計算した答えをつなげると, 一度に計算した答えと違うかを返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    tensors: list[TableRows]
        定義の順の, 見本の入力
    singles: list[list[torch.Tensor]]
        件ごとの, 定義の順の入力
    shared: bool
        一度の計算で引いた乱数を, 1 件ずつの計算でも使うか

    Returns
    ----------
    differs: bool
        違うか, 1 件ずつでは計算できないなら True
    """
    # 読む側にある関数なので, 使うときに読み込む
    from ml_inference.formulas import CLOSE, Draws, formula_value
    from ml_inference.procedures import make_generator

    model, seed = bundle.model(), bundle.info["model"].get("seed")
    generator = None if seed is None else make_generator(seed)
    joined, count = joined_items(tensors, singles), len(singles)
    with Draws() as once:
        together = formula_value(model, joined, count, generator)
    given = once.values if shared else ()
    alone, drawn = [], []
    for rows in singles:
        try:
            with Draws(given) as single:
                alone.append(formula_value(model, rows, 1, generator))
        except Exception:
            # 1 件だけでは計算できない
            return True
        if single.limits != once.limits or shared and (
            [value.shape for value in single.values]
            != [value.shape for value in once.values]
        ):
            # 件数や行の数で, 整数の乱数の範囲か, 引く数が変わる
            return True
        drawn.append(single.values)
    if drawn[0] and not shared:
        # 件ごとに引いた乱数をつなげて計算し直す. つなげられない乱数は, 件ごと
        # のものではないので違いになる
        given = [torch.cat(values) if values[0].ndim and len(
            {value.shape[1:] for value in values}
        ) == 1 else values[0] for values in zip(*drawn)]
        with Draws(given):
            together = formula_value(model, joined, count, generator)

    # 真偽値と整数の答えも, 小数にして比べる
    values = torch.cat(alone) if together.ndim and len(
        {value.shape[1:] for value in alone}
    ) == 1 else None
    if values is None or values.shape != together.shape:
        return True
    if not together.is_complex():
        values, together = values.double(), together.double()
    size = float(together.abs().nan_to_num(0.0, 0.0, 0.0).max()) if (
        together.numel()
    ) else 0.0
    differs = not bool(torch.isclose(
        values, together, rtol=0.0, atol=CLOSE * size, equal_nan=True
    ).all())

    return differs


def table_order(given: NewGraphs, table: str) -> np.ndarray:
    """
    計算した答えの行を, 渡した表の行の順に並べ替える番号を返す関数

    Parameters
    ----------
    given: NewGraphs
        読んだ表
    table: str
        答えの表の名前

    Returns
    ----------
    order: np.ndarray
        表の上の行から順の, 答えの行の番号
    """
    order = np.argsort(given.rows[table])

    return order


def skipped_sentences(given: NewGraphs, table: str) -> list[str]:
    """
    計算しなかった件のうち, 答えの表に行の無いものの理由を返す関数

    行のある件の理由は表の reason の列にある

    Parameters
    ----------
    given: NewGraphs
        読んだ表
    table: str
        答えの表の名前

    Returns
    ----------
    sentences: list[str]
        理由ごとの, 名前と枚数と理由の文 (多い理由は枚数だけ)
    """
    shown = {*given.owners[table].tolist()}
    told: dict[str, list[str]] = {}
    for number, (name, reason) in enumerate(zip(given.names, given.reasons)):
        if reason and number not in shown:
            told.setdefault(reason, []).append(str(name))
    sentences = []
    for reason, names in [*told.items()][:SHOWN_REASONS]:
        listed = "、".join(names[:SHOWN_NAMES]) + (
            f" など {len(names):,} 枚は" if len(names) > SHOWN_NAMES else " は"
        )
        sentences.append(f"グラフ {listed}計算しませんでした。" + reason)
    rest = sum(map(len, [*told.values()][SHOWN_REASONS:]))
    if rest:
        sentences.append(
            f"ほかの {rest:,} 枚も、同じように渡した表に直す所があるので、計算し"
            "ませんでした。"
        )

    return sentences


def told_tables(bundle: "Bundle") -> list[dict]:
    """
    画面が使う, 渡す表の説明を返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ

    Returns
    ----------
    tables: list[dict]
        表ごとの name, label (画面の呼び名), item (どの件の行かの列), key (行の
        名前の列), links (ほかの表の行の名前を書く列), values (式に使う値の列),
        needed (渡さないと計算できない表か), answer (答えの並ぶ表か)
    """
    columns = {item["name"]: item.get("column")
               for item in bundle.dataset.info["arrays"]}
    used: dict[str, list[str]] = {name: [] for name in PARTS}
    for item in bundle.info["inputs"].values():
        column = columns.get(item["value"])
        if column is not None and column not in used[item["table"]]:
            used[item["table"]].append(column)
    answer = bundle.output_info["table"]
    tables = [
        {"name": name, "label": PART_LABELS[name], "item": item["item"],
         "key": item["key"], "links": [*item["links"]], "values": used[name],
         "needed": bool(item["links"] or used[name] or (
             name == "nodes" and item["key"]
         )), "answer": name == answer}
        for name, item in bundle.info[TABLES].items()
    ]

    return tables


def table_sentence(bundle: "Bundle") -> str:
    """
    結果に添える, 答えがどの表の行かを伝える文を返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ

    Returns
    ----------
    sentence: str
        文
    """
    label = PART_LABELS[bundle.output_info["table"]]
    sentence = (
        "答えはグラフ 1 枚ごとに 1 行です。" if label == PART_LABELS[ITEMS]
        else f"答えは、{label}ごとに 1 行です。行の順は渡した表のままです。"
    )

    return sentence
