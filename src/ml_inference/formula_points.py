"""
座標から値を求める式 (場所と時刻から温度を返すモデルなど) の推論パッケージ

学習では座標を範囲の中から引くので, データセットが無い. 新しいデータは, 値を
知りたい座標を 1 行に 1 つ書いた表で, 答えは同じ表に足す列になる
"""
import ast
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from ml_eda import load_data

from ml_inference.tables import RESERVED_COLUMNS, RESERVED_PREFIXES

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 座標の入力の出どころと, 座標ごとに使う列を選ぶ読み込みの設定
COLUMN, POINTS = "column", "points"

# 学習した範囲の外の座標の名前を入れる, 結果の表の列
OUTSIDE = "outside"

# 答えを表の列にする個数の上限 (多いと表を読めないため)
COLUMN_LIMIT = 100

# 範囲の端とみなす差の割合 (0.1 を 10 回足した 1 などを, 外としないため)
EDGE = 1e-6

# 複素数の答えの列の名前の終わり
PARTS = ("実部", "虚部")


def is_points(spec: dict) -> bool:
    """
    座標だけから値を求める式かを返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    points: bool
        入力があり, 全ての入力に学習した範囲があれば True
    """
    inputs = spec.get("inputs") or {}
    points = bool(inputs) and all("low" in item for item in inputs.values())

    return points


def free_places(model: Any, places: Iterable[str]) -> set[str]:
    """
    式の書き方から, 答えが変わりうる座標を見分ける関数

    at(d(u, x), x=0) の x のように, 式が値を決めている座標は, 渡しても答えに
    効かない. モデルやその出力の名前がどの座標を使うかは, ML-ModelControl が
    式を読んだ結果 (book) から取る

    Parameters
    ----------
    model: Any
        式でつないだモデル
    places: Iterable[str]
        全ての座標の名前

    Returns
    ----------
    names: set[str]
        座標の名前 (繰り返しのある式では, 全ての座標)
    """
    book, known = model.book, {name: {name} for name in places}
    if book.loops:
        return {*known}

    def reached(name: str) -> set[str]:
        """
        名前の値が使う座標を返す関数

        Parameters
        ----------
        name: str
            座標, 途中の量, モデル, モデルの出力, 決まった値の名前

        Returns
        ----------
        names: set[str]
            座標の名前
        """
        if name not in known:
            inner = [book.outputs[name]] if name in book.outputs else (
                book.models.get(name) or []
            )
            known[name] = used(book.rows[name]) if name in book.rows else (
                set().union(*map(reached, inner))
            )
        return known[name]

    def used(node: ast.AST) -> set[str]:
        """
        式の中の節が使う座標を返す関数

        Parameters
        ----------
        node: ast.AST
            式の節

        Returns
        ----------
        names: set[str]
            座標の名前
        """
        if isinstance(node, ast.Name):
            return reached(node.id)
        if not isinstance(node, ast.Call):
            return set().union(*map(used, ast.iter_child_nodes(node)))

        # 関数の名前は値でない. at が決めた座標は, その中では使わない
        inner = set().union(*map(used, node.args))
        if node.func.id == "at":
            inner -= {item.arg for item in node.keywords}
        return inner.union(*[used(item.value) for item in node.keywords])

    names = used(model.tree)

    return names


def point_inputs(spec: dict) -> dict:
    """
    座標ごとに, 表のどの列を使うかを決める関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    inputs: dict
        入力の名前から, source (column) と columns (列の名前の並び. 1 つの
        数の座標は座標と同じ名前で, 2 つ以上の数なら番号も付ける). 渡しても
        答えが変わらない座標の列は, 確かめてから空にする (settle_places)
    """
    inputs = {}
    for name, item in spec["inputs"].items():
        width = prod(item["shape"][1:])
        columns = [name] if width == 1 else [
            f"{name} {place + 1}" for place in range(width)
        ]
        inputs[name] = {"source": COLUMN, "columns": columns}

    return inputs


def same_points(spec: dict, inputs: Any) -> bool:
    """
    推論パッケージに書いた座標の列が, 式の定義と合うかを返す関数

    Parameters
    ----------
    spec: dict
        式の定義
    inputs: Any
        推論パッケージの inputs

    Returns
    ----------
    same: bool
        合えば True (答えに効かないと確かめた座標の列は空でよい)
    """
    expected = point_inputs(spec)
    same = isinstance(inputs, dict) and inputs.keys() == expected.keys() and (
        all(inputs[name] in (item, {**item, "columns": []})
            for name, item in expected.items())
    )

    return same


def point_output(name: str, shape: tuple, dtype: str) -> Optional[dict]:
    """
    座標の式の答えを, 表に足す列として書いた出力の欄を返す関数

    Parameters
    ----------
    name: str
        求める値の名前
    shape: tuple
        1 点の値の形 (1 つの数なら空)
    dtype: str
        値の型の名前

    Returns
    ----------
    output: Optional[dict]
        form (table), columns, shape. 1 点の値が縦横のある配列か, 数が多くて表に
        できなければ None
    """
    width = len(column_names(name, shape, dtype))
    if len(shape) > 1 or width > COLUMN_LIMIT:
        return None

    # 結果の表がほかの意味で使う列の名前は, 値の列の名前にしない
    if name in (*RESERVED_COLUMNS, OUTSIDE) or name.endswith(" (入力)") or (
        name.startswith(RESERVED_PREFIXES)
    ):
        name = f"求めた値 ({name})"
    output = {"form": "table", "shape": [width], "columns": [
        {"name": column, "type": "number", "mean": 0.0, "std": 1.0,
         "integer": False} for column in column_names(name, shape, dtype)
    ]}

    return output


def column_names(name: str, shape: Sequence[int], dtype: str) -> list[str]:
    """
    1 件の値を表に並べるときの, 列の名前を返す関数

    Parameters
    ----------
    name: str
        値の名前
    shape: Sequence[int]
        1 件の形 (1 つの数なら空)
    dtype: str
        値の型の名前

    Returns
    ----------
    columns: list[str]
        後ろの軸から先に進む順の列の名前 (2 つ以上の数なら番号も付け, 複素数は
        実部と虚部の 2 列ずつ)
    """
    parts, count = PARTS if dtype.startswith("complex") else ("",), prod(shape)
    names = [name] if count == 1 else [
        f"{name} {place + 1}" for place in range(count)
    ]
    columns = [f"{one} {part}".strip() for one in names for part in parts]

    return columns


def sample_points(
    spec: dict, count: int, seed: int = 0
) -> list[torch.Tensor]:
    """
    式を確かめるための, 学習した範囲の中の座標を作る関数

    Parameters
    ----------
    spec: dict
        式の定義
    count: int
        点の数
    seed: int = 0
        乱数の種

    Returns
    ----------
    tensors: list[torch.Tensor]
        定義の順の, 何点かの座標
    """
    generator = torch.Generator().manual_seed(seed)
    tensors = [
        item["low"] + (item["high"] - item["low"]) * torch.rand(
            count, *item["shape"][1:], generator=generator,
            dtype=getattr(torch, item["dtype"])
        ) for item in spec["inputs"].values()
    ]

    return tensors


def read_table(source: Any, options: dict, wanted: str) -> pd.DataFrame:
    """
    式に渡す値の表を読む関数

    Parameters
    ----------
    source: Any
        ファイルの場所か表
    options: dict
        読み込みの設定
    wanted: str
        表でないものを渡されたときの文の, 「を渡してください。」の前の部分

    Returns
    ----------
    frame: pd.DataFrame
        表

    Raises
    ----------
    ValueError
        表として読めないものを渡された場合
    """
    if isinstance(source, pd.DataFrame):
        frame = source.reset_index(drop=True)
        return frame
    if not isinstance(source, (str, Path)):
        raise ValueError(f"{wanted} を渡してください。")
    path = Path(source).expanduser()
    if not path.is_file():
        raise ValueError(
            f"{path} はファイルではありません。{wanted} を渡してください。"
        )
    frame = load_data(path, **{"kind": "table", **options}).frame

    return frame


def chosen_columns(
    bundle: "Bundle", frame: pd.DataFrame, chosen: Any
) -> dict[str, list[str]]:
    """
    座標ごとに使う列を決める関数

    Parameters
    ----------
    bundle: Bundle
        座標の式の推論パッケージ
    frame: pd.DataFrame
        座標の表
    chosen: Any
        座標の名前から, 使う列の名前 (2 つ以上の数の座標は並び. 書かない座標は
        推論パッケージに書いた名前)

    Returns
    ----------
    columns: dict[str, list[str]]
        答えに効く座標の名前から, 使う列の名前の並び

    Raises
    ----------
    ValueError
        知らない座標を書いた場合, 列の数が座標と合わない場合, 列が表に無い
        場合
    """
    chosen = chosen or {}
    inputs = {name: item for name, item in bundle.info["inputs"].items()
              if item["columns"]}
    unknown = [str(name) for name in chosen if name not in inputs]
    if unknown:
        raise ValueError(
            f"{'、'.join(unknown)} は、この式に渡す座標ではありません。渡す座標"
            f"は {'、'.join(inputs) or '無し'} です。"
        )
    columns = {}
    for name, item in inputs.items():
        given = chosen.get(name) or item["columns"]
        columns[name] = [given] if isinstance(given, str) else [*given]
        if len(columns[name]) != len(item["columns"]):
            raise ValueError(
                f"座標 {name} は {len(item['columns'])} 個の数なので、使う列を "
                f"{len(item['columns'])} つ選んでください。"
            )

    # 足りない座標をまとめて伝える
    known = {str(column) for column in frame.columns}
    missing = {name: [one for one in given if one not in known]
               for name, given in columns.items()}
    lost = [f"{name} ({'、'.join(given)})" for name, given in missing.items()
            if given]
    if lost:
        raise ValueError(
            f"渡した表に、座標 {'、'.join(lost)} の列がありません。表の列は "
            f"{'、'.join(map(str, frame.columns))} です。座標ごとに、使う列を選"
            "んでください。"
        )

    return columns


def column_numbers(
    frame: pd.DataFrame, column: str, name: str, reasons: list[str]
) -> np.ndarray:
    """
    列を数にし, 数にできない行の理由を書き足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        渡した表
    column: str
        列の名前
    name: str
        渡す値の呼び名. 例: 座標 x
    reasons: list[str]
        行ごとの, 計算しない理由 (空なら計算する. 書き足す)

    Returns
    ----------
    numbers: np.ndarray
        行ごとの数 (数にできない行は nan)
    """
    # 日時と真偽値を, 別の数として読まない
    values = frame.loc[:, column]
    kind = getattr(values.dtype, "kind", "O")
    numbers = pd.to_numeric(
        values if kind in "iuf" else values.astype(str), errors="coerce"
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    empty = values.isna().to_numpy()
    for row in np.flatnonzero(~np.isfinite(numbers)):
        if not reasons[row]:
            reasons[row] = (
                f"{name} の列「{column}」が空です。" if empty[row] else
                f"{name} の列「{column}」の値「{values.iloc[row]}」は、計算に使え"
                "る数ではありません。"
            )

    return numbers


def read_points(
    bundle: "Bundle", source: Any, options: Optional[dict]
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str], list[str]]:
    """
    座標の表から, 式に渡す値を取り出す関数

    Parameters
    ----------
    bundle: Bundle
        座標の式の推論パッケージ
    source: Any
        座標の表かファイルの場所
    options: Optional[dict]
        読み込みの設定と, points (座標の名前から, 使う列の名前)

    Returns
    ----------
    frame: pd.DataFrame
        渡した表
    points: dict[str, np.ndarray]
        座標の名前から, 式の入力の形の値
    reasons: list[str]
        行ごとの, 計算しない理由 (空なら計算する)
    outside: list[str]
        行ごとの, 学習した範囲の外の座標の名前 (無ければ空)

    Raises
    ----------
    ValueError
        表を読めない場合と, 座標の列が無い場合
    """
    options = dict(options or {})
    chosen = options.pop(POINTS, None)
    frame = read_table(source, options, (
        "この推論パッケージは座標から計算するので、座標の列がある表 (CSV など)"
    ))
    frame.columns = [str(column) for column in frame.columns]
    columns = chosen_columns(bundle, frame, chosen)
    reasons, points = [""] * len(frame), {}
    beyond: list[list[str]] = [[] for _ in range(len(frame))]
    for name, item in bundle.spec["inputs"].items():
        if name not in columns:
            # 式が値を決めている座標は, 何を渡しても答えが同じ
            points[name] = np.full((len(frame), *item["shape"][1:]),
                                   item["low"], dtype=item["dtype"])
            continue
        numbers = np.column_stack([
            column_numbers(frame, column, f"座標 {name}", reasons)
            for column in columns[name]
        ])
        edge = EDGE * (item["high"] - item["low"])
        out = (numbers < item["low"] - edge) | (numbers > item["high"] + edge)
        for row in np.flatnonzero(out.any(axis=1)):
            beyond[row].append(name)
        points[name] = numbers.reshape(
            len(frame), *item["shape"][1:]
        ).astype(item["dtype"])
    outside = ["、".join(names) for names in beyond]

    return frame, points, reasons, outside


def with_outside(
    result: pd.DataFrame, outside: list[str]
) -> pd.DataFrame:
    """
    結果の表に, 学習した範囲の外の座標の名前の列を足す関数

    Parameters
    ----------
    result: pd.DataFrame
        結果の表
    outside: list[str]
        行ごとの, 範囲の外の座標の名前

    Returns
    ----------
    result: pd.DataFrame
        outside の列を足した表 (渡した表に同じ名前の列があれば「(入力)」を付け
        て残す)
    """
    result = result.rename(columns={OUTSIDE: f"{OUTSIDE} (入力)"})
    result[OUTSIDE] = outside

    return result


def range_text(bundle: "Bundle") -> str:
    """
    学習した座標の範囲を, 文に入れる形で返す関数

    Parameters
    ----------
    bundle: Bundle
        座標の式の推論パッケージ

    Returns
    ----------
    text: str
        「x は 0〜1、t は 0〜2」の形 (答えに効く座標だけ. 無ければ空)
    """
    text = "、".join(
        f"{item['name']} は {item['low']:g}〜{item['high']:g}"
        for item in points_of(bundle)
    )

    return text


def outside_sentence(bundle: "Bundle", count: int) -> str:
    """
    学習した範囲の外の行があるかを伝える文を返す関数

    Parameters
    ----------
    bundle: Bundle
        座標の式の推論パッケージ
    count: int
        範囲の外の座標がある, 計算した行の数

    Returns
    ----------
    sentence: str
        結果に添える文
    """
    text = range_text(bundle)
    if not text:
        sentence = "この値は座標によらないので、どの行も同じ値になります。"
        return sentence
    if count == 0:
        sentence = f"計算した座標は、全て学習した範囲 ({text}) の中です。"
        return sentence
    sentence = (
        f"計算した座標のうち {count:,} 行は、学習した範囲 ({text}) "
        "の外です。範囲の外は学習していないので、答えが大きく外れることがあり"
        f"ます。その行は、表の {OUTSIDE} の列に、範囲の外の座標の名前が入って"
        "います。"
    )

    return sentence


def points_of(bundle: "Bundle") -> list[dict]:
    """
    画面が使う, 座標の説明を返す関数

    Parameters
    ----------
    bundle: Bundle
        座標の式の推論パッケージ

    Returns
    ----------
    points: list[dict]
        式の順の, 答えに効く座標の name, columns (使う列の名前), low, high
        (学習した範囲)
    """
    points = [
        {"name": name, "columns": [*bundle.info["inputs"][name]["columns"]],
         "low": item["low"], "high": item["high"]}
        for name, item in bundle.spec["inputs"].items()
        if bundle.info["inputs"][name]["columns"]
    ]

    return points
