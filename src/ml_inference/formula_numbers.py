"""
番号で表の行や種類を選ぶ式 (計算した温度の表から, 時刻と場所の番号で 1 つの値を
選ぶものなど) に渡す, 番号の確認

新しい表の番号が選べる範囲を外れると, 1 行だけでも全ての計算が止まり, -1 では最後
の値が返る. 番号として使う所と選べる数を推論パッケージを作るときに残し, 合わない行
だけを, 理由を付けて計算から外す
"""
import ast
import copy
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch

from ml_inference.formula_beside import column_tensors
from ml_inference.formula_points import COLUMN
from ml_inference.formulas import CHECKED_ITEMS, formula_value
from ml_inference.procedures import make_generator

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 番号と種類の数を順に渡す関数
KINDS = "one_hot"

# 種類の名前を番号に直す前処理. 学習に無い種類と空は -1 になる
ENCODED = "label_encode"


def number_checks(bundle: "Bundle", tensors: list) -> list[dict]:
    """
    式が番号として使う値と, 選べる数を調べる関数

    学習の行の番号が 1 つでも範囲を外れる式 (前の行を選ぶ「k - 1」で, 始めの行だけ
    最後の行を選ぶものなど) は, 書いたとおりの計算とみなして調べない. モデルの出力
    から決まる番号, 写真などの値から決まる番号, 繰り返しの今の値から決まる番号も調
    べない

    Parameters
    ----------
    bundle: Bundle
        表の列の式の推論パッケージ (行ごとに計算できるもの)
    tensors: list
        定義の順の, 学習の全ての行の入力 (column_tensors の値)

    Returns
    ----------
    checks: list[dict]
        番号の formula (式) と size (選べる数)
    """
    model, sizes = bundle.model(), {}
    files = {name for name, item in bundle.info["inputs"].items()
             if item["source"] != COLUMN}
    few = [tensor[:CHECKED_ITEMS] for tensor in tensors]
    for tree, chosen, place in number_places(model):
        if not is_direct(model, tree, files):
            continue
        try:
            numbers = part_value(bundle, tree, tensors)
            value = part_value(bundle, chosen, few)
            size = int(value if place is None else value.shape[
                axis_of(*place, value.ndim)
            ])
        except Exception:
            # 1 つの値にならないもの. 渡したときの計算で, 理由が分かる
            continue
        if numbers.ndim and len(numbers) == len(tensors[0]) and bool(
            fitting(numbers, size).all()
        ):
            text = ast.unparse(tree)
            sizes[text] = min(size, sizes.get(text, size))
    checks = [{"formula": text, "size": size}
              for text, size in sizes.items()]

    return checks


def number_reasons(
    bundle: "Bundle", values: dict[str, np.ndarray], reasons: list[str]
) -> list[str]:
    """
    番号が選べる範囲に無い行に, 計算しない理由を足す関数

    Parameters
    ----------
    bundle: Bundle
        表の列の式の推論パッケージ
    values: dict[str, np.ndarray]
        入力の名前から, 全ての行の値
    reasons: list[str]
        行ごとの, 計算しない理由 (空なら計算する)

    Returns
    ----------
    reasons: list[str]
        理由を足したもの
    """
    checks = bundle.info["model"].get("numbers")
    if not checks:
        return reasons
    reasons, model = [*reasons], bundle.model()
    trees = {ast.unparse(tree): tree for tree, *_ in number_places(model)}
    for item in checks:
        # 番号で選んだ値をまた番号に使う式があるので, 残った行だけを順に調べる
        kept = [row for row, reason in enumerate(reasons) if not reason]
        tree = trees.get(item["formula"])
        if not kept or tree is None:
            continue
        numbers = part_value(bundle, tree, column_tensors(bundle, {
            name: np.asarray(value)[kept] for name, value in values.items()
        }))
        fits = fitting(numbers, item["size"])
        message = number_message(bundle, tree, item["size"])
        for row, fit in zip(kept, fits.tolist()):
            reasons[row] = "" if fit else message

    return reasons


def number_places(model: Any) -> list[tuple]:
    """
    式の中で, 番号として使う所を集める関数

    種類の名前から絵を作る式のように, 列が繰り返しの中だけに出てくることがあるので,
    繰り返しの始めの値と次の値の式もたどる

    Parameters
    ----------
    model: Any
        式でつないだモデル

    Returns
    ----------
    places: list[tuple]
        番号の式, 選ばれる値か種類の数の式, [ ] の中の並びと何番目か (種類の数な
        ら None). 中で先に計算するものから順に並べる
    """
    places, seen, loops, owners = [], set(), [], model.book.owners

    def visit(node: ast.AST) -> None:
        """
        1 つの式と, その中で使う途中の量をたどる関数

        Parameters
        ----------
        node: ast.AST
            式の構文木

        Returns
        ----------
        None
        """
        if isinstance(node, ast.Name) and node.id in model.book.rows and (
            node.id not in seen
        ):
            seen.add(node.id)
            visit(model.book.rows[node.id])
        if isinstance(node, ast.Name) and node.id in owners and (
            owners[node.id] not in loops
        ):
            loops.append(owners[node.id])
        for child in ast.iter_child_nodes(node):
            visit(child)
        if isinstance(node, ast.Subscript):
            items = node.slice.elts if isinstance(
                node.slice, ast.Tuple
            ) else [node.slice]
            places.extend(
                (item, node.value, (items, order))
                for order, item in enumerate(items)
                if not isinstance(item, (ast.Slice, ast.Constant))
            )
        elif isinstance(node, ast.Call) and isinstance(
            node.func, ast.Name
        ) and node.func.id == KINDS:
            places.append((*node.args, None))

    visit(model.tree)
    # 繰り返しの中で別の繰り返しを使えば, たどる間に loops に足される
    for loop in loops:
        count = len(places)
        for tree in (*loop.starts.values(), *loop.nexts.values()):
            visit(tree)
        # 進める途中の値は, 外で見ると回数の軸が付き, 選べる数を取り違える
        places[count:] = [
            item for item in places[count:]
            if used_names(model, item[1]).isdisjoint(owners)
        ]

    return places


def is_direct(model: Any, tree: ast.expr, files: set[str]) -> bool:
    """
    表の列の値から, モデルと繰り返しを通さずに決まる番号かを返す関数

    Parameters
    ----------
    model: Any
        式でつないだモデル
    tree: ast.expr
        番号の式
    files: set[str]
        写真などのファイルを受け取る入力の名前

    Returns
    ----------
    direct: bool
        表の列の入力を使い, モデル, 繰り返し, ファイルを使わなければ True
    """
    book, names = model.book, used_names(model, tree)
    direct = bool(names & {*model.input_names}) and names.isdisjoint(
        {*book.models, *book.outputs, *book.owners, *files}
    )

    return direct


def used_names(model: Any, tree: ast.expr) -> set[str]:
    """
    式と, その中で使う途中の量の式に出てくる名前を集める関数

    Parameters
    ----------
    model: Any
        式でつないだモデル
    tree: ast.expr
        式の構文木

    Returns
    ----------
    names: set[str]
        名前
    """
    rows, names, rest = model.book.rows, set(), [tree]
    while rest:
        # 途中の量は, その行の式もたどる
        found = {node.id for node in ast.walk(rest.pop())
                 if isinstance(node, ast.Name)} - names
        names |= found
        rest += [rows[name] for name in found if name in rows]

    return names


def axis_of(items: list, order: int, ndim: int) -> int:
    """
    [ ] の中の何番目かの番号が, どの軸から選ぶかを返す関数

    Parameters
    ----------
    items: list
        [ ] の中の並び
    order: int
        何番目か
    ndim: int
        選ばれる値の軸の数

    Returns
    ----------
    axis: int
        軸の番号
    """
    # None は軸を足すだけで, … は残りの軸を全て飛ばす
    marks = [item.value if isinstance(item, ast.Constant) else 0
             for item in items]
    if ... in marks[:order]:
        axis = ndim - sum(mark is not None for mark in marks[order:])
    else:
        axis = sum(mark is not None for mark in marks[:order])

    return axis


def part_value(
    bundle: "Bundle", tree: ast.expr, tensors: list
) -> torch.Tensor:
    """
    推論パッケージの式の一部の値を計算する関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    tree: ast.expr
        式の一部の構文木
    tensors: list
        定義の順の入力

    Returns
    ----------
    value: torch.Tensor
        値
    """
    # 重みは同じものを使い, 計算する式だけを替える
    part, seed = copy.copy(bundle.model()), bundle.info["model"].get("seed")
    part.tree = tree
    value = formula_value(part, tensors, len(tensors[0]),
                          None if seed is None else make_generator(seed))

    return value


def fitting(numbers: torch.Tensor, size: int) -> torch.Tensor:
    """
    行ごとの番号が, 全て選べる範囲の整数かを返す関数

    Parameters
    ----------
    numbers: torch.Tensor
        番号 (先頭が行の軸)
    size: int
        選べる数

    Returns
    ----------
    fits: torch.Tensor
        行ごとの真偽値
    """
    rows = numbers.reshape(len(numbers), -1)
    fits = ((rows == rows.round()) & (rows >= 0) & (rows < size)).all(dim=1)

    return fits


def number_message(bundle: "Bundle", tree: ast.expr, size: int) -> str:
    """
    番号が選べる範囲に無い行の, 計算しない理由の文を作る関数

    同じ理由の行を画面でまとめて数えるので, 行ごとに違う番号は書かない

    Parameters
    ----------
    bundle: Bundle
        表の列の式の推論パッケージ
    tree: ast.expr
        番号の式
    size: int
        選べる数

    Returns
    ----------
    message: str
        理由の文
    """
    allowed = f"0 から {size - 1} までの整数" if size > 1 else "0"
    column = number_column(bundle, tree)
    if column is None:
        message = (
            f"式の中の番号「{ast.unparse(tree)}」が、{allowed}になりません。"
        )
    elif any(step.get("op") == ENCODED
             and column in ((step.get("state") or {}).get("categories") or {})
             for step in bundle.dataset.recipe.get("steps") or []):
        # 種類の名前の列は, 渡した表に番号が無い. 手順の columns は auto のこと
        # や, 書いていないことがあるので, 学習のときに覚えた種類で見る
        message = f"列「{column}」の値が、学習のデータに無い種類か、空です。"
    else:
        message = f"列「{column}」の番号は、{allowed}にしてください。"

    return message


def number_column(bundle: "Bundle", tree: ast.expr) -> Optional[str]:
    """
    番号の式が 1 つの列の値そのものなら, その列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        表の列の式の推論パッケージ
    tree: ast.expr
        番号の式

    Returns
    ----------
    column: Optional[str]
        列の名前 (列の値を使って計算した番号なら None)
    """
    # k[:, 0] のように, 1 つの列の軸を外しただけのものは同じ値
    if isinstance(tree, ast.Subscript):
        tree = tree.value
    columns = bundle.info["inputs"].get(tree.id, {}).get(
        "columns"
    ) if isinstance(tree, ast.Name) else None
    column = columns[0] if columns and len(columns) == 1 else None

    return column
