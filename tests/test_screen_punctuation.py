import ast
import re
from pathlib import Path

import ml_inference
from ml_inference.sentences import inner

# 画面に出る文の置き場 (ライブラリの本体)
SOURCE = Path(ml_inference.__file__).parent

# 日本語の文字
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")


def docstrings(tree: ast.AST) -> set:
    """
    docstring の文字列の節の集合を返す関数

    Parameters
    ----------
    tree: ast.AST
        読んだ構文木

    Returns
    ----------
    found: set
        docstring にあたる節
    """
    # モジュールと関数とクラスの先頭の文字列
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(
                first.value, ast.Constant
            ) and isinstance(first.value.value, str):
                found.add(first.value)

    return found


def tails(node: ast.AST) -> list:
    """
    文を組み立てる式の, 末尾にくる文字列の節を返す関数

    Parameters
    ----------
    node: ast.AST
        文を組み立てる式

    Returns
    ----------
    found: list
        末尾の文字列の節 (文字列で終わらない式は含めない)
    """
    # 連結の右側と, 条件式の両方
    if isinstance(node, (ast.Constant, ast.JoinedStr)):
        found = [node]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        found = tails(node.right)
    elif isinstance(node, ast.IfExp):
        found = tails(node.body) + tails(node.orelse)
    else:
        found = []

    return found


def test_no_english_period_in_screen_sentences() -> None:
    """
    画面に出る文に「. 」が残っていないことを確かめる関数

    Returns
    ----------
    None
    """
    # docstring 以外の日本語の文字列に, 英語の句点が無い
    found = []
    for path in sorted(SOURCE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = docstrings(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(
                node.value, str
            ) and node not in skip and JAPANESE.search(node.value):
                if re.search(
                    r"[぀-ヿ一-鿿)」]\.( |$)", node.value
                ):
                    found.append(f"{path.name}:{node.lineno}")
    assert found == []


def test_raised_messages_end_with_period() -> None:
    """
    例外と一覧に足す文が「。」で閉じていることを確かめる関数

    Returns
    ----------
    None
    """
    # raise の引数と, errors と notes と sentences に足す文の末尾は
    # 「。」で終わる (空の文字列は除く)
    found = []
    for path in sorted(SOURCE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            roots = None
            if isinstance(node, ast.Raise) and isinstance(
                node.exc, ast.Call
            ) and node.exc.args:
                root = node.exc.args[0]
            elif isinstance(node, ast.Call) and isinstance(
                node.func, ast.Attribute
            ) and node.func.attr == "append" and node.args and isinstance(
                node.func.value, ast.Name
            ) and node.func.value.id in ("errors", "notes", "sentences"):
                root = node.args[0]
            elif isinstance(node, ast.Assign) and isinstance(
                node.value, ast.List
            ) and any(isinstance(t, ast.Name) and t.id in (
                "errors", "notes", "sentences"
            ) for t in node.targets):
                roots = node.value.elts
            else:
                continue
            for leaf in (
                [x for r in roots for x in tails(r)] if roots else tails(root)
            ):
                parts = [leaf] if isinstance(leaf, ast.Constant) else (
                    leaf.values
                )
                last = parts[-1] if parts else None
                text = last.value if isinstance(last, ast.Constant) else "x"
                if JAPANESE.search(ast.unparse(leaf)) and not (
                    isinstance(text, str) and text.endswith("。")
                ):
                    found.append(f"{path.name}:{leaf.lineno}")
    assert found == []


def test_inner_strips_the_closing_period() -> None:
    """
    別の文に埋め込む前に, 文末の「。」を外すことを確かめる関数

    Returns
    ----------
    None
    """
    # 閉じた文, 閉じていない文, 例外, 空
    assert inner("読めません。") == "読めません"
    assert inner("読めません") == "読めません"
    assert inner(ValueError("足りません。")) == "足りません"
    assert inner("") == "理由は不明"
