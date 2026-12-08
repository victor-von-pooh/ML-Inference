"""
画面に出す文を組み立てるときの, 句点の扱い
"""

from typing import Any


def inner(text: Any) -> str:
    """
    別の文を括弧の中や文の途中に埋め込めるよう, 文末の句点を外す関数

    他のライブラリが返す文は「。」で閉じていることがあり, そのまま埋め込む
    と「。)。」になる. 空の文は「理由は不明」にする

    Parameters
    ----------
    text: Any
        埋め込む文 (例外でもよい)

    Returns
    ----------
    stripped: str
        文末の「。」を外した文字列 (空なら「理由は不明」)
    """
    stripped = str(text).rstrip().removesuffix("。") or "理由は不明"

    return stripped
