"""
写真や音のある記録で, 前後の行の値も受け取る式 (次の時刻の写真の特徴を予測するモデルや,
前と後の写真から間の動きを当てるモデルなど) に渡す値

同じ写真を何度も書き出さないように, 学習では, 並べる行がどの件かの列から値を引く. 渡さ
れたデータでも, 学習と同じ手順で前後の行を探し, 同じ値を並べる
"""
from typing import Any, Iterator, Optional

import numpy as np

from ml_inference.dropped import listed
from ml_inference.formula_points import COLUMN

# 前後の行の値を並べる入力の, 定義の source の鍵 (元の値の名前と, 並べる行がどの件かの列
# の並び). 推論パッケージの inputs では, rows だけを書く
OF, ROWS = "of", "rows"

# 前後の行の値を並べられる, 推論パッケージの入力の出どころ
NEAR_SOURCES = ("items", COLUMN)


def plain_source(source: Any) -> tuple[Any, list[str]]:
    """
    定義の source を, 元の値の名前と, 並べる行の列に分ける関数

    Parameters
    ----------
    source: Any
        定義の入力の source (名前か, 名前の並びか, of と rows の辞書)

    Returns
    ----------
    name: Any
        元の値の名前か, 名前の並び (読めない辞書なら None)
    rows: list[str]
        並べる行がどの件かの列 (今の行の値だけを渡すなら空)
    """
    if not isinstance(source, dict):
        return source, []
    rows = [*map(str, listed(source.get(ROWS)))]
    name = source.get(OF) if rows else None

    return name, rows


def is_near(spec: dict) -> bool:
    """
    前後の行の値を並べて受け取る入力がある式かを返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    near: bool
        source に rows を書いた入力が 1 つでもあれば True
    """
    near = any(plain_source(item.get("source"))[1]
               for item in (spec.get("inputs") or {}).values())

    return near


def single_shape(name: str, item: dict, count: int) -> list:
    """
    前後の行の値を並べた入力の, 1 行分の値の形を返す関数

    Parameters
    ----------
    name: str
        入力の名前
    item: dict
        定義の入力 (先頭が件の軸の shape を持つ. 並べる行は, 次の軸でつなぐ)
    count: int
        並べる行の数

    Returns
    ----------
    shape: list
        先頭が件の軸の, 1 行分の形

    Raises
    ----------
    ValueError
        並べる行の数で割り切れない場合
    """
    head, *shape = item["shape"]
    width, *rest = shape or [0]
    if not width or width % count:
        raise ValueError(
            f"式の入力 {name} の 1 件の形 {tuple(shape)} を、並べる {count} 行に"
            "分けられません。推論パッケージを作れません。"
        )
    shape = [head, width // count, *rest]

    return shape


def single_inputs(spec: dict) -> tuple[dict, dict[str, list[str]]]:
    """
    前後の行の値を並べる入力を, 1 行分の値を受け取る入力に直す関数

    どの値を渡すかの決まりは, 今の行の値だけを渡す入力と同じ

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    single: dict
        直した定義
    rows: dict[str, list[str]]
        直した入力の名前から, 並べる行がどの件かの列
    """
    inputs, rows = {}, {}
    for name, item in spec["inputs"].items():
        source, columns = plain_source(item.get("source"))
        if columns:
            rows[name] = columns
            item = {**item, "source": source,
                    "shape": single_shape(name, item, len(columns))}
        elif isinstance(item.get("source"), dict):
            item = {**item, "source": None}
        inputs[name] = item
    single = {**spec, "inputs": inputs}

    return single, rows


def near_inputs(inputs: dict) -> dict[str, list[str]]:
    """
    推論パッケージの inputs のうち, 前後の行の値を並べるものを返す関数

    Parameters
    ----------
    inputs: dict
        推論パッケージの inputs

    Returns
    ----------
    rows: dict[str, list[str]]
        入力の名前から, 並べる行がどの件かの列 (無ければ空)
    """
    rows = {name: [*item[ROWS]] for name, item in (inputs or {}).items()
            if item.get(ROWS)}

    return rows


def check_near(name: str, item: dict, near: bool) -> list[str]:
    """
    推論パッケージの入力の rows の書き方を確かめる関数

    Parameters
    ----------
    name: str
        入力の名前
    item: dict
        inference.yaml の inputs の 1 つ
    near: bool
        前後の行の値を渡す式のバージョンか

    Returns
    ----------
    errors: list[str]
        エラーの文 (無ければ空)
    """
    rows = item.get(ROWS)
    if rows is None:
        return []
    if not near or item.get("source") not in NEAR_SOURCES:
        return [f"inputs.{name}.rows は、前後の行の値を渡す式の推論パッケージの、"
                f"source が {' か '.join(NEAR_SOURCES)} の入力だけに書けます。"]
    if not isinstance(rows, list) or not rows or not all(
        isinstance(one, str) and one for one in rows
    ):
        return [f"inputs.{name}.rows は、列の名前の並びにしてください。"]

    return []


class NearRows:
    # 件ごとに選んだ行の値. 写真は重いので, 使う件の分だけを読む
    def __init__(self, values: Any, rows: np.ndarray):
        # 全ての行の値と, 件ごとに並べる行の番号 (件数, 並べる行の数) を保存. 番
        # 号が件ごとに 1 つ (件数,) なら, その行の値のまま
        self.values, self.rows = values, rows
        shape = values.shape[1:]
        if rows.ndim == 2:
            shape = (rows.shape[1] * (shape or (1,))[0], *shape[1:])
        self.shape = (len(rows), *shape)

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
        return len(self.rows)

    def __getitem__(self, index: Any) -> Any:
        """
        件を選ぶ関数

        Parameters
        ----------
        index: Any
            件の番号か, 範囲か, 件ごとの真偽値

        Returns
        ----------
        picked: Any
            番号なら 1 件の値, ほかは選んだ件の NearRows (値はまだ読まない)
        """
        if isinstance(index, (int, np.integer)):
            picked = np.asarray(NearRows(self.values, self.rows[[index]]))[0]
            return picked
        picked = NearRows(self.values, self.rows[index])

        return picked

    def __iter__(self) -> Iterator[np.ndarray]:
        """
        1 件ずつの値を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        items: Iterator[np.ndarray]
            1 件ずつの値
        """
        items = (self[index] for index in range(len(self)))

        return items

    def __array__(
        self, dtype: Any = None, copy: Optional[bool] = None
    ) -> np.ndarray:
        """
        全ての件の値を読む関数

        Parameters
        ----------
        dtype: Any = None
            値の型 (省略すると元の値の型)
        copy: Optional[bool] = None
            NumPy の約束の引数 (いつも新しい配列を返すので使わない)

        Returns
        ----------
        array: np.ndarray
            (件数, 1 件の形) の値. 並べる行は, 1 件の最初の軸でつなぐ
        """
        array = np.asarray(
            self.values[self.rows.reshape(-1)], dtype=dtype
        ).reshape(self.shape)

        return array


def near_reasons(
    numbers: dict[str, np.ndarray], failed: dict[str, list[str]],
    reasons: list[str]
) -> list[str]:
    """
    並べる前後の行の値を使えない行に, 計算しない理由を足す関数

    Parameters
    ----------
    numbers: dict[str, np.ndarray]
        入力の名前から, 件ごとに並べる行の番号
    failed: dict[str, list[str]]
        入力の名前から, 行ごとの, その値を使えない理由 (使える行は空の文字)
    reasons: list[str]
        行ごとの, 計算しない理由 (計算する行は空の文字)

    Returns
    ----------
    reasons: list[str]
        理由を足したもの
    """
    reasons = [*reasons]
    for name, rows in numbers.items():
        for row, places in enumerate(rows.tolist()):
            if reasons[row]:
                continue
            found = next((failed[name][place] for place in places
                          if failed[name][place]), "")
            reasons[row] = found and (
                f"一緒に使う前後の行に、計算に使えない値があります。{found}"
            )

    return reasons
