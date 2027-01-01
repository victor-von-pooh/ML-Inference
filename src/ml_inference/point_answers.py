"""
点群の 1 点ずつの値を求める式で, 渡した点群の全ての点に答えるための部品

- 学習では, 点の数をそろえるために, 点群ごとに一部の点を選ぶことが多い. 新しい点群でも
  同じように選ぶと, 答えは選んだ点の分だけになり, どの点の値かも分からない
- 有効な点を, 学習と同じ数ずつの組に分けて順に渡し, 答えを渡した点群の点の順に並べ直す.
  最後の組の足りない所は, ほかの点を重ねて埋め, その答えは捨てる
- 答えが渡した点の順に並ぶ式だけに使う. 点の集まりを作り直す式の答えは, 渡した点とは対応
  しないため
"""
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple, Optional

import numpy as np
from ml_eda import Data, Dataset

from ml_inference.arrays import item_shape, point_materials
from ml_inference.formulas import is_whole, value_item

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 点の数をそろえる手順の名前
SAMPLE_STEP = "sample_points"

# 点群と, その点ごとの値を並べた配列の, 出どころの名前
ITEMS = "items"

# 入れ替えた点の答えを同じとみなす, 答えの大きさに対する差の割合 (足す順が変わると, 丸め
# の差が出るため) と, 違ってもよい値の割合 (種類の番号は, 点数がほとんど同じ 2 つの間で,
# 丸めの差だけで変わるため)
SAME_RATE, MOST_APART = 1e-2, 0.05

# 答えが, 渡した点群の全ての点の順に並んでいることの, 予測の表の印
EVERY_POINT = "every_point"

# まとめて計算する点の数の目安 (何百万点もある点群を並べても, メモリに載るように)
POINTS_AT_ONCE = 2_000_000

# 答えを出さない点のある点群の, 理由の文
LOST_TEXT = "位置が数でない {count:,} 点の答えは、空 (NaN) です。"
NO_POINTS = "位置が数の点が、1 つもありません。"


class PointParts(NamedTuple):
    """
    1 件の点群を, 学習と同じ点の数ずつに分けたもの

    Attributes
    ----------
    row: int
        件の番号
    total: int
        渡した点群の点の数
    rows: np.ndarray
        組の順に並べた, 有効な点の番号
    inputs: dict[str, np.ndarray]
        出どころの名前から, (組の数, 1 組の点の数, 値の数) の配列
    """
    row: int
    total: int
    rows: np.ndarray
    inputs: dict[str, np.ndarray]


def point_count(bundle: "Bundle") -> Optional[int]:
    """
    全ての点に答えられるかもしれない推論パッケージの, 1 回に渡す点の数を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    count: Optional[int]
        学習の 1 件の点の数. 点ごとの値で学習した式でないか, 答えの先頭の軸がその数で
        ないか, 渡した件を必ず一度に計算する式なら None
    """
    if not bundle.from_formula or bundle.dataset is None or (
        bundle.from_near or is_whole(bundle.info["model"])
        or not point_materials(bundle.dataset)
    ):
        return None
    shape = item_shape(bundle.dataset.info) or (0,)
    made = value_item(bundle.spec)[0]
    count = shape[0] if len(made) == 2 and made[0] == shape[0] else None

    return count


def turned_points(
    bundle: "Bundle", sources: Mapping[str, np.ndarray], order: np.ndarray
) -> dict[str, np.ndarray]:
    """
    点群と点ごとの値の, 点の並びを入れ替える関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    sources: Mapping[str, np.ndarray]
        出どころの名前から, 先頭の軸が件の配列
    order: np.ndarray
        入れ替えた後の, 点の番号の並び

    Returns
    ----------
    turned: dict[str, np.ndarray]
        入れ替えた配列 (点の並ばない出どころは, 渡したもののまま)
    """
    pointed = {ITEMS, *point_materials(bundle.dataset)}
    turned = {name: values[:, order] if name in pointed else values
              for name, values in sources.items()}

    return turned


def is_same(answer: np.ndarray, turned: np.ndarray) -> bool:
    """
    入れ替えて計算した答えが, 答えを入れ替えたものと同じかを返す関数

    Parameters
    ----------
    answer: np.ndarray
        答えを入れ替えたもの
    turned: np.ndarray
        入れ替えた点を渡した答え

    Returns
    ----------
    same: bool
        違う値の割合が MOST_APART 以下なら True (数でない値は比べない)
    """
    known = np.isfinite(answer) & np.isfinite(turned)
    ours, theirs = answer[known], turned[known]
    largest = np.abs(ours).max(initial=0)
    apart = np.abs(ours - theirs) > SAME_RATE * largest
    same = not len(apart) or float(apart.mean()) <= MOST_APART

    return same


def filled_rows(rows: np.ndarray, count: int) -> np.ndarray:
    """
    点の番号を, 同じ数ずつの組に分ける関数

    Parameters
    ----------
    rows: np.ndarray
        組の順に並べた点の番号 (1 つ以上)
    count: int
        1 組の点の数

    Returns
    ----------
    groups: np.ndarray
        (組の数, count) の番号. 足りない所には, 先頭の番号から順に重ねて入れる
    """
    lack = -len(rows) % count
    groups = np.concatenate([rows, np.resize(rows, lack)]).reshape(-1, count)

    return groups


def shuffled_rows(valid: np.ndarray, count: int) -> np.ndarray:
    """
    有効な点の番号を, 組に分ける順に並べる関数

    Parameters
    ----------
    valid: np.ndarray
        点ごとの, 使えるかどうか
    count: int
        1 組の点の数

    Returns
    ----------
    rows: np.ndarray
        番号. どの組も形の全体から選んだ点になるように, 無作為に並べる (いつも同じ順).
        1 組で足りるなら, 渡した順のまま
    """
    rows = np.flatnonzero(valid)
    if len(rows) != count:
        rows = np.random.default_rng(0).permutation(rows)

    return rows


def first_points(array: np.ndarray, count: int) -> np.ndarray:
    """
    点の数をそろえずに学習した式に, 点の数の違う点群を渡したときの, 1 組目を返す関数

    Parameters
    ----------
    array: np.ndarray
        (点の数, 値の数) の配列
    count: int
        1 組の点の数

    Returns
    ----------
    points: np.ndarray
        (count, 値の数) の配列 (位置が数でない点は除く. 使える点が無ければ, 渡したもの
        のまま)
    """
    rows = shuffled_rows(np.isfinite(array).all(axis=1), count)
    points = array[filled_rows(rows, count)[0]] if len(rows) else array

    return points


def with_steps(dataset: Dataset, steps: list[dict]) -> Dataset:
    """
    点群にかける手順だけを替えたデータセットを返す関数

    Parameters
    ----------
    dataset: Dataset
        データセット
    steps: list[dict]
        替える手順

    Returns
    ----------
    changed: Dataset
        新しいデータセット (元のものは変えない)
    """
    changed = replace(dataset, recipe={**dataset.recipe, "item_steps": steps})

    return changed


def point_values(
    dataset: Dataset, name: str, value: Any, source: dict,
    cloud: Mapping[str, Any], count: Optional[int]
) -> np.ndarray:
    """
    点群の手順が選んだ点の, 点ごとの値を返す関数

    Parameters
    ----------
    dataset: Dataset
        学習に使ったデータセット
    name: str
        入力データの名前
    value: Any
        表のセルの値 (配列の場所)
    source: dict
        渡されたデータの読み込みの記録
    cloud: Mapping[str, Any]
        組の点群
    count: Optional[int]
        全ての点に答えるときの, 1 回に渡す点の数 (答えないなら None)

    Returns
    ----------
    values: np.ndarray
        (点の数, 値の数) の配列. count があって点の数が違えば, 選んだ count 個
    """
    values = dataset.transform_material(name, value, source, cloud=cloud)
    if count is not None and len(values) != count:
        values = first_points(values, count)

    return values


def split_points(
    bundle: "Bundle", data: Data, row: int, count: int
) -> PointParts:
    """
    1 件の点群と点ごとの値を, 学習と同じ点の数ずつに分ける関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        渡されたデータ
    row: int
        件の番号
    count: int
        1 組の点の数

    Returns
    ----------
    parts: PointParts
        分けたもの (使える点が無ければ, rows が空で, inputs も空)
    """
    dataset, cloud = bundle.dataset, data.load_item(row)
    steps = dataset.recipe.get("item_steps") or []
    places = [place for place, step in enumerate(steps)
              if step["op"] == SAMPLE_STEP]
    first = places[0] if places else 0

    # 点を選ぶ前の手順は点群の全体に, 後の手順は組ごとにかける (学習と同じ)
    whole = with_steps(dataset, [])
    points = with_steps(dataset, steps[:first]).transform_item(
        cloud
    ) if first else np.asarray(cloud["points"], dtype=np.float64)
    after = with_steps(dataset, [step for step in steps[first:]
                                 if step["op"] != SAMPLE_STEP])
    values = {
        name: whole.transform_material(
            name, data.frame[item["column"]].iloc[row], data.source,
            cloud=cloud
        ) for name, item in bundle.added_materials.items()
        if name in point_materials(dataset)
    }
    rows = shuffled_rows(np.isfinite(points).all(axis=1), count)
    groups = filled_rows(rows, count) if len(rows) else []
    inputs = {
        ITEMS: np.stack([after.transform_item({"points": points[group]})
                         for group in groups]),
        **{name: array[groups] for name, array in values.items()}
    } if len(rows) else {}
    parts = PointParts(row, len(points), rows, inputs)

    return parts


def placed_answers(parts: PointParts, answers: list) -> np.ndarray:
    """
    組ごとの答えを, 渡した点群の点の順に並べ直す関数

    Parameters
    ----------
    parts: PointParts
        分けた点群
    answers: list
        組ごとの (1 組の点の数, 値の数) の答え

    Returns
    ----------
    placed: np.ndarray
        (渡した点の数, 値の数) の答え (答えの無い点は NaN)
    """
    joined = np.concatenate(answers)
    placed = np.full((parts.total, *joined.shape[1:]), np.nan,
                     dtype=joined.dtype)
    placed[parts.rows] = joined[:len(parts.rows)]

    return placed


def joined_inputs(
    held: list[PointParts], sources: Mapping[str, Any]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    何件かの点群の組を, 1 つの並びにつなぐ関数

    Parameters
    ----------
    held: list[PointParts]
        分けた点群 (1 つ以上)
    sources: Mapping[str, Any]
        式の入力の, 出どころの名前から, 先頭の軸が件の配列

    Returns
    ----------
    inputs: dict[str, np.ndarray]
        出どころの名前から, 先頭の軸が組の配列. 1 件に 1 つの値 (表の列など) は, その件
        のどの組にも同じものを渡す
    owners: np.ndarray
        組ごとの, 件の番号
    """
    owners = np.repeat([parts.row for parts in held],
                       [len(parts.inputs[ITEMS]) for parts in held])
    inputs = {
        name: np.concatenate([parts.inputs[name] for parts in held])
        if name in held[0].inputs else np.asarray(values)[owners]
        for name, values in sources.items()
    }

    return inputs, owners


def point_advice(bundle: "Bundle", column: str) -> str:
    """
    渡したデータに, 点群の 1 点ずつの値が無いときの, 要るものと置き方の文を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    column: str
        渡したデータに無かった, 値の列

    Returns
    ----------
    advice: str
        画面に出す文 (点ごとの値の列でなければ空)
    """
    info = bundle.dataset.info
    names = [name for name, item in bundle.added_materials.items()
             if item["column"] == column and (
                 name in point_materials(bundle.dataset)
             )]
    if not names:
        return ""
    read = (info.get("source") or {}).get("paired_arrays") or []
    inside = next((item.get("columns_inside") for item in read
                   if item.get("column") == column), None)
    width = (item_shape(info, names[0]) or (1,))[-1]
    way = (
        f"点群のファイルに、学習と同じ {'、'.join(map(str, inside))} の列を入れてく"
        "ださい。"
    ) if inside else (
        f"点群の点と同じ順に並べた (点の数, {width}) の配列を .npy のファイルにし、"
        "学習と同じ置き方で点群と一緒に渡してください。"
    )
    advice = f"このモデルは、点ごとの値「{column}」も使います。{way}"

    return advice


def tell_points(
    sizes: Mapping[int, tuple[int, int]], count: int, length: int
) -> tuple[list[str], list[str]]:
    """
    点群の分け方と, 答えの無い点のあることを伝える文を返す関数

    Parameters
    ----------
    sizes: Mapping[int, tuple[int, int]]
        答えた件の番号から, 渡した点の数と, 答えの付いた点の数
    count: int
        1 回に渡した点の数
    length: int
        渡した件の数

    Returns
    ----------
    reasons: list[str]
        行ごとの理由 (全ての点に答えた件は空)
    sentences: list[str]
        結果に添える文
    """
    lost = {row: total - known for row, (total, known) in sizes.items()
            if total > known}
    reasons = [LOST_TEXT.format(count=lost[row]) if row in lost else ""
               for row in range(length)]
    apart = sum(known != count for _, known in sizes.values())
    sentences = [
        f"学習の 1 件は {count:,} 点なので、点の数の違う {apart:,} 件は {count:,} "
        "点ずつに分けて計算し、答えを、渡した点の順に並べました。"
    ] if apart else []
    if lost:
        sentences.append(
            f"{len(lost):,} 件の点群には、位置が数でない点があります。その点の答えは"
            "、空 (NaN) にしてあります。"
        )

    return reasons, sentences
