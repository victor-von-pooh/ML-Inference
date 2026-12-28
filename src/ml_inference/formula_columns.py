"""
表の列から値を求める式 (面積と駅からの距離から家賃を返すモデルなど) の推論
パッケージ

式が使う列だけを新しい表に求める. 学習の表にはあって新しい表には無い列 (これから
知りたい家賃など) は, 式が使わなければ無くてよい
"""
from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import pandas as pd
from ml_eda import STEP_NAMES, Dataset

from ml_inference.dropped import MISSING_PREFIX
from ml_inference.formula_points import COLUMN

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 表の列を持つデータの種類
TABLE_KINDS = ("table", "timeseries")

# ほかの列や行の値を読まない手順 (使わない列が無くても, 残りの列の値は同じ)
ALONE_STEPS = ("drop_columns", "drop_missing", "drop_duplicates",
               "normalize_text", "filter_rows", "condition", "cast", "impute",
               "clip", "log", "standardize", "minmax", "one_hot",
               "label_encode", "datetime_parts")

# 列の値を別の大きさの数に変える手順
SCALING_STEPS = ("clip", "log", "standardize", "minmax")

# 学習で行を絞るのに使ったが, 渡した表に無い列の並びを書く, 結果の表の attrs の鍵
UNCHECKED = "unchecked_columns"

# 文に並べる列の名前の数
NAMES_LIMIT = 5


def is_columns(info: dict) -> bool:
    """
    表の列だけを持つデータセットかを返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    columns: bool
        材料が 1 つの, 表か時系列なら True
    """
    columns = bool(info) and not info.get("materials") and (
        info.get("kind", "table") in TABLE_KINDS
    )

    return columns


def column_inputs(spec: dict, dataset: Dataset) -> dict:
    """
    式の入力ごとに, 表のどの列を渡すかを決める関数

    Parameters
    ----------
    spec: dict
        式の定義
    dataset: Dataset
        表のデータセット

    Returns
    ----------
    inputs: dict
        入力の名前から, source (column) と columns (列の名前 1 つの並び)

    Raises
    ----------
    ValueError
        正解の列を使う式の場合, データセットに無い列を使う場合, 1 件に 1 つの数
        でない入力がある場合
    """
    text = f"式「{spec['formula']}」"
    sources = {name: str(item.get("source") or "")
               for name, item in spec["inputs"].items()}
    truths = [name for name in sources.values() if name in dataset.targets]
    if truths:
        raise ValueError(
            f"{text}は、正解の列 ({'、'.join(truths)}) も使って計算します。新し"
            "いデータには正解が無いので、推論パッケージを作れません。"
        )
    unknown = [f"{name} ({source or '列の名前が無い'})"
               for name, source in sources.items()
               if source not in dataset.features]
    if unknown:
        raise ValueError(
            f"{text}の入力 {'、'.join(unknown)} の列が、データセットにありませ"
            "ん。学習に使ったデータセットを選んでください。"
        )
    wide = [name for name, item in spec["inputs"].items()
            if prod(item["shape"][1:]) != 1]
    if wide:
        raise ValueError(
            f"{text}の入力 {'、'.join(wide)} は、1 行に 2 つ以上の数を受け取り"
            "ます。表の列は 1 行に 1 つの数なので、推論パッケージを作れません。"
        )
    inputs = {name: {"source": COLUMN, "columns": [source]}
              for name, source in sources.items()}

    return inputs


def used_columns(bundle: "Bundle") -> list[str]:
    """
    式が使う, 前処理の後の列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        表の列の式の推論パッケージ

    Returns
    ----------
    names: list[str]
        重なりの無い列の名前
    """
    names = [*dict.fromkeys(
        name for item in bundle.info["inputs"].values()
        for name in item["columns"]
    )]

    return names


def without_columns(step: dict, lost: set[str]) -> dict:
    """
    前処理の手順 1 つから, 新しい表に無い列を除く関数

    Parameters
    ----------
    step: dict
        当てはめた値 (state) を持つ手順
    lost: set[str]
        新しい表に無い列

    Returns
    ----------
    result: dict
        除いた手順 (かける列が残らなければ空)
    """
    def kept(value: Any) -> Any:
        """
        列の並びと, 列の名前から値の辞書から, 無い列を除く関数

        Parameters
        ----------
        value: Any
            手順の値

        Returns
        ----------
        value: Any
            除いた値 (並びでも辞書でもなければ, そのまま)
        """
        if isinstance(value, list):
            return [one for one in value if one not in lost]
        if isinstance(value, dict):
            return {key: one for key, one in value.items() if key not in lost}
        return value

    if step.get("column") in lost:
        return {}
    state = {key: kept(value)
             for key, value in (step.get("state") or {}).items()}
    if step.get("state", {}).get("columns") and not state["columns"]:
        return {}
    result = {**step, **({"state": state} if "state" in step else {})}
    if isinstance(step.get("columns"), list):
        result["columns"] = kept(step["columns"])
        if step["columns"] and not result["columns"]:
            return {}

    return result


def used_only(
    bundle: "Bundle", frame: pd.DataFrame
) -> tuple["Bundle", list[str]]:
    """
    式が使う列だけに前処理をかける推論パッケージを返す関数

    Parameters
    ----------
    bundle: Bundle
        表の列の式の推論パッケージ
    frame: pd.DataFrame
        新しい表

    Returns
    ----------
    part: Bundle
        使う列だけを求める推論パッケージ
    unchecked: list[str]
        学習で行を絞るのに使ったが, 新しい表に無いので絞れない列

    Raises
    ----------
    ValueError
        式が使う列が新しい表に無い場合
    """
    dataset, names = bundle.dataset, used_columns(bundle)
    given = {str(name) for name in frame.columns}
    known = {str(name) for name in (
        dataset.info.get("source") or {}
    ).get("columns") or []}
    steps, unchecked = dataset.recipe.get("steps") or [], []
    lost = known - given - {str(name) for name in dataset.truth_names()}

    # 使う列と, 使う列を作る条件の列は, 無いまま計算しない
    needed = [name for name in names if name in lost] + [
        step["column"] for step in steps
        if step["op"] == "condition" and step.get("column") in lost
        and (step.get("name") or step["column"]) in names
    ]
    if needed:
        raise ValueError(
            f"渡した表に、式で使う列 {'、'.join(dict.fromkeys(needed))} があり"
            f"ません。表の列は {'、'.join(map(str, frame.columns))} です。"
        )
    if lost and all(step["op"] in ALONE_STEPS for step in steps):
        unchecked = [step["column"] for step in steps
                     if step["op"] == "filter_rows"
                     and step.get("column") in lost]
        steps = [kept for kept in (
            without_columns(step, lost) for step in steps
        ) if kept]
    features = [item for item in dataset.info["features"]
                if item["name"] in names]
    part = replace(bundle, dataset=replace(
        dataset, info={**dataset.info, "features": features},
        recipe={**dataset.recipe, "steps": steps}
    ))

    return part, unchecked


def column_values(
    bundle: "Bundle", frame: pd.DataFrame
) -> tuple[dict[str, np.ndarray], list[str]]:
    """
    前処理をかけた表から, 式に渡す値を取り出す関数

    Parameters
    ----------
    bundle: Bundle
        表の列の式の推論パッケージ
    frame: pd.DataFrame
        前処理をかけた表

    Returns
    ----------
    values: dict[str, np.ndarray]
        入力の名前から, 式の入力の形と型の値
    reasons: list[str]
        行ごとの, 計算しない理由 (空なら計算する)
    """
    numbers, reasons = {}, [""] * len(frame)
    empty: list[list[str]] = [[] for _ in range(len(frame))]
    for name in used_columns(bundle):
        column = frame[name]
        kind = getattr(column.dtype, "kind", "O")
        numbers[name] = pd.to_numeric(
            column if kind in "biuf" else column.astype(object).where(
                column.notna(), None
            ).map(str), errors="coerce"
        ).to_numpy(dtype=np.float64, na_value=np.nan)
        missing = column.isna().to_numpy()
        for row in np.flatnonzero(missing):
            empty[row].append(name)
        for row in np.flatnonzero(~np.isfinite(numbers[name]) & ~missing):
            reasons[row] = reasons[row] or (
                f"列「{name}」の値「{column.iloc[row]}」は、計算に使える数では"
                "ありません。"
            )
    reasons = [
        MISSING_PREFIX + "、".join(names[:NAMES_LIMIT])
        + (" など。" if len(names) > NAMES_LIMIT else "。")
        if names else reason for names, reason in zip(empty, reasons)
    ]
    values = {
        name: numbers[bundle.info["inputs"][name]["columns"][0]].reshape(
            len(frame), *item["shape"][1:]
        ).astype(item.get("dtype", "float32"))
        for name, item in bundle.spec["inputs"].items()
    }

    return values, reasons


def scaling_sentence(dataset: Dataset) -> str:
    """
    列の値の大きさを変えてから式に入れることを伝える文を返す関数

    Parameters
    ----------
    dataset: Dataset
        表のデータセット

    Returns
    ----------
    sentence: str
        文 (大きさを変える手順が無ければ空)
    """
    names, steps = {}, {}
    for step in dataset.recipe.get("steps") or []:
        if step["op"] not in SCALING_STEPS:
            continue
        columns = [name for name in (step.get("state") or {}).get(
            "columns"
        ) or [] if name in dataset.features]
        if columns:
            steps[STEP_NAMES.get(step["op"], step["op"])] = True
            names.update(dict.fromkeys(columns, True))
    if not steps:
        return ""
    listed = "、".join([*names][:NAMES_LIMIT]) + (
        " など" if len(names) > NAMES_LIMIT else ""
    )
    sentence = (
        f"列 {listed} の値は、前処理 ({'、'.join(steps)}) で変えてから式に入れ"
        "ています。これらの列と同じものを求める式では、答えも前処理の後の値に"
        "なります。"
    )

    return sentence


def unchecked_sentence(names: Optional[list[str]]) -> str:
    """
    学習で行を絞った条件に合うかを確かめていないことを伝える文を返す関数

    Parameters
    ----------
    names: Optional[list[str]]
        新しい表に無い, 行を絞るのに使った列

    Returns
    ----------
    sentence: str
        文 (無ければ空)
    """
    if not names:
        return ""
    sentence = (
        f"学習では列 {'、'.join(names)} で行を絞りましたが、渡した表にその列が"
        "ないので、条件に合う行かは確かめていません。"
    )

    return sentence
