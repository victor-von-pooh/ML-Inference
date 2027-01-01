"""
表の列から値を求める式 (面積と駅からの距離から家賃を返すモデルなど) の推論
パッケージ

式が使う列だけを新しい表に求める. 学習の表にはあって新しい表には無い列 (これから
知りたい家賃など) は, 式が使わなければ無くても空でもよい. 学習のときだけ使った次
の行の値も作らないので, 今の 1 行だけからでも計算できる
"""
from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import pandas as pd
from ml_eda import STEP_NAMES, Dataset

from ml_inference.dropped import (
    MISSING_PREFIX, listed, missing_reason, neighbor_name
)
from ml_inference.formula_points import COLUMN
from ml_inference.formula_rows import NearRows, near_inputs, near_reasons
from ml_inference.shaped import transform_shaped

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 表の列を持つデータの種類
TABLE_KINDS = ("table", "timeseries")

# ほかの列や行の値を読まない手順 (使わない列が無くても, 残りの列の値は同じ)
ALONE_STEPS = ("drop_columns", "drop_missing", "drop_duplicates",
               "normalize_text", "filter_rows", "condition", "cast", "impute",
               "clip", "log", "standardize", "minmax", "one_hot",
               "label_encode", "datetime_parts")

# 続けて記録した表の, 前後の行の値を並べる手順
NEIGHBOR_STEP = "neighbor_rows"

# 写真や音声のフォルダを読んだ表の, ファイルの場所の列
FILE_COLUMN = "path"

# 日時を分ける手順が作る部分の既定 (ML-EDA の公開の名前に無いので, 写して持つ)
DATE_PARTS = ("year", "month", "day", "weekday", "hour")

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
        入力データが 1 つの, 表か時系列なら True
    """
    columns = bool(info) and not info.get("materials") and (
        info.get("kind", "table") in TABLE_KINDS
    )

    return columns


def is_beside(info: dict) -> bool:
    """
    ファイルの中身に組にしたものや表の列を足したデータセットか, 表に文の列を足した
    データセットかを返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    beside: bool
        入力データが 2 つ以上で, 先頭が表か時系列でないか, 足したのが文だけなら True
    """
    materials = info.get("materials") or []
    added = {item["kind"] for item in materials[1:]}
    beside = is_filed(info) or added == {"text"}

    return beside


def is_filed(info: dict) -> bool:
    """
    1 件ごとの中身がファイルの, 入力データが 2 つ以上のデータセットかを返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    filed: bool
        先頭の入力データが表か時系列でなければ True (入力データの記録が無ければ False)
    """
    materials = info.get("materials") or []
    filed = bool(materials) and materials[0]["kind"] not in TABLE_KINDS

    return filed


def known_columns(dataset: Dataset) -> set[str]:
    """
    学習に使ったデータの, 前処理の前の表にあった列の名前を返す関数

    Parameters
    ----------
    dataset: Dataset
        データセット

    Returns
    ----------
    names: set[str]
        列の名前. ファイルのデータでは, 一緒に置いた表の列 (ロボットの実演の記録
        では, 状態や操作の列, 配列では, 一緒に入れた 1 件に 1 つの値の列) と, 前処
        理の手順に書いてある列 (読み込みが付ける, ファイルの大きさや指紋の列など)
    """
    source = dataset.info.get("source") or {}
    if dataset.info.get("kind", "table") in TABLE_KINDS:
        names = {str(name) for name in source.get("columns") or []}
        return names
    names = {str(name) for name in (
        source.get("metadata") or {}
    ).get("columns") or []}
    if source.get("demonstrations") or source.get("array_kinds"):
        # 実演の記録と配列の値の列は, ファイルと一緒に置いた表のものではない
        written = dataset.info.get("written") or {}
        names |= {str(name) for name in written.get("columns") or {}}
    for step in dataset.recipe.get("steps") or []:
        names |= {str(name) for name in (
            *listed(step.get("columns")), *listed(step.get("column"))
        ) if name != "auto"}

    return names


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
        入力の名前から, source (column) と columns (列の名前の並び. 前後の何行
        かの値を並べた入力では, 行の順に何本も)

    Raises
    ----------
    ValueError
        正解の列を使う式の場合, データセットに無い列を使う場合, 1 件の数と列の数
        が合わない入力がある場合
    """
    text = f"式「{spec['formula']}」"
    sources = {name: [*map(str, listed(item.get("source")))]
               for name, item in spec["inputs"].items()}
    truths = [*dict.fromkeys(name for columns in sources.values()
                             for name in columns if name in dataset.targets)]
    if truths:
        raise ValueError(
            f"{text}は、正解の列 ({'、'.join(truths)}) も使って計算します。新し"
            "いデータには正解が無いので、推論パッケージを作れません。"
        )
    unknown = [
        f"{name} ({'、'.join(lacks) or '列の名前が無い'})"
        for name, columns in sources.items()
        for lacks in [[one for one in columns if one not in dataset.features]]
        if lacks or not columns
    ]
    if unknown:
        raise ValueError(
            f"{text}の入力 {'、'.join(unknown)} の列が、データセットにありませ"
            "ん。学習に使ったデータセットを選んでください。"
        )
    uneven = [
        f"{name} (1 行に {prod(item['shape'][1:])} つの数、列は "
        f"{len(sources[name])} 本)" for name, item in spec["inputs"].items()
        if prod(item["shape"][1:]) != len(sources[name])
    ]
    if uneven:
        raise ValueError(
            f"{text}の入力 {'、'.join(uneven)} は、受け取る数と表の列の数が合い"
            "ません。推論パッケージを作れません。"
        )
    inputs = {name: {"source": COLUMN, "columns": columns}
              for name, columns in sources.items()}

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
        重なりの無い列の名前 (前後の行の値を並べる入力では, 並べる行がどの件かの
        列も)
    """
    inputs = bundle.info["inputs"]
    names = [*dict.fromkeys([
        *(name for item in inputs.values()
          if item["source"] == COLUMN for name in item["columns"]),
        *(name for rows in near_inputs(inputs).values() for name in rows)
    ])]

    return names


def place_columns(bundle: "Bundle") -> dict[str, str]:
    """
    並べる行がどの件かの列から, 行がどの件かの元の列を返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ

    Returns
    ----------
    places: dict[str, str]
        列の名前から, 元の列の名前 (前後の行の値を並べる入力が無ければ空). 元の列
        は写真の場所などで, 新しいデータでは行の番号に替える
    """
    made: dict[str, str] = {}
    for step in bundle.dataset.recipe.get("steps") or []:
        if step["op"] == NEIGHBOR_STEP:
            made.update(made_columns(step))
    places = {
        name: made.get(name, name)
        for rows in near_inputs(bundle.info.get("inputs") or {}).values()
        for name in rows
    }

    return places


def numbered_rows(bundle: "Bundle", frame: pd.DataFrame) -> pd.DataFrame:
    """
    行がどの件かの列を, 渡した表の行の番号に替える関数

    学習と同じ手順をかけると, 前後の行の番号が並ぶ. 写真の要らない式には, この列の
    無い表も渡せる

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    frame: pd.DataFrame
        新しい表

    Returns
    ----------
    result: pd.DataFrame
        替えた表 (前後の行の値を並べる入力が無ければ, 渡した表のまま)
    """
    places = {*place_columns(bundle).values()}
    result = frame.assign(**{
        name: np.arange(len(frame), dtype=float) for name in places
    }) if places else frame

    return result


def numbered_split(bundle: "Bundle", frame: pd.DataFrame) -> pd.DataFrame:
    """
    前処理を済ませた分割の, 並べる行がどの件かの列を, 分割の中の行の番号に替える関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    frame: pd.DataFrame
        分割の表 (全ての行)

    Returns
    ----------
    result: pd.DataFrame
        替えた表 (同じ回に無い行, 除いた行, 別の分割にある行は欠損)

    Raises
    ----------
    ValueError
        列が分割に無い場合
    """
    places = place_columns(bundle)
    missing = [name for name in dict.fromkeys(
        [*places, *places.values()]
    ) if name not in frame]
    if missing:
        raise ValueError(
            f"データセットに、前後の行がどの件かの列 {'、'.join(missing)} があ"
            "りません。学習に使ったデータセットを選んでください。"
        )
    result = frame.assign(**{
        name: frame[name].map({
            value: row for row, value in enumerate(frame[place])
        }) for name, place in places.items()
    })

    return result


def chosen_columns(step: dict) -> list[str]:
    """
    手順に名前で書いた列を返す関数

    Parameters
    ----------
    step: dict
        前処理の手順

    Returns
    ----------
    names: list[str]
        列の名前 (省いたか auto なら空)
    """
    names = listed(step.get("columns"))
    names = [] if names == ["auto"] else names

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
    if chosen_columns(step):
        result["columns"] = kept(chosen_columns(step))
        if not result["columns"]:
            return {}

    return result


def neighbor_columns(step: dict) -> dict[str, tuple[str, int]]:
    """
    前後の行の値を並べる手順が作る列の名前から, 元の列と行のずれを返す関数

    Parameters
    ----------
    step: dict
        neighbor_rows の手順

    Returns
    ----------
    made: dict[str, tuple[str, int]]
        作る列の名前から, 元の列の名前と行のずれ
    """
    made = {
        neighbor_name(name, offset): (name, offset)
        for name in listed(step.get("columns"))
        for offset in listed(step.get("offsets", [1]))
    }

    return made


def made_columns(step: dict) -> dict[str, str]:
    """
    手順が作る列の名前から, 元の列の名前を返す関数

    Parameters
    ----------
    step: dict
        当てはめた値 (state) を持つ手順

    Returns
    ----------
    made: dict[str, str]
        作る列の名前から, 元の列の名前 (同じ名前の列を変えるだけの手順は空)
    """
    op, state, made = step["op"], step.get("state") or {}, {}
    if op == NEIGHBOR_STEP:
        made = {name: column
                for name, (column, _) in neighbor_columns(step).items()}
    elif op == "one_hot":
        made = {f"{name}={value}": name
                for name, values in (state.get("categories") or {}).items()
                for value in values}
    elif op == "datetime_parts":
        made = {f"{name}_{part}": name
                for name in listed(state.get("columns"))
                for part in listed(step.get("parts", DATE_PARTS))}
    elif op == "impute" and step.get("indicator"):
        made = {f"{name}_missing": name for name in state.get("values") or {}}
    elif op == "condition":
        made = {step.get("name") or step["column"]: step["column"]}

    return made


def source_columns(steps: list[dict], names: list[str]) -> list[str]:
    """
    式が使う列と, それを作るのに使う列の名前を返す関数

    前の行の種類を 0 と 1 の列にしたときのように, 手順を続けて作った列も, 元の表
    の列までさかのぼる

    Parameters
    ----------
    steps: list[dict]
        前処理の手順
    names: list[str]
        式が使う, 前処理の後の列

    Returns
    ----------
    names: list[str]
        重なりの無い列の名前
    """
    names = [*names]
    for step in reversed(steps):
        made = made_columns(step)
        names += [made[name] for name in names if name in made]
    names = [*dict.fromkeys(names)]

    return names


def used_neighbors(
    steps: list[dict], names: list[str], gone: set[str]
) -> tuple[list[dict], set[str]]:
    """
    前後の行の値を並べる手順から, 式が使わない行の値を作る分を除く関数

    動きのモデルは次の行の値を正解にして学ぶが, 学習した後に渡すのは今の行だけ.
    使わない値まで作ると, 次の行が無い最後の行を計算できない

    Parameters
    ----------
    steps: list[dict]
        前処理の手順
    names: list[str]
        式が使う列と, その元の列 (source_columns の値)
    gone: set[str]
        渡した表に無い列

    Returns
    ----------
    kept: list[dict]
        残した手順
    gone: set[str]
        渡した表に無い列と, それが無いか使わないので作らない列
    """
    kept, gone = [], {*gone}
    for place, step in enumerate(steps):
        gone |= {name for name, source in made_columns(step).items()
                 if source in gone}
        if step["op"] != NEIGHBOR_STEP or step.get("run") in names:
            kept.append(step)
            continue
        made = neighbor_columns(step)
        used = {name: pair for name, pair in made.items() if name in names}
        if not used:
            gone |= {*made, *listed(step.get("run"))}
            continue

        # 使う行の値は, 表にある列の全てで作る (学習と同じ条件で行を除く)
        sources = {column for column, _ in used.values()}
        columns = [name for name in listed(step["columns"])
                   if name in sources or name not in gone]
        offsets = [*dict.fromkeys(offset for _, offset in used.values())]
        lacks = {name: offset for name, (column, offset) in made.items()
                 if column not in columns or offset not in offsets}
        gone |= {*lacks}
        kept.append({
            **step, "columns": columns, "offsets": offsets,
            "state": {**(step.get("state") or {}), "columns": columns}
        })

        # 前後の行が無い行を, 表に無い列で見分けて除いていたら, 使う列で見分け
        # る. 残すと, 0 と 1 の列が全て 0 になるなどして, そのまま計算される
        watched = {
            lacks[name] for later in steps[place:]
            if later["op"] == "drop_missing"
            for name in chosen_columns(later) or lacks if name in lacks
        }
        short = [name for name, (_, offset) in used.items()
                 if offset in watched]
        if short:
            kept.append({"op": "drop_missing", "columns": short,
                         "state": {"columns": short}})

    return kept, gone


def without_blanks(bundle: "Bundle", frame: pd.DataFrame) -> pd.DataFrame:
    """
    式が使わない列のうち, 値の無い行があるものを新しい表から除く関数

    これから決める操作の列を空にした表のように, 答えに関わらない列が空の行も,
    その列が無い表と同じに計算する. 残すと, 学習で欠損のある行を除いた手順が,
    計算できる行まで除く

    Parameters
    ----------
    bundle: Bundle
        表の列の式の推論パッケージ
    frame: pd.DataFrame
        新しい表

    Returns
    ----------
    result: pd.DataFrame
        除いた表 (ほかの列や行の値を読む手順があれば, 渡した表のまま)
    """
    steps = bundle.dataset.recipe.get("steps") or []
    if any(step["op"] not in (*ALONE_STEPS, NEIGHBOR_STEP) for step in steps):
        return frame

    # 行を絞る列と, 前後の行を見分ける列は, 空ならその行を計算しない
    needed = source_columns(steps, [
        *used_columns(bundle), *(step["column"] for step in steps
                                 if step["op"] == "filter_rows"),
        *(name for step in steps if step["op"] == NEIGHBOR_STEP
          for name in (*listed(step.get("by")), *listed(step.get("time"))))
    ])
    blank = [name for name in frame.columns[frame.isna().any()]
             if str(name) not in needed]
    result = frame.drop(columns=blank)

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
        式が使う列か, 前後の行の値を取り出すのに使う列が新しい表に無い場合
    """
    dataset, names = bundle.dataset, used_columns(bundle)
    given = {str(name) for name in frame.columns}
    steps, unchecked = dataset.recipe.get("steps") or [], []
    given |= {*place_columns(bundle).values()}
    gone = known_columns(dataset) - given
    truths = {str(name) for name in dataset.truth_names()}

    # 使わない前後の行の値は作らない. それを読む後の手順からも除く
    alone = all(step["op"] in (*ALONE_STEPS, NEIGHBOR_STEP)
                for step in steps)
    sources, lost = source_columns(steps, names), gone - truths
    if alone:
        steps, gone = used_neighbors(steps, sources, gone)
    neighbors = [step for step in steps if step["op"] == NEIGHBOR_STEP]

    # 使う列と, 使う列を作る元の列は, 無いまま計算しない
    needed = [name for name in [
        *sources, *(name for step in neighbors
                    for name in listed(step.get("columns")))
    ] if name in lost]
    if needed:
        raise ValueError(
            f"渡した表に、式で使う列 {'、'.join(dict.fromkeys(needed))} があり"
            f"ません。表の列は {'、'.join(map(str, frame.columns))} です。"
        )
    needed = [name for step in neighbors for name in [
        *listed(step.get("by")), *listed(step.get("time"))
    ] if name in lost]
    if needed:
        raise ValueError(
            "この式は、続けて記録した前後の行の値を使います。どの行が続いてい"
            f"るかを見分ける列 {'、'.join(dict.fromkeys(needed))} も、渡す表に"
            "入れてください。"
        )
    lost = gone - truths
    if lost and alone:
        unchecked = [step["column"] for step in steps
                     if step["op"] == "filter_rows"
                     and step.get("column") in lost]
        steps = [kept for kept in (
            without_columns(step, lost) for step in steps
        ) if kept]
    features = [item for item in dataset.info["features"]
                if item["name"] in names]
    features += [{"name": name, "type": "float"}
                 for name in place_columns(bundle)]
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
    inputs = bundle.info["inputs"]
    near = {name: rows for name, rows in near_inputs(inputs).items()
            if inputs[name]["source"] == COLUMN}
    own = {*place_columns(bundle), *(
        column for name, item in inputs.items()
        if item["source"] == COLUMN and name not in near
        for column in item["columns"]
    )}
    wrong: dict[str, dict[int, str]] = {}
    for name in used_columns(bundle):
        column = frame[name]
        kind = getattr(column.dtype, "kind", "O")
        numbers[name] = pd.to_numeric(
            column if kind in "biuf" else column.astype(object).where(
                column.notna(), None
            ).map(str), errors="coerce"
        ).to_numpy(dtype=np.float64, na_value=np.nan)
        missing = column.isna().to_numpy()
        if name not in own:
            # 前後の行の値だけを使う列は, 今の行の値が空でもよい
            wrong[name] = {
                int(row): f"列「{name}」の値が、空か、計算に使える数ではありま"
                "せん。" for row in np.flatnonzero(~np.isfinite(numbers[name]))
            }
            continue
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
    places = {name: row_numbers(numbers, rows) for name, rows in near.items()}
    reasons = near_reasons(places, {
        name: [
            next((wrong[column][row] for column in inputs[name]["columns"]
                  if row in wrong.get(column, {})), "")
            for row in range(len(frame))
        ] for name in near
    }, reasons)
    values = {}
    for name, item in bundle.spec["inputs"].items():
        if inputs[name]["source"] != COLUMN:
            continue
        value = np.stack([
            numbers[column] for column in inputs[name]["columns"]
        ], axis=1)
        if name in near:
            value = np.asarray(NearRows(value, places[name]))
        values[name] = value.reshape(len(frame), *item["shape"][1:]).astype(
            item.get("dtype", "float32")
        )

    return values, reasons


def row_numbers(columns: Any, rows: list[str]) -> np.ndarray:
    """
    並べる行がどの件かの列から, 行の番号を取り出す関数

    Parameters
    ----------
    columns: Any
        列の名前から, 行の番号の並び (表か辞書. 行が無ければ欠損)
    rows: list[str]
        並べる行がどの件かの列

    Returns
    ----------
    numbers: np.ndarray
        (件数, 並べる行の数) の番号 (行が無い所は 0. その件は計算しない)
    """
    numbers = np.nan_to_num(np.stack([
        np.asarray(columns[name], dtype=float) for name in rows
    ], axis=1)).astype(int)

    return numbers


def near_numbers(
    bundle: "Bundle", frame: pd.DataFrame
) -> dict[str, np.ndarray]:
    """
    写真などの前後の行の値を並べる入力の, 並べる行の番号を返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    frame: pd.DataFrame
        並べる行の列に, 行の番号が入った表 (numbered_rows に前処理をかけたもの
        か, numbered_split の値)

    Returns
    ----------
    numbers: dict[str, np.ndarray]
        入力の名前から, (件数, 並べる行の数) の番号. 表の列を受け取る入力は,
        column_values が値を並べるので除く
    """
    inputs = bundle.info["inputs"]
    numbers = {name: row_numbers(frame, rows)
               for name, rows in near_inputs(inputs).items()
               if inputs[name]["source"] != COLUMN}

    return numbers


def side_names(offsets: list[int]) -> list[str]:
    """
    行のずれの並びから, 前と後の何行かを表す言葉を作る関数

    Parameters
    ----------
    offsets: list[int]
        行のずれ (正なら先の行, 負なら前の行. 今の行の 0 を含む)

    Returns
    ----------
    names: list[str]
        「前の 2 行」のような言葉 (使わない側は入れない)
    """
    names = [f"{word}の {count} 行" for word, count in (
        ("前", -min(offsets)), ("後", max(offsets))
    ) if count]

    return names


def rows_sentence(bundle: "Bundle") -> str:
    """
    1 件の計算に, 続けて記録した何行が要るかを伝える文を返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ

    Returns
    ----------
    sentence: str
        文 (前後の行の値を並べる入力が無ければ空. 表では, 足りない行があれば計算
        しない理由で伝わるので, 端の行の値を使うときだけ)
    """
    table = bundle.kind in TABLE_KINDS
    names = used_columns(bundle) if table else place_columns(bundle)

    # 足りない行があると計算しないものと, 同じ回の端の行の値を繰り返すもの
    needed, held = [0], [0]
    for step in bundle.dataset.recipe.get("steps") or []:
        if step["op"] == NEIGHBOR_STEP:
            offsets = held if step.get("edge") == "repeat" else needed
            offsets += [offset for name, (_, offset)
                        in neighbor_columns(step).items() if name in names]
    sides = side_names(needed + held)
    if not sides or table and not any(held):
        return ""
    lacking = side_names(needed)
    count = max(needed + held) - min(needed + held) + 1
    must = "が要ります" if lacking == sides else "を使います"
    files = "" if table else (
        f"写真は、続けて撮った {count} 枚{must}。"
        if bundle.kind == "image" else
        f"ファイルは、続けて記録した {count} 個{must}。"
    )
    sentence = (
        f"1 件の計算に、続けて記録した {count} 行を使います (その行と、"
        f"{'と、'.join(sides)})。{files}同じ回の行を一緒に渡してください。" + (
            "足りない行は計算しません。" if lacking == sides else
            f"{'と、'.join(lacking)}が足りない行は計算しません。" if lacking
            else ""
        )
    )

    # 端の行の値で埋めて計算するので, 渡し忘れても止まらない
    if any(held):
        sentence += (
            f"{'ほかの行が' if lacking else '前後の行が'}足りない所には、渡した行"
            "のうち、同じ回の端の行の値を使います。回の途中の行だけを渡すと、学"
            "習したときと違う値になります。"
        )

    # フォルダのファイルは名前の順に読むので, 桁がそろわないと時刻の順にならない
    if files and FILE_COLUMN in names.values():
        sentence += (
            "フォルダのファイルは名前の順に読むので、2 の前に 10 が来ないように"
            "、名前の数字の桁をそろえてください (0002、0010)。"
        )

    return sentence


def neighbor_reasons(
    dataset: Dataset, frame: pd.DataFrame, shaped: bool, reasons: list[str]
) -> list[str]:
    """
    続けて記録した前後の行が足りずに計算しない行の理由を, 何行を一緒に渡せばよ
    いかの文に替える関数

    Parameters
    ----------
    dataset: Dataset
        使う列だけを求めるデータセット (used_only)
    frame: pd.DataFrame
        前処理の前の表 (reasons と同じ行の並び)
    shaped: bool
        表を整えた後か
    reasons: list[str]
        行ごとの計算しない理由 (計算する行は空の文字)

    Returns
    ----------
    reasons: list[str]
        替えた並び
    """
    steps = [step for step in dataset.recipe.get("steps") or []
             if step["op"] == NEIGHBOR_STEP]
    if not steps or not any(map(missing_reason, reasons)):
        return reasons

    # 元の値が欠けた行と区別するために, 値を 1 に替えて前後の行を並べる
    short = np.zeros((2, len(frame)), dtype=int)
    for step in steps:
        name = listed(step["columns"])[0]
        made = {neighbor_name(name, offset): offset
                for offset in listed(step.get("offsets", [1]))}

        # 写真のフォルダに置いた表では, 時刻も文字で読むので, 数にする手順もかける
        clocks = listed(step.get("time"))
        casts = [{**cast, "columns": clocks, "state": {"columns": clocks}}
                 for cast in dataset.recipe["steps"] if cast["op"] == "cast"
                 and clocks and {*clocks} <= {*cast["state"]["columns"]}]
        marks = transform_shaped(replace(
            dataset, recipe={**dataset.recipe, "steps": [
                *casts,
                {**step, "columns": [name], "state": {"columns": [name]}}
            ]}, info={**dataset.info, "features": [
                {"name": column, "type": "float"} for column in made
            ]}
        ), frame.assign(**{name: 1.0}), shaped)
        for column, offset in made.items():
            side, lacks = short[int(offset > 0)], marks[column].isna()
            side[lacks] = np.maximum(side[lacks], abs(offset))
    reasons = [
        "続けて記録した行が足りません。この行の" + "と、".join(
            f"{word}の {count} 行" for word, count in zip("前後", row) if count
        ) + "も一緒に渡してください。"
        if any(row) and missing_reason(reason) else reason
        for row, reason in zip(short.T.tolist(), reasons)
    ]

    return reasons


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
