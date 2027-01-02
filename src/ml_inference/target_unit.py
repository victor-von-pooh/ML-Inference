"""
目的変数の値を書き換えた前処理の手順を読み, 予測と正解を元の単位に戻す

戻せない手順があれば, その理由を伝える文も返す
"""
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from ml_eda import STEP_NAMES

# 学習用の行に当てはめた 2 つの数で値を変える手順
SCALE_STEPS = ("standardize", "minmax")

# 元の単位に戻せる手順
UNIT_STEPS = (*SCALE_STEPS, "log")

# 値を作り直すので, 前の値に戻せない手順
REBUILT_STEPS = ("condition", "label_encode")

# 目的変数の列を選んでも, 値の単位は変わらない手順
SAME_UNIT_STEPS = (
    "aggregate_rows", "fill_dates", "drop_columns", "drop_missing",
    "drop_duplicates", "normalize_text", "filter_rows", "cast", "impute",
    "clip", "one_hot", "datetime_parts", "lag", "neighbor_rows"
)

# 予測の列と同じ名前の, 元の列の名前に付ける印
INPUT_MARK = " (入力)"

# 予測を元の単位に戻す決まりの番号 (戻す決まりを変えたら上げる)
UNIT_RULE = 2


def written_columns(spec: dict) -> list[str]:
    """
    前処理の手順が値を書く列の名前を返す関数

    Parameters
    ----------
    spec: dict
        レシピの手順

    Returns
    ----------
    names: list[str]
        条件で列を作る手順は作る列, 他の手順は値を変えた列
    """
    state = spec.get("state") or {}
    if spec["op"] == "condition":
        return [str(spec.get("name") or spec.get("column"))]
    if spec["op"] in SCALE_STEPS:
        return list(state.get("values") or [])
    columns = state.get("columns") or spec.get("columns")
    names = [columns] if isinstance(columns, str) else list(columns or [])

    return names


def target_steps(recipe: dict, name: str) -> list[tuple[dict, str]]:
    """
    正解の列の値に関わる手順を, かけた順に返す関数

    1 期先から N 期先までを当てるデータセットでは, 正解の列を先へずらす手順が
    元の目的変数から作る. それより前の手順は元の目的変数の名前で探す

    Parameters
    ----------
    recipe: dict
        データセットのレシピ
    name: str
        正解の列の名前

    Returns
    ----------
    steps: list[tuple[dict, str]]
        手順と, その手順をかけたときの列の名前の組
    """
    specs = recipe.get("steps") or []
    ranged = any(spec["op"] == "lead" and spec.get("mode") == "range"
                 for spec in specs)
    column = str(recipe.get("target") or name) if ranged else name
    steps = []
    for spec in specs:
        if spec["op"] == "lead":
            column = name
        elif column in written_columns(spec):
            steps.append((spec, column))

    return steps


def is_unrestorable(op: str) -> bool:
    """
    かける前の値に戻せない手順かを返す関数

    Parameters
    ----------
    op: str
        手順の名前

    Returns
    ----------
    unrestorable: bool
        値を作り直す手順か, 値をどう変えるかが分からない手順か
    """
    unrestorable = op not in (*UNIT_STEPS, *SAME_UNIT_STEPS)

    return unrestorable


def unit_steps(recipe: dict, name: str) -> list[tuple[dict, str]]:
    """
    正解の列の値の単位を変えた, 元に戻せる手順をかけた順に返す関数

    Parameters
    ----------
    recipe: dict
        データセットのレシピ
    name: str
        正解の列の名前

    Returns
    ----------
    steps: list[tuple[dict, str]]
        手順と, その手順をかけたときの列の名前の組. 前の値に戻せない手順が
        あれば, その後の手順だけ
    """
    steps = target_steps(recipe, name)
    start = max((place + 1 for place, (spec, _) in enumerate(steps)
                 if is_unrestorable(spec["op"])), default=0)
    steps = [step for step in steps[start:] if step[0]["op"] in UNIT_STEPS]

    return steps


def original_unit(recipe: dict, values: Any, name: str) -> np.ndarray:
    """
    正解の列の値を, 前処理の前の単位に戻す関数

    Parameters
    ----------
    recipe: dict
        データセットのレシピ
    values: Any
        前処理の後の単位の値 (予測か正解)
    name: str
        正解の列の名前

    Returns
    ----------
    result: np.ndarray
        元の単位の値 (float64. 複素数は complex128)
    """
    # かけた順の逆に戻す
    result = np.array(values)
    result = result.astype(
        np.complex128 if np.iscomplexobj(result) else np.float64
    )
    for spec, column in reversed(unit_steps(recipe, name)):
        if spec["op"] == "log":
            result = np.expm1(result)
        else:
            center, scale = spec["state"]["values"][column]
            result = result * scale + center

    return result


def is_rewritten(recipe: dict, name: str) -> bool:
    """
    前処理が, 列の値を違う単位か番号に書き換えたかを返す関数

    Parameters
    ----------
    recipe: dict
        データセットのレシピ
    name: str
        目的変数でない列の名前

    Returns
    ----------
    rewritten: bool
        SAME_UNIT_STEPS でない手順が値を書いた列か
    """
    rewritten = any(
        spec["op"] not in SAME_UNIT_STEPS and name in written_columns(spec)
        for spec in recipe.get("steps") or []
    )

    return rewritten


def original_values(
    recipe: dict, values: pd.Series, name: str
) -> Optional[pd.Series]:
    """
    前処理を済ませた入力の列の値を, 前処理の前の値に戻す関数

    店や天気のような行の種類を, 新しい表と同じ値で見分けるために使う. 番号に
    した列は元の値の名前に戻す. 単位も番号も変えていない列はそのまま返す

    Parameters
    ----------
    recipe: dict
        データセットのレシピ (当てはめた値を持つ)
    values: pd.Series
        前処理の後の値
    name: str
        目的変数でない列の名前

    Returns
    ----------
    result: Optional[pd.Series]
        前の値. 値を作り直した列か, 値をどう変えたかが分からない列なら None
    """
    result = values
    scaled: list[dict] = []
    for spec in reversed(recipe.get("steps") or []):
        if spec["op"] in SAME_UNIT_STEPS or name not in written_columns(spec):
            continue
        if spec["op"] == "label_encode":
            # 番号から元の値の名前が分かる
            codes = unscaled(result, scaled, name).round()
            names = dict(enumerate(spec["state"]["categories"][name]))
            result, scaled = codes.map(names), []
        elif is_unrestorable(spec["op"]):
            return None
        else:
            scaled = [spec, *scaled]
    if scaled:
        result = unscaled(result, scaled, name)

    return result


def unscaled(values: pd.Series, steps: list[dict], name: str) -> pd.Series:
    """
    単位を変える手順をかけた値を, かける前の数に戻す関数

    逆に計算しただけの数は, 計算の誤差で元の数と少し違う. 同じ手順をかけ直す
    と今の値に戻る数のうち, 最も桁の少ない数を元の数とみなす

    Parameters
    ----------
    values: pd.Series
        手順をかけた後の値
    steps: list[dict]
        UNIT_STEPS の手順 (かけた順)
    name: str
        列の名前

    Returns
    ----------
    result: pd.Series
        かける前の数 (欠けた値と無限大はそのまま. かけ直して今の値に戻る数が
        無ければ, 有効数字 12 桁に丸めた数)
    """
    scales = [None if spec["op"] == "log" else spec["state"]["values"][name]
              for spec in steps]
    after = values.to_numpy(dtype=float, na_value=np.nan, copy=True)
    finite = np.isfinite(after)
    kinds, places = np.unique(after[finite], return_inverse=True)
    before = kinds
    for scale in reversed(scales):
        before = np.expm1(before) if scale is None else (
            before * scale[1] + scale[0]
        )

    # 桁の少ない数から順に, かけ直して確かめる. 対数の最後の桁は計算機で変わる
    # ことがあるので, 12 桁までの数は最後の桁の違いを許す
    found = np.array([float(f"{number:.12g}") for number in before])
    left = np.arange(len(kinds))
    for digits in range(1, 18):
        tried = np.array([float(f"{n:.{digits}g}") for n in before[left]])
        again = tried
        for scale in scales:
            again = np.log1p(again) if scale is None else (
                (again - scale[0]) / scale[1]
            )
        allowed = 4 * np.spacing(np.abs(kinds[left])) if digits <= 12 else 0
        same = np.abs(again - kinds[left]) <= allowed
        found[left[same]] = tried[same]
        left = left[~same]
        if not len(left):
            break
    after[finite] = found[places]
    result = pd.Series(after, index=values.index)

    return result


def source_values(
    dataset: Any, values: pd.Series, name: str
) -> Optional[pd.Series]:
    """
    分割の予測の表の入力の列の値を, 新しい表と同じ値に戻す関数

    Parameters
    ----------
    dataset: Any
        推論パッケージのデータセット (info と recipe を使う)
    values: pd.Series
        分割の予測の表の列の値
    name: str
        予測の表の列の名前 (予測の列と重なる列は「 (入力)」付き)

    Returns
    ----------
    result: Optional[pd.Series]
        元の表の値. 前処理が作った列は元の表に無いので, そのまま返す. 元の値
        が分からない列なら None
    """
    columns = (dataset.info.get("source") or {}).get("columns")
    if isinstance(columns, list) and name not in columns:
        name = name.removesuffix(INPUT_MARK)
        if name not in columns:
            return values
    result = original_values(dataset.recipe, values, name)

    return result


def restoring_changed(recipe: dict, names: Sequence[str]) -> bool:
    """
    前のバージョンと今とで, 予測の単位が違うデータセットかを返す関数

    前のバージョンは正解の列と同じ名前の列にかけた UNIT_STEPS を全て戻して
    いた. そのときに測った値を見分けるために使う

    Parameters
    ----------
    recipe: dict
        データセットのレシピ
    names: Sequence[str]
        正解の列の名前

    Returns
    ----------
    changed: bool
        戻す手順が, どれかの正解の列で前のバージョンと違うか
    """
    specs = [spec for spec in recipe.get("steps") or []
             if spec["op"] in UNIT_STEPS]
    changed = any(
        [spec for spec in specs if name in written_columns(spec)]
        != [spec for spec, _ in unit_steps(recipe, name)]
        for name in names
    )

    return changed


def unrestorable_steps(recipe: dict, names: Sequence[str]) -> list[str]:
    """
    目的変数にかけた, 前の値に戻せない手順の名前を返す関数

    Parameters
    ----------
    recipe: dict
        データセットのレシピ
    names: Sequence[str]
        正解の列の名前

    Returns
    ----------
    steps: list[str]
        画面に出す手順の名前 (重なりは除く)
    """
    steps = list(dict.fromkeys(
        STEP_NAMES.get(spec["op"], spec["op"]) for name in names
        for spec, _ in target_steps(recipe, name)
        if is_unrestorable(spec["op"])
    ))

    return steps


def unit_notes(recipe: dict, names: Sequence[str]) -> list[str]:
    """
    数の予測を元の単位に戻せない理由の文を返す関数

    Parameters
    ----------
    recipe: dict
        データセットのレシピ
    names: Sequence[str]
        正解の列の名前

    Returns
    ----------
    notes: list[str]
        理由の文 (元の単位に戻せれば空)
    """
    remake = [STEP_NAMES[op] for op in REBUILT_STEPS]
    steps = unrestorable_steps(recipe, names)
    rebuilt = [step for step in steps if step in remake]
    others = [step for step in steps if step not in remake]
    notes = []
    if rebuilt:
        notes.append(
            f"目的変数の値を「{'」と「'.join(rebuilt)}」で作り直して学習して"
            "いるので、予測は元の値ではなく、作り直した後の値です。元の値を"
            "予測するには、この手順を前処理から外して学習し直してください。"
        )

    # 後から登録した手順は値をどう変えたかが分からない
    if others:
        notes.append(
            f"目的変数に「{'」と「'.join(others)}」の手順をかけて学習してい"
            "ます。値をどう変える手順かが分からないので、予測はこの手順を"
            "かけた後の値です。元の値を予測するには、この手順を前処理から"
            "外して学習し直してください。"
        )

    return notes


def outcome_notes(recipe: dict, effect: str) -> list[str]:
    """
    値段と効果の予測を, 元の単位で答えられない理由の文を返す関数

    選ぶ値段と配る相手は実験と同じ単位の予測から決める. 予測だけを戻すと
    実験の答えと食い違うので, 戻さずに理由を伝える

    Parameters
    ----------
    recipe: dict
        データセットのレシピ
    effect: str
        答えがどう変わるかの文

    Returns
    ----------
    notes: list[str]
        理由の文 (単位を変えていなければ空)
    """
    target = str(recipe.get("target"))
    changed = list(dict.fromkeys(
        STEP_NAMES.get(spec["op"], spec["op"])
        for spec, _ in target_steps(recipe, target)
        if spec["op"] not in SAME_UNIT_STEPS
    ))
    notes = [
        f"目的変数の列 {target} に「{'」と「'.join(changed)}」をかけて学習し"
        f"ているので、{effect}前処理からこの手順を外して学習し直してください。"
    ] if changed else []

    return notes
