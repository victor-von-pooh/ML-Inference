"""
目的変数の値を書き換えた前処理の手順を読み, 予測と正解を元の単位に戻す

戻せない手順があれば, その理由を伝える文も返す
"""
from typing import Any, Sequence

import numpy as np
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

# 予測を元の単位に戻す決まりの番号. 作ったときに測った値 (予測誤差と, 実験の
# 記録との比べ) に残し, 戻す決まりを変えたら上げる. 番号の無い記録は, 正解の
# 列と同じ名前の列にかけた UNIT_STEPS を全て戻していたバージョンのもの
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

    1 期先から N 期先までの全てを当てるデータセットでは, 正解の列
    (y_lead1 など) は先へずらす手順が元の目的変数 (y) から作る. それより前
    の手順は元の目的変数の名前で, 後の手順は正解の列の名前で探す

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
        値を作り直す手順か, 値をどう変えるかが分からない手順 (後から登録した
        手順) か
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
        あれば, その後の手順だけ (それより前の手順を戻しても, 元の値にも
        手順の後の値にもならない)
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
        元の単位の値 (float64. 複素数の値は, 虚部が消えないように complex128)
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


def restoring_changed(recipe: dict, names: Sequence[str]) -> bool:
    """
    前のバージョンと今とで, 予測の単位が違うデータセットかを返す関数

    前のバージョンは, 正解の列と同じ名前の列にかけた UNIT_STEPS を全て戻して
    いた. 先へずらして正解の列を作る前の手順は戻さず, 前の値に戻せない手順
    より前の手順は戻していたので, そのときに測った値を見分けるために使う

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

    # 後から登録した手順は, 値をどう変えたかが分からない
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
    値段と効果の推論パッケージが, 元の単位で答えられない理由の文を返す関数

    選ぶ値段と配る相手は, 実験と同じ単位の予測から決める. 予測だけを元の
    単位に戻すと実験の答えと食い違うので, 戻さずに理由を伝える

    Parameters
    ----------
    recipe: dict
        値段を変えた記録か, 介入の記録のデータセットのレシピ
    effect: str
        答えがどう変わるかの文

    Returns
    ----------
    notes: list[str]
        理由の文 (目的変数の単位を変えていなければ空)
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
