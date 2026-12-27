"""
評価のデータの正解に書いてあるクラスと, 答えのクラスの名前を合わせる

正解は書いてある値のまま使い, 答えのほうを正解の書き方に合わせる. 数の書き方
の違い (1 と 1.0) だけをそろえ, 0 で始まる番号 (01), 大文字と小文字, 空白の
違いは, 別のクラスとして残す
"""
import re
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from ml_eda import STEPS

from ml_inference.bundle import Bundle
from ml_inference.decision import group_key
from ml_inference.evaluation import is_number, zero_led
from ml_inference.truth import is_blank

# 数の目盛りを変える手順 (当てはめた値から元の数に戻せる)
SCALE_STEPS = ("standardize", "minmax", "log")

# 学習のときに目的変数の値を書き換え, クラスの名前を変える表の手順
LABEL_STEPS = ("condition", "cast", "normalize_text", "label_encode", "clip",
               *SCALE_STEPS)

# 数を変えない型の変換 (数の文字にしても, 数に戻せる)
KEPT_CASTS = ("float", "str", "category")

# 数の文字
NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")


def label_names(values: Any) -> np.ndarray:
    """
    クラスの値を, 比べられる名前にする関数

    Parameters
    ----------
    values: Any
        値の並び

    Returns
    ----------
    names: np.ndarray
        名前の文字 (整数の小数は整数の文字. 空の値は None) の配列
    """
    names = np.empty(len(values), dtype=object)
    names[:] = [None if is_blank(value) else group_key(value)
                for value in values]

    return names


def number_name(name: str) -> Optional[str]:
    """
    数の文字を, 同じ数なら同じになる名前にする関数

    Parameters
    ----------
    name: str
        クラスの名前

    Returns
    ----------
    number: Optional[str]
        1.0 と 01 は 1, 1.50 は 1.5 (数の文字でなければ None)
    """
    text = name.strip()
    if NUMBER.fullmatch(text) is None:
        return None
    number = str(int(text)) if text.lstrip("+-").isdigit() else (
        group_key(float(text))
    )

    return number


def matched_names(values: pd.Series, classes: Sequence[str]) -> np.ndarray:
    """
    正解の値ごとに, 同じクラスを指す答えの名前を返す関数

    Parameters
    ----------
    values: pd.Series
        正解の列 (書いてある値)
    classes: Sequence[str]
        答えのクラスの名前

    Returns
    ----------
    names: np.ndarray
        行ごとの答えの名前 (合うクラスが無ければ書いてある値の文字. 空の
        値は None)

    Raises
    ----------
    ValueError
        数として読まれた正解と 0 で始まるクラスを見分けられない場合と, 正解
        の中の 0 で始まる番号と始まらない番号が同じ答えに当たる場合
    """
    # 数になった正解は, 先頭の 0 があったかが分からない
    names = label_names(values)
    led = [name for name in classes if zero_led(name)]
    if led and any(
        isinstance(value, (int, float, np.number))
        and not isinstance(value, (bool, np.bool_)) and not is_blank(value)
        for value in values
    ):
        raise ValueError(
            "正解の列が数として読まれているので、0 で始まるクラス "
            f"({'、'.join(led[:3])}) と見分けられません。正解の列を文字の"
            "まま持つ表か、CSV のファイルを渡してください。"
        )

    # 同じ数のクラス. 0 で始まる番号は, 数の列で学習してクラスの名前が全て
    # 数になっている場合だけ合わせる
    numbers = {number_name(name): name for name in classes
               if not zero_led(name) and number_name(name) is not None}
    plain = len(numbers) == len(set(classes))
    found = {}
    for name in dict.fromkeys(name for name in names if name is not None):
        number = number_name(name)
        found[name] = numbers[number] if (
            name not in classes and number in numbers
            and (plain or not zero_led(name))
        ) else name
    for name, label in found.items():
        twins = [other for other in found if found[other] == label]
        if zero_led(name) and len(twins) > 1:
            raise ValueError(
                f"正解の {'、'.join(twins[:3])} は、答えでは同じ {label} に"
                "なるので見分けられません。文字のまま読んで学習したモデルを"
                "使ってください。"
            )
    names[:] = [None if name is None else found[name] for name in names]

    return names


def class_names(bundle: Bundle) -> list[str]:
    """
    推論パッケージの答えのクラスを, 前処理の前の書き方で返す関数

    Parameters
    ----------
    bundle: Bundle
        分類の推論パッケージ

    Returns
    ----------
    names: list[str]
        bundle.classes と同じ順の名前 (番号に変えるか目盛りを変えて学習した
        クラスは, 変える前の値. 元に戻せなければそのまま)
    """
    # 番号に変えた手順から後は, 番号に変える前の値に同じ手順をかけて, どの
    # クラスになったかを求める (番号の型を変えた後でも戻せる)
    names, target = list(bundle.classes), bundle.dataset.target
    steps = label_steps(bundle)
    start, encoded = undone_steps(steps)
    if encoded < len(steps):
        values = steps[encoded]["state"]["categories"][target]
        labels = learned_labels(bundle, pd.Series(values), steps[encoded:])
        found: dict[str, list[str]] = {}
        for value, label in zip(values, labels):
            found.setdefault(label, []).append(group_key(value))
        names = [found[name][0] if len(found.get(name, [])) == 1 else name
                 for name in names]

    # 目盛りを変えた手順は, 間の型の変換で値が変わっていなければ, 当てはめた
    # 値から戻す
    if keeps_numbers(steps[start:encoded]):
        for spec in reversed(steps[start:encoded]):
            if spec["op"] in SCALE_STEPS:
                names = [unscaled_name(name, spec, target) for name in names]

    return names


def undone_steps(steps: Sequence[dict]) -> tuple[int, int]:
    """
    目的変数を書き換えた手順のうち, 元に戻せるものの始まりを返す関数

    条件で 2 つに分けた目的変数は, 分けた後の値を正解に書くので, 条件より前
    には戻さない

    Parameters
    ----------
    steps: Sequence[dict]
        label_steps の手順

    Returns
    ----------
    start: int
        戻せる手順の始まりの位置 (無ければ手順の数)
    encoded: int
        条件より後で, 初めに番号へ変えた手順の位置 (無ければ手順の数)
    """
    first = max((place + 1 for place, spec in enumerate(steps)
                 if spec["op"] == "condition"), default=0)
    encoded = next((place for place in range(first, len(steps))
                    if steps[place]["op"] == "label_encode"), len(steps))

    # 目盛りを変えた手順まで, その後の型の変換も飛ばしてさかのぼる
    start = encoded
    for place in range(encoded - 1, first - 1, -1):
        if steps[place]["op"] in SCALE_STEPS:
            start = place
        elif steps[place]["op"] != "cast":
            break

    return start, encoded


def keeps_numbers(steps: Sequence[dict]) -> bool:
    """
    目盛りを変えた後の型の変換が, 数を変えていないかを返す関数

    Parameters
    ----------
    steps: Sequence[dict]
        目盛りを変えた手順から後の, 目盛りの手順と型の変換

    Returns
    ----------
    result: bool
        変えていないか. 整数への変換は端数を切り捨てるので, 初めから 0 と 1
        の, 最小と最大にそろえた直後だけ
    """
    scale = None
    for spec in steps:
        if spec["op"] in SCALE_STEPS:
            scale = spec["op"]
        elif spec.get("to") not in KEPT_CASTS and (
            scale != "minmax" or spec.get("to") != "int"
        ):
            return False

    return True


def unscaled_name(name: str, spec: dict, target: str) -> str:
    """
    目盛りを変えたクラスの名前を, 変える前の数の名前に戻す関数

    Parameters
    ----------
    name: str
        クラスの名前
    spec: dict
        目盛りを変えた手順 (SCALE_STEPS)
    target: str
        目的変数

    Returns
    ----------
    unscaled: str
        変える前の数の名前 (数の文字でなければそのまま). 計算の誤差が出ない
        ように, 12 桁に丸める
    """
    if number_name(name) is None:
        return name
    number = float(name)
    if spec["op"] == "log":
        number = float(np.expm1(number))
    else:
        center, scale = spec["state"]["values"][target]
        number = number * scale + center
    unscaled = group_key(float(f"{number:.12g}"))

    return unscaled


def label_steps(bundle: Bundle) -> list[dict]:
    """
    目的変数の値を書き換える, レシピの表の手順を返す関数

    Parameters
    ----------
    bundle: Bundle
        分類の推論パッケージ

    Returns
    ----------
    steps: list[dict]
        かける順の手順 (他の列から目的変数を作る条件の手順は含まない)
    """
    target = bundle.dataset.target
    steps = []
    for spec in bundle.dataset.recipe.get("steps", []):
        if spec["op"] == "condition":
            names = [spec.get("column")] if (
                spec.get("name") in (None, "", target)
            ) else []
        else:
            names = (spec.get("state") or {}).get("columns") or []
        if spec["op"] in LABEL_STEPS and target in names:
            steps.append(spec)

    return steps


def rewriting_steps(bundle: Bundle) -> list[dict]:
    """
    クラスの名前を, 元の値から変えた手順を返す関数

    Parameters
    ----------
    bundle: Bundle
        分類の推論パッケージ

    Returns
    ----------
    steps: list[dict]
        label_steps のうち, 目盛りと番号に変えた手順から後を除いたもの (元の
        値に戻せるので, 除いた手順の前の値が正解の書き方になる)
    """
    steps = label_steps(bundle)
    steps = steps[:undone_steps(steps)[0]]

    return steps


def value_kind(values: Sequence[Any]) -> str:
    """
    値の並びが, 数, 真偽値, 他の文字のどれかを返す関数

    Parameters
    ----------
    values: Sequence[Any]
        空でない値の並び

    Returns
    ----------
    kind: str
        全て数 (数の文字も含む) なら number, 全て真偽値なら bool, 他は text
    """
    names = [group_key(value) for value in values]
    if all(number_name(name) is not None for name in names):
        kind = "number"
    else:
        kind = "bool" if set(names) <= {"True", "False"} else "text"

    return kind


def compared_values(spec: dict) -> list:
    """
    条件の手順が, 列の値と比べる値を返す関数

    Parameters
    ----------
    spec: dict
        condition の手順

    Returns
    ----------
    values: list
        比べる値の並び (空かどうかを見る条件なら空の並び)
    """
    value = spec.get("value")
    if spec.get("compare") in ("notna", "isna") or value is None:
        return []
    values = list(value) if isinstance(value, (list, tuple)) else [value]

    return values


def before_split(values: pd.Series, spec: dict) -> pd.Series:
    """
    正解の列を, 分ける条件と比べられる型にする関数

    同じ 0 と 1 でも, 学習では数, 評価では文字 (その逆も) のことがある. 型が
    違うと, 条件に合う値も合わないことになる

    Parameters
    ----------
    values: pd.Series
        正解の列
    spec: dict
        condition の手順

    Returns
    ----------
    before: pd.Series
        数の条件なら数に, 文字の条件なら文字にした列. 数にできない文字
        (「不明」など) は空にし, 1 つも数にできなければ元のまま
    """
    compared = compared_values(spec)
    if not compared:
        return values
    words = any(isinstance(value, str) for value in compared)
    if words == (not is_number(values)):
        return values
    if words:
        before = pd.Series(label_names(values), index=values.index)
        return before
    numbers = pd.to_numeric(values, errors="coerce")
    before = numbers if numbers.notna().any() else values

    return before


def learned_labels(
    bundle: Bundle, values: pd.Series, steps: Optional[list[dict]] = None
) -> np.ndarray:
    """
    正解の列が前処理の前の値だった場合の, 学習のときのクラスを返す関数

    Parameters
    ----------
    bundle: Bundle
        分類の推論パッケージ
    values: pd.Series
        正解の列
    steps: Optional[list[dict]] = None
        かける手順 (None なら label_steps の全て)

    Returns
    ----------
    labels: np.ndarray
        行ごとの, 学習のときの手順をかけたクラスの名前 (空の値と, 手順を
        かけられない列は None)
    """
    target = bundle.dataset.target
    steps = label_steps(bundle) if steps is None else steps
    if steps and steps[0]["op"] == "condition":
        values = before_split(values, steps[0])
    frame = pd.DataFrame({target: values})
    try:
        for spec in steps:
            params = {key: value for key, value in spec.items()
                      if key not in ("op", "state")}
            if "columns" in params:
                params["columns"] = [target]
            state = {key: {target: value[target]} if isinstance(value, dict)
                     else value for key, value in (spec.get("state")
                                                   or {}).items()}
            frame = STEPS[spec["op"]].apply(
                frame, params, {**state, "columns": [target]}
            )
    except (TypeError, ValueError):
        # 数の手順に文字の列など, 前処理の前の値ではない
        return np.full(len(values), None, dtype=object)
    labels = label_names(frame[target])
    labels[values.isna().to_numpy()] = None

    return labels


def check_truth_labels(
    bundle: Bundle, values: pd.Series, truth: np.ndarray,
    names: Sequence[str]
) -> None:
    """
    正解の列に, 推論パッケージの答えの名前が入っているかを確かめる関数

    学習のときの手順をかける前の値と, 番号などに変えた後の値は, 答えの名前と
    同じ文字でも別のクラスを指すことがあるので, 数えずに止める

    Parameters
    ----------
    bundle: Bundle
        分類の推論パッケージ
    values: pd.Series
        正解の列
    truth: np.ndarray
        matched_names で合わせた名前
    names: Sequence[str]
        推論パッケージの答えのクラスの名前

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        2 つに分ける前の数など, 学習のときの手順をかける前の値か, 番号などに
        変えた後の値が入っている場合
    """
    # 答えに無い値のうち, 学習のときの手順をかけるとクラスになるもの
    outside = np.array([
        name is not None and name not in names for name in truth
    ], dtype=bool)
    if not outside.any() or not label_steps(bundle):
        return
    labels = learned_labels(bundle, values)
    before = [name for name, label in zip(truth[outside], labels[outside])
              if label in bundle.classes]
    if before:
        shown = "、".join(dict.fromkeys(before[:3]))
        raise ValueError(
            f"正解の列 {bundle.dataset.target} に、学習のときにクラスへ直す"
            f"前の値 ({shown} など) が入っています。この推論パッケージは "
            f"{'、'.join(names[:5])} のどれかを答えるので、正解の列には同じ"
            "名前を入れてください。"
        )

    # 答えに無い値があり, 全てクラスの番号と読めるもの
    if {name for name in truth if name is not None} <= set(bundle.classes):
        shown = "、".join(dict.fromkeys(truth[outside][:3]))
        raise ValueError(
            f"正解の列 {bundle.dataset.target} に、学習のときに番号などへ変えた"
            f"後の値 ({shown} など) が入っています。この推論パッケージは "
            f"{'、'.join(names[:5])} のどれかを答えるので、正解の列には変える"
            "前の値を入れてください。"
        )


def reads_both_ways(
    bundle: Bundle, values: pd.Series, truth: np.ndarray,
    names: Sequence[str]
) -> bool:
    """
    条件で 2 つに分けた目的変数の正解が, 分ける前の値とも分けた後の値とも
    読め, どちらと読むかで結果が変わるかを返す関数

    0 なら 1 と分けた推論パッケージに 0 と 1 の正解を渡すと, 値だけでは
    どちらか見分けられない

    Parameters
    ----------
    bundle: Bundle
        分類の推論パッケージ
    values: pd.Series
        正解の列
    truth: np.ndarray
        matched_names で合わせた名前
    names: Sequence[str]
        推論パッケージの答えのクラスの名前 (bundle.classes と同じ順)

    Returns
    ----------
    both: bool
        どちらとも読めて, 結果が変わるなら True
    """
    # 分けた後の値と読めるか. クラスの名前と合わない正解 (「不明」など) が
    # 混ざっていても, 合う正解だけで見る
    steps = [spec for spec in label_steps(bundle)
             if spec["op"] == "condition"]
    has = np.array([name in names for name in truth], dtype=bool)
    if not steps or not has.any():
        return False

    # 分ける前の値と読めるか. 「解約」と比べる条件に 0 と 1 など, 種類の違う
    # 値は分ける前の値ではない (真偽値の条件は 0 と 1 にもかかる)
    compared = compared_values(steps[0])
    if compared:
        kind, other = value_kind(compared), value_kind(truth[has])
        if kind != other and (kind, other) != ("bool", "number"):
            return False
    renamed = dict(zip(bundle.classes, names))
    labels = [renamed.get(label)
              for label in learned_labels(bundle, values)[has]]
    both = None not in labels and labels != truth[has].tolist()

    return both


def require_known(
    truth: np.ndarray, names: Sequence[str], what: str, other: str
) -> None:
    """
    クラスの名前が 1 つも合わない (別の書き方の列を比べている) ときに止める
    関数

    Parameters
    ----------
    truth: np.ndarray
        正解の名前 (空の値は None)
    names: Sequence[str]
        答えの名前
    what: str
        エラーの文に出す, 正解の呼び方
    other: str
        エラーの文に出す, 答えの呼び方

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        どちらにも名前があるのに, 1 つも合わない場合
    """
    found = list(dict.fromkeys(name for name in truth if name is not None))
    if found and len(names) and not set(found) & set(names):
        raise ValueError(
            f"{what} ({'、'.join(found[:3])} など) が、{other} "
            f"({'、'.join(list(names)[:3])} など) のどれとも合いません。"
            "正解の列に、答えと同じ書き方のクラスを入れてください。"
        )
