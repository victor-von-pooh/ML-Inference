"""
評価に使う分を取り分けるときの, 表の行とフォルダの件で同じ決まり

表は set_aside.py, 画像と音声のフォルダは folder_sides.py が読み書きする
"""
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ml_inference.bundle import Bundle
from ml_inference.class_labels import (
    compared_values, label_names, learned_labels, rewriting_steps, value_kind
)
from ml_inference.evaluation import EvaluationRows
from ml_inference.row_links import (
    DEDUPLICATE, linked_rows, near_rows, repeated_rows
)
from ml_inference.shaped import SHAPE_OPS
from ml_inference.truth import is_blank
from ml_inference.written import derived_specs

# 時刻の順で行を分ける分割
TIME_SPLITS = ("time", "group_time")

# 同じまとまりの行を同じ側に入れる分割 (他の分割に書いてある列は使わない)
GROUP_SPLITS = ("group", "stratified_group")

# 他の行の値を使う前処理の手順. 行を抜き出すと, 前の行が別の行になる
ROW_ORDER_OPS = ("lag", "lead", "neighbor_rows", *SHAPE_OPS)

# 取り分けた 2 つの側 (結果の辞書の鍵と, ファイルやフォルダの名前の終わり)
SIDES = ("evaluation", "rest")

# ファイルとフォルダの名前の長さの上限 (多くのファイルシステムに共通のバイト数)
MAX_NAME_BYTES = 255

# 表のモデルなのに, 1 つの表のファイルでないデータを渡したときの理由の文
NOT_TABLE = (
    "データが 1 つの表のファイルではないので、評価に使う行を取り分けられま"
    "せん。"
)


class NotSetAside(Exception):
    """評価に使う分を取り分けられない理由"""


def check_outside(place: Path, roots: Sequence[Path]) -> None:
    """
    書き出す場所が, 元のデータのフォルダの外にあるかを確かめる関数

    Parameters
    ----------
    place: Path
        書き出す場所 (リンクをたどった絶対パス)
    roots: Sequence[Path]
        中に書き出してはいけないフォルダ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        どれかのフォルダの中の場合
    """
    if any(place.is_relative_to(root.resolve()) for root in roots):
        raise ValueError(
            "元のデータのフォルダの中には書き出せません。別の場所を選んで"
            "ください。"
        )


def uses_other_rows(bundle: Bundle) -> bool:
    """
    前後の行の値も使って予測する推論パッケージかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    found: bool
        行を抜き出すと予測が変わりうるか
    """
    found = any(spec["op"] in ROW_ORDER_OPS
                for spec in bundle.dataset.recipe.get("steps", []))

    return found


def group_name(bundle: Bundle) -> Optional[str]:
    """
    まとまりごとに分けた推論パッケージの, まとまりの列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    name: Optional[str]
        列の名前 (まとまりで分けていなければ None)
    """
    split = bundle.dataset.recipe.get("split") or {}
    name = str(split["column"]) if (
        split.get("method") in GROUP_SPLITS and split.get("column")
    ) else None

    return name


def labeled_rows(bundle: Bundle, rows: EvaluationRows) -> np.ndarray:
    """
    行ごとに, 目的変数の値が全てあるかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    rows: EvaluationRows
        ファイルに書かれた順の表

    Returns
    ----------
    labeled: np.ndarray
        行ごとの真偽値 (値を予測するなら, 数として読めない値は無いとみなす)
    """
    labeled = np.ones(len(rows.frame), dtype=bool)
    for name in bundle.targets:
        if bundle.form in ("class", "text"):
            labeled &= ~np.array(
                [is_blank(value) for value in rows.frame[name]], dtype=bool
            )
            continue
        numbers = pd.to_numeric(rows.frame[name], errors="coerce")
        labeled &= np.isfinite(numbers.to_numpy(dtype=np.float64,
                                                na_value=np.nan))

    return labeled


def not_numbers(values: pd.Series, spec: dict) -> np.ndarray:
    """
    数と比べる条件にかける値のうち, 数にできないものを返す関数

    「不明」のような値は, 条件に合わない値として 2 つのどちらかに入るが,
    本当の答えは分からない

    Parameters
    ----------
    values: pd.Series
        条件にかける前の値
    spec: dict
        条件の設定 (condition の手順か derive)

    Returns
    ----------
    unknown: np.ndarray
        行ごとの真偽値 (数と比べる条件でなければ全て False)
    """
    compared = compared_values(spec)
    if not compared or value_kind(compared) != "number":
        return np.zeros(len(values), dtype=bool)
    unknown = pd.to_numeric(values, errors="coerce").isna().to_numpy()

    return unknown


def written_labels(
    bundle: Bundle, rows: EvaluationRows, options: dict
) -> dict[str, np.ndarray]:
    """
    評価の行に, 元の値の代わりに書く正解を返す関数

    正解の列は書いてある値のまま予測と比べるので, 目的変数を条件で 2 つに
    分けたのなら, 分けた後の値を書いておく. 表記をそろえるなど, 他の手順で
    クラスの名前が変わった場合も同じ

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    rows: EvaluationRows
        ファイルに書かれた順の表
    options: dict
        読み込みの設定

    Returns
    ----------
    labels: dict[str, np.ndarray]
        目的変数の名前から, 行ごとの正解の文字 (決められない行は None).
        元の値のままでよい目的変数は含まない
    """
    steps = rewriting_steps(bundle) if bundle.form == "class" else []
    made = {str(spec.get("name")): spec for spec in derived_specs(options)}
    labels = {}
    for name in bundle.targets:
        values = rows.frame[name]
        if steps:
            labels[name] = learned_labels(bundle, values, steps)
        elif name in made:
            labels[name] = label_names(values)
        else:
            continue
        for spec in steps:
            if spec["op"] == "condition":
                labels[name][not_numbers(values, spec)] = None
        if name in made:
            source = rows.frame[str(made[name].get("column"))]
            labels[name][not_numbers(source, made[name])] = None

    return labels


def repeated_marks(bundle: Bundle, frame: pd.DataFrame) -> np.ndarray:
    """
    学習のときに前処理が重複として落とした行を返す関数

    会員ごとに最初の 1 行だけを残す前処理では, 2 行目からは学習のときの
    テスト用に入らない. 評価に入れると, 1 人を何件にも数えてしまう

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    frame: pd.DataFrame
        推論パッケージの読み込みで読んだ順の表 (行の名前は 0 からの位置)

    Returns
    ----------
    repeated: np.ndarray
        行ごとの真偽値

    Raises
    ----------
    ValueError
        重複した行を落とす前の前処理をかけられない場合
    """
    repeated = np.zeros(len(frame), dtype=bool)
    steps = bundle.dataset.recipe.get("steps", [])
    if all(spec["op"] != DEDUPLICATE for spec in steps):
        return repeated

    # 目的変数の値の無い行は, 重複を落とす前に除かれているので, 会員の最初の
    # 行に正解が無ければ 2 行目が残る
    known = np.all([
        [not is_blank(value) for value in frame[name]]
        for name in bundle.targets
    ], axis=0)
    repeated[repeated_rows(frame[known], steps)] = True

    return repeated


def check_free(learned: np.ndarray, unit: str) -> None:
    """
    学習にも検証にも使っていない行があるかを確かめる関数

    Parameters
    ----------
    learned: np.ndarray
        行 (フォルダなら件) ごとの, 学習か検証に使ったか
    unit: str
        数える単位の名前 (行か件)

    Returns
    ----------
    None

    Raises
    ----------
    NotSetAside
        全て使っている場合
    """
    if learned.all():
        raise NotSetAside(
            f"全ての{unit}を学習か検証に使っているので、評価に使う{unit}を"
            "取り分けられません。"
        )


def picked_places(
    learned: np.ndarray, counted: np.ndarray, codes: list[np.ndarray],
    repeats: list[np.ndarray], wide: list[np.ndarray], unit: str,
    grouped: bool
) -> dict[str, np.ndarray]:
    """
    評価に使う分と, 次の問題に渡す残りを選ぶ関数

    Parameters
    ----------
    learned: np.ndarray
        行 (フォルダなら件) ごとの, 学習か検証に使ったか
    counted: np.ndarray
        行ごとの, 評価に入れたときに 1 件として測るか
    codes: list[np.ndarray]
        中身かまとまりが同じ行の番号 (決まりごと)
    repeats: list[np.ndarray]
        前処理が重複とみなす行の番号 (deduplicated_codes の 1 つ目)
    wide: list[np.ndarray]
        deduplicated_codes の 2 つ目
    unit: str
        数える単位の名前 (行か件)
    grouped: bool
        まとまりで分けて学習したか

    Returns
    ----------
    places: dict[str, np.ndarray]
        evaluation と rest の, 行の位置 (元の順. どちらにも入れない行もある)

    Raises
    ----------
    NotSetAside
        評価に使う行が無い場合
    """
    # 学習にも検証にも使わず, 測れる行を, つながる行ごと評価に入れる. つな
    # がる行に測れない行があっても, 測るときに外れるだけなので一緒に入れる
    # (最新の月の正解がまだ無いまとまりを残りに入れると, 評価の行が無くなっ
    # てしまう. 前の行の値を使う次のモデルのためにも, まとまりの行は揃えて
    # おく). 学習に使った行とつながる行と, 測れる行とつながらない行は残りに
    # 入れる
    free = ~learned
    linked = [*codes, *repeats]
    held = linked_rows(free & counted, linked) & ~linked_rows(~free, linked)
    if not held.any():
        same = "同じ中身や同じまとまり" if grouped else "同じ中身"
        raise NotSetAside(
            f"学習にも検証にも使っていない{unit}は {int(free.sum()):,} {unit}"
            f"ありますが、評価に使える{unit}がありません。正解が無いか、予測"
            f"できないか、{same}の{unit}が残りの側にあるためです。"
        )

    # 重複の中では, 測る行だけを評価に入れる. 落とした行も入れると, 学習の
    # ときは 1 件だった会員を何件にも数えてしまう (重複を落としてから lag を
    # 作る次のモデルでは, 予測に使う行も読む順で変わる). 外した行を残りに
    # 入れると, 評価の会員の行で次のモデルが学習してしまうので, どちらにも
    # 入れない
    spare = np.zeros(len(held), dtype=bool)
    for numbers in repeats:
        spare |= ~counted & (np.bincount(numbers) > 1)[numbers]

    # 欠損や条件の手順で先に落ちた行も, 評価で測る会員の行なら残りに入れ
    # ない. 次のモデルがその手順を外すと, 評価の会員の行で学習してしまう.
    # 評価の行を選んだ後に外すのは, 選ぶときにつなぐと, 落ちた行のまとまりが
    # 学習に使われているだけで, 測れる行まで評価から外れるため
    near = near_rows(held & counted, wide)
    places = {"evaluation": np.flatnonzero(held & ~spare),
              "rest": np.flatnonzero(~held & ~near)}

    return places


def side_names(path: Path) -> dict[str, str]:
    """
    取り分けた 2 つの側の名前を, 元のデータの名前から決める関数

    Parameters
    ----------
    path: Path
        問題の元のデータ (churn.csv や churn.xlsx や, 画像のフォルダ pets)

    Returns
    ----------
    names: dict[str, str]
        evaluation と rest の名前. 表は CSV のファイルの名前
        (churn_evaluation.csv と churn_rest.csv), フォルダはフォルダの名前
        (pets_evaluation と pets_rest). 長すぎて書けなければ, 元の名前の
        終わりを縮める. 残りの側からもう一度取り分けても, _rest は重ねない
    """
    # フォルダの名前の「.」から後は拡張子ではない
    folder = path.is_dir()
    whole = path.name if folder else path.stem

    # 2 つを見比べられるように, 縮めた元の名前は同じにする
    ends = {side: f"_{side}" + ("" if folder else ".csv") for side in SIDES}
    room = MAX_NAME_BYTES - max(map(len, ends.values()))
    stem = whole.removesuffix("_rest") or whole
    start = os.fsencode(stem)[:room].decode("utf-8", errors="ignore")
    names = {side: f"{start}{end}" for side, end in ends.items()}

    return names
