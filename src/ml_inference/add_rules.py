"""
取り分けた評価に件を足すときの, 表の行とフォルダの件で同じ決まり

表は add_items.py, 画像と音声のフォルダは add_folder_items.py, 画像と領域の組は
add_pair_items.py が読み書きする
"""
import contextlib
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ml_inference import folder_sides, pair_sides
from ml_inference.bundle import Bundle
from ml_inference.class_labels import number_name
from ml_inference.evaluation import EvaluationRows
from ml_inference.row_links import near_rows
from ml_inference.set_aside import (
    NO_ROWS, NOT_PLAIN, NOT_TABLE, OTHER_ROWS, TIME_ORDER, UNSTEPPED, UNSURE,
    WITH_PHOTOS, NotSetAside, plain_options
)
from ml_inference.side_rules import MAX_NAME_BYTES

# 足さなかった理由 (結果の辞書の鍵. 1 つの行に 2 つ以上当てはまれば, 先のもの
# に数える)
LEFT_OUT = ("learned", "rest", "grouped", "repeated", "undecided",
            "unlabeled", "failed")

# もう評価にあるか, 学習の側にあるので, 足す候補にならない理由
KNOWN = ("learned", "rest", "grouped", "repeated")

# 書いた CSV かフォルダの名前の終わり
ENDING = "_added"

# 理由の文に例として出す値の長さの上限 (秒より細かい時刻と時差まで入る長さ)
SHOWN = 32

# 理由の文での, 渡されたデータの呼び方. 学習に渡したデータはモデルごとにあるので,
# ファイルかフォルダの名前を添える (何番目のモデルかは書かない. 1 つのモデル
# だけを渡しても, 同じ文になるようにするため)
EVALUATION = "今の評価"
ADDED = "足すデータ"
TRAINED = "学習に渡したデータ ({}) "

# 取り分けの理由の文のうち, どのデータのことかを書いていない所と, 文の終わり
UNNAMED = re.compile(r"こ(?:の表|のデータ|のフォルダ)")
SET_ASIDE_END = re.compile(r"(?:評価に使う([行件])[をは])?取り分けられません。$")
END = "評価に行を足せません。"
ITEMS_END = "評価に件を足せません。"

# 取り分けの理由の文から, 行を足せない理由の文 ({} はデータの呼び方)
REASONS = {
    NOT_TABLE: "{}が 1 つの表のファイルではないので、" + END,
    NO_ROWS: "{}に行が 1 つも無いので、" + END,
    NOT_PLAIN: (
        "{}のファイルからは、書いてある文字のまま行を取り出せないので、" + END
    ),
    UNSURE: (
        "{}では、日付の書き方や番号の先頭の 0 が学習のときと違う可能性があり、"
        "どの行を学習に使ったかを見分けられません。学習に使った行が評価に混ざり"
        "うるので、" + END
    ),
    TIME_ORDER: (
        "{}で学習した推論パッケージは、データを時間の順で分けて学習しています。"
        "後から集めた行を足すと時間のつながりが切れるので、" + END
    ),
    OTHER_ROWS: (
        "{}で学習した推論パッケージは、前後の行の値も使って予測します。行を足すと"
        "前後の行が変わり、予測が変わるので、" + END
    ),
    WITH_PHOTOS: (
        "{}で学習した推論パッケージは、表の列に書いた場所の写真も使います。行を"
        "足した評価は別のフォルダに書くので、書いてある場所では写真を読めなく"
        "なります。そのため、" + END
    ),
    UNSTEPPED: (
        "{}で学習した推論パッケージには、重複した行を落とす前の前処理をかけられ"
        "ない行があります。学習に使った行と重複する行を見分けられないので、" + END
    )
}

# 画像や音声のフォルダと, 画像と領域の組の, 取り分けの理由の文から, 件を足せない
# 理由の文 ({} はデータの呼び方)
ITEM_REASONS = {
    folder_sides.NOT_FOLDER: (
        "{}で学習した推論パッケージが使うのは、画像か音声のファイルを集めた"
        " 1 つのフォルダではないので、" + ITEMS_END
    ),
    folder_sides.WITH_PARTNERS: (
        "{}で学習した推論パッケージは、1 件に 2 つ以上のファイルを合わせて予測に使い"
        "ます。この形のデータでは、まだ" + ITEMS_END
    ),
    folder_sides.MADE_COLUMNS: (
        "{}で学習した推論パッケージは、表の列のほかに、画像の幅や音声の長さなどの、"
        "読み込みが作る列も予測に使います。この形のデータでは、まだ" + ITEMS_END
    ),
    folder_sides.TIME_ORDER: (
        "{}で学習した推論パッケージは、データを時間の順で分けて学習しています。"
        "後から集めた件を足すと時間のつながりが切れるので、" + ITEMS_END
    ),
    folder_sides.OTHER_ROWS: (
        "{}で学習した推論パッケージは、前後の件の値も使って予測します。件を足すと"
        "前後の件が変わり、予測が変わるので、" + ITEMS_END
    ),
    folder_sides.NO_RECORD: (
        "{}で学習した推論パッケージに、学習に使った件の記録がありません。足す件が"
        "学習に使われていないと確かめられないので、" + ITEMS_END
    ),
    pair_sides.NO_RECORD: (
        "{}で学習した推論パッケージに、学習に使った画像の記録がありません。同じ"
        "学習の結果から推論パッケージを作り直すと、記録が残ります。足す件が学習に"
        "使われていないと確かめられないので、" + ITEMS_END
    ),
    folder_sides.UNSTEPPED: (
        "{}で学習した推論パッケージには、重複した件を落とす前の前処理をかけられ"
        "ない件があります。学習に使った件と重複する件を見分けられないので、"
        + ITEMS_END
    )
}
UNMEASURED = "この種類の推論パッケージは"

# 学習に使った行か件が, 渡したデータに見つからないときの理由の文
EDITED = (
    "{}が、学習のときから変わっています。学習のときのままのデータを選んで"
    "ください。"
)

# 学習のときの前処理が止まったときの文 ({} はデータの呼び方と, 例外)
UNPREPARED = (
    "{}に、学習のときの前処理をかけられません ({})。学習のときと同じ列と値がある"
    "かを確かめてください。"
)


class ModelDataError(ValueError):
    def __init__(self, reason: str, position: int) -> None:
        # 親クラスのコンストラクタを呼び出す (別のプロセスへ渡せるように
        # 引数をそのまま保存)
        super(ModelDataError, self).__init__(reason, position)

        # 理由の文と, models の何番目 (0 から) のモデルのデータかを保存
        self.reason = reason
        self.position = position

    def __str__(self) -> str:
        """
        エラーメッセージを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        message: str
            理由の文 (何番目のモデルかは書かない)
        """
        message = self.reason

        return message


class NotAdded(NotSetAside):
    """行か件を足せない理由 (position は, どのモデルのことか. 無ければ None)"""

    def __init__(self, reason: str, position: Optional[int]) -> None:
        # 親クラスのコンストラクタを呼び出す
        super(NotAdded, self).__init__(reason)

        # models の何番目 (0 から) のモデルのことかを保存
        self.position = position


@dataclass
class Model:
    # 比べるモデルの推論パッケージ
    bundle: Bundle
    # その学習に渡したデータ
    path: Path
    # その読み込みの設定
    options: dict
    # models の何番目か (0 から)
    position: int

    @property
    def place(self) -> str:
        """
        学習に渡したデータの, 理由の文での呼び方を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        place: str
            ファイルかフォルダの名前を添えた呼び方
        """
        place = trained_place(self.path)

        return place


@dataclass
class Findings:
    # 足さない理由から, 足すデータの行ごとの真偽値
    marks: dict[str, np.ndarray]
    # 足すデータの中で中身が同じ行の番号 (決まりごと)
    codes: list[np.ndarray]
    # クラスを予測するモデルの, 目的変数の名前から行ごとの正解の名前
    labels: dict[str, np.ndarray] = field(default_factory=dict)
    # 目的変数の名前から, 今の評価とモデルの答えにあるクラス
    classes: dict[str, set] = field(default_factory=dict)


def trained_place(path: Path) -> str:
    """
    学習に渡したデータの, 理由の文での呼び方を返す関数

    Parameters
    ----------
    path: Path
        学習に渡したデータ

    Returns
    ----------
    place: str
        ファイルかフォルダの名前を添えた呼び方 (「.」で渡したフォルダにも, その
        名前を添える)
    """
    place = TRAINED.format(Path(os.path.abspath(path)).name)

    return place


def named_list(names: Sequence[str]) -> str:
    """
    文に出す名前の並びを, 初めの 3 つまでつなぐ関数

    Parameters
    ----------
    names: Sequence[str]
        名前の並び

    Returns
    ----------
    text: str
        「、」でつないだ名前
    """
    text = "、".join(map(str, names[:3]))

    return text


def added_reason(text: str, data: str) -> str:
    """
    取り分けられない理由の文を, 行か件を足せない理由の文に直す関数

    Parameters
    ----------
    text: str
        NotSetAside の文
    data: str
        読んでいたデータの呼び方

    Returns
    ----------
    reason: str
        どのデータのことかが分かる文 (もう足せない理由の文なら, そのまま)
    """
    known = {**REASONS, **ITEM_REASONS}
    if text in known:
        return known[text].format(data)
    text = text.replace(UNMEASURED, f"{data}で学習した推論パッケージは")
    reason = SET_ASIDE_END.sub(
        lambda found: ITEMS_END if found[1] == "件" else END,
        UNNAMED.sub(data, text)
    )

    return reason


@contextlib.contextmanager
def reading(
    data: str, name: Optional[str] = None, position: Optional[int] = None,
    steps: bool = False, failed: str = UNPREPARED
) -> Iterator[None]:
    """
    中で止まった理由を, どのデータのことかが分かるように直す関数

    Parameters
    ----------
    data: str
        中で読むデータの呼び方
    name: Optional[str] = None
        呼び方に入れたファイルかフォルダの名前 (元の文にもあれば除く)
    position: Optional[int] = None
        1 つのモデルの学習に渡したデータなら, models の何番目か (0 から)
    steps: bool = False
        position が無くても, 中でモデルの前処理をかけるか. 自作の手順はどの
        例外も起こしうるので, ValueError でなくても, 読めない場合とみなす
    failed: str = UNPREPARED
        ValueError でない例外を知らせる文 ({} は, データの呼び方と例外)

    Yields
    ----------
    None

    Raises
    ----------
    NotAdded
        中で止まった場合 (理由は added_reason の文)
    ModelDataError
        position があり, 中でどれかの例外が起きた場合. 元の例外を __cause__ に
        持つ
    ValueError
        position が無く, 中でデータを読めない場合. どちらの文も, 評価のデータか
        このフォルダと書いてあれば呼び方を直し, ほかの文は変えない (画面の
        アプリが, 文から足りない列の名前を読むため)
    """
    place, folder = ("", "") if name is None else (
        f"(?: {re.escape(name)} )?", rf"(?: \({re.escape(name)}\) )?"
    )
    try:
        yield
    except NotSetAside as error:
        raise NotAdded(added_reason(str(error), data), position) from error
    except ValueError as error:
        text = re.sub(f"評価のデータ{place}|このフォルダ{folder}",
                      lambda _: data, str(error))
        if position is not None:
            raise ModelDataError(text, position) from error
        if text == str(error):
            raise
        raise ValueError(text) from error.__cause__
    except Exception as error:
        text = failed.format(data, f"{type(error).__name__}: {error}")
        if position is not None:
            raise ModelDataError(text, position) from error
        if not steps or isinstance(error, (OSError, MemoryError)):
            raise
        raise ValueError(text) from error


def check_lacking(names: Sequence[str], rows: EvaluationRows) -> None:
    """
    今の評価にある列が, 足すデータに全てあるかを確かめる関数

    Parameters
    ----------
    names: Sequence[str]
        今の評価のファイルにある列の名前
    rows: EvaluationRows
        足すデータ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        無い列がある場合
    """
    lacking = [name for name in names if name not in rows.frame.columns]
    if lacking:
        raise ValueError(
            f"足すデータに、今の評価にある列 ({named_list(lacking)}) がありま"
            "せん。列の名前をそろえてください。"
        )


def check_keys(
    keys: Sequence[str], names: Iterable[str], place: str
) -> None:
    """
    同じ人や物を表す列が, データに全てあるかを確かめる関数

    Parameters
    ----------
    keys: Sequence[str]
        同じ人や物を表す列の名前
    names: Iterable[str]
        データにある列の名前
    place: str
        データの, 理由の文での呼び方

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        無い列がある場合
    """
    lacking = [name for name in keys if name not in set(names)]
    if lacking:
        raise ValueError(
            f"同じ人や物を表す列 ({named_list(lacking)}) が、{place}にありま"
            "せん。"
        )


def merged_options(bundle: Bundle, options: dict) -> dict:
    """
    渡された読み込みの設定を, 学習のときの設定に上書きする関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    options: dict
        渡された読み込みの設定

    Returns
    ----------
    merged: dict
        モデルで読むときの設定 (measure_bundle と同じ)
    """
    recorded = bundle.dataset.info.get("source") or {}
    merged = plain_options({**(recorded.get("options") or {}), **options})

    return merged


def differing_labels(found: Sequence[Findings], count: int) -> np.ndarray:
    """
    正解のクラスの名前が, モデルによって違う行を返す関数

    Parameters
    ----------
    found: Sequence[Findings]
        モデルごとの結果
    count: int
        足すデータの行の数

    Returns
    ----------
    differing: np.ndarray
        行ごとの真偽値 (どれかのモデルで決められない行は含まない)
    """
    seen: dict[str, np.ndarray] = {}
    differing = np.zeros(count, dtype=bool)
    for findings in found:
        for name, values in findings.labels.items():
            keys = np.empty(count, dtype=object)
            keys[:] = [None if value is None else number_name(value) or value
                       for value in values]
            first = seen.setdefault(name, keys)
            differing |= np.array([
                None not in pair and pair[0] != pair[1]
                for pair in zip(first, keys)
            ], dtype=bool)

    return differing


def check_classes(found: Sequence[Findings], rows: np.ndarray) -> None:
    """
    足す行の正解に, 今の評価にもモデルにも無いクラスが無いかを確かめる関数

    書き方の違うクラスを黙って外すと, 1 つのクラスがまるごと抜けて評価が偏る.
    足すと, 全て外れとして数えられる

    Parameters
    ----------
    found: Sequence[Findings]
        モデルごとの結果
    rows: np.ndarray
        行ごとの, 足す候補か

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        知らないクラスがある場合
    """
    known: dict[str, set] = {}
    for findings in found:
        for name, classes in findings.classes.items():
            known.setdefault(name, set()).update(classes)
    for findings in found:
        for name, values in findings.labels.items():
            strange = [value for value in dict.fromkeys(values[rows])
                       if value is not None and value not in known[name]]
            if strange:
                raise ValueError(
                    f"今の評価にもモデルにも無いクラス ({named_list(strange)})"
                    " が、足すデータの正解にあります。書き方をそろえてください。"
                )


def chosen_rows(
    found: Sequence[Findings], count: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    足す行を選び, 足さない行を理由ごとに返す関数

    Parameters
    ----------
    found: Sequence[Findings]
        モデルごとの結果
    count: int
        足すデータの行の数

    Returns
    ----------
    chosen: tuple[np.ndarray, dict[str, np.ndarray]]
        行ごとの足すかと, LEFT_OUT の理由から行ごとの真偽値 (1 つの行は 1 つ
        の理由だけに数える)

    Raises
    ----------
    ValueError
        正解に知らないクラスがある場合
    """
    # どれか 1 つのモデルに当てはまれば外す
    marks = {name: np.any([findings.marks[name] for findings in found],
                          axis=0) for name in LEFT_OUT}
    marks["undecided"] |= differing_labels(found, count)
    known = np.any([marks[name] for name in KNOWN], axis=0)
    check_classes(found, ~known)

    # 足すデータの中で中身が同じ行は, 足せる行のうち初めの 1 つだけを足す
    kept = ~np.any(list(marks.values()), axis=0)
    codes = [numbers for findings in found for numbers in findings.codes]
    for numbers in codes:
        places = np.flatnonzero(kept)
        kept[places[pd.Series(numbers[places]).duplicated()]] = False
    marks["repeated"] |= near_rows(kept, codes) & ~kept

    counted = kept.copy()
    left_out = {}
    for name in LEFT_OUT:
        left_out[name] = marks[name] & ~counted
        counted |= left_out[name]

    return kept, left_out


def refused_reason(
    kept: np.ndarray, left_out: dict[str, np.ndarray],
    words: tuple[str, str, str], alike: Optional[np.ndarray] = None
) -> Optional[str]:
    """
    選んだ行を足さない理由の文を返す関数

    Parameters
    ----------
    kept: np.ndarray
        行ごとの, 足すか
    left_out: dict[str, np.ndarray]
        chosen_rows の結果
    words: tuple[str, str, str]
        足せる候補が 1 つも無いとき, 候補を全て外したとき ({} に候補の数が入る)
        と, 候補の半分より多くを外したときの文
    alike: Optional[np.ndarray] = None
        行ごとの, 前からある行を書き直したものかもしれないか

    Returns
    ----------
    reason: Optional[str]
        文 (足してよければ None)
    """
    # もう評価にある行と学習の側の行を除いた候補のうち, 外した行の割合を見る
    lost = np.any([rows for name, rows in left_out.items()
                   if name not in KNOWN], axis=0)
    count, (nothing, unusable, biased) = int(kept.sum()), words

    # 前の行も入った表を足せば, 書き直された行は多くなるので数えない
    uneven = lost if alike is None else lost & ~alike
    reason = None
    if not count:
        reason = unusable.format(int(lost.sum())) if lost.any() else nothing
    elif uneven.sum() > count:
        reason = biased

    return reason


def added_name(path: Path) -> str:
    """
    書く CSV かフォルダの名前を, 今の評価の名前から決める関数

    Parameters
    ----------
    path: Path
        今の評価の CSV かフォルダ

    Returns
    ----------
    name: str
        今の評価の名前の後ろに _added を付けた名前. 2 回目からも _added は
        重ねない. 長すぎて書けなければ, 元の名前の終わりを縮める
    """
    # フォルダの名前の「.」から後は拡張子ではない
    folder = path.is_dir()
    end = ENDING if folder else f"{ENDING}.csv"
    whole = path.name if folder else path.stem
    stem = whole.removesuffix(ENDING) or whole
    start = os.fsencode(stem)[:MAX_NAME_BYTES - len(end)]
    name = start.decode("utf-8", errors="ignore") + end

    return name
