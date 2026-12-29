"""
途中の名前に測ったデータを渡す式の推論パッケージ

学習では, 途中の値 (向きから計算した電波など) を式で作るので, データセットが無
い. 学習の後は, その値を測ったデータを, 配列のファイルか表で受け取る. 学習で見
た値の範囲は定義の seen にあり, 範囲の外の件は計算した上で必ず伝える
"""
from math import isfinite, prod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional

import numpy as np
import pandas as pd
import torch
from ml_modelcontrol import compare_seen

from ml_inference.formula_kinds import KINDS, kind_numbers, kinds_of
from ml_inference.formula_points import (
    COLUMN_LIMIT, OUTSIDE, column_names, column_numbers, read_table
)
from ml_inference.sentences import inner

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 入力の出どころと, 名前ごとに使う列を選ぶ読み込みの設定
TAKES = "takes"

# 推論パッケージに入れる見本のファイルと, 実験の中の見本の名前の終わり
SAMPLE_FILE, SAMPLE_END = "sample.npz", "_takes.npz"

# 配列のファイルの拡張子
ARRAY_FILES = (".npy", ".npz")

# 見本が無いときに作る件数
MADE_COUNT = 8

# 1 件の大きさが学習の何倍 (か何分の 1) なら, 行ごとの印に倍率も書くか
TOLD_RATIO = 5

# 範囲と 1 度に比べる件数
CHUNK = 64

# 文の中に並べる名前の数の上限
LISTED = 10

# 予測の表に添える, 範囲を外れたことを伝える文 (ほかの文は TAKES)
OUTSIDE_TOLD = "outside_sentences"


def is_takes(spec: dict) -> bool:
    """
    測ったデータの配列か表だけを受け取る式かを返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    takes: bool
        入力があり, 全ての入力に, 学習で見た値の範囲 (seen) があって, データセッ
        トの中の名前 (source) が無ければ True
    """
    inputs = spec.get("inputs") or {}
    takes = bool(inputs) and all(
        item.get("seen") and item.get("source") is None
        for item in inputs.values()
    )

    return takes


def is_measured(spec: dict) -> bool:
    """
    測った値を渡す入力がある式かを返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    measured: bool
        学習で見た値の範囲 (seen) を持つ入力が 1 つでもあれば True (配列か表で渡
        す入力も, 音や画像のファイルで渡す入力も)
    """
    measured = any(
        item.get("seen") for item in (spec.get("inputs") or {}).values()
    )

    return measured


def item_columns(name: str, item: Mapping) -> list[str]:
    """
    測ったデータを表で渡すときの, 列の名前を返す関数

    Parameters
    ----------
    name: str
        渡す名前
    item: Mapping
        定義の入力

    Returns
    ----------
    columns: list[str]
        1 件の中の順の列の名前 (複素数は実部と虚部の 2 列ずつ)
    """
    columns = column_names(name, item["shape"][1:], type_of(item))

    return columns


def type_of(item: Mapping) -> str:
    """
    定義の入力の, 型の名前を返す関数

    Parameters
    ----------
    item: Mapping
        定義の入力

    Returns
    ----------
    dtype: str
        型の名前
    """
    dtype = item.get("dtype", "float32")

    return dtype


def is_complex(item: Mapping) -> bool:
    """
    複素数を受け取る入力かを返す関数

    Parameters
    ----------
    item: Mapping
        定義の入力

    Returns
    ----------
    complexed: bool
        複素数なら True
    """
    complexed = type_of(item).startswith("complex")

    return complexed


def listed(names: Iterable[Any], limit: int = LISTED) -> str:
    """
    名前の並びを, 文に入れる長さで返す関数

    Parameters
    ----------
    names: Iterable[Any]
        名前
    limit: int = LISTED
        並べる数の上限

    Returns
    ----------
    text: str
        「、」でつないだ名前 (多ければ「…」で終わる)
    """
    names = [str(name) for name in names]
    text = "、".join(names[:limit] + ["…"] * (len(names) > limit))

    return text


def size_text(shape: tuple) -> str:
    """
    1 件の形を, 文に入れる形で返す関数

    Parameters
    ----------
    shape: tuple
        1 件の形

    Returns
    ----------
    text: str
        「1 つの数」「8 個の数」「2 × 8 個の数」の形
    """
    text = "1 つの数" if prod(shape) == 1 else (
        f"{' × '.join(map(str, shape))} 個の数"
    )

    return text


def read_arrays(source: Any, names: list[str]) -> Optional[dict]:
    """
    配列のファイルか配列を渡されたときに, 名前ごとの配列を取り出す関数

    Parameters
    ----------
    source: Any
        ファイルの場所, 配列, 名前から配列の辞書か, 表
    names: list[str]
        渡す名前

    Returns
    ----------
    arrays: Optional[dict]
        渡す名前から配列 (表を渡されたら None)

    Raises
    ----------
    ValueError
        読めない場合と, 渡す名前の配列が無い場合
    """
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if path.suffix.lower() not in ARRAY_FILES:
            return None
        source = load_arrays(path)
    if isinstance(source, pd.DataFrame):
        return None
    if not isinstance(source, Mapping):
        source = {"": np.asarray(source)}
    arrays = {str(name): np.asarray(array) for name, array in source.items()}

    # 渡す名前も配列も 1 つなら, 名前が違っても同じものとみなす
    if len(names) == len(arrays) == 1:
        return {names[0]: next(iter(arrays.values()))}
    if [*arrays] == [""]:
        raise ValueError(
            f"この式には {listed(names)} の {len(names)} つを渡しますが、渡した"
            "配列は 1 つだけです。名前ごとの配列を入れた .npz か、列を並べた表 "
            "(CSV など) を渡してください。"
        )
    missing = [name for name in names if name not in arrays]
    if missing:
        raise ValueError(
            f"{listed(missing)} という名前の配列がありません。入っている配列は "
            f"{listed(arrays) or '無し'} です。配列の名前を {listed(names)} にし"
            "て、保存し直してください。"
        )

    return {name: arrays[name] for name in names}


def load_arrays(path: Path) -> Any:
    """
    配列のファイルを読む関数

    Parameters
    ----------
    path: Path
        .npy か .npz

    Returns
    ----------
    source: Any
        配列か, 名前から配列の辞書

    Raises
    ----------
    ValueError
        ファイルが無い場合と, 読めない場合
    """
    if not path.is_file():
        raise ValueError(
            f"{path} はファイルではありません。測ったデータのファイルを選んで"
            "ください。"
        )

    # 拡張子が違っていても, 中身の形で読み分ける. 任意のコードが動く pickle は
    # 読まない
    try:
        loaded = np.load(path, allow_pickle=False)
        if isinstance(loaded, np.ndarray):
            return loaded
        with loaded:
            source = {name: loaded[name] for name in loaded.files}
    except Exception as error:
        raise ValueError(
            f"{path.name} を読めません ({type(error).__name__}: "
            f"{inner(error)})。数の配列にして、NumPy の save か savez で保存し直"
            "してください。"
        ) from error

    return source


def item_array(name: str, item: Mapping, array: np.ndarray) -> np.ndarray:
    """
    渡された配列を, (件数, 1 件の形) にそろえる関数

    Parameters
    ----------
    name: str
        渡す名前
    item: Mapping
        定義の入力
    array: np.ndarray
        渡された配列

    Returns
    ----------
    rows: np.ndarray
        (件数, 1 件の形) の配列

    Raises
    ----------
    ValueError
        数の配列でない場合, 件が無い場合, 形が合わない場合
    """
    shape = tuple(item["shape"][1:])
    if array.dtype.kind not in "biufc":
        raise ValueError(
            f"{name} に渡した配列は、数の配列ではありません (型は "
            f"{array.dtype})。数だけの配列にして保存し直してください。"
        )
    if array.ndim and not len(array):
        raise ValueError(
            f"{name} に渡した配列には、1 件も入っていません (形は "
            f"{array.shape})。"
        )
    if prod(shape) == 1 and array.size == (len(array) if array.ndim else 1):
        # 1 件が 1 つの数なら, (件数,) と (件数, 1) のどちらも同じ意味になる
        rows = array.reshape(-1, *shape)
    elif array.shape == shape:
        rows = array[None]
    elif array.shape[1:] == shape:
        rows = array
    else:
        raise ValueError(shape_message(name, item, array))

    return rows


def shape_message(name: str, item: Mapping, array: np.ndarray) -> str:
    """
    配列の形が合わないときの, 違いと直し方を返す関数

    Parameters
    ----------
    name: str
        渡す名前
    item: Mapping
        定義の入力
    array: np.ndarray
        渡された配列

    Returns
    ----------
    message: str
        画面に出す文
    """
    shape, given = tuple(item["shape"][1:]), array.shape
    wanted = f"({', '.join(['件数', *map(str, shape)])})"
    found = f"渡した配列の形は {given} " + (
        f"で、1 件が {size_text(given[1:])}です。" if len(given) > 1 else
        "です。"
    )

    # 直し方が 1 つに決まる違い
    if len(given) > 1 and given[:-1] == shape:
        fix = "行と列を入れ替えると合います。" if len(shape) == 1 else (
            "最後の軸を先頭に移すと合います。"
        )
    elif is_complex(item) and given[1:] == (*shape, 2):
        fix = (
            "最後の軸が実部と虚部なら、1 つの複素数にまとめて保存すると合い"
            "ます。"
        )
    elif prod(given[1:]) == prod(shape):
        fix = f"1 件の中の数の個数は同じなので、{wanted} に並べ直すと合います。"
    else:
        fix = ""
    message = (
        f"{name} は、1 件が {size_text(shape)}です。{found}先頭の軸に件を並べて"
        f"、{wanted} の形で保存してください。{fix}"
    )

    return message


def settle_values(
    name: str, item: Mapping, rows: np.ndarray, reasons: list[str]
) -> np.ndarray:
    """
    値を式の型にそろえ, 計算できない件の理由を書き足す関数

    Parameters
    ----------
    name: str
        渡す名前
    item: Mapping
        定義の入力
    rows: np.ndarray
        (件数, 1 件の形) の値
    reasons: list[str]
        件ごとの, 計算しない理由 (空なら計算する. 書き足す)

    Returns
    ----------
    values: np.ndarray
        式の型の値 (計算しない件は 0)

    Raises
    ----------
    ValueError
        実数を受け取る所に, 複素数を渡した場合
    """
    dtype = np.dtype(type_of(item))
    if rows.dtype.kind == "c" and dtype.kind != "c":
        raise ValueError(
            f"{name} は実数ですが、渡した値は複素数です。大きさや実部など、学習"
            "で使ったものと同じ量にしてから渡してください。"
        )

    # 型を変えると無限大になる大きさの値も除く
    with np.errstate(over="ignore", invalid="ignore"):
        known = np.isfinite(rows)
        if dtype.kind in "fc":
            known &= np.isfinite(rows.astype(dtype))
        cleared = np.where(known, rows, 0)
        values = cleared.astype(dtype)
    whole = values == cleared if dtype.kind in "biu" else np.ones_like(known)
    kind = "0 と 1 のどちらでもない" if dtype.kind == "b" else "整数でない"
    for right, reason in ((known, f"{name} に、空か数でない値があります。"),
                          (whole, f"{name} に、{kind}値があります。")):
        for row in np.flatnonzero(~right.reshape(len(rows), -1).all(axis=1)):
            reasons[row] = reasons[row] or reason

    return values


def taken_columns(
    items: Mapping[str, Mapping], frame: pd.DataFrame, chosen: Any
) -> dict[str, list[str]]:
    """
    渡す名前ごとに, 表の使う列を決める関数

    Parameters
    ----------
    items: Mapping[str, Mapping]
        定義の入力
    frame: pd.DataFrame
        渡した表
    chosen: Any
        渡す名前から, 使う列の名前の並び (書かない名前は決まった名前の列)

    Returns
    ----------
    columns: dict[str, list[str]]
        渡す名前から, 1 件の中の順の列の名前

    Raises
    ----------
    ValueError
        知らない名前を書いた場合, 列の数が合わない場合, 列が表に無い場合
    """
    chosen = chosen or {}
    unknown = [name for name in chosen if name not in items]
    if unknown:
        raise ValueError(
            f"{listed(unknown)} は、この式に渡す名前ではありません。渡す名前は "
            f"{listed(items)} です。"
        )
    known, columns = {*map(str, frame.columns)}, {}
    for name, item in items.items():
        usual = item_columns(name, item)
        given = chosen.get(name) or usual
        columns[name] = [given] if isinstance(given, str) else [*given]
        if len(columns[name]) != len(usual):
            raise ValueError(
                f"{name} は、1 件が {size_text(tuple(item['shape'][1:]))}"
                f"{' (複素数)' if is_complex(item) else ''} なので、使う列を "
                f"{len(usual)} つ、{listed(usual, 4)} の順に選んでください (今は "
                f"{len(columns[name])} つ)。"
            )
        lost = [column for column in columns[name] if column not in known]
        if lost:
            raise ValueError(
                f"渡した表に、{name} の列 ({listed(lost, 4)}) がありません。表の"
                f"列は {listed(frame.columns)} です。列の名前を直すか、使う列を "
                f"{listed(usual, 4)} の順に選んでください。"
            )

    return columns


def table_array(
    name: str, item: Mapping, frame: pd.DataFrame, columns: list[str],
    reasons: list[str], kinds: Optional[list[str]] = None
) -> np.ndarray:
    """
    表の列から, (件数, 1 件の形) の値を作る関数

    Parameters
    ----------
    name: str
        渡す名前
    item: Mapping
        定義の入力
    frame: pd.DataFrame
        渡した表
    columns: list[str]
        1 件の中の順の列の名前
    reasons: list[str]
        件ごとの, 計算しない理由 (書き足す)
    kinds: Optional[list[str]] = None
        名前でも渡せる値の, 番号の順の種類の名前

    Returns
    ----------
    rows: np.ndarray
        値 (数にできない所は nan)
    """
    numbers = np.column_stack([
        kind_numbers(frame, column, name, kinds, reasons) if kinds else
        column_numbers(frame, column, name, reasons) for column in columns
    ])
    if is_complex(item):
        # 空の虚部が, 実部だけの数にならないように, 1 つずつ組にする
        pairs = numbers.reshape(len(frame), -1, 2)
        numbers = np.empty(pairs.shape[:2], dtype=np.complex128)
        numbers.real, numbers.imag = pairs[..., 0], pairs[..., 1]
    rows = numbers.reshape(len(frame), *item["shape"][1:])

    return rows


def read_takes(
    bundle: "Bundle", source: Any, options: Optional[dict]
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str], list[str]]:
    """
    測ったデータから, 式に渡す値を取り出す関数

    Parameters
    ----------
    bundle: Bundle
        測ったデータを渡す式の推論パッケージ
    source: Any
        配列のファイルか表のファイルの場所, 配列, 名前から配列の辞書, 表
    options: Optional[dict]
        表の読み込みの設定と, takes (渡す名前から, 使う列の名前の並び)

    Returns
    ----------
    frame: pd.DataFrame
        渡した表 (配列なら, 件の名前の列 path だけの表)
    values: dict[str, np.ndarray]
        渡す名前から, 式の入力の形と型の値
    reasons: list[str]
        件ごとの, 計算しない理由 (空なら計算する)
    notes: list[str]
        結果に添える, 値の読み方の文

    Raises
    ----------
    ValueError
        読めない場合と, 名前, 件数, 形, 型が式と合わない場合
    """
    items, options = bundle.spec["inputs"], dict(options or {})
    arrays = read_arrays(source, [*items])
    if arrays is None:
        chosen = options.pop(TAKES, None)
        frame = read_table(source, options, (
            f"この推論パッケージには、{listed(items)} を測ったデータを渡しま"
            "す。配列のファイル (.npy、.npz) か、列を並べた表 (CSV など)"
        ))
        frame.columns = [str(column) for column in frame.columns]
        columns = taken_columns(items, frame, chosen)
        reasons, kinds = [""] * len(frame), kinds_of(bundle.spec)
        rows = {name: table_array(name, item, frame, columns[name], reasons,
                                  kinds.get(name))
                for name, item in items.items()}
    else:
        if options:
            raise ValueError(
                f"読み込みの設定 ({listed(options)}) は、表を渡すときだけ使えま"
                "す。配列には渡さないでください。"
            )
        rows = {name: item_array(name, item, arrays[name])
                for name, item in items.items()}
        counts = {name: len(value) for name, value in rows.items()}
        if len({*counts.values()}) > 1:
            raise ValueError(
                "渡した配列の件数が違います (" + "、".join(
                    f"{name} は {count:,} 件" for name, count in counts.items()
                ) + ")。同じ件を同じ順に並べて、件数をそろえてください。"
            )
        first, count = next(iter(counts.items()))
        frame = pd.DataFrame({
            "path": [f"{first}[{index}]" for index in range(count)]
        })
        reasons = [""] * count

    notes = [
        f"{name} は複素数ですが、渡した値は実数なので、虚部を 0 とみなして計算し"
        "ました。" for name, item in items.items()
        if is_complex(item) and rows[name].dtype.kind != "c"
    ]
    values = {name: settle_values(name, item, rows[name], reasons)
              for name, item in items.items()}

    return frame, values, reasons, notes


def compare_takes(
    bundle: "Bundle", values: Mapping[str, np.ndarray], keep: np.ndarray
) -> tuple[list[str], list[str], list[str]]:
    """
    途中の名前に渡した値を, 学習で見た値の範囲と比べる関数

    Parameters
    ----------
    bundle: Bundle
        測ったデータを渡す式の推論パッケージ
    values: Mapping[str, np.ndarray]
        渡す名前から値 (比べる名前だけでよい)
    keep: np.ndarray
        件ごとの, 計算したか

    Returns
    ----------
    compared: tuple[list[str], list[str], list[str]]
        compare_values の結果
    """
    inputs = bundle.spec["inputs"]
    compared = compare_values({name: inputs[name] for name in values}, values,
                              keep)

    return compared


def compare_values(
    items: Mapping[str, Mapping], values: Mapping[str, np.ndarray],
    keep: np.ndarray
) -> tuple[list[str], list[str], list[str]]:
    """
    渡した値を, 学習で見た値の範囲と比べる関数

    Parameters
    ----------
    items: Mapping[str, Mapping]
        名前から, 値の説明 (shape, dtype, seen. 前処理の後の値なら prepared)
    values: Mapping[str, np.ndarray]
        名前から値 (先頭が件の軸)
    keep: np.ndarray
        件ごとの, 計算したか

    Returns
    ----------
    outside: list[str]
        件ごとの, 範囲の外の名前 (無ければ空)
    told: list[str]
        全体の大きさのずれと, 範囲の外の件があることを伝える文 (無ければ空)
    within: list[str]
        全ての件が範囲の中だったことを伝える文 (計算した件が無ければ空)
    """
    marks: list[list[str]] = [[] for _ in keep]
    told: list[str] = []
    within: list[str] = []
    kept = np.flatnonzero(keep)
    if not len(kept):
        return [""] * len(keep), told, within
    for name, value in values.items():
        item = items[name]
        beyond, ratios, shifted = seen_gap(item["seen"], value, kept)
        for index in np.flatnonzero(beyond):
            ratio = float(ratios[index])
            times = times_text(ratio) if (
                not 1 / TOLD_RATIO < ratio < TOLD_RATIO
            ) else ""
            marks[kept[index]].append(
                f"{name} (大きさが学習の{times})" if times else name
            )
        shift = "" if shifted is None else times_text(shifted)
        if shift:
            told.append(
                f"渡した {name} の大きさは、学習で見た値の{shift}です。単位が違う"
                "可能性があります。"
            )
        if beyond.any():
            told.append(
                f"渡した {name} のうち {beyond.sum():,} 件は、学習で見た値の範囲"
                "の外です。範囲の外は学習していないので、答えが大きく外れること"
                f"があります。{range_text(item)}その件は、表の {OUTSIDE} の列に"
                f"、{name} が入っています。"
            )
        else:
            within.append(
                f"渡した {name} は、全て学習で見た値の範囲の中です。"
            )
    outside = ["、".join(names) for names in marks]

    return outside, told, within


def seen_gap(
    seen: Mapping, value: np.ndarray, kept: np.ndarray
) -> tuple[np.ndarray, np.ndarray, Optional[float]]:
    """
    計算した件の値を, 何件かずつ, 学習で見た範囲と比べる関数

    写真を何千枚も渡されても, 倍の精度に直した全ての件を一度に持たないようにする

    Parameters
    ----------
    seen: Mapping
        学習で見た値の範囲
    value: np.ndarray
        値 (先頭が件の軸)
    kept: np.ndarray
        計算した件の番号

    Returns
    ----------
    gap: tuple[np.ndarray, np.ndarray, Optional[float]]
        計算した件ごとの範囲の外か, 件ごとの大きさが学習の中央値の何倍か, 全体の
        大きさが何倍ずれているか (ずれていなければ None)
    """
    gaps = [
        compare_seen(seen, torch.from_numpy(value[kept[start:start + CHUNK]]))
        for start in range(0, len(kept), CHUNK)
    ]
    beyond = torch.cat([gap.outside for gap in gaps]).numpy()
    ratios = torch.cat([gap.ratios for gap in gaps])

    # 全体のずれは, 件ごとの大きさだけを 1 つの数の件とみなして決める
    shift = compare_seen(seen, ratios[:, None] * seen["size_mid"]).shift

    return beyond, ratios.numpy(), shift


def times_text(ratio: float) -> str:
    """
    倍率を, 文に入れる形で返す関数

    Parameters
    ----------
    ratio: float
        倍率 (0 以上)

    Returns
    ----------
    text: str
        「約 1,000 倍」か「約 1,000 分の 1」の形 (数で書けない倍率なら空)
    """
    if not (isfinite(ratio) and ratio > 0):
        return ""
    larger = ratio >= 1
    number = float(f"{ratio if larger else 1 / ratio:.2g}")
    text = f"約 {number:,g} {'倍' if larger else '分の 1'}"

    return text


def range_text(item: Mapping) -> str:
    """
    学習で見た値の範囲を, 文にして返す関数

    Parameters
    ----------
    item: Mapping
        定義の入力か, compare_values に渡す値の説明

    Returns
    ----------
    text: str
        1 つ 1 つの値の範囲と, 1 件が 2 つ以上の数なら 1 件の大きさの範囲の文
    """
    seen = item["seen"]
    text = (
        f"学習で見た{'値の絶対値' if is_complex(item) else '値'}"
        f"{' (読み込みと前処理の後) ' if item.get('prepared') else ''}は "
        f"{number_text(seen['low'])}〜{number_text(seen['high'])}"
    )
    if prod(item["shape"][1:]) > 1:
        text += (
            "、1 件の大きさ (二乗平均の平方根) は "
            f"{number_text(seen['size_low'])}〜"
            f"{number_text(seen['size_high'])}"
        )

    return text + " です。"


def number_text(value: float) -> str:
    """
    範囲の端の数を, 読みやすい桁で返す関数

    Parameters
    ----------
    value: float
        数

    Returns
    ----------
    text: str
        1,000 より小さければ 3 桁, ほかは整数
    """
    text = f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"

    return text


def run_sample(spec: Any) -> Optional[Path]:
    """
    実験が残した, 渡すデータの見本のファイルを探す関数

    Parameters
    ----------
    spec: Any
        式の定義のファイルの場所か, 定義

    Returns
    ----------
    sample: Optional[Path]
        定義の隣の, 同じ番号の見本 (無ければ None)
    """
    if not isinstance(spec, (str, Path)):
        return None
    file = Path(spec).expanduser()
    sample = file.with_name(file.stem + SAMPLE_END)

    return sample if sample.is_file() else None


def sample_takes(bundle: "Bundle") -> tuple[list[torch.Tensor], bool]:
    """
    式を確かめるための, 何件かの値を返す関数

    Parameters
    ----------
    bundle: Bundle
        測ったデータを渡す式の推論パッケージ

    Returns
    ----------
    tensors: list[torch.Tensor]
        定義の順の値
    known: bool
        学習が残した見本なら True (見本が無く, 範囲の中の乱数なら False)
    """
    file = bundle.path / SAMPLE_FILE
    if file.is_file():
        values = read_takes(bundle, file, None)[1]
        return [torch.from_numpy(value) for value in values.values()], True
    generator = np.random.default_rng(0)
    tensors = []
    for item in bundle.spec["inputs"].values():
        seen, dtype = item["seen"], np.dtype(type_of(item))
        shape = (MADE_COUNT, *item["shape"][1:])
        value = generator.uniform(seen["low"], seen["high"], shape)
        if dtype.kind == "c":
            # 範囲は絶対値なので, 向きは一様に選ぶ
            value = value * np.exp(2j * np.pi * generator.random(shape))
        elif dtype.kind in "biu":
            value = value.round()
        tensors.append(torch.from_numpy(value.astype(dtype)))

    return tensors, False


def takes_of(bundle: "Bundle") -> dict:
    """
    画面が使う, 測ったデータの渡し方の説明を返す関数

    Parameters
    ----------
    bundle: Bundle
        測ったデータを渡す式の推論パッケージ

    Returns
    ----------
    fields: dict
        takes (渡す名前ごとの name, shape (1 件の形), complex, columns (表で渡す
        ときの列の名前. 多ければ空), low, high, size_low, size_high. 種類の名前で
        も渡せる値だけ, kinds (番号の順の名前) も) と, sample (推論パッケージの
        中の見本のファイルの名前. 無ければ None)
    """
    takes, kinds = [], kinds_of(bundle.spec)
    for name, item in bundle.spec["inputs"].items():
        columns = item_columns(name, item)
        takes.append({
            "name": name, "shape": [*item["shape"][1:]],
            "complex": is_complex(item),
            "columns": columns if len(columns) <= COLUMN_LIMIT else [],
            **{key: item["seen"][key]
               for key in ("low", "high", "size_low", "size_high")},
            **({KINDS: kinds[name]} if name in kinds else {})
        })
    fields = {
        TAKES: takes,
        "sample": SAMPLE_FILE if (bundle.path / SAMPLE_FILE).is_file()
        else None
    }

    return fields
