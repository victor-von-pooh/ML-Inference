"""
式でつないだモデル (ML-ModelControl の定義のバージョン 4) の推論パッケージ

画像を縮めて戻す G(E(image)) のように, 学習したモデルを式でつないだ値 1 つを,
推論パッケージ 1 つにする. ここには, 式の定義から入力と答えの形を決める部分と,
式を計算する部分だけを置く
"""
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np
import torch
from ml_eda import STEP_NAMES, Dataset
from torch.overrides import TorchFunctionMode

from ml_inference.arrays import COMPLEX_DTYPE, item_shape, point_materials
from ml_inference.formula_beside import (
    beside_inputs, goal_words, needed_materials, takes_rows
)
from ml_inference.formula_columns import (
    SCALING_STEPS, TABLE_KINDS, column_inputs, is_columns, rows_sentence,
    scaling_sentence
)
from ml_inference.formula_draws import (
    DRAWN_NOTE, check_draws, is_draws, spread_draws
)
from ml_inference.formula_files import (
    check_filed, filed_inputs, files_of
)
from ml_inference.formula_points import (
    COLUMN, COLUMN_LIMIT, free_places, is_points, point_inputs, point_output,
    points_of, same_points, sample_points
)
from ml_inference.formula_rows import ROWS, is_near, single_inputs
from ml_inference.formula_sounds import add_sounds, kept_rates, kept_sound
from ml_inference.formula_tables import (
    TABLES, answer_lines, answered_table, fitting_items, is_tabled,
    table_inputs, table_sentence, tables_of, told_tables
)
from ml_inference.formula_takes import (
    TAKES, is_measured, is_takes, takes_of
)
from ml_inference.procedures import make_generator
from ml_inference.sentences import inner
from ml_inference.target_unit import SAME_UNIT_STEPS, target_steps
from ml_inference.value_truth import VALUE_FORMS, value_column

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# ML-Found の実験の中の, 式のディレクトリ, 一覧のファイル, 形のバージョン
FORMULA_DIR, INDEX_FILE, INDEX_VERSION = "formulas", "index.json", 1

# 式の推論パッケージの答えの形
FORMULA_FORMS = ("image", "vector", "array", "audio", "point_cloud",
                 "table")

# 式の中の名前に渡す, 1 件の中身と正解の, データセットの中の名前
CONTENT, TRUTH = "x", "y"

# 値を変える 1 件ごとの前処理
CHANGING_STEPS = ("normalize", "coarsen_array", "standardize_array",
                  "normalize_cloud", "pretrained_feature_extractor",
                  "pretrained_image_processor")

# 定義の ui の中の, 学習で正解とそのまま比べた値であることの記録
COMPARED = "truth"

# 同じく, 件と組にした配列とそのまま比べた値であることの記録
PAIRED = "paired_truth"

# 正解の配列の値を変えない正解の手順
SAME_VALUE_STEPS = ("align_array", "coarsen_array")

# 件と組にした配列と比べる, 答えの形
PAIRED_FORMS = ("array", "vector")

# 件どうしで計算する式かを確かめる件数と, 同じとみなす差の割合
CHECKED_ITEMS, CLOSE = 4, 1e-4

# 形の種類ごとの軸の数と, 比べる記号
SHAPE_AXES = {"surface": 3, "outline": 2}
RELATIONS = ("==", "<=", ">=", "<", ">")

# 効かない座標を確かめるときの, 点の数の上限と途中の値の数の上限 (点ごとに
# 画像や立体を作る式では, 32 点を一度に計算するとメモリが足りないため)
CHECKED_POINTS, CHECKED_VALUES = 32, 2 ** 20

# 1 回に計算する件数を決める, 途中の値の数の上限 (1 件の一番大きい途中の値の
# 数 × 件数)
MADE_VALUES = 2 ** 26

# 乱数を引く PyTorch の関数
DRAWING = (torch.randn, torch.rand, torch.randint)

# 式の推論パッケージに渡せない設定と, その理由になる呼び方
UNUSED_OPTIONS = {
    "inputs": "入力の出どころ", "output": "使う出力", "kind": "出力の扱い方",
    "target_scale": "目的の値の標準化", "conclusion": "結論の決め方",
    "decision": "意思決定の決め方", "form": "出力の形",
    "output_options": "出力の形ごとの欄", "target": "正解の種類",
    "procedure": "繰り返しの手順", "items": "ファイルの組の扱い",
    "calibrate": "確率の補正",
}

# 件どうしで計算する式の注意
WHOLE_NOTE = (
    "この式は一緒に渡した件どうしで計算します。渡す件を変えると、同じ件でも"
    "答えが変わります。"
)


def read_index(file: Path, version: int) -> dict:
    """
    式で求める値の一覧のファイルを読む関数

    Parameters
    ----------
    file: Path
        一覧の JSON のファイル
    version: int
        読めるバージョン

    Returns
    ----------
    index: dict
        formulas に値ごとの name と formula を持つ一覧

    Raises
    ----------
    ValueError
        読めない場合と, 知らないバージョンの場合
    """
    try:
        index = json.loads(file.read_text("utf-8"))
        known = index["format_version"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(
            f"式で求める値の一覧 {file} を読めません "
            f"({type(error).__name__}: {inner(error)})。"
        ) from error
    if known != version:
        raise ValueError(
            f"式で求める値の一覧 {file} のバージョン {known} は読めません "
            f"(読めるのは {version})。ML-Inference を新しくしてください。"
        )
    rows = index.get("formulas")
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and isinstance(row.get("name"), str)
        and isinstance(row.get("formula"), str) for row in rows
    ):
        raise ValueError(
            f"式で求める値の一覧 {file} の formulas が、name と formula を"
            "持つ値の並びではありません。"
        )

    return index


def run_index(run: Path) -> dict:
    """
    実験に残した, 学習の後に使う値の一覧を読む関数

    Parameters
    ----------
    run: Path
        ML-Found の実験のディレクトリ

    Returns
    ----------
    index: dict
        weights と formulas

    Raises
    ----------
    ValueError
        一覧が無い場合, 読めない場合, 名前がディレクトリの外を指す場合
    """
    file = run / FORMULA_DIR / INDEX_FILE
    if not file.is_file():
        raise ValueError(
            f"実験 {run} に、式で求める値の一覧 ({FORMULA_DIR}/{INDEX_FILE}) "
            "がありません。書いた式で学習し、学習の後に使う値を決めた実験を"
            "選んでください。"
        )
    index = read_index(file, INDEX_VERSION)
    for name in (index.get("weights"),
                 *(row.get("spec") for row in index["formulas"])):
        if name is not None and Path(str(name)).name != name:
            raise ValueError(
                f"式で求める値の一覧 {file} の {name} が、同じディレクトリの"
                "ファイルの名前ではありません。"
            )

    return index


def run_weights(run: Path) -> Optional[Path]:
    """
    実験に残した, 式で使う重みのファイルを返す関数

    Parameters
    ----------
    run: Path
        ML-Found の実験のディレクトリ

    Returns
    ----------
    weights: Optional[Path]
        重みのファイル
    """
    name = run_index(run).get("weights")
    weights = None if name is None else run / FORMULA_DIR / name

    return weights


def refuse_options(options: Mapping[str, Any]) -> None:
    """
    式の推論パッケージでは使わない設定を渡されたら, エラーにする関数

    Parameters
    ----------
    options: Mapping[str, Any]
        make_bundle に渡された設定

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        使わない設定を渡された場合
    """
    given = [f"{UNUSED_OPTIONS[name]} ({name})"
             for name, value in options.items() if value]
    if given:
        raise ValueError(
            "式でつないだモデルでは、入力と答えの形を式の定義から決めます。"
            f"{'、'.join(given)} は渡さないでください。"
        )


def formula_name(spec: dict) -> str:
    """
    式で求める値の名前を返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    name: str
        定義に書いた名前 (無ければ式)
    """
    name = str(spec.get("name") or spec["formula"])

    return name


def formula_fields(spec: dict, dataset: Dataset) -> tuple[dict, dict]:
    """
    式の定義とデータセットの説明から, 推論パッケージの項目を決める関数

    Parameters
    ----------
    spec: dict
        式の定義
    dataset: Dataset
        データセット

    Returns
    ----------
    kinds: dict
        role, output, target
    inputs: dict
        入力ごとの出どころ

    Raises
    ----------
    ValueError
        まだ推論パッケージにできない式の場合と, データセットと合わない場合
    """
    drawn, takes, tabled = is_draws(spec), is_takes(spec), is_tabled(spec)
    if drawn:
        inputs = {}
    elif tabled:
        inputs = table_inputs(spec, dataset.info)
    elif is_points(spec):
        inputs = point_inputs(spec)
    elif takes:
        inputs = {name: {"source": TAKES} for name in spec["inputs"]}
    else:
        inputs = formula_inputs(spec, dataset)

    # 表の行ごとの答えと, 新しく作る 1 件ごとの答えは表の列にする
    output = None
    if drawn or takes or tabled or is_points(spec) or (
        takes_rows(inputs, dataset.info)
    ):
        output = point_output(formula_name(spec), *value_item(spec))
    output = output or formula_output(spec, dataset)
    if tabled:
        output["table"] = answered_table(spec)
    kinds = {"role": "generate" if drawn else "predict", "output": output,
             "target": None}

    return kinds, inputs


def formula_inputs(spec: dict, dataset: Dataset) -> dict:
    """
    式の入力ごとに, データセットのどの値を渡すかを決める関数

    Parameters
    ----------
    spec: dict
        式の定義
    dataset: Dataset
        データセット

    Returns
    ----------
    inputs: dict
        入力の名前から, source, material, rows など

    Raises
    ----------
    ValueError
        まだ推論パッケージにできない式の場合と, データセットと合わない場合
    """
    # 入力データが 1 つのデータセットの中身は x
    info = dataset.info
    materials = info.get("materials") or [
        {"name": CONTENT, "kind": str(info.get("kind", "table"))}
    ]
    kinds = {item["name"]: item["kind"] for item in materials}
    spec, near = single_inputs(spec)
    near = {name: {ROWS: rows} for name, rows in near.items()}
    placed = beside_inputs(spec, dataset)
    items = {name: item for name, item in spec["inputs"].items()
             if name not in placed}
    refuse_formula({**spec, "inputs": items}, kinds, is_columns(info))
    check_filed(spec, kinds)
    if is_columns(info) and near:
        raise ValueError(
            f"式「{spec['formula']}」の入力 {'、'.join(near)} は前後の行の値を"
            "並べたものです。表だけのデータセットでは、前後の行の値の列を作り、列"
            "の名前で書いてください。推論パッケージを作れません。"
        )
    if is_columns(info):
        inputs = column_inputs(spec, dataset)
        return inputs

    # 足した入力データを受ける入力には, 入力データの名前も書く (ファイルで
    # 渡す値は, 件の形がデータと違ってよい)
    filed, inputs = filed_inputs(spec), {}
    for name, item in spec["inputs"].items():
        if name in placed:
            inputs[name] = {**placed[name], **near.get(name, {})}
            continue
        added = item["source"] != materials[0]["name"]
        if name not in filed:
            check_shape(name, item, item_shape(
                info, item["source"] if added else None
            ))
        inputs[name] = {"source": "items", **near.get(name, {})}
        if added:
            inputs[name]["material"] = item["source"]

    return inputs


def refuse_formula(
    spec: dict, kinds: Mapping[str, str], columns: bool
) -> None:
    """
    まだ推論パッケージにできない式を, 理由を伝えて断る関数

    Parameters
    ----------
    spec: dict
        式の定義
    kinds: Mapping[str, str]
        データセットの中の名前から, データの種類
    columns: bool
        表の列だけを持つデータセットか

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        まだ推論パッケージにできない式の場合と, どの値かが分からない入力が
        ある場合
    """
    text, items = f"式「{spec['formula']}」", spec["inputs"]
    places = [name for name, item in items.items() if "low" in item]
    if places:
        raise ValueError(
            f"{text}は座標 ({'、'.join(places)}) とデータの両方から計算しま"
            "す。両方を渡す式の推論パッケージはまだ作れません。"
        )

    if columns:
        return

    # 正解の無い新しいデータで, 正解の代わりに別の値を渡さない
    sources = {name: source if isinstance(source, str) else None
               for name, item in items.items()
               for source in [item.get("source")]}
    truths = [name for name, source in sources.items()
              if source == TRUTH and source not in kinds]
    if truths:
        raise ValueError(
            f"{text}は正解 ({'、'.join(truths)}) も使って計算します。新しい"
            "データには正解が無いので、推論パッケージを作れません。"
        )
    main, *added = kinds.values()
    if main in TABLE_KINDS and {*added} != {"text"}:
        raise ValueError(
            f"{text}のデータは表に画像などを足したものです。この形のデータの式"
            "の推論パッケージはまだ作れません。画像のフォルダを先に選び、表は"
            "その直下に metadata.csv として置いてください。"
        )
    unknown = [name for name, source in sources.items()
               if source not in kinds]
    if unknown:
        raise ValueError(
            f"{text}の入力 {'、'.join(unknown)} が、データセットのどの値かが"
            "分かりません。定義の inputs に、入力ごとの source を "
            f"{' か '.join(kinds)} で書いてください。"
        )


def check_shape(name: str, item: dict, known: Optional[tuple]) -> None:
    """
    式の入力の 1 件の形が, データセットの 1 件の形と同じかを確かめる関数

    Parameters
    ----------
    name: str
        入力の名前
    item: dict
        定義の入力
    known: Optional[tuple]
        データセットの 1 件の形 (分からなければ None)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        形が違う場合
    """
    shape = tuple(item["shape"][1:])
    if known is not None and shape != known:
        raise ValueError(
            f"式の入力 {name} の 1 件の形 {shape} が、データセットの 1 件の形 "
            f"{known} と違います。学習に使ったデータセットを選んでください。"
        )


def value_item(spec: dict) -> tuple[tuple, str]:
    """
    定義に書いた, 式の値の 1 件の形と型を返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    shape: tuple
        1 件の形 (1 件に 1 つの数なら空)
    dtype: str
        型の名前

    Raises
    ----------
    ValueError
        値の形が定義に無い場合と, 1 件ごとの値でない場合
    """
    item = next(iter((spec.get("outputs") or {}).values()), None)
    if item is None:
        raise ValueError(
            f"式「{spec['formula']}」の定義に、値の形がありません。定義の "
            "outputs に、値の shape を書いてください。"
        )

    # 値の先頭の長さが, 入力の仮の件数と同じか
    first = next(iter((spec.get("inputs") or {}).values()), item)
    if not item["shape"] or item["shape"][0] != first["shape"][0]:
        raise ValueError(joined_text(spec))
    shape = tuple(item["shape"][1:])
    if 0 in shape:
        raise ValueError(
            f"式「{spec['formula']}」の値の 1 件の形 {shape} には、値が 1 つ"
            "もありません。"
        )

    return shape, item.get("dtype", "float32")


def joined_text(spec: dict) -> str:
    """
    1 件ごとの値を求めない式を断る文を返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    text: str
        エラーの文
    """
    joined = "値の先頭に、作る件が並びません" if is_draws(spec) else (
        "渡した件を 1 つにまとめた値を求めます"
    )
    text = (
        f"式「{spec['formula']}」は、{joined}。1 件ごとの答えが無いので、推論"
        "パッケージを作れません。"
    )

    return text


def formula_output(spec: dict, dataset: Dataset) -> dict:
    """
    式の定義から, 推論パッケージの出力の欄を決める関数

    正解の形は使わない. 答えは正解と同じものとは限らないため

    Parameters
    ----------
    spec: dict
        式の定義
    dataset: Dataset
        データセット

    Returns
    ----------
    output: dict
        form と shape (数値の配列は shape の代わりに channel_axis, channels,
        target_shape. 複素数は dtype も)
    """
    shape, dtype = value_item(spec)
    kind, rated = dataset.info.get("kind"), any(
        step.get("op") == "resample" for step in item_steps(dataset)
    )
    materials = dataset.info.get("materials") or []
    kinds = {item["kind"] for item in materials}
    valued = [item_shape(dataset.info, name)
              for name in point_materials(dataset)]
    if dtype.startswith("complex"):
        output = array_fields(spec, dataset.info, shape, True)
    elif len(shape) < 2:
        # 1 件に 1 つの数は, 長さ 1 の並び
        output = {"form": "vector", "shape": [*(shape or (1,))]}
    elif kind == "image" and len(shape) == 3 and shape[0] in (1, 3):
        output = {"form": "image", "shape": [*shape]}
    elif len(shape) == 2 and shape[1] == 3 and shape not in valued and (
        kind == "pointcloud" or shape[0] > 3 and "pointcloud" in kinds
    ):
        # 3 行 3 列は向きの行列のことが多いので点の集まりとみなさない. 点ごとに
        # 3 つの値を持つデータでは, 同じ形の答えは点の位置でなく値
        output = {"form": "point_cloud", "shape": [*shape]}
    elif kind == "audio" and rated and shape == item_shape(dataset.info):
        # 入力と同じ長さの波形だけが, 音として書ける (周波数が分かるため)
        output = {"form": "audio", "shape": [*shape]}
    else:
        output = array_fields(spec, dataset.info, shape, False)

    return output


def item_steps(dataset: Dataset) -> list[dict]:
    """
    1 件ごとの前処理の手順を返す関数

    Parameters
    ----------
    dataset: Dataset
        データセット

    Returns
    ----------
    steps: list[dict]
        先頭の入力データと, 足した入力データの手順
    """
    recipe = dataset.recipe or {}
    parts = [recipe, *(recipe.get("materials") or [])]
    steps = [step for part in parts for step in part.get("item_steps") or []]

    return steps


def array_fields(
    spec: dict, info: dict, shape: tuple, complexed: bool
) -> dict:
    """
    数値の配列の答えの, 出力の欄を返す関数

    Parameters
    ----------
    spec: dict
        式の定義
    info: dict
        dataset.yaml の中身
    shape: tuple
        式の値の 1 件の形
    complexed: bool
        式の値が複素数か

    Returns
    ----------
    output: dict
        form, channel_axis, channels, target_shape (複素数は dtype も)
    """
    # 正解の配列を入れていないデータでは, target は空
    arrays = info.get("arrays") or {}
    given = [arrays[name] for name in ("input", "target") if arrays.get(name)]
    sides = [side for side in given if tuple(side["shape"]) == shape]
    count = shape[0] if sides else 1
    output = {
        "form": "array",
        "channel_axis": sides[0]["channel_axis"] if sides else None,
        "channels": [formula_name(spec)] if count == 1 else [
            f"チャンネル {number}" for number in range(1, count + 1)
        ],
        "target_shape": [*shape] if sides else [1, *(shape or (1,))],
    }
    if complexed:
        output["dtype"] = COMPLEX_DTYPE

    return output


def check_formula_info(info: dict) -> list[str]:
    """
    式の推論パッケージの inference.yaml だけの決まりを確かめる関数

    Parameters
    ----------
    info: dict
        inference.yaml の中身

    Returns
    ----------
    errors: list[str]
        エラーの一覧
    """
    errors = []
    output = info.get("output")
    if not isinstance(output, dict) or (
        output.get("form") not in FORMULA_FORMS
    ):
        errors.append(
            "式の推論パッケージの output.form は "
            f"{'、'.join(FORMULA_FORMS)} のどれかにしてください。"
        )
    if info.get("procedure") is not None:
        errors.append("式の推論パッケージは procedure を持てません。")

    # データセットが無いのは, データを受け取らない式だけ
    inputs = info.get("inputs")
    sources = [
        item.get("source") for item in inputs.values()
        if isinstance(item, dict)
    ] if isinstance(inputs, dict) else []
    if info.get("dataset") is None and any(
        one not in (COLUMN, TAKES) for one in sources
    ):
        errors.append(
            "式の推論パッケージの dataset を null にできるのは、座標だけから計算"
            f"する式 (inputs の source が全て {COLUMN})、測ったデータだけを渡す"
            f"式 (source が全て {TAKES}) と、データを受け取らない式 (inputs が空) "
            "だけです。"
        )

    # 書いていないまま小分けに計算すると, 違う答えになる式がある
    model = info.get("model")
    model = model if isinstance(model, dict) else {}
    if not isinstance(model.get("whole"), bool):
        errors.append(
            "式の推論パッケージの model.whole (渡した件を一度に計算するか) は "
            "true か false にしてください。"
        )
    if not isinstance(model.get("shared_draws", False), bool):
        errors.append(
            "model.shared_draws (引いた乱数を全ての件で使い回すか) は true か "
            "false にしてください。"
        )
    numbers = model.get("numbers")
    if numbers is not None and not (isinstance(numbers, list) and all(
        isinstance(item, dict) and isinstance(item.get("formula"), str)
        and type(item.get("size")) is int and item["size"] > 0
        for item in numbers
    )):
        errors.append(
            "model.numbers (番号として使う値) は、formula (式) と size (選べ"
            "る数。1 以上の整数) の並びにしてください。"
        )
    seed = model.get("seed")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int)
        or not -(2 ** 63) <= seed < 2 ** 64
    ):
        errors.append(
            "model.seed (乱数の種) は整数 (-2^63 以上 2^64 未満) にしてくだ"
            "さい。"
        )

    return errors


def formula_version(
    spec: dict, versions: tuple[int, int, int, int]
) -> int:
    """
    式の推論パッケージのバージョンを, 渡す値から決める関数

    Parameters
    ----------
    spec: dict
        式の定義
    versions: tuple[int, int, int, int]
        ほかの式, 測った値を渡す式, 前後の行の値を渡す式, 1 件が表の何行かに
        なる値を渡す式のバージョン

    Returns
    ----------
    version: int
        バージョン
    """
    version = versions[3 if is_tabled(spec) else 2 if is_near(spec)
                       else int(is_measured(spec))]

    return version


def check_formula_bundle(
    bundle: "Bundle", versions: tuple[int, int, int, int]
) -> None:
    """
    読んだ推論パッケージの, 式の定義とほかの項目が合うかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        読んだ推論パッケージ
    versions: tuple[int, int, int, int]
        式の推論パッケージのバージョン

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        バージョンと項目が定義と合わない場合
    """
    number = bundle.info["format_version"]
    wanted = formula_version(bundle.spec, versions) if (
        bundle.from_formula
    ) else None
    if (number if number in versions else None) != wanted:
        raise ValueError(
            "この式の推論パッケージはバージョン "
            f"{wanted} にしてください。" if wanted else
            f"バージョン {'、'.join(map(str, versions))} は式でつないだモデル"
            "の推論パッケージだけに使えます。"
        )
    if not bundle.from_formula:
        return

    # データを受け取る式はデータセットを必ず持つ (何も受け取らない式は
    # どちらでもよい)
    if not is_draws(bundle.spec) and (
        is_points(bundle.spec) or bundle.from_takes
    ) != (bundle.info.get("dataset") is None):
        raise ValueError(
            "inference.yaml の dataset が、式の定義と合いません。座標や測った"
            "データだけから計算する式なら null に、ほかの式ならデータセットの"
            "説明の場所にしてください。"
        )

    # 作ったときと同じ決め方で, もう一度決めて比べる
    kinds, inputs = formula_fields(bundle.spec, bundle.dataset)
    given = bundle.info.get("inputs")
    kinds["output"], inputs = add_sounds(
        kinds["output"], inputs, value_item(bundle.spec),
        kept_sound(bundle), kept_rates(given)
    )
    outputs = [kinds["output"]]
    if bundle.dataset is not None and point_materials(bundle.dataset):
        # 点ごとに 3 つの値の答えを, 点の位置と書いていたときのもの
        outputs.append({"form": "point_cloud",
                        "shape": [*value_item(bundle.spec)[0]]})
    wrong = [name for name, same in (
        ("output", bundle.info["output"] in outputs),
        ("inputs", same_points(bundle.spec, given) if is_points(bundle.spec)
         else given == inputs),
        (TABLES, bundle.info.get(TABLES) == (
            tables_of(bundle.dataset.info) if bundle.from_tables else None
        )),
    ) if not same]
    if wrong:
        raise ValueError(
            f"inference.yaml の {'、'.join(wrong)} が、式の定義と合いません。"
            "推論パッケージを作り直してください。"
        )


def formula_seed(bundle: "Bundle", seed: Optional[int]) -> Optional[int]:
    """
    推論パッケージに残す, 式の中の乱数の種を決める関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    seed: Optional[int]
        渡された種

    Returns
    ----------
    settled: Optional[int]
        種 (乱数を引かない式なら None)

    Raises
    ----------
    ValueError
        乱数を引かない式に種を渡された場合と, 新しい値を作れない式の場合
    """
    if is_draws(bundle.spec):
        check_draws(bundle.spec, bundle.model().needs)
    if "generator" in bundle.model().needs:
        settled = 0 if seed is None else seed
        return settled
    if seed is not None:
        raise ValueError(
            f"式「{bundle.spec['formula']}」は計算の中で乱数を引きません。"
            "乱数の種 (seed) は渡さないでください。"
        )

    return None


def used_state(state: Mapping, expected: Mapping) -> dict:
    """
    重みのファイルから, 式で使うものだけを取り出す関数

    1 つの実験の式は重みのファイルを一緒に使うので, ほかの式の重みも入る

    Parameters
    ----------
    state: Mapping
        重みのファイルの中身
    expected: Mapping
        組み立てたモデルの state_dict

    Returns
    ----------
    used: dict
        使う重み

    Raises
    ----------
    ValueError
        使う重みがファイルに無い場合
    """
    # models.<モデルの名前>.… か fixed.<値の名前>
    missing = dict.fromkeys(
        key.split(".")[1] for key in expected if key not in state
    )
    if missing:
        raise ValueError(
            f"重みのファイルに、式で使う {'、'.join(missing)} の重みがありま"
            "せん。学習が式の定義と一緒に書き出した重みを選んでください。"
        )
    used = {key: state[key] for key in expected}

    return used


class Draws(TorchFunctionMode):
    # 式が引いた乱数を順に残し, 渡した値があれば, その値に替える部分
    def __init__(self, given: Sequence[torch.Tensor] = ()):
        # 親クラスのコンストラクタを呼び出す
        super(Draws, self).__init__()

        # 引く順に, 替えて渡す値を保存
        self.given = given

        # 引いた値と, 整数の乱数の上限 (ほかの乱数は None) の入れ物を用意
        self.values: list[torch.Tensor] = []
        self.limits: list[Optional[int]] = []

    def __torch_function__(
        self, func: Any, types: Any, args: tuple = (),
        kwargs: Optional[dict] = None
    ) -> Any:
        """
        PyTorch の関数を呼び, 式の乱数を引いたときだけ値を残して替える関数

        Parameters
        ----------
        func: Any
            呼ぶ関数
        types: Any
            渡した値の型 (使わない)
        args: tuple = ()
            引数
        kwargs: Optional[dict] = None
            名前を付けた引数

        Returns
        ----------
        value: Any
            関数の値
        """
        kwargs = kwargs or {}
        value = func(*args, **kwargs)
        if func not in DRAWING or kwargs.get("generator") is None:
            return value
        order = len(self.values)
        if order < len(self.given) and self.given[order].shape == value.shape:
            value = self.given[order]
        self.values.append(value)
        self.limits.append(args[0] if func is torch.randint else None)

        return value


class Largest(TorchFunctionMode):
    # PyTorch の関数が返した中で, 一番大きい値の数を残す部分
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Largest, self).__init__()

        # 値の数を用意
        self.size = 1

    def __torch_function__(
        self, func: Any, types: Any, args: tuple = (),
        kwargs: Optional[dict] = None
    ) -> Any:
        """
        PyTorch の関数を呼び, 返した値の数を残す関数

        Parameters
        ----------
        func: Any
            呼ぶ関数
        types: Any
            渡した値の型 (使わない)
        args: tuple = ()
            引数
        kwargs: Optional[dict] = None
            名前を付けた引数

        Returns
        ----------
        value: Any
            関数の値
        """
        value = func(*args, **(kwargs or {}))
        made = value if isinstance(value, (tuple, list)) else [value]
        self.size = max(self.size, *(
            part.numel() for part in made if isinstance(part, torch.Tensor)
        ), 1)

        return value


def formula_value(
    model: Any, tensors: list, count: int,
    generator: Optional[torch.Generator]
) -> torch.Tensor:
    """
    何件かの式の値を計算する関数

    Parameters
    ----------
    model: Any
        式でつないだモデル
    tensors: list
        定義の順の入力
    count: int
        件数
    generator: Optional[torch.Generator]
        乱数の生成器 (乱数を引かない式なら None)

    Returns
    ----------
    value: torch.Tensor
        式の値
    """
    given = {"generator": generator, "count": count}
    with torch.no_grad():
        value = model(*tensors, **{name: given[name] for name in model.needs})

    return value


def run_formula(
    bundle: "Bundle", tensors: list, count: int, batch_size: int,
    device: str, seed: Optional[int] = None
) -> list[torch.Tensor]:
    """
    式の値を, 答えが変わらない分け方で計算する関数

    1 回に渡す件数は, 途中の値の大きさから決める (メモリが足りるように)

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    tensors: list
        定義の順の入力
    count: int
        件数
    batch_size: int
        1 回に渡す件数の上限
    device: str
        使うデバイス
    seed: Optional[int] = None
        乱数の種

    Returns
    ----------
    parts: list[torch.Tensor]
        何件かずつの, 出力の欄の形の値

    Raises
    ----------
    ValueError
        乱数の種, 値の先頭, 値の形が定義と合わない場合
    """
    # 件どうしで計算する式は一度に, 件ごとに乱数を引く式は 1 件ずつ渡す
    # (件数を増やしても前の件の答えが変わらないようにするため)
    model = bundle.model()
    settled = bundle.info["model"].get("seed")
    if ("generator" in model.needs) != (settled is not None):
        raise ValueError(
            "inference.yaml の model.seed (乱数の種) が、式の定義と合いま"
            "せん。推論パッケージを作り直してください。"
        )
    seed = settled if seed is None else seed
    together, shared = is_whole(bundle.info["model"]), bool(
        bundle.info["model"].get("shared_draws")
    )
    size = count if together else 1
    generator = None if seed is None else make_generator(seed)
    model.to(device)
    output = bundle.output_info
    expected = value_item(bundle.spec)[0]
    shape = output["target_shape" if output["form"] == "array" else "shape"]
    parts, kept, start = [], [], 0
    while start < count:
        batch = [part[start:start + size].to(device) for part in tensors]
        rows = min(size, count - start)
        with Draws(kept) as drawn, Largest() as largest:
            value = formula_value(model, batch, rows, generator)
        lines = answer_lines(bundle.spec, tensors, start, start + rows)
        lines = value.shape[:1].numel() if lines is None else lines
        if start == 0 and shared and not together:
            kept = drawn.values
        split = not together and (shared or seed is None)
        if split and is_tabled(bundle.spec):
            size = fitting_items(tensors, start, start + rows, largest.size,
                                 MADE_VALUES, batch_size)
        elif split and start == 0:
            size = min(batch_size, max(1, MADE_VALUES // largest.size))
        start += rows
        if value.shape[:1] != (lines,):
            raise ValueError(joined_text(bundle.spec))
        if value.shape != (lines, *expected):
            raise ValueError(
                f"式「{bundle.spec['formula']}」の値の形が {tuple(value.shape)}"
                f" で、定義に書いた {(lines, *expected)} と違います。"
                "式の定義を書き出し直してください。"
            )
        if output["form"] == "table" and value.is_complex():
            # 表の列は実部と虚部に分ける
            value = torch.view_as_real(value)
        parts.append(value.reshape(len(value), *shape))
    model.to("cpu")

    return parts


def is_whole(model: Mapping[str, Any]) -> bool:
    """
    渡した件を必ず一度に計算する式かを返す関数

    引く乱数が件数に依らない式は, 引いた値を使い回せば分けて計算できる. 古い
    読む側は使い回さないので, whole は true のまま書き, shared_draws を足す

    Parameters
    ----------
    model: Mapping[str, Any]
        inference.yaml の model

    Returns
    ----------
    whole: bool
        一度に計算するなら True
    """
    whole = model["whole"] and not model.get("shared_draws")

    return whole


def mixes_items(
    bundle: "Bundle", tensors: list, shared: bool = False
) -> bool:
    """
    一緒に渡した件で答えが変わる式かを, 見本で確かめる関数

    値がそろっていると件どうしの計算が見えないので, 大きさを変えても確かめる

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    tensors: list
        定義の順の, 何件かの見本の入力
    shared: bool = False
        引いた乱数を全ての件で使い回すか

    Returns
    ----------
    mixed: bool
        変わるなら True (確かめられないときも)
    """
    if is_draws(bundle.spec):
        with Draws() as drawn:
            formula_value(
                bundle.model(), [], CHECKED_ITEMS,
                make_generator(bundle.info["model"]["seed"])
            )
        mixed = any(
            changes_together(bundle, [], CHECKED_ITEMS, given) for given in (
                [], spread_draws(drawn.values, CHECKED_ITEMS)
            )
        )
        return mixed

    tensors = [tensor[:CHECKED_ITEMS] for tensor in tensors]
    count = len(tensors[0])
    if count < 2:
        return True
    scales = torch.linspace(0.25, 1.0, count)
    resized = [
        tensor * scales.reshape(-1, *[1] * (tensor.ndim - 1))
        if tensor.is_floating_point() or tensor.is_complex() else tensor
        for tensor in tensors
    ]
    seed = bundle.info["model"].get("seed")
    try:
        formula_value(bundle.model(), resized, count,
                      None if seed is None else make_generator(seed))
    except Exception:
        # 表の行や種類を選ぶ番号は小数にすると計算できないので整数に直す.
        # いつも直すと件どうしの計算を見落とすので, 失敗したときだけ
        resized = [whole_items(new, old)
                   for new, old in zip(resized, tensors)]
    mixed = any(changes_together(bundle, given, count, shared=shared)
                for given in (tensors, resized))

    return mixed


def whole_items(resized: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
    """
    大きさを変えた値のうち, もとが整数だけの列を, もとの範囲の中の整数にする関数

    もとの範囲に収めるのは, 番号から定数を引いて使う式で負の番号にしないため

    Parameters
    ----------
    resized: torch.Tensor
        件ごとに大きさを変えた値
    tensor: torch.Tensor
        もとの値

    Returns
    ----------
    numbers: torch.Tensor
        整数だけの列を直した値
    """
    if not tensor.is_floating_point():
        return resized
    low, high = tensor.amin(dim=0), tensor.amax(dim=0)
    whole = (tensor == tensor.round()).all(dim=0)
    numbers = torch.where(whole, resized.round().clamp(low, high), resized)

    return numbers


def mixes_made(
    bundle: "Bundle", tensors: list, shared: bool = False
) -> bool:
    """
    一緒に渡した件で答えが変わる式かを, 作った値だけで確かめる関数

    作った値では計算できないことがあるので, 確かめられないときは変わるとみなす

    Parameters
    ----------
    bundle: Bundle
        測ったデータを渡す式の推論パッケージ
    tensors: list
        定義の順の, 範囲の中の乱数
    shared: bool = False
        引いた乱数を全ての件で使い回すか

    Returns
    ----------
    mixed: bool
        変わるか, 確かめられないなら True
    """
    seed, mixed = bundle.info["model"].get("seed"), True
    for made in (tensors, whole_made(bundle.spec, tensors)):
        try:
            value = formula_value(
                bundle.model(), made, len(made[0]),
                None if seed is None else make_generator(seed)
            )
            mixed = not bool(value.isfinite().all()) or (
                mixes_items(bundle, made, shared)
            )
        except Exception:
            # 種類や表の行を選ぶ番号は, 小数では計算できない
            continue
        break

    return mixed


def whole_made(spec: dict, tensors: list) -> list[torch.Tensor]:
    """
    範囲の中の乱数のうち, 番号かもしれない値を整数にする関数

    定義には学習で見た値が整数だけだったかが無いので, 範囲の両端で見分ける

    Parameters
    ----------
    spec: dict
        測ったデータを渡す式の定義
    tensors: list
        定義の順の, 範囲の中の乱数

    Returns
    ----------
    numbers: list[torch.Tensor]
        両端が整数の値を丸めたもの
    """
    numbers = [
        tensor.round() if tensor.is_floating_point() and all(
            float(item["seen"][key]).is_integer() for key in ("low", "high")
        ) else tensor
        for item, tensor in zip(spec["inputs"].values(), tensors)
    ]

    return numbers


def changes_together(
    bundle: "Bundle", tensors: list, count: int,
    given: Sequence[torch.Tensor] = (), shared: bool = False
) -> bool:
    """
    1 件ずつ計算した答えが, 一度に計算した答えと違うかを返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    tensors: list
        定義の順の, 何件かの入力
    count: int
        件数
    given: Sequence[torch.Tensor] = ()
        引く順に, 乱数の代わりに使う値
    shared: bool = False
        1 件ずつでも, 一度に計算したときの乱数を使うか

    Returns
    ----------
    changed: bool
        どれか 1 件でも違えば True

    Raises
    ----------
    ValueError
        1 件ごとの値を求める式でない場合
    """
    # 真偽値と整数の答えも, 小数にして比べる
    def value_of(rows: list, size: int) -> torch.Tensor:
        value = formula_value(model, rows, size, generator)
        return value if value.is_complex() else value.double()

    model, seed = bundle.model(), bundle.info["model"].get("seed")
    generator = None if seed is None else make_generator(seed)
    with Draws(given) as drawn:
        together = value_of(tensors, count)

    # 1 件ずつの計算でも, 一度に計算したときと同じ乱数を使う
    size = together.abs().nan_to_num(0.0, 0.0, 0.0).max()
    for index in range(count):
        picked = slice(index, index + 1)
        try:
            with Draws([value if shared else value[picked]
                        for value in drawn.values]) as single:
                alone = value_of([tensor[picked] for tensor in tensors], 1)
        except Exception:
            # 1 件だけでは計算できない
            return True
        if alone.shape != together[picked].shape:
            # 値の先頭の長さが, 渡した件数で変わらない
            raise ValueError(joined_text(bundle.spec))
        if single.limits != drawn.limits or shared and (
            [value.shape for value in single.values]
            != [value.shape for value in drawn.values]
        ):
            # 件数で範囲が変わる整数の乱数 (替えて比べると違いが見えない)
            return True
        if not torch.isclose(
            alone, together[picked], rtol=0.0, atol=CLOSE * float(size),
            equal_nan=True
        ).all():
            return True

    return False


def checked_points(bundle: "Bundle", seed: Optional[int]) -> int:
    """
    答えに効かない座標かを確かめるときに, 一度に計算する点の数を決める関数

    少ない点で 1 回計算し, 途中の値の大きさから決める

    Parameters
    ----------
    bundle: Bundle
        座標の式の推論パッケージ
    seed: Optional[int]
        乱数の種 (乱数を引かない式なら None)

    Returns
    ----------
    count: int
        点の数
    """
    with Largest() as largest:
        formula_value(
            bundle.model(), sample_points(bundle.spec, CHECKED_ITEMS, 0),
            CHECKED_ITEMS, None if seed is None else make_generator(seed)
        )
    fitting = CHECKED_VALUES * CHECKED_ITEMS // largest.size
    count = min(max(fitting, CHECKED_ITEMS), CHECKED_POINTS)

    return count


def settle_places(bundle: "Bundle") -> dict:
    """
    渡しても答えが変わらない座標を確かめ, その列を空にした inputs を返す関数

    効かないとした座標を替えて計算し直し, 変わった座標は求める座標に戻す

    Parameters
    ----------
    bundle: Bundle
        座標の式の推論パッケージ

    Returns
    ----------
    inputs: dict
        推論パッケージの inputs
    """
    model, items = bundle.model(), bundle.spec["inputs"]
    seed = bundle.info["model"].get("seed")
    count = checked_points(bundle, seed)
    points, others = (
        dict(zip(items, sample_points(bundle.spec, count, number)))
        for number in range(2)
    )
    lows = {name: torch.full_like(points[name], item["low"])
            for name, item in items.items()}

    def value_with(replaced: dict) -> torch.Tensor:
        """
        一部の座標を替えて, 式の値を計算する関数

        Parameters
        ----------
        replaced: dict
            座標の名前から, 替える値

        Returns
        ----------
        value: torch.Tensor
            式の値
        """
        value = formula_value(
            model, [*{**points, **replaced}.values()], count,
            None if seed is None else make_generator(seed)
        )

        return value.to(torch.complex128)

    def matters(names: list[str]) -> bool:
        """
        座標を替えると, 答えが 1 つでも変わるかを返す関数

        Parameters
        ----------
        names: list[str]
            替える座標の名前

        Returns
        ----------
        changed: bool
            変われば True
        """
        changed = any(
            not torch.isclose(
                value_with({name: given[name] for name in names}), before,
                rtol=0.0, atol=0.0, equal_nan=True
            ).all() for given in (lows, others)
        )

        return changed

    # 効かない座標は範囲の下の端にし, まとめて替えて変わるなら 1 つずつ調べる
    free, before = free_places(model, items), value_with({})
    rest = [name for name in items if name not in free]
    while rest and matters(rest):
        found = [name for name in rest if matters([name])] or rest
        rest = [name for name in rest if name not in found]
    inputs = {
        name: {**item, "columns": [] if name in rest else item["columns"]}
        for name, item in bundle.info["inputs"].items()
    }

    return inputs


def number_columns(bundle: "Bundle", outputs: np.ndarray) -> dict:
    """
    数の並びの答えを, 表の列にする関数

    配列のファイルを開かなくても, 答えを読めるようにする

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ
    outputs: np.ndarray
        (件数, 個数) の値

    Returns
    ----------
    columns: dict
        値の名前から, 件ごとの数
    """
    name, width = formula_name(bundle.spec), outputs.shape[1]
    if width > COLUMN_LIMIT:
        return {}
    columns = {
        name if width == 1 else f"{name} {place + 1}":
        [float(value) for value in outputs[:, place]]
        for place in range(width)
    }

    return columns


def whole_note(spec: dict) -> str:
    """
    一緒に計算する件で答えが変わることを伝える文を返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    note: str
        文
    """
    note = DRAWN_NOTE if is_draws(spec) else WHOLE_NOTE

    return note


def written_formula(spec: dict) -> str:
    """
    結果に出す, 使う人が書いた式を返す関数

    画面が式を書き換えて渡すことがあり, 前の式は定義の ui に残る

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    text: str
        書き換える前の式
    """
    hints = spec.get("ui")
    given = hints.get("formula") if isinstance(hints, dict) else None
    text = given if isinstance(given, str) and given else spec["formula"]

    return text


def value_axes(spec: dict) -> list[dict]:
    """
    1 件の答えが範囲全体の図になる式の, 図の軸を返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    axes: list[dict]
        答えの後ろの軸の順の name, low, high, count
    """
    hints = spec.get("ui")
    rows = hints.get("axes") if isinstance(hints, dict) else None
    if not isinstance(rows, list) or not rows or not all(
        isinstance(row, dict) and isinstance(row.get("name"), str) and all(
            isinstance(row.get(key), (int, float))
            for key in ("low", "high", "count")
        ) for row in rows
    ):
        return []
    shape = [*value_item(spec)[0]]
    axes = rows if shape[-len(rows):] == [
        row["count"] for row in rows
    ] else []

    return axes


def axes_sentence(spec: dict) -> str:
    """
    1 件の答えが範囲全体の図になる式の, 答えの形と図の軸を伝える文を返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    sentence: str
        文 (図にならなければ空)
    """
    axes = value_axes(spec)
    if not axes:
        return ""
    counts = [axis["count"] for axis in axes]
    width = math.prod(value_item(spec)[0]) // math.prod(counts)
    sizes = [*([width] if width > 1 else []), *counts]
    size = f"{sizes[0]} 個" if len(sizes) == 1 else (
        f"{' x '.join(map(str, sizes))} "
    )
    ways = {1: ["始めから終わりへ"], 2: ["上から下へ", "左から右へ"]}.get(
        len(axes), [f"{order + 1} つ目の軸で" for order in range(len(axes))]
    )
    parts = "、".join(
        f"{way} {axis['name']} が {axis['low']:g} から {axis['high']:g} まで"
        for way, axis in zip(ways, axes)
    )
    sentence = f"1 件の答えは {size}の値で、{parts}動きます。"

    return sentence


def value_notes(spec: dict) -> list[str]:
    """
    書いた式と, 計算する値の違いを伝える文を返す関数

    ML-Found が, 定義の ui に画面に出せる文で残す

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    notes: list[str]
        文
    """
    hints = spec.get("ui")
    rows = hints.get("notes") if isinstance(hints, dict) else None
    notes = [row for row in rows if isinstance(row, str) and row] if (
        isinstance(rows, list)
    ) else []

    return notes


def compared_truth(bundle: "Bundle") -> Optional[dict]:
    """
    式で求めた値を, 学習で正解とそのまま比べていれば, その記録を返す関数

    式の値は正解と同じとは限らないので, 差の相手が正解のときだけ比べる

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ

    Returns
    ----------
    truth: Optional[dict]
        定義の ui に ML-Found が残した truth の data と compared (表の列と
        比べていれば source と column も)
    """
    hints = bundle.spec.get("ui")
    truth = hints.get(COMPARED) if isinstance(hints, dict) else None
    if not isinstance(truth, dict) or bundle.dataset is None or (
        bundle.from_draws or bundle.from_points or bundle.from_takes
    ):
        return None
    if bundle.form in VALUE_FORMS and value_item(bundle.spec)[0] in ((), (1,)):
        column = value_column(bundle.dataset, truth.get("source"))
        truth = None if column is None else {**truth, "column": column}
        return truth
    if bundle.form != "array":
        return None
    side = (bundle.dataset.info.get("arrays") or {}).get("target") or {}
    steps = (bundle.dataset.recipe or {}).get("target_steps") or []
    same = tuple(side.get("shape") or ()) == value_item(bundle.spec)[0] and (
        all(step.get("op") in SAME_VALUE_STEPS for step in steps)
    )
    truth = truth if same else None

    return truth


def paired_truth(bundle: "Bundle") -> Optional[dict]:
    """
    式で求めた値を, 学習で件と組にした配列とそのまま比べていれば, その記録を返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ

    Returns
    ----------
    truth: Optional[dict]
        定義の ui に ML-Found が残した paired_truth の data, compared,
        source と, column
    """
    hints = bundle.spec.get("ui")
    truth = hints.get(PAIRED) if isinstance(hints, dict) else None
    if not isinstance(truth, dict) or bundle.dataset is None or (
        bundle.from_draws or bundle.from_points or bundle.from_takes
        or bundle.form not in PAIRED_FORMS
    ):
        return None
    held = next((
        item for item in (bundle.dataset.recipe or {}).get("materials") or []
        if item["kind"] == "array" and item["name"] == truth.get("source")
    ), None)
    if held is None or value_item(bundle.spec)[0] != (
        item_shape(bundle.dataset.info, held["name"])
    ) or any(step["op"] not in SAME_VALUE_STEPS
             for step in held.get("item_steps") or []):
        return None
    truth = {**truth, "column": held["column"]}

    return truth


def shape_hint(spec: dict) -> Optional[dict]:
    """
    1 件の答えから, 立体の STL か平面の形の DXF (図面) を作るときの書き方を返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    hint: Optional[dict]
        ML-Found が定義の ui に残した form, relation, cell (答えが座標の
        範囲全体の図なら, cell の代わりに axes)
    """
    hints = spec.get("ui")
    hint = hints.get("shape") if isinstance(hints, dict) else None
    if not isinstance(hint, dict):
        return None
    count = SHAPE_AXES.get(str(hint.get("form")))
    shape = [*value_item(spec)[0]]
    if count and len(shape) == count + 1 and shape[0] == 1:
        # チャンネルの軸
        shape = shape[1:]
    key = "axes" if "axes" in hint else "cell"
    placed = hint.get(key)
    if not isinstance(placed, list) or not len(placed) == count == len(shape):
        return None
    if hint.get("relation") not in RELATIONS or not all(
        is_span(part) if key == "axes" else is_number(part) and part > 0
        for part in placed
    ):
        return None
    hint = {name: hint[name] for name in ("form", "relation", key)}

    return hint


def is_number(value: Any) -> bool:
    """
    有限の実数かを返す関数

    Parameters
    ----------
    value: Any
        定義から読んだ値

    Returns
    ----------
    number: bool
        数なら True
    """
    number = isinstance(value, (int, float)) and math.isfinite(value)

    return number


def is_span(item: Any) -> bool:
    """
    形の軸にする座標の, 名前と範囲かを返す関数

    Parameters
    ----------
    item: Any
        定義から読んだ値. 例: {"name": "x", "low": -1, "high": 1}

    Returns
    ----------
    span: bool
        名前があり, 上の端が下の端より大きければ True
    """
    span = isinstance(item, dict) and isinstance(item.get("name"), str) and (
        is_number(item.get("low")) and is_number(item.get("high"))
        and item["low"] < item["high"]
    )

    return span


def formula_sentences(bundle: "Bundle") -> list[str]:
    """
    結果に添える, 答えの意味と読み方の文を返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ

    Returns
    ----------
    sentences: list[str]
        何を計算したか, 図の軸, 書いた式との違い, 答えが渡す件で変わるか,
        乱数の種, 前処理の後の値であること, 目標の写真に何を渡すか
    """
    spec, model = bundle.spec, bundle.info["model"]
    name, formula = formula_name(spec), written_formula(spec)
    sentences = [
        f"求めた値は「{name}」で、式は「{formula}」です。"
        if name not in (formula, spec["formula"]) else
        f"求めた値の式は「{formula}」です。"
    ]
    told = axes_sentence(spec)
    if told:
        sentences.append(told)
    sentences += value_notes(spec)
    drawn = is_draws(spec)
    whole = is_whole(model)
    if whole:
        sentences.append(whole_note(spec))
    if drawn:
        sentences.append(
            "データは使わず、乱数を引いて新しく作ります。乱数の種が同じなら、"
            "同じ答えになります。" + (
                "" if whole else
                "作る件数を増やしても、前の件の答えは変わりません。"
            )
        )
    elif model.get("seed") is not None:
        sentences.append(
            f"式の中の乱数の種は {model['seed']} です。同じデータを渡すと、"
            "同じ答えになります。"
        )
    steps = [step for step in item_steps(bundle.dataset)
             if step.get("op") in CHANGING_STEPS]
    made = drawn or bundle.from_beside and takes_rows(
        bundle.info["inputs"], bundle.dataset.info
    )
    if drawn:
        steps += [step for step in (bundle.dataset.recipe or {}).get(
            "steps"
        ) or [] if step["op"] in SCALING_STEPS]
    names = dict.fromkeys(
        STEP_NAMES.get(step["op"], step["op"]) for step in steps
    )
    if names and made:
        sentences.append(
            "学習に使ったデータの値は前処理 "
            f"({'、'.join(names)}) で変えたものです。学習に使ったデータと同じ"
            "ものを作る式では、答えも前処理の後の値になります。"
        )
    elif names:
        sentences.append(
            f"渡したデータの値は前処理 ({'、'.join(names)}) で変えてから式に"
            "入れています。渡したデータと同じものを求める式では、答えも前処理の"
            "後の値になります。"
        )

    if bundle.from_tables:
        sentences.append(table_sentence(bundle))
    if bundle.from_columns:
        sentences += [text for text in [
            rows_sentence(bundle), scaling_sentence(bundle.dataset)
        ] if text]

    # 目標の写真は今の写真とは別に撮って渡す
    if bundle.from_beside:
        sentences += [text for text in (
            goal_words(bundle, str(item.get("column")))
            for item in needed_materials(bundle)
        ) if text]

    # 数の正解の単位を変えた手順 (クラスの名前には単位が無い)
    info, recipe = bundle.dataset.info, bundle.dataset.recipe or {}
    target = info.get("target")
    changed = dict.fromkeys(
        STEP_NAMES.get(step["op"], step["op"])
        for step, _ in target_steps(recipe, str(target))
        if step["op"] not in SAME_UNIT_STEPS
    ) if target and info.get("task") != "classification" else {}
    if changed:
        sentences.append(
            f"学習に使った正解の値は前処理 ({'、'.join(changed)}) で変えた"
            "ものです。正解と同じものを求める式では、答えも前処理の後の値に"
            "なります。"
        )

    return sentences


def formula_of_bundle(bundle: "Bundle") -> dict:
    """
    画面が使う, 式の説明を返す関数

    Parameters
    ----------
    bundle: Bundle
        式の推論パッケージ

    Returns
    ----------
    formula: dict
        - name, formula: 求める値の名前と, 使う人が書いた式
        - whole: 渡した件を一度に計算するか
        - seed: 乱数の種 (引かない式なら None)
        - sentences: 結果に添える文

        式の種類に当てはまるときだけ, 次も入る.

        - axes: value_axes の図の軸
        - shape: shape_hint の書き方
        - points: points_of の座標の説明
        - tables: told_tables の表の説明
        - takes, sample: takes_of か files_of の説明
        - truth, paired_truth: compared_truth と paired_truth の記録
    """
    model, axes = bundle.info["model"], value_axes(bundle.spec)
    shape, truth = shape_hint(bundle.spec), compared_truth(bundle)
    paired = paired_truth(bundle)
    formula = {
        "name": formula_name(bundle.spec),
        "formula": written_formula(bundle.spec),
        "whole": is_whole(model), "seed": model.get("seed"),
        "sentences": formula_sentences(bundle),
        **({"axes": axes} if axes else {}),
        **({"shape": shape} if shape else {}),
        **({"points": points_of(bundle)} if bundle.from_points else {}),
        **(takes_of(bundle) if bundle.from_takes else {}),
        **({TABLES: told_tables(bundle)} if bundle.from_tables else {}),
        **({TAKES: files_of(bundle)} if filed_inputs(bundle.spec) else {}),
        **({COMPARED: truth} if truth is not None else {}),
        **({PAIRED: paired} if paired is not None else {}),
    }

    return formula
