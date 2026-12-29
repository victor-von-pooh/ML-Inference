"""
写真や音などのファイルと, 一緒に置いた表 (metadata.csv) の列のうち, 式が使うものだけ
を渡す推論パッケージ

学習に使ったデータには, 式に渡さないものもある (loss だけで使う深度の写真, ほかの式だ
けが使う列など). 新しいデータには, 式が使うものだけがあればよい. 表の列だけを使う式 (撮
った角度や, 写真を説明する文から写真を作るモデルなど) は, ファイルが無くても, 表だけで計
算できる
"""
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch
from ml_eda import Data, Dataset, load_data

from ml_inference.dropped import listed
from ml_inference.formula_columns import (
    NEIGHBOR_STEP, TABLE_KINDS, column_inputs, is_beside, is_filed,
    known_columns, place_columns, source_columns, used_columns, used_neighbors
)
from ml_inference.formula_points import COLUMN
from ml_inference.formula_rows import NearRows
from ml_inference.learned import (
    DIGEST_BYTES, LEARNED_FILE, LEARNED_SPLITS, item_digest, learned_splits,
    read_learned
)
from ml_inference.sentences import inner

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# ファイルごとの数を書いて, フォルダの直下に置く表
BESIDE_TABLE = "metadata.csv"

# 組にするファイルの置き方を選ぶ, 読み込みの設定
FOLDERS_OPTION = "folders"

# 指紋が, 式の使う値だけで取ったものであることを表す印
USED_KEY = "used_only"

# 1 件の中身の呼び方
KIND_WORDS = {"image": "画像", "audio": "音声", "array": "配列",
              "text": "文", "pointcloud": "点の集まり"}


def beside_inputs(spec: dict, dataset: Dataset) -> dict[str, dict]:
    """
    式の入力のうち, 一緒に置いた表の列を受け取るものの, 列を決める関数

    Parameters
    ----------
    spec: dict
        式の定義. 列を受け取る入力の source は, 表の材料の名前か, その後に「.」と
        列の名前を続けたもの (columns.角度) か, その並び. 表に文の列を足したデー
        タセットでは, 列の名前だけ
    dataset: Dataset
        データセット

    Returns
    ----------
    inputs: dict[str, dict]
        入力の名前から, source (column) と columns (列の名前の並び). 列を受け取る
        入力が無ければ空

    Raises
    ----------
    ValueError
        データセットに無い列を使う場合, 正解の列を使う場合, 1 件の数と列の数が合わ
        ない入力がある場合
    """
    if not is_beside(dataset.info):
        return {}
    tables = [item["name"] for item in dataset.info["materials"]
              if item["kind"] in TABLE_KINDS]
    texts = [item["name"] for item in dataset.info["materials"]
             if item["kind"] == "text"]
    sources: dict[str, Any] = {}
    for name, item in spec["inputs"].items():
        written = [*map(str, listed(item.get("source")))]
        if not is_filed(dataset.info) and not set(written) & {*texts}:
            sources[name] = written
            continue
        for table in tables:
            head = f"{table}."
            if written == [table]:
                sources[name] = dataset.features
            elif written and all(one.startswith(head) for one in written):
                sources[name] = [one.removeprefix(head) for one in written]
    inputs = column_inputs({**spec, "inputs": {
        name: {**spec["inputs"][name], "source": source}
        for name, source in sources.items()
    }}, dataset)

    return inputs


def is_all_columns(inputs: dict) -> bool:
    """
    式が, 表の列だけを受け取るかを返す関数

    Parameters
    ----------
    inputs: dict
        推論パッケージの inputs

    Returns
    ----------
    columns: bool
        入力が 1 つ以上あり, どれも表の列なら True
    """
    columns = bool(inputs) and all(
        item.get("source") == COLUMN for item in inputs.values()
    )

    return columns


def takes_rows(inputs: dict, info: dict) -> bool:
    """
    式が, 表の数の列と文の列だけを受け取るかを返す関数

    Parameters
    ----------
    inputs: dict
        推論パッケージの inputs
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    rows: bool
        入力が 1 つ以上あり, どれも表の列か, 表の列の文なら True (1 件が 1 つの
        文のファイルの中身は, 列ではない)
    """
    texts = {item["name"] for item in (info.get("materials") or [])[1:]
             if item["kind"] == "text"}
    rows = bool(inputs) and all(
        item.get("source") == COLUMN or item.get("material") in texts
        for item in inputs.values()
    )

    return rows


def column_key(name: str) -> str:
    """
    表の列を受け取る入力の値を, 出どころごとの配列に入れるときの鍵を返す関数

    式の中の名前は使う人が付けるので, items のような, ほかの出どころの鍵と重なるこ
    とがある

    Parameters
    ----------
    name: str
        入力の名前

    Returns
    ----------
    key: str
        鍵 (「.」は, 式の名前にも材料の名前にも使えない)
    """
    key = f"{COLUMN}.{name}"

    return key


def column_tensors(
    bundle: "Bundle", values: dict[str, np.ndarray]
) -> list[torch.Tensor]:
    """
    表の列だけに値を入れた, 式の入力を返す関数

    番号の列を確かめる所のように, 表の列だけから決まる値を計算するときに使う. 写真
    などは, 学習の全ての件を読むと場所を取るので, 値を並べない 0 を入れる

    Parameters
    ----------
    bundle: Bundle
        表の列を使う式の推論パッケージ
    values: dict[str, np.ndarray]
        表の列を受け取る入力の名前から, 件ごとの値

    Returns
    ----------
    tensors: list[torch.Tensor]
        定義の順の入力
    """
    count = len(next(iter(values.values())))
    tensors = [
        torch.from_numpy(np.array(values[name])) if name in values
        else torch.zeros(
            (), dtype=getattr(torch, str(item.get("dtype", "float32")))
        ).expand(count, *item["shape"][1:])
        for name, item in bundle.spec["inputs"].items()
    ]

    return tensors


def needed_columns(bundle: "Bundle") -> list[str]:
    """
    式が使う列を作るのに, 新しい表に要る列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        表の列を使う式の推論パッケージ

    Returns
    ----------
    names: list[str]
        元の表の列の名前 (前後の行の値を並べる式では, 続いた行かを見分ける列も. 行
        がどの件かの列は, 渡す人が書くものではないので除く)
    """
    dataset, places = bundle.dataset, place_columns(bundle)
    known = known_columns(dataset) - {*places.values()}
    steps = dataset.recipe.get("steps") or []
    names = source_columns(steps, used_columns(bundle))
    if places:
        names += [
            name for step in used_neighbors(steps, names, set())[0]
            if step["op"] == NEIGHBOR_STEP
            for name in (*listed(step.get("by")), *listed(step.get("time")))
        ]
    names = [name for name in dict.fromkeys(names) if name in known]

    return names


def needed_materials(bundle: "Bundle") -> list[dict]:
    """
    式が使う材料だけの説明を返す関数

    Parameters
    ----------
    bundle: Bundle
        is_beside のデータセットの, 式の推論パッケージ

    Returns
    ----------
    materials: list[dict]
        データセットの説明の materials のうち, 新しいデータに要るもの (表の材料は,
        要る列だけ)
    """
    inputs = [*bundle.info["inputs"].values()]
    main, *added = bundle.dataset.info["materials"]
    names = {item.get("material", main["name"]) for item in inputs
             if item["source"] != COLUMN}
    columns = needed_columns(bundle)
    materials = [
        {**item, "columns": columns} if item["kind"] in TABLE_KINDS
        else dict(item) for item in (main, *added)
        if (columns if item["kind"] in TABLE_KINDS else item["name"] in names)
    ]

    return materials


def given_columns(bundle: "Bundle") -> list[str]:
    """
    新しいデータに要る, 数の列と文の列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        is_beside のデータセットの, 式の推論パッケージ

    Returns
    ----------
    names: list[str]
        元の表の列の名前 (文の列は, 表だけを渡す式のときだけ入れる. ファイルも渡す
        式では, needed_materials が材料として返す)
    """
    texts = [item["column"] for item in bundle.added_materials.values()
             if bundle.kind in TABLE_KINDS and item["kind"] == "text"]
    names = [*dict.fromkeys([*needed_columns(bundle), *texts])]

    return names


def near_sources(
    bundle: "Bundle", sources: dict, numbers: dict[str, np.ndarray]
) -> dict:
    """
    出どころごとの配列を, 前後の行の値を並べた, 入力ごとの配列に替える関数

    Parameters
    ----------
    bundle: Bundle
        from_near の推論パッケージ
    sources: dict
        出どころごとの, 全ての行の配列 (読めた件が無い出どころは無い)
    numbers: dict[str, np.ndarray]
        写真などの前後の行の値を並べる入力の名前から, 並べる行の番号

    Returns
    ----------
    result: dict
        式が使うものだけを, 入力の順に並べた配列
    """
    result = {}
    for name, item in bundle.input_plan().items():
        place = column_key(name) if item["source"] == COLUMN else (
            item.get("material") or item["source"]
        )
        if place not in sources:
            continue
        if name in numbers:
            result[column_key(name)] = NearRows(sources[place], numbers[name])
        else:
            result[place] = sources[place]

    return result


def near_failed(
    bundle: "Bundle", numbers: dict[str, np.ndarray],
    failed: dict[str, list[str]]
) -> dict[str, list[str]]:
    """
    前後の行の値を並べる入力ごとに, 元の値を読めなかった理由を返す関数

    Parameters
    ----------
    bundle: Bundle
        from_near の推論パッケージ
    numbers: dict[str, np.ndarray]
        写真などの前後の行の値を並べる入力の名前から, 並べる行の番号
    failed: dict[str, list[str]]
        出どころの名前から, 行ごとの読めなかった理由

    Returns
    ----------
    reasons: dict[str, list[str]]
        入力の名前から, 行ごとの理由 (読めた行は空の文字)
    """
    plan = bundle.input_plan()
    reasons = {
        name: failed[plan[name].get("material") or plan[name]["source"]]
        for name in numbers
    }

    return reasons


def table_place(path: Path) -> Path:
    """
    表の列だけを使う式に渡す, 表のファイルの場所を返す関数

    Parameters
    ----------
    path: Path
        表のファイルか, 学習のときと同じように, 直下に metadata.csv を置いたフォルダ

    Returns
    ----------
    table: Path
        表のファイル

    Raises
    ----------
    ValueError
        表の無いフォルダの場合
    """
    table = path / BESIDE_TABLE if path.is_dir() else path
    if not table.is_file():
        raise ValueError(
            f"{path.name} は、表 {BESIDE_TABLE} の無いフォルダです。この式は表の"
            "列だけから計算するので、表のファイルを選んでください。"
        )

    return table


def read_columns(path: Path, options: Optional[dict]) -> Data:
    """
    表の列だけを使う式に渡す表を読む関数

    Parameters
    ----------
    path: Path
        table_place に渡す場所
    options: Optional[dict]
        読み込みの設定 (学習に使ったファイルの読み込みの設定は, 表には使えない)

    Returns
    ----------
    data: Data
        読んだ表

    Raises
    ----------
    ValueError
        表の無いフォルダの場合と, 表を読めない場合
    """
    path = table_place(path)
    try:
        data = load_data(path, **(options or {}))
    except Exception as error:
        raise ValueError(f"{path.name} を読めません ({inner(error)})。") from error
    if data.kind not in TABLE_KINDS:
        raise ValueError(
            f"{path.name} は表のファイルではありません。この式は表の列だけから計"
            "算するので、CSV などの表のファイルを選んでください。"
        )

    return data


def alone_options(bundle: "Bundle", options: dict) -> dict:
    """
    組にしたものを使わない式に, 写真などだけのフォルダを渡したときの, 読み込みの設定
    を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    options: dict
        学習のときの読み込みの設定

    Returns
    ----------
    alone: dict
        組にする置き方を外した設定 (外すものが無いか, 式が組にしたものを使うなら空)
    """
    if not options.get(FOLDERS_OPTION) or not bundle.from_beside or (
        bundle.added_materials
    ):
        return {}
    alone = {**options, FOLDERS_OPTION: None}

    return alone


def reads_other_pairs(bundle: "Bundle", data: Data) -> bool:
    """
    学習のときの組とは違うファイルを, 組にして読んだかを返す関数

    写真のフォルダが 1 つだけだと, 読み込みは, フォルダの中のファイルどうしを 1 件の
    組とみなす. そのままでは, ほとんどの写真が 1 件として計算されない

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        組にする設定で読んだデータ

    Returns
    ----------
    other: bool
        組にしたファイルがあり, 学習のときと同じ名前のものが 1 つも無ければ True
    """
    trained, read = ({
        item["column"] for item in (source or {}).get("paired_files") or []
    } for source in (bundle.dataset.info.get("source"), data.source))
    other = bool(read) and not read & trained

    return other


def require_columns(bundle: "Bundle", data: Data) -> None:
    """
    渡したファイルに, 式で使う表の列が添えてあるかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        ファイルと表の列の両方を使う式の推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        列が無い場合 (表が無いか, 列が足りないかを分けて伝える)
    """
    given = {str(name) for name in data.frame.columns}
    lost = [name for name in needed_columns(bundle) if name not in given]
    if not lost:
        return
    shown = "、".join(lost)
    record = data.source.get("metadata") or {}
    if record.get("columns"):
        raise ValueError(
            f"フォルダの表 {BESIDE_TABLE} に、式で使う列 {shown} がありません。今"
            f"の列は {'、'.join(map(str, record['columns']))} です。"
        )
    kind = str(bundle.dataset.info["kind"])
    raise ValueError(
        f"この式は、{KIND_WORDS.get(kind, 'ファイル')}のほかに、表の列 {shown} "
        f"も使います。渡すファイルをフォルダに入れ、その直下に表 {BESIDE_TABLE} "
        f"を置いてください。列 file_name にファイルの場所、{shown} の列に値を書き"
        "ます。"
    )


def write_used_learned(
    directory: Path, splits: dict[str, dict]
) -> None:
    """
    学習に使った件の指紋を, 式が使う値だけで取り直して書く関数

    Parameters
    ----------
    directory: Path
        推論パッケージの dataset のディレクトリ
    splits: dict[str, dict]
        分割の名前から, 出どころごとの配列 (split_sources の値)

    Returns
    ----------
    None
    """
    arrays = {
        name: np.array(sorted(
            {item_digest(row) for row in zip(*sources.values())}
        ), dtype=f"S{DIGEST_BYTES}")
        for name, sources in splits.items() if name in LEARNED_SPLITS
    }
    if arrays:
        np.savez(directory / LEARNED_FILE, **arrays, **{USED_KEY: True})


def used_learned(
    bundle: "Bundle", sources: dict, reasons: list[str]
) -> Optional[list[str]]:
    """
    渡した件ごとに, 学習に使った分割の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        is_beside のデータセットの, 式の推論パッケージ
    sources: dict
        出どころごとの配列
    reasons: list[str]
        行ごとの計算できない理由 (計算できる行は空の文字)

    Returns
    ----------
    learned: Optional[list[str]]
        行ごとの分割の名前 (使っていない件は空の文字. 比べる記録が無ければ None)
    """
    known = read_learned(bundle.dataset.path)
    if known is None:
        return None
    with np.load(bundle.dataset.path / LEARNED_FILE) as stored:
        used_only = USED_KEY in stored.files
    if not used_only and len(needed_materials(bundle)) < len(
        bundle.dataset.info["materials"]
    ):
        # 式が使わないものも混ぜた指紋では, 学習に使った件も一致しない. 使っていな
        # い件と取り違えないように, 比べない
        return None
    learned = learned_splits(known, [*zip(*sources.values())], reasons)

    return learned
