"""
写真や音などのファイルと, 一緒に置いた表 (metadata.csv) の列のうち, 式が使うものだけ
を渡す推論パッケージ

学習に使ったデータには, 式に渡さないものもある (loss だけで使う深度の写真, ほかの式だ
けが使う列など). 新しいデータには, 式が使うものだけがあればよい. 表の列だけを使う式 (撮
った角度や, 写真を説明する文から写真を作るモデルなど) は, ファイルが無くても, 表だけで計
算できる
"""
import re
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Callable, Optional
from unicodedata import normalize

import numpy as np
import pandas as pd
import torch
from ml_eda import Data, Dataset, load_data

from ml_inference.dropped import listed
from ml_inference.formula_columns import (
    NEIGHBOR_STEP, TABLE_KINDS, column_inputs, is_beside, is_filed,
    known_columns, place_columns, source_columns, used_columns, used_neighbors
)
from ml_inference.formula_points import COLUMN
from ml_inference.formula_rows import NearRows
from ml_inference.hdf5_place import opened_place
from ml_inference.learned import (
    DIGEST_BYTES, LEARNED_FILE, LEARNED_SPLITS, item_digest, learned_splits,
    read_learned
)
from ml_inference.sentences import inner
from ml_inference.value_files import read_value_files

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# ファイルごとの数を書いて, フォルダの直下に置く表
BESIDE_TABLE = "metadata.csv"

# 組にするファイルの置き方を選ぶ, 読み込みの設定
FOLDERS_OPTION = "folders"

# 名前で組にしたときの, 名前の違う所. フォルダの名前, ファイルの名前の番号のほかの部
# 分, 件ごとのフォルダの中のファイルの名前, 拡張子 (画像と音声など, 種類の違う組)
NAMED_LAYOUTS = ("folder", "name", "inside", "beside")

# 指紋が, 式の使う値だけで取ったものであることを表す印
USED_KEY = "used_only"

# 1 件の中身の呼び方
KIND_WORDS = {"image": "画像", "audio": "音声", "array": "配列",
              "text": "文", "pointcloud": "点群"}

# 種類の違う組を作れる種類から, フォルダを読む読み込みの名前と, 例に書く拡張子
FOLDER_LOADERS = {"image": "image_folder", "audio": "audio_folder",
                  "pointcloud": "pointcloud"}
TAILS = {"image": ".png", "audio": ".wav", "pointcloud": ".ply"}


def beside_inputs(spec: dict, dataset: Dataset) -> dict[str, dict]:
    """
    式の入力のうち, 一緒に置いた表の列を受け取るものの, 列を決める関数

    Parameters
    ----------
    spec: dict
        式の定義. 列を受け取る入力の source は, 表の入力データの名前か, その後に「.」と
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
        鍵 (「.」は, 式の名前にも入力データの名前にも使えない)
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
    式が使う入力データだけの説明を返す関数

    Parameters
    ----------
    bundle: Bundle
        is_beside のデータセットの, 式の推論パッケージ

    Returns
    ----------
    materials: list[dict]
        データセットの説明の materials のうち, 新しいデータに要るもの (表の入力データは,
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
        式では, needed_materials が入力データとして返す)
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


def is_value_place(path: Path) -> bool:
    """
    表のファイルでなく, 1 件に 1 つの値の配列を読む場所かを返す関数

    Parameters
    ----------
    path: Path
        表の列だけを使う式に渡された場所

    Returns
    ----------
    valued: bool
        .npz か .npy か HDF5 のファイルか, 直下に metadata.csv の無いフォルダなら
        True
    """
    path = opened_place(path)
    valued = path.suffix.lower() in (".npy", ".npz") if path.is_file() else (
        path.is_dir() and not (path / BESIDE_TABLE).is_file()
    )

    return valued


def read_columns(
    bundle: "Bundle", path: Path, options: Optional[dict]
) -> Data:
    """
    表の列だけを使う式に渡す表を読む関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    path: Path
        table_place に渡す場所か, 1 件に 1 つの値の .npy か .npz か HDF5 の場所
    options: Optional[dict]
        読み込みの設定 (学習に使ったファイルの読み込みの設定は, 表には使えない)

    Returns
    ----------
    data: Data
        読んだ表

    Raises
    ----------
    ValueError
        表も値の配列も無いフォルダの場合と, 表か配列を読めない場合
    """
    path = opened_place(path)
    frame = read_value_files(
        path, bundle.dataset.info, given_columns(bundle)
    ) if is_value_place(path) else None
    if frame is not None:
        data = Data(kind="table", frame=frame, source={"path": str(path)})
        return data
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


def used_partners(bundle: "Bundle") -> list[dict]:
    """
    式が, 件のファイルを使わず, 組にした相手のファイルだけを使うときの, 相手の入力データを
    返す関数

    2 台のカメラの写真の組で学習し, 片方の写真だけを重ね直す式などで, 新しいデータに
    は相手のファイルだけがあればよい

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    partners: list[dict]
        データセットの説明の入力データ (name, kind, column). ほかの式なら空
    """
    if not bundle.from_beside or not is_filed(bundle.dataset.info):
        return []
    main = bundle.dataset.info["materials"][0]["name"]
    files = [item for item in needed_materials(bundle)
             if item["kind"] not in (*TABLE_KINDS, "text")]
    partners = [] if main in {item["name"] for item in files} else files

    return partners


def alone_options(bundle: "Bundle", options: dict) -> dict:
    """
    組の片方だけを使う式に, その側のファイルだけを渡したときの, 読み込みの設定を返す
    関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    options: dict
        学習のときの読み込みの設定

    Returns
    ----------
    alone: dict
        組にする置き方を外した設定 (件のファイルだけを使う式で, 外すものが無いか, 式
        が組の両方を使うなら空)
    """
    if len(used_partners(bundle)) != 1 and (
        not options.get(FOLDERS_OPTION) or not bundle.from_beside
        or bundle.added_materials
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


def reads_partner_first(bundle: "Bundle") -> bool:
    """
    組のままのフォルダでも, 相手のファイルを件として読む式かを返す関数

    相手だけを使う式の結果に件のファイルの名前が付くと, 使っていないファイルの答えに見
    える. 表の列も使う式は, 列の値が件のファイルの行にあるので, 組のまま読む

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    first: bool
        名前で組にしたデータで学習し, 相手 1 つだけを使う (表の列は使わない) なら
        True
    """
    first = len(used_partners(bundle)) == 1 and bool(
        named_pairs(bundle)
    ) and not needed_columns(bundle)

    return first


def partner_loader(bundle: "Bundle") -> Optional[str]:
    """
    相手だけを使う式で, 相手のファイルを件として読む読み込みの名前を返す関数

    写真と音声の組で学習し, 音声だけを使う式では, 組のままのフォルダを学習のときと同じ
    写真の読み込みで読むと, 使わない写真が件になる

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    loader: Optional[str]
        読み込みの名前 (相手 1 つだけを使う式でないか, 件と同じ種類なら None)
    """
    kinds = [item["kind"] for item in used_partners(bundle)]
    loader = FOLDER_LOADERS.get(kinds[0]) if len(kinds) == 1 and (
        kinds[0] != bundle.dataset.info["kind"]
    ) else None

    return loader


def pair_kind(
    bundle: "Bundle", options: dict, loader: Optional[str]
) -> dict[str, str]:
    """
    組にして読むとき, 相手を学習のときと同じ種類にする設定を返す関数

    写真, 深度, 音声を一緒に置いたフォルダでは, 読み込みが写真と深度を組にする. 写真と
    音声の組で学習した式には, 音声を相手として読む. 表に書いた音声の場所が違うときに,
    写真どうしを組にすることも無くなる

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    options: dict
        読み込みの設定
    loader: Optional[str]
        読み込みの名前

    Returns
    ----------
    given: dict[str, str]
        足す設定 (組にして読まないか, 相手の種類が 1 つに決まらなければ空)
    """
    kinds = {item["kind"] for item in (
        *named_pairs(bundle), *crossed_pairs(bundle)
    )}
    given = {"partner_kind": kinds.pop()} if len(kinds) == 1 and (
        options.get(FOLDERS_OPTION) and loader in FOLDER_LOADERS.values()
    ) else {}

    return given


def with_pair_cells(bundle: "Bundle", data: Data, pairs: Data) -> Data:
    """
    件のファイルの行に書いた表の値を, 同じ組の相手の件に移して返す関数

    表には件のファイルの場所だけが書いてあるので, 相手のファイルを件として読むと, 天気
    などの列が欠損になる

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ (reads_partner_first が True のもの)
    data: Data
        相手のファイルを件として読んだデータ
    pairs: Data
        同じ場所を組のまま読んだデータ

    Returns
    ----------
    filled: Data
        欠損を埋めたデータ (組の無い件は欠損のまま)
    """
    [partner] = used_partners(bundle)
    column, frame = partner["column"], data.frame.copy()
    if column not in pairs.frame.columns:
        return data
    rows = pairs.frame.dropna(subset=[column]).drop_duplicates(
        column
    ).set_index(column)
    names = (pairs.source.get("metadata") or {}).get("columns") or []
    for name in names:
        if name in frame.columns and name in rows.columns:
            frame[name] = frame[name].where(
                frame[name].notna(), frame["path"].map(rows[name])
            )
    filled = replace(data, frame=frame)

    return filled


def named_pairs(bundle: "Bundle") -> list[dict]:
    """
    学習のときに, 名前で組にしたファイルの記録を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    records: list[dict]
        組の相手ごとの記録 (column, layout, main (1 つ目の側の名前), place (相手の名
        前) など. 名前で組にしていなければ空)
    """
    source = bundle.dataset.info.get("source") or {}
    records = [item for item in source.get("paired_files") or []
               if item["layout"] in NAMED_LAYOUTS]

    return records


def crossed_pairs(bundle: "Bundle") -> list[dict]:
    """
    学習のときの組のうち, 画像と音声のように, 件と種類の違う相手の記録を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    records: list[dict]
        組の相手ごとの記録 (named_pairs の記録に main_kind (件の種類) を足したもの. 表
        の列に場所を書いた相手 (layout が table) も含む)
    """
    source = bundle.dataset.info.get("source") or {}
    records = [item for item in source.get("paired_files") or []
               if "main_kind" in item]

    return records


def pair_advice(bundle: "Bundle", column: Optional[str] = None) -> str:
    """
    2 つ以上のファイルを組にして使う推論パッケージの, 要るものと置き方の文を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    column: Optional[str] = None
        渡したデータに無かった, 組の相手の列 (省略すると, 組を 1 つも作れなかった)

    Returns
    ----------
    advice: str
        画面に出す文 (名前で組にしたデータでないか, 使うのが片方だけなら空)
    """
    # 表の列に場所を書いた組でも, 種類の違う相手なら, 列に何を書くかを伝える
    records = named_pairs(bundle) or crossed_pairs(bundle)
    used = {item["column"] for item in bundle.added_materials.values()}
    columns = {item["column"] for item in records}
    if not records or column is not None and column not in columns:
        return ""
    needs = [(item["place"], item["kind"]) for item in records
             if item["column"] in used]
    if any(item["source"] == "items" and item.get("material") is None
           for item in bundle.input_plan().values()):
        first = records[0]
        needs.insert(0, (first["main"], first.get("main_kind", first["kind"])))
    if len(needs) < 2:
        return ""
    if len({kind for _, kind in needs}) > 1:
        return mixed_advice(records[0]["layout"], needs)
    names = [name for name, _ in needs]
    word = KIND_WORDS.get(records[0]["kind"], "ファイル")
    sides = "と".join(f"「{name}」" for name in names)
    way = {
        "folder": f"フォルダ{sides}を作り、組にする{word}を同じ名前で入れて、"
                  f"{len(names)} つのフォルダを入れたフォルダを渡してください。",
        "name": f"{sides}の付いた名前にし、組にする{word}の番号をそろえて ("
                f"{'、'.join(f'001_{name}' for name in names)} など)、1 つのフ"
                "ォルダに入れて渡してください。",
        "inside": f"件ごとのフォルダに、{sides}という名前の{word}を入れて、それらの"
                  "フォルダを入れたフォルダを渡してください。",
    }[records[0]["layout"]]
    advice = f"この推論パッケージは、{sides}の{word}を組にして使います。{way}"

    return advice


def mixed_advice(layout: str, needs: list[tuple[str, str]]) -> str:
    """
    画像と音声のように種類の違うファイルを組にして使う推論パッケージの, 要るものと置き
    方の文を返す関数

    Parameters
    ----------
    layout: str
        学習のときの, 名前の違う所 (NAMED_LAYOUTS のどれか. 相手の場所を書いた表の列
        なら table)
    needs: list[tuple[str, str]]
        使う側ごとの, 名前と種類 (件の側が先)

    Returns
    ----------
    advice: str
        画面に出す文
    """
    named = layout not in ("beside", "table")
    parts = [(f"「{name}」", KIND_WORDS[kind], TAILS[kind])
             for name, kind in needs]
    both = "と".join(
        f"{name}の{word}" if named else word for name, word, _ in parts
    )
    twins = "と ".join(f"001{tail} " for *_, tail in parts) + "など"
    way = {
        "folder": "フォルダ" + "、".join(
            f"{name}に{word}" for name, word, _ in parts
        ) + f"を入れ、組にするファイルを同じ名前にそろえて ({twins})、{len(parts)} "
            "つのフォルダを入れたフォルダを渡してください。",
        "name": "と".join(name for name, *_ in parts) + (
            "の付いた名前にし、組にするファイルの番号をそろえて ("
        ) + "、".join(f"001_{name}{TAILS[kind]}" for name, kind in needs) + (
            " など)、1 つのフォルダに入れて渡してください。"
        ),
        "inside": "件ごとのフォルダに、" + "と".join(
            f"{name}という名前の{word}" for name, word, _ in parts
        ) + "を入れて、それらのフォルダを入れたフォルダを渡してください。",
        "beside": f"組にする{both}を同じ名前にして ({twins})、1 つのフォルダに入れて"
                  "渡してください。",
        "table": f"{both}を入れたフォルダの直下に表 {BESIDE_TABLE} を置き、列 "
                 f"file_name に{parts[0][1]}の場所を、" + "、".join(
                     f"列{name}に組になる{word}の場所"
                     for name, word, _ in parts[1:]
                 ) + "を書いて、そのフォルダを渡してください。"
    }[layout]
    advice = f"この推論パッケージは、{both}を組にして使います。{way}"

    return advice


def check_kind(bundle: "Bundle", data: Data) -> None:
    """
    画像を使う推論パッケージに音声や点群を渡したときなどに, 要る種類を伝えて止める関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        渡したファイルの種類 (画像, 音声, 点群) が, 使うものと食い違う場合
    """
    partners = used_partners(bundle)
    wanted = {item["kind"] for item in partners} or {bundle.kind}
    held = {item["column"] for item in partners} & {*data.frame.columns}
    if held or data.kind in wanted or len(wanted) > 1 or (
        not {data.kind, *wanted} <= {*FOLDER_LOADERS}
    ):
        return
    used, given = KIND_WORDS[wanted.pop()], KIND_WORDS[data.kind]
    message = ("" if partners else pair_advice(bundle)) or (
        f"この推論パッケージが使うのは{used}です。渡したファイルは{given}です。"
        f"{used}を渡してください。"
    )
    raise ValueError(message)


def goal_words(bundle: "Bundle", column: str) -> str:
    """
    目標の写真の列に, 何の写真を渡すかを伝える文を返す関数

    実演の記録から学んだモデルの目標の写真は, 1 回の実演の最後の写真. 使うときは今
    の写真とは別に撮って渡すが, 列の名前だけでは何の写真かが分からない

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    column: str
        推論するデータに要る列の名前

    Returns
    ----------
    words: str
        ロボットが目標の動作を終えた姿の写真を渡すことと, 学習で使った写真の文
        (目標の写真の列でなければ空)
    """
    source = bundle.dataset.info.get("source") or {}
    goals = (source.get("demonstrations") or {}).get("goals") or {}
    words = (
        f"「{column}」には、ロボットが目標の動作を終えた姿の写真を渡してください。"
        f"学習では、1 回の実演の最後の「{goals[column]}」の写真を使いました。"
    ) if column in goals else ""

    return words


def side_names(place: str, root: str, layout: str) -> list[str]:
    """
    ファイルが組のどちらの側かを見分ける名前を返す関数

    Parameters
    ----------
    place: str
        渡したフォルダからの, ファイルの場所
    root: str
        渡したフォルダの名前
    layout: str
        学習のときの, 名前の違う所 (NAMED_LAYOUTS のどれか)

    Returns
    ----------
    names: list[str]
        名前 (先に書いたものほど確か. 名前で組にしていなければ空)
    """
    path = PurePosixPath(place)
    words = [word.strip("_-. ") for word in re.split(r"[0-9]+", path.stem)]
    names = {
        "folder": [*path.parent.parts[::-1], root],
        "name": ["_".join(filter(None, words))],
        "inside": [path.stem],
    }.get(layout, [])

    return names


def partner_data(bundle: "Bundle", data: Data) -> Data:
    """
    相手のファイルだけを渡されたデータを, 相手の列を持つ形にして返す関数

    渡したフォルダに, 学習のときの組の両方の名前があれば, 相手の側だけを残す. 使わない
    側の写真で計算すると, 止まらずに違う答えになる

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    given: Data
        列を足したデータ (相手だけを使う式でないか, 列がもうあれば, 渡したまま)

    Raises
    ----------
    ValueError
        渡したファイルが, どれも使わない側の場合
    """
    frame, partners = data.frame, used_partners(bundle)
    lost = [item for item in partners if item["column"] not in frame.columns
            and item["kind"] == data.kind]
    if not lost or "path" not in frame.columns:
        return data

    # 学習のときの組の名前のうち, 渡したファイルごとに当てはまるもの
    records = named_pairs(bundle)
    wanted = {item["column"]: item["place"] for item in records}
    known = {item[key] for item in records for key in ("main", "place")}
    root = Path(str(data.source.get("root") or data.source.get("path"))).name
    sides = [next((
        name for name in side_names(
            normalize("NFC", str(place)), normalize("NFC", root),
            records[0]["layout"] if records else ""
        ) if name in known
    ), None) for place in frame["path"]]

    # 相手を 2 つ以上使う式では, 名前が合わないと, どの相手のファイルかが分からない
    partner = next((item for item in lost if len(partners) == 1
                    or wanted.get(item["column"]) in {*sides} - {None}), None)
    if partner is None:
        return data
    name = wanted.get(partner["column"])
    kept = [index for index, side in enumerate(sides)
            if side is not None and side == name]
    kept = kept or [index for index, side in enumerate(sides) if side is None]
    if not kept:
        word = KIND_WORDS.get(partner["kind"], "ファイル")
        raise ValueError(
            f"この式が使うのは「{name}」の{word}です。渡した{word}は、どれも"
            f"「{sides[0]}」のものです。「{name}」の{word}を渡してください。"
        )
    frame = frame.iloc[kept].reset_index(drop=True)
    frame[partner["column"]] = frame["path"]
    given = replace(
        data, frame=frame, item_loader=kept_loader(data.item_loader, kept),
        head_loader=kept_loader(data.head_loader, kept)
    )

    return given


def side_sentence(bundle: "Bundle", prediction: pd.DataFrame) -> str:
    """
    件の名前が, 計算に使っていないファイルのものであることを伝える文を返す関数

    組の相手だけを使う式でも, 表の列も使うときなどは, 件の名前が 1 つ目の側のファイル
    になる. 答えを見る人は, 名前のファイルの答えだと受け取ってしまう

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    prediction: pd.DataFrame
        predict() の返した予測の表

    Returns
    ----------
    sentence: str
        画面に出す文 (件のファイルも使う式か, 件の名前が使ったファイルのものなら空)
    """
    partners = used_partners(bundle)
    columns = [item["column"] for item in partners]
    if not partners or not {"path", *columns} <= {*prediction.columns}:
        return ""
    rows = prediction[prediction["status"] == "ok"]
    if rows.empty or any(
        (rows[column] == rows["path"]).all() for column in columns
    ):
        return ""

    # 種類の違う相手を一緒に使う式では, 画像や音声とは言えない
    words = {KIND_WORDS.get(item["kind"], "ファイル") for item in partners}
    word = "ファイル" if len(words) > 1 else words.pop()
    records = named_pairs(bundle)
    sides = {item["column"]: item["place"] for item in records}
    places = "と".join(f"「{column}」" for column in columns)
    if {*columns} <= {*sides} and records[0]["main"]:
        used = "と".join(f"「{sides[column]}」" for column in columns)
        sentence = (
            f"件の名前は「{records[0]['main']}」のファイルです。計算に使った{word}は"
            f"{used}で、場所は結果の表の{places}の列にあります。"
        )
    else:
        sentence = (
            f"件の名前のファイルは、計算に使っていません。計算に使った{word}の場所は、"
            f"結果の表の{places}の列にあります。"
        )

    return sentence


def kept_loader(loader: Optional[Callable], kept: list[int]) -> Optional[
    Callable
]:
    """
    1 件の中身を読む関数を, 残した件の番号で読むものに替える関数

    Parameters
    ----------
    loader: Optional[Callable]
        元の件の番号で読む関数 (無ければ None)
    kept: list[int]
        残した件の, 元の番号

    Returns
    ----------
    reader: Optional[Callable]
        残した件の番号で読む関数
    """
    reader = None if loader is None else (
        lambda index, *rest: loader(kept[index], *rest)
    )

    return reader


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
