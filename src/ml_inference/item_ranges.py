"""
写真, 音, 数値の配列をそのまま渡すモデルで, 学習した件の値の範囲を推論パッケージに
残し, 渡したデータの値が範囲の外かを伝える部分

測るときも, 新しいデータを渡されたときも, 読み込みと前処理を済ませた, モデルに渡す
値で比べる. 学習に使ったデータセットには, 前処理の後の値だけが入っているため
"""
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np
import torch
from ml_modelcontrol import measure_seen

from ml_inference.formula_beside import KIND_WORDS
from ml_inference.formula_files import taken_files
from ml_inference.formula_takes import compare_values

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 測った範囲を置く, 推論パッケージの dataset の中のファイル. 無くても推論できるの
# で, 推論パッケージのバージョンは変えない
RANGES_FILE = "ranges.json"

# ファイルの形のバージョン. 違うバージョンのファイルは読まない
RANGES_VERSION = 1

# 範囲を測るデータの種類. 文のトークンの番号は大きさを比べる値ではない
MEASURED_KINDS = ("image", "audio", "array")

# 測る件数の上限と, 1 度に読む件数. 件数の多いデータセットでも, 推論パッケージを
# 作る時間が延びないようにする
MEASURED, CHUNK = 1024, 64


def measured_places(bundle: "Bundle") -> dict[str, str]:
    """
    範囲を測る中身を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    places: dict[str, str]
        中身の出どころ (先頭の入力データは items, 足した入力データは入力データの名前) から, 文に書く
        呼び名. 途中の値をファイルで渡す入力は, 別に範囲を持つので除く
    """
    if bundle.dataset is None or bundle.from_near:
        return {}
    filed = taken_files(bundle)
    kind = bundle.dataset.info.get("kind")
    places = {"items": KIND_WORDS[kind]} if (
        kind in MEASURED_KINDS and None not in filed
    ) else {}
    places.update({
        name: name for name, material in bundle.added_materials.items()
        if material["kind"] in MEASURED_KINDS and name not in filed
    })

    return places


def spread_starts(total: int) -> list[int]:
    """
    測る件の, 読み始めの位置を返す関数

    件数が上限より多ければ, 並び順の片寄りに寄らないように, 全体から同じ間隔で取る

    Parameters
    ----------
    total: int
        学習用の分割の件数

    Returns
    ----------
    starts: list[int]
        CHUNK 件ずつ読む, 始めの位置
    """
    if total <= MEASURED:
        return [*range(0, total, CHUNK)]
    ends = np.linspace(0, total - CHUNK, MEASURED // CHUNK)

    return [int(end) for end in ends]


def write_ranges(bundle: "Bundle", dataset: Any, folder: Path) -> None:
    """
    学習用の分割の件の値の範囲を測り, ファイルに書く関数

    Parameters
    ----------
    bundle: Bundle
        作っている推論パッケージ
    dataset: Any
        学習に使ったデータセット (ML-EDA の Dataset)
    folder: Path
        書くディレクトリ (推論パッケージの dataset)

    Returns
    ----------
    None
    """
    # 推論パッケージのモジュールはこのモジュールを読むので, 使うときに読み込む
    from ml_inference.bundle import split_sources, train_split

    split = train_split(dataset)
    starts = spread_starts(len(dataset.frames[split]))

    def parts(place: str) -> Iterator[np.ndarray]:
        # 式が使わない写真などは, 分割から読まれない
        for start in starts:
            part = split_sources(bundle, dataset, split, start, start + CHUNK)
            if len(part.get(place, ())):
                yield part[place]

    inputs = {}
    for place, name in measured_places(bundle).items():
        first = next(parts(place), None)
        if first is None:
            continue
        try:
            seen = measure_seen(
                torch.from_numpy(np.array(part)) for part in parts(place)
            )
        except ValueError:
            # 数でない値のある配列では, 範囲を決められない
            continue
        inputs[place] = {
            "name": name, "shape": [*first.shape], "dtype": str(first.dtype),
            "seen": seen
        }
    if inputs:
        text = json.dumps({"version": RANGES_VERSION, "inputs": inputs},
                          ensure_ascii=False, indent=2)
        (folder / RANGES_FILE).write_text(text, encoding="utf-8")


def read_ranges(bundle: "Bundle") -> dict[str, dict]:
    """
    推論パッケージに残した, 学習した件の値の範囲を読む関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    inputs: dict[str, dict]
        中身の出どころから, name (呼び名), shape, dtype, seen (値の範囲). ファイル
        の無い, 前に作った推論パッケージでは空
    """
    if bundle.dataset is None:
        return {}
    path = bundle.dataset.path / RANGES_FILE
    if not path.is_file():
        return {}
    found = json.loads(path.read_text(encoding="utf-8"))
    inputs = found["inputs"] if found["version"] == RANGES_VERSION else {}

    return inputs


def compare_items(
    bundle: "Bundle", sources: dict, keep: np.ndarray
) -> tuple[list[str], list[str]]:
    """
    渡したデータの値を, 学習した件の値の範囲と比べる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    sources: dict
        中身の出どころから, 前処理を済ませた全ての件の値
    keep: np.ndarray
        件ごとの, 計算したか

    Returns
    ----------
    outside: list[str]
        件ごとの, 範囲の外の中身の呼び名 (無ければ空)
    told: list[str]
        範囲を外れたことを伝える文 (無ければ空)
    """
    places = {place: item for place, item in read_ranges(bundle).items()
              if place in sources}
    outside, told, _ = compare_values(
        {item["name"]: {**item, "prepared": True} for item in places.values()},
        {item["name"]: sources[place] for place, item in places.items()}, keep
    )

    return outside, told
