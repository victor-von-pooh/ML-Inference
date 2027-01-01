"""
途中の名前に, 音や画像のファイルで測った値を渡す部分

2 つの音を重ねた音や小さくした画像は, 学習では元のデータから式で作るので, 1 件の
形 (チャンネルの数や大きさ) が元のデータと違う. 学習の後は, 本当の音や画像を, 元
のデータと同じ手順で読んでから, 途中の値の形に合わせる
"""
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Mapping, Optional

import numpy as np
import torch
from ml_eda import Dataset

from ml_inference.arrays import item_shape
from ml_inference.formula_rows import plain_source

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# ファイルで渡せるデータの種類と, 文の中の呼び方
FILE_WORDS = {"image": "画像", "audio": "音"}

# 違う値のチャンネルを平均したことを伝える文
MIXED_NOTES = {
    "image": "色のある画像は、色の平均をとって白黒にしました。",
    "audio": "チャンネルが 2 つ以上ある音は、平均して 1 チャンネルにしました。",
}


def filed_inputs(spec: dict) -> dict[str, dict]:
    """
    ファイルで測った値を渡す入力を返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    inputs: dict[str, dict]
        学習で見た値の範囲 (seen) と, 読み方を借りるデータの名前 (source) の両方
        を持つ入力
    """
    inputs = {
        name: item for name, item in (spec.get("inputs") or {}).items()
        if item.get("seen") and item.get("source") is not None
    }

    return inputs


def check_filed(spec: dict, kinds: Mapping[str, str]) -> None:
    """
    ファイルで測った値を渡せる式かを, データの種類から確かめる関数

    Parameters
    ----------
    spec: dict
        式の定義
    kinds: Mapping[str, str]
        データセットの中の名前から, データの種類

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        音と画像のほかのデータの場合と, 1 件の形の軸の数が違う場合, 同じファイル
        を 2 つの入力に渡すことになる場合
    """
    filed = filed_inputs(spec)
    sources = [plain_source(item.get("source"))[0]
               for item in spec["inputs"].values()]
    for name, item in filed.items():
        # 前後の行の値を並べたものは, 1 つのファイルでは渡せない
        source, rows = plain_source(item["source"])
        kind = None if rows else kinds.get(source)
        axes = len(item["shape"]) - 1
        if kind not in FILE_WORDS or axes != (3 if kind == "image" else 2):
            raise ValueError(
                f"式「{spec['formula']}」の {name} は、ファイルで渡せません。"
                "ファイルで渡せるのは、音と画像だけです。学習の設定の takes で"
                f"、{name} を配列で渡すようにしてください。"
            )
        if sources.count(source) > 1:
            raise ValueError(
                f"式「{spec['formula']}」は、{name} と同じファイルから、ほかの"
                "値も読みます。1 つのファイルは 1 つの値にしか使えないので、推"
                "論パッケージを作れません。"
            )


class TakenFile:
    # 1 つの入力に渡すファイルの読み方と, 読んだ値の合わせ方
    def __init__(
        self, name: str, item: dict, kind: str, dataset: Dataset,
        material: Optional[str] = None
    ):
        # 入力の名前, 定義, データの種類, 足した入力データの名前を保存
        self.name, self.item, self.kind = name, item, kind
        self.material = material
        self.shape = tuple(item["shape"][1:])

        # 画像の大きさだけは, 途中の値に合わせて読む
        known = item_shape(dataset.info, material)
        size = self.shape[1:] if kind == "image" and known is not None and (
            known[1:] != self.shape[1:]
        ) else None
        self.dataset = with_steps(dataset, material, size, False)

        # 色の違いを見るための, 値を変えない読み方
        self.plain = with_steps(dataset, material, size, True)

        # 違う値のチャンネルを平均した件があったか
        self.mixed = False

    def read(
        self, load: Callable[[Dataset], np.ndarray]
    ) -> tuple[Optional[np.ndarray], str]:
        """
        1 件を読み, 途中の値の形に合わせる関数

        Parameters
        ----------
        load: Callable[[Dataset], np.ndarray]
            渡したデータセットの手順で, 1 件を読む関数

        Returns
        ----------
        array: Optional[np.ndarray]
            途中の値の 1 件 (合わせられなければ None)
        reason: str
            合わせられない理由と直し方 (合えば空)
        """
        array = load(self.dataset)
        fitted = fit_channels(array, self.shape)
        if fitted is None or fitted.shape != self.shape:
            return None, self.gap(array)
        if not self.mixed and self.shape[0] < len(array):
            colors = array if self.kind == "audio" else load(self.plain)
            self.mixed = bool((colors != colors[:1]).any())

        return fitted, ""

    def gap(self, array: np.ndarray) -> str:
        """
        形が合わない件の, 違いと直し方の文を返す関数

        Parameters
        ----------
        array: np.ndarray
            手順をかけた後の 1 件

        Returns
        ----------
        reason: str
            画面に出す文
        """
        fixes = [] if fit_channels(array, self.shape) is not None else [
            "チャンネルの数"
        ]
        if array.shape[1:] != self.shape[1:]:
            fixes.append("縦と横の大きさ" if self.kind == "image" else "長さ")
        reason = (
            f"{self.name} は、{form_text(self.kind, self.shape)}です。渡した"
            f"{FILE_WORDS[self.kind]}は、{form_text(self.kind, array.shape)}で"
            f"す。{'と'.join(fixes)}をそろえてから渡してください。"
        )

        return reason

    def fit_split(self, arrays: np.ndarray) -> np.ndarray:
        """
        学習のデータの分割の件を, 途中の値の形に合わせる関数

        推論パッケージを作るときに, 式が計算できるかを確かめる値に使う

        Parameters
        ----------
        arrays: np.ndarray
            (件数, 1 件の形) の, 前処理を済ませた値

        Returns
        ----------
        fitted: np.ndarray
            (件数, 途中の値の 1 件の形)

        Raises
        ----------
        ValueError
            合わせられない場合
        """
        if self.kind == "image" and arrays.shape[2:] != self.shape[1:]:
            arrays = torch.nn.functional.interpolate(
                torch.from_numpy(np.array(arrays)), self.shape[1:],
                mode="bilinear", antialias=True
            ).numpy()
        items = [fit_channels(array, self.shape) for array in arrays]
        for array, item in zip(arrays, items):
            if item is None or item.shape != self.shape:
                raise ValueError(
                    f"{self.name} は、{form_text(self.kind, self.shape)}です。"
                    f"学習に使ったデータは {form_text(self.kind, array.shape)}で"
                    "、読み方を合わせられません。学習の設定の takes で、"
                    f"{self.name} を配列で渡すようにしてください。"
                )
        fitted = np.stack(items)

        return fitted


def with_steps(
    dataset: Dataset, material: Optional[str], size: Optional[tuple],
    plain: bool
) -> Dataset:
    """
    1 件ごとの前処理の手順だけを変えたデータセットを返す関数

    Parameters
    ----------
    dataset: Dataset
        データセットの説明とレシピ
    material: Optional[str]
        足した入力データの名前 (先頭の入力データなら None)
    size: Optional[tuple]
        変える先の (高さ, 幅) (変えないなら None)
    plain: bool
        値を変える手順 (normalize) を除くか

    Returns
    ----------
    changed: Dataset
        手順を変えたデータセット (渡したデータセットは変えない)
    """
    def change(part: dict) -> dict:
        steps = [
            {**step, "height": size[0], "width": size[1]}
            if size is not None and step.get("op") == "resize" else step
            for step in part.get("item_steps") or []
            if not (plain and step.get("op") == "normalize")
        ]
        return {**part, "item_steps": steps}

    recipe = dataset.recipe or {}
    if material is None:
        recipe = change(recipe)
    else:
        recipe = {**recipe, "materials": [
            change(part) if part["name"] == material else part
            for part in recipe.get("materials") or []
        ]}
    changed = replace(dataset, recipe=recipe)

    return changed


def fit_channels(
    array: np.ndarray, shape: tuple
) -> Optional[np.ndarray]:
    """
    先頭の軸のチャンネルの数を合わせる関数

    Parameters
    ----------
    array: np.ndarray
        1 件の値
    shape: tuple
        合わせる 1 件の形

    Returns
    ----------
    fitted: Optional[np.ndarray]
        平均して 1 つにしたか, 1 つを並べた値 (合わせ方が決まらなければ None)
    """
    if array.ndim != len(shape):
        return None
    if len(array) == shape[0]:
        fitted = array
    elif shape[0] == 1:
        fitted = array.mean(axis=0, keepdims=True, dtype=array.dtype)
    elif len(array) == 1:
        fitted = np.repeat(array, shape[0], axis=0)
    else:
        fitted = None

    return fitted


def form_text(kind: str, shape: tuple) -> str:
    """
    1 件の形を, 音や画像の言葉で返す関数

    Parameters
    ----------
    kind: str
        データの種類
    shape: tuple
        1 件の形

    Returns
    ----------
    text: str
        「1 チャンネルで 4,000 個の音」か「1 チャンネルで縦 16、横 16 の画像」の
        形 (軸の数がほかの値は「形が (10, 3, 2) の値」の形)
    """
    if len(shape) != (3 if kind == "image" else 2):
        text = f"形が {shape} の値"
        return text
    size = f"縦 {shape[1]:,}、横 {shape[2]:,} の" if kind == "image" else (
        f" {shape[1]:,} 個の"
    )
    text = f"{shape[0]} チャンネルで{size}{FILE_WORDS[kind]}"

    return text


def taken_files(bundle: "Bundle") -> dict[Optional[str], TakenFile]:
    """
    推論パッケージの, ファイルで測った値を渡す入力の読み方を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    files: dict[Optional[str], TakenFile]
        足した入力データの名前 (先頭の入力データなら None) から読み方 (無ければ空)
    """
    if not bundle.from_formula:
        return {}
    files = {}
    plan = bundle.input_plan()
    for name, item in filed_inputs(bundle.spec).items():
        material = plan[name].get("material")
        kind = bundle.kind if material is None else (
            bundle.added_materials[material]["kind"]
        )
        files[material] = TakenFile(name, item, kind, bundle.dataset, material)

    return files


def files_of(bundle: "Bundle") -> list[dict]:
    """
    画面が使う, ファイルで渡す値の説明を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    takes: list[dict]
        渡す名前ごとの name, kind (image か audio), material (足した入力データの名前か
        None), shape (1 件の形), rate (音の周波数. 手順がそろえないなら, 学習に
        使った音の周波数. 分からなければ None), low, high, size_low, size_high
    """
    takes = [{
        "name": file.name, "kind": file.kind, "material": material,
        "shape": [*file.shape],
        "rate": (
            step_rate(file) or bundle.info["inputs"][file.name].get("rate")
        ) if file.kind == "audio" else None,
        **{key: file.item["seen"][key]
           for key in ("low", "high", "size_low", "size_high")}
    } for material, file in taken_files(bundle).items()]

    return takes


def step_rate(file: TakenFile) -> Optional[int]:
    """
    音をそろえる周波数を, 手順から返す関数

    Parameters
    ----------
    file: TakenFile
        音のファイルの読み方

    Returns
    ----------
    rate: Optional[int]
        最後の resample の rate (無ければ None)
    """
    recipe = file.dataset.recipe
    part = recipe if file.material is None else next(
        part for part in recipe["materials"] if part["name"] == file.material
    )
    rates = [step["rate"] for step in part["item_steps"]
             if step.get("op") == "resample" and step.get("rate")]
    rate = int(rates[-1]) if rates else None

    return rate
