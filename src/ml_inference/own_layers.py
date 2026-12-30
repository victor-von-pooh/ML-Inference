"""
学習したモデル (推論パッケージ) に評価のデータを通し, 部品ごとの, 1 件に 1 つの
特徴を集める

件の並びと前処理は measure_bundle と同じ. 公開のモデルの層と同じ読み取り器で比べ
ると, 知りたい情報がどこで減ったかが分かる
"""
import copy
import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import torch
from ml_eda import Data
from ml_modelcontrol import (
    GraphModel, build_model, get_unit, model_layers
)

from ml_inference.bundle import Bundle, load_bundle
from ml_inference.formula_beside import kept_loader
from ml_inference.formula_tables import is_tabled
from ml_inference.formulas import is_whole
from ml_inference.layers import LayerSide, LayerValues, gathered_layers
from ml_inference.learned_types import learned_marks
from ml_inference.measure import evaluation_input
from ml_inference.predict import (
    OK, SPLIT_RECORD, predict, read_inputs, shape_inputs, trained_shape
)

# 1 件ずつの中身を持つ種類. 件が多いと全ては一度に持てないので, 分けて読む
ITEM_KINDS = ("image", "audio", "text")

# 予測できない理由の無い件に付ける文
UNTOLD = "予測できません。"

# 入力の幅を直すかを持つ, torchvision の部品の属性の名前
INPUT_SCALE = "transform_input"


def check_kind(bundle: Bundle) -> None:
    """
    部品ごとの特徴を取り出せる種類の推論パッケージかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        1 件ごとに 1 回計算するモデルでない場合
    """
    if (
        bundle.from_rank or bundle.from_search or bundle.from_group
        or bundle.from_anomaly or bundle.from_uplift or bundle.from_price
        or bundle.from_demand or bundle.from_items or bundle.from_ready
        or bundle.from_noise or bundle.from_points or bundle.from_takes
        or bundle.from_tables or bundle.from_language
        or bundle.procedure or bundle.form == "segments"
    ):
        raise ValueError(
            "この種類の推論パッケージは、まだ層ごとに測れません。測れるのは、"
            "表、時系列、画像、音声、文、数値の配列の 1 件ごとに 1 つの答えを出"
            "すモデルです。"
        )

    # 1 件ごとの値にならない式
    if not bundle.from_formula:
        return
    written = bundle.info["model"]
    if is_whole(written) or written.get("seed") is not None or (
        is_tabled(bundle.spec)
    ):
        raise ValueError(
            "この推論パッケージの式は、まだ層ごとに測れません。渡した件どうしで"
            "計算するか、乱数を使うか、1 件が表の何行かになるので、1 件ごとの値"
            "を取り出せないためです。"
        )


def offline_of(unit: str) -> dict:
    """
    部品の引数のうち, 重みを読むものの, 読まない値を返す関数

    Parameters
    ----------
    unit: str
        部品の名前

    Returns
    ----------
    offline: dict
        引数の名前から値 (定義の中で決めた部品なら空)
    """
    try:
        offline = get_unit(unit).offline
    except KeyError:
        offline = {}

    return offline


def blank_spec(value: Any) -> Any:
    """
    定義の写しを, 配布元の学習済みの重みを使わない設定にして返す関数

    Parameters
    ----------
    value: Any
        定義か, その一部

    Returns
    ----------
    blank: Any
        重みを読む引数を, 読まない値にした写し. 引数の名前は部品によって違う
        (pretrained, weights など). 省くと重みを読む部品もあるので, 書いていなく
        ても足す
    """
    if isinstance(value, dict):
        blank = {key: blank_spec(item) for key, item in value.items()}
        offline = offline_of(value["unit"]) if (
            isinstance(value.get("unit"), str)
        ) else {}
        if offline:
            blank["params"] = {**(blank.get("params") or {}), **offline}
    elif isinstance(value, list):
        blank = [blank_spec(item) for item in value]
    else:
        blank = copy.copy(value)

    return blank


def blank_model(bundle: Bundle, seed: int) -> Any:
    """
    同じ形で, 重みが乱数のモデルを組み立てる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    seed: int
        重みの乱数の種

    Returns
    ----------
    model: Any
        評価の状態のモデル
    """
    # (自分で書いた部品は, 学習したモデルを組み立てると名前が登録される)
    parts = dict(bundle.model().named_modules())
    model = build_model(
        blank_spec(bundle.spec), seed=seed, load_weights=False,
        base_dir=bundle.path, pretrained=False
    ).eval()

    # 重みを持たない部品の値 (学習のデータの平均と幅など) は, 学習で得た情報ではな
    # いので同じにする. 重みから求める値 (重みの大きさをそろえる部品の途中の値) は,
    # 乱数の重みに合わせたまま
    for name, part in model.named_modules():
        kept = parts.get(name)
        if kept is None:
            continue
        if isinstance(getattr(part, INPUT_SCALE, None), bool):
            # torchvision の部品が, 読む重みに合わせて決める, 入力の幅の直し方 (自分
            # で書いた部品には, 同じ名前の関数があるかもしれない)
            setattr(part, INPUT_SCALE, getattr(kept, INPUT_SCALE))
        if any(True for _ in part.parameters(recurse=False)) or (
            hasattr(part, "running_mean") or "parametrizations" in name
        ):
            continue
        for key, _ in list(part.named_buffers(recurse=False)):
            setattr(part, key, getattr(kept, key).clone())

    return model


def node_weights(model: Any) -> dict[str, list[torch.Tensor]]:
    """
    モデルの部品ごとの重みを返す関数

    Parameters
    ----------
    model: Any
        build_model の値

    Returns
    ----------
    weights: dict[str, list[torch.Tensor]]
        model_layers と同じ部品の名前から, 値が 1 つでない行列の重み
    """
    weights: dict[str, list[torch.Tensor]] = {}
    for name, value in model.named_parameters():
        # 部品は nodes の中. 部分モデルではその中の nodes の中, 式のモデルでは
        # models の中のモデルの nodes の中. 自分で書いた部品が, 同じ名前の入れ物を
        # 持つことがあるので, 名前だけでは決めない
        part, path, places = model, name.split("."), []
        while path[0] == "nodes" if isinstance(part, GraphModel) else (
            part is model and path[0] == "models"
        ):
            part = getattr(part, path[0])[path[1]]
            places.append(path[1])
            path = path[2:]
        node = ".".join(places)
        if value.ndim > 1 and value.numel() > 1 and (
            bool((value != value.flatten()[0]).any())
        ):
            weights.setdefault(node, []).append(value.detach())

    return weights


def fixed_nodes(bundle: Bundle, model: Any, seed: int) -> list[str]:
    """
    乱数の種を変えても, 重みの半分以上が同じになる部品を返す関数

    自分で書いた部品が, 学習済みの重みを中で読むと, 乱数の重みにできない. 読んだ本
    体の後ろに, 乱数で始まる頭を足した部品もある. 位置を表す決まった値のように, 学
    習していない重みも同じになるので, 1 つでも同じなら, とはしない

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    model: Any
        blank_model の値
    seed: int
        model を組み立てた種

    Returns
    ----------
    names: list[str]
        部品の名前
    """
    other = node_weights(blank_model(bundle, seed + 1))
    names = []
    for name, weights in node_weights(model).items():
        pairs = list(zip(weights, other.get(name, [])))
        same = sum(one.numel() for one, two in pairs if torch.equal(one, two))
        if 2 * same >= sum(one.numel() for one in weights):
            names.append(name)

    return names


def item_order(places: np.ndarray, ids: Sequence[str]) -> np.ndarray:
    """
    件の位置を, 識別子だけで決まる順に並べて返す関数

    Parameters
    ----------
    places: np.ndarray
        件の位置
    ids: Sequence[str]
        データの件ごとの識別子

    Returns
    ----------
    order: np.ndarray
        並べた位置. どのモデルを測るときも同じ順になる
    """
    order = np.array(sorted(places.tolist(), key=lambda place: hashlib.sha256(
        f"layers {ids[place]}".encode()
    ).digest()), dtype=np.int64)

    return order


def is_apart(bundle: Bundle, data: Data) -> bool:
    """
    件を分けて読んでも, 全てをまとめて読んだときと同じ値になるかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        予測するデータ

    Returns
    ----------
    apart: bool
        1 件ずつの中身だけを使うモデルなら True. 前後の行を使う前処理, 続きの録音,
        ほかの件と比べて決める形があれば False
    """
    apart = (
        bundle.kind in ITEM_KINDS and not bundle.from_columns
        and not data.source.get(SPLIT_RECORD)
        and all(item["source"] == "items"
                for item in bundle.input_plan().values())
        and trained_shape(bundle) is not None
    )

    return apart


class OwnModel:
    # 測る手間の前の半分のうち, どの件を測るかを決める手間の割合
    choosing = 0.5

    def __init__(
        self, given: Union[str, Path, Bundle], source: Any,
        options: Optional[dict]
    ):
        # 推論パッケージと, 評価のデータの行との対応を保存
        if not isinstance(given, (str, Path, Bundle)):
            raise ValueError(
                "推論パッケージ (bundle) には、そのディレクトリの場所を渡してく"
                "ださい。"
            )
        self.bundle = given if isinstance(given, Bundle) else (
            load_bundle(given)
        )
        check_kind(self.bundle)
        self.rows, self.data, places, self.same = evaluation_input(
            self.bundle, source, options
        )
        self.apart = is_apart(self.bundle, self.data)
        self.texts = self.rows.texts.reindex(places).reset_index(drop=True)

        # 件ごとの, 予測するデータの行. 記録の無い日を埋めた行 (-1) は使わない
        count = len(self.rows.frame)
        self.lines = np.zeros(count, dtype=np.int64)
        self.lines[places[places >= 0]] = np.flatnonzero(places >= 0)

        # 件ごとの, 学習に使ったかと, 測れない理由. choose で埋める
        self.learned = np.zeros(count, dtype=bool)
        self.reasons = np.full(count, "", dtype=object)
        self.checked = True
        self.fixed: list[str] = []

    def picked(self, lines: np.ndarray) -> Data:
        """
        予測するデータの, 一部の行だけを持つデータを返す関数

        Parameters
        ----------
        lines: np.ndarray
            行の位置

        Returns
        ----------
        part: Data
            lines の順のデータ
        """
        data, kept = self.data, lines.tolist()
        part = replace(
            data, frame=data.frame.iloc[kept].reset_index(drop=True),
            item_loader=kept_loader(data.item_loader, kept),
            head_loader=kept_loader(data.head_loader, kept)
        )

        return part

    def check(
        self, places: np.ndarray, batch_size: int, device: str
    ) -> None:
        """
        予測できない件と学習に使った件を, measure_bundle と同じ決め方で調べる関数

        Parameters
        ----------
        places: np.ndarray
            件の, 評価のデータの中の位置. 分けて読めないモデルでは使わず, 全ての件
            を調べる
        batch_size: int
            1 回に渡す件数の上限
        device: str
            使うデバイス

        Returns
        ----------
        None
        """
        data, texts = self.data, self.texts
        if self.apart:
            lines = self.lines[places]
            data = self.picked(lines)
            texts = texts.iloc[lines].reset_index(drop=True)
            rows = np.arange(len(places))
        else:
            places, rows = np.arange(len(self.lines)), self.lines
        table = predict(self.bundle, data, None, batch_size, device)
        marks, checked, _ = learned_marks(
            self.bundle, data, table, texts, self.same
        )
        self.checked = self.checked and checked
        self.learned[places] = marks[rows]
        fine = (table["status"] == OK).to_numpy()
        told = table["reason"].tolist()
        self.reasons[places] = [
            "" if fine[row] else str(told[row] or UNTOLD) for row in rows
        ]

    def choose(
        self, known: np.ndarray, ids: Sequence[str], limit: int,
        batch_size: int = 32, device: str = "cpu",
        progress: Optional[Callable[[float], None]] = None
    ) -> np.ndarray:
        """
        測る件を, 学習に使っていない件から先に選ぶ関数

        Parameters
        ----------
        known: np.ndarray
            評価のデータの件ごとの, 答えがあるか
        ids: Sequence[str]
            評価のデータの件ごとの識別子
        limit: int
            件数の上限
        batch_size: int = 32
            1 回に渡す件数の上限
        device: str = "cpu"
            使うデバイス
        progress: Optional[Callable[[float], None]] = None
            調べ終えた割合を受け取る関数. 調べ始める前にも 0 を渡す

        Returns
        ----------
        places: np.ndarray
            測る件の位置 (小さい順). 学習に使っていない件が上限に足りなければ, 残
            りは学習に使った件で埋める (読み取り器の当てはめに使える)
        """
        if progress is not None:
            progress(0.0)
        order = item_order(np.flatnonzero(known), ids)
        step = batch_size if self.apart else max(len(order), 1)
        fresh = 0
        for start in range(0, len(order), step):
            part = order[start:start + step]
            self.check(part, batch_size, device)
            fresh += int((~self.learned[part]).sum())
            if progress is not None:
                progress(max((start + len(part)) / len(order),
                             min(fresh / limit, 1.0)))
            if fresh >= limit:
                # 残りの件は読まなくても決まる
                order = order[:start + len(part)]
                break
        learned = self.learned[order]
        places = np.sort(
            np.concatenate([order[~learned], order[learned]])[:limit]
        )

        return places

    def gather(
        self, places: Sequence[int], untrained: bool = True, seed: int = 0,
        batch_size: int = 32, device: str = "cpu",
        progress: Optional[Callable[[int, int], None]] = None
    ) -> LayerValues:
        """
        件を通し, 部品ごとの特徴を集める関数 (choose の後に呼ぶ)

        Parameters
        ----------
        places: Sequence[int]
            通す件の, 評価のデータの中の位置
        untrained: bool = True
            同じ形で重みが乱数のモデルにも通すか
        seed: int = 0
            乱数の重みの種
        batch_size: int = 32
            1 回に渡す件数の上限
        device: str = "cpu"
            使うデバイス
        progress: Optional[Callable[[int, int], None]] = None
            終わった件数と全ての件数を受け取る関数

        Returns
        ----------
        found: LayerValues
            places の順の, 部品ごとの特徴と読めなかった理由
        """
        models = [self.bundle.model()]
        if untrained:
            models.append(blank_model(self.bundle, seed))
            self.fixed = fixed_nodes(self.bundle, models[1], seed)
        places = np.asarray(places, dtype=np.int64)
        whole: Optional[tuple[list, list[str]]] = None
        try:
            side = LayerSide(
                len(places), models, model_layers, device, progress
            )
            fine = []
            for spot, reason in enumerate(self.reasons[places]):
                if reason:
                    side.refuse(spot, reason)
                else:
                    fine.append(spot)
            for start in range(0, len(fine), batch_size):
                spots = np.array(fine[start:start + batch_size])
                lines = self.lines[places[spots]]
                if self.apart:
                    tensors, reasons = self.inputs(self.picked(lines))
                    lines = np.arange(len(lines))
                else:
                    whole = whole or self.inputs(self.data)
                    tensors, reasons = whole
                self.run(side, spots, lines, tensors, reasons)
        finally:
            # 推論パッケージの持つモデルは, 後の予測でも使う
            self.bundle.model().to("cpu")
        found = gathered_layers(side)

        return found

    def inputs(self, data: Data) -> tuple[list, list[str]]:
        """
        学習のときと同じ前処理をかけた, モデルの入力を返す関数

        Parameters
        ----------
        data: Data
            予測するデータか, その一部

        Returns
        ----------
        inputs: tuple[list, list[str]]
            モデルの入力の順の値 (読めた件が無ければ空) と, 件ごとの読めない理由
        """
        sources, reasons, _ = read_inputs(self.bundle, data)
        tensors = shape_inputs(self.bundle, sources) if sources else []

        return tensors, reasons

    def run(
        self, side: LayerSide, spots: np.ndarray, lines: np.ndarray,
        tensors: list, reasons: list[str]
    ) -> None:
        """
        何件かの特徴を計算する関数

        Parameters
        ----------
        side: LayerSide
            特徴の入れ物
        spots: np.ndarray
            入れ物の中の, 件の位置
        lines: np.ndarray
            件ごとの, 入力の中の位置
        tensors: list
            モデルの入力の順の値
        reasons: list[str]
            入力の件ごとの, 読めない理由

        Returns
        ----------
        None
        """
        # 調べた後に消されたか書き換えられたファイル
        read = np.array([not reasons[line] for line in lines], dtype=bool)
        for spot, line in zip(spots[~read], lines[~read]):
            side.refuse(int(spot), reasons[line])
        if read.any():
            side.run(spots[read].tolist(), [
                tensor[lines[read]] for tensor in tensors
            ])

    def told(self) -> dict:
        """
        測ったモデルを, 結果に書く形で返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        told: dict
            推論パッケージの場所 bundle と, 乱数の重みにできなかった部品の名前
            fixed (gather の後に決まる)
        """
        told = {"bundle": str(self.bundle.path), "fixed": self.fixed}

        return told
