"""
学習したモデル (推論パッケージ) に評価のデータを通し, 部品ごとの, 1 件に 1 つの
特徴を集める

件の並びと前処理は measure_bundle と同じ. 公開のモデルの層と同じ読み取り器で比べ
ると, 知りたい情報がどこで減ったかが分かる
"""
import copy
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
from ml_modelcontrol import build_model, model_layers

from ml_inference.bundle import Bundle, load_bundle
from ml_inference.formula_tables import is_tabled
from ml_inference.formulas import is_whole
from ml_inference.layers import LayerSide, LayerValues, gathered_layers
from ml_inference.learned_types import learned_marks
from ml_inference.measure import evaluation_input
from ml_inference.predict import OK, predict, read_inputs, shape_inputs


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
    special = (
        bundle.from_rank or bundle.from_search or bundle.from_group
        or bundle.from_anomaly or bundle.from_uplift or bundle.from_price
        or bundle.from_demand or bundle.from_items or bundle.from_ready
        or bundle.from_noise or bundle.from_points or bundle.from_takes
        or bundle.from_tables or bundle.from_language
        or bundle.procedure or bundle.form == "segments"
    )

    # 渡した件どうしで計算する式, 乱数を引く式, 1 件が表の何行かになる式では, 1 件
    # ごとの値にならない
    if not special and bundle.from_formula:
        written = bundle.info["model"]
        special = (is_whole(written) or written.get("seed") is not None
                   or is_tabled(bundle.spec))
    if special:
        raise ValueError(
            "この種類の推論パッケージは、まだ層ごとに測れません。測れるのは、"
            "表、時系列、画像、音声、文の 1 件ごとに 1 つの答えを出すモデルで"
            "す。"
        )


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
        引数 pretrained を全て False にした写し
    """
    if isinstance(value, dict):
        blank = {
            key: False if key == "pretrained" and item is True
            else blank_spec(item) for key, item in value.items()
        }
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
    model = build_model(
        blank_spec(bundle.spec), seed=seed, load_weights=False,
        base_dir=bundle.path, pretrained=False
    ).eval()

    # 重みを持たない部品の値 (学習のデータの平均と幅など) は, 学習で得た情報ではな
    # いので同じにする
    parts = dict(bundle.model().named_modules())
    for name, part in model.named_modules():
        if any(True for _ in part.parameters(recurse=False)) or (
            hasattr(part, "running_mean")
        ):
            continue
        for key, value in part.named_buffers(recurse=False):
            value.copy_(getattr(parts[name], key))

    return model


class OwnModel:
    def __init__(
        self, given: Union[str, Path, Bundle], source: Any,
        options: Optional[dict], device: str = "cpu"
    ):
        # 推論パッケージと, 評価のデータの行との対応を保存
        self.bundle = given if isinstance(given, Bundle) else (
            load_bundle(given)
        )
        check_kind(self.bundle)
        self.rows, self.data, places, same = evaluation_input(
            self.bundle, source, options
        )
        self.lines = np.full(len(self.rows.frame), -1, dtype=np.int64)
        self.lines[places[places >= 0]] = np.flatnonzero(places >= 0)

        # 予測できない件と学習に使った件は, measure_bundle と同じ決め方
        table = predict(self.bundle, self.data, device=device)
        texts = self.rows.texts.reindex(places).reset_index(drop=True)
        marks, self.checked, _ = learned_marks(
            self.bundle, self.data, table, texts, same
        )
        self.learned = (self.lines >= 0) & marks[self.lines]
        self.reasons = self.told_reasons(table)

    def told_reasons(self, table: pd.DataFrame) -> list[str]:
        """
        評価のデータの行ごとに, 予測できない理由を返す関数

        Parameters
        ----------
        table: pd.DataFrame
            predict の表

        Returns
        ----------
        reasons: list[str]
            理由 (予測できる行は空の文字)
        """
        fine = (table["status"] == OK).to_numpy()
        told = table["reason"].tolist()
        reasons = [
            "前処理で除かれた件です。" if line < 0
            else "" if fine[line]
            else str(told[line] or "予測できません。")
            for line in self.lines
        ]

        return reasons

    def gather(
        self, places: Sequence[int], untrained: bool = True, seed: int = 0,
        batch_size: int = 32, device: str = "cpu",
        progress: Optional[Callable[[int, int], None]] = None
    ) -> LayerValues:
        """
        件を通し, 部品ごとの特徴を集める関数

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
        # 学習のときと同じ前処理をかけた入力
        tensors = shape_inputs(
            self.bundle, read_inputs(self.bundle, self.data)[0]
        )
        models = [self.bundle.model()]
        if untrained:
            models.append(blank_model(self.bundle, seed))
        side = LayerSide(len(places), models, model_layers, device, progress)
        fine = []
        for spot, place in enumerate(places):
            if self.reasons[place]:
                side.refuse(spot, self.reasons[place])
            else:
                fine.append(spot)
        try:
            for start in range(0, len(fine), batch_size):
                spots = fine[start:start + batch_size]
                lines = self.lines[np.asarray(places)[spots]]
                side.run(spots, [tensor[lines] for tensor in tensors])
        finally:
            # 推論パッケージの持つモデルは, 後の予測でも使う
            self.bundle.model().to("cpu")
        found = gathered_layers(side)

        return found

    def told(self) -> dict:
        """
        測ったモデルを, 結果に書く形で返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        told: dict
            推論パッケージの場所 bundle
        """
        told = {"bundle": str(self.bundle.path)}

        return told
