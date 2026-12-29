"""
公開のモデルに評価のデータを通し, 全ての層の, 1 件に 1 つの特徴を集める

層の番号と特徴のまとめ方は, 公開のモデルの部品 (hf.AudioFeatures など) に layer
を書いたときと同じ. ここで比べて選んだ番号は, そのままモデルの定義に書ける
"""
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
from ml_eda import ITEM_STEPS, Data
from ml_modelcontrol import LayerError, get_unit, layer_features

from ml_inference.items import match_channels
from ml_inference.learned import item_digest
from ml_inference.sentences import inner

# データの種類ごとの, 特徴を取り出す部品
FEATURE_UNITS = {
    "audio": "hf.AudioFeatures", "image": "hf.ImageFeatures",
    "text": "hf.TextFeatures",
}

# 1 件ごとの途中の値が数でないときの理由
NOT_FINITE = "層の値に、数でないもの (無限大など) があります。"


@dataclass
class LayerValues:
    # 層の名前から, 件ごとの特徴 (渡した件の数, 特徴). 読めなかった件は 0
    trained: dict[str, np.ndarray] = field(default_factory=dict)
    # 同じ形で重みが乱数のモデルの, 層の名前から件ごとの特徴 (比べないなら空)
    untrained: dict[str, np.ndarray] = field(default_factory=dict)
    # 件ごとの, 読めなかった理由 (読めた件は空の文字)
    reasons: list[str] = field(default_factory=list)
    # 件ごとの, モデルに渡した値の指紋 (読めなかった件は None)
    digests: list[Optional[bytes]] = field(default_factory=list)


class PublicModel:
    def __init__(self, name: str, kind: str, revision: str = "main"):
        # モデルの名前, データの種類, リビジョンを保存
        if kind not in FEATURE_UNITS:
            raise ValueError(
                "公開のモデルの層を測れるのは、画像、音声、文のデータだけです。"
                "表の文の列を使うときは、読み込みの設定で文の列を選んでくださ"
                "い。"
            )
        unit = get_unit(FEATURE_UNITS[kind])
        if not unit.available:
            raise ValueError(unit.reason)
        self.name, self.kind, self.revision = name, kind, revision
        self.builder = unit.builder

        # 前処理に要る値. 音は, モデルが学習した標本化の周波数にそろえる. 文は,
        # モデルが 1 度に読める長さまで使う
        self.rate: Optional[int] = None
        self.tokenizer: Any = None
        self.most: Optional[int] = None
        library = import_module("transformers")
        options = {"revision": revision, "trust_remote_code": False}
        if kind == "audio":
            self.rate = int(library.AutoFeatureExtractor.from_pretrained(
                name, **options
            ).sampling_rate)
        if kind == "text":
            self.tokenizer = library.AutoTokenizer.from_pretrained(
                name, **options
            )
            most = getattr(self.tokenizer, "model_max_length", None)
            if isinstance(most, int) and 0 < most < 10 ** 6:
                self.most = most

    def build(self, pretrained: bool = True, seed: int = 0) -> Any:
        """
        特徴を取り出す部品を組み立てる関数

        Parameters
        ----------
        pretrained: bool = True
            配布元の重みを読むか. False なら, 同じ形で重みが乱数のモデル
        seed: int = 0
            重みの乱数の種 (外の乱数の状態は変えない)

        Returns
        ----------
        module: Any
            評価の状態の部品
        """
        # 番号を 1 つ書いておくと, 途中の層を選べないモデルは, 計算を始める前に止ま
        # る. 取り出すのは, 書いた番号に依らず全ての層
        options: dict = {"layer": 1}
        if self.kind == "audio":
            options["sampling_rate"] = self.rate
        if self.kind == "image":
            options["resize"] = True
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            module = self.builder(
                model_name=self.name, pretrained=pretrained,
                revision=self.revision, **options
            ).eval()

        return module

    def prepare(self, item: Any) -> np.ndarray:
        """
        1 件の中身を, 部品に渡す形にする関数

        長さや大きさはそろえない (切ったり無音を足したりすると, 情報が減る)

        Parameters
        ----------
        item: Any
            読んだ中身 (音, 画像, 文)

        Returns
        ----------
        array: np.ndarray
            音は (標本の数,), 画像は 0 から 1 の (3, 高さ, 幅), 文は番号とマスク
            の (2, 長さ)

        Raises
        ----------
        ValueError
            空の中身の場合
        """
        if self.kind == "audio":
            sound = ITEM_STEPS["mix_channels"].apply(item, {"channels": 1}, {})
            sound = ITEM_STEPS["resample"].apply(
                sound, {"rate": self.rate}, {}
            )
            array = np.asarray(sound["samples"], dtype=np.float32)[:, 0]
            if not len(array):
                raise ValueError("音の長さが 0 です。")
        elif self.kind == "image":
            image = np.asarray(match_channels(item, 3))
            array = image.transpose(2, 0, 1).astype(np.float32) / 255.0
        else:
            if not str(item).strip():
                raise ValueError("文が空です。")
            encoded = self.tokenizer(
                str(item), truncation=self.most is not None,
                max_length=self.most
            )
            array = np.array(
                [encoded["input_ids"], encoded["attention_mask"]],
                dtype=np.int64
            )

        return array


def finite_rows(found: dict[Any, torch.Tensor]) -> np.ndarray:
    """
    件ごとに, 全ての層の値が数かを返す関数

    Parameters
    ----------
    found: dict[Any, torch.Tensor]
        層の番号から (件数, 特徴) の値

    Returns
    ----------
    finite: np.ndarray
        件ごとの真偽値
    """
    finite = torch.stack([
        value.isfinite().all(dim=1) for value in found.values()
    ]).all(dim=0).cpu().numpy()

    return finite


def public_layers(
    model: PublicModel, data: Data, places: Sequence[int],
    untrained: bool = True, seed: int = 0, batch_size: int = 32,
    device: str = "cpu",
    progress: Optional[Callable[[int, int], None]] = None
) -> LayerValues:
    """
    公開のモデルに件を通し, 全ての層の特徴を集める関数

    Parameters
    ----------
    model: PublicModel
        公開のモデル
    data: Data
        読んだデータ
    places: Sequence[int]
        通す件の, データの中の位置
    untrained: bool = True
        同じ形で重みが乱数のモデルにも通すか
    seed: int = 0
        乱数の重みの種
    batch_size: int = 32
        1 回に渡す件数の上限. 長さか大きさが同じ件だけを一緒に渡す
    device: str = "cpu"
        使うデバイス
    progress: Optional[Callable[[int, int], None]] = None
        終わった件数と全ての件数を受け取る関数

    Returns
    ----------
    found: LayerValues
        places の順の, 層ごとの特徴と読めなかった理由

    Raises
    ----------
    LayerError
        途中の層を選べないモデルの場合
    """
    count = len(places)
    found = LayerValues(reasons=[""] * count, digests=[None] * count)
    sides = [(found.trained, model.build().to(device))]
    if untrained:
        sides.append((found.untrained, model.build(False, seed).to(device)))
    waiting: dict[tuple, list[tuple[int, np.ndarray]]] = {}
    done = 0

    def run(rows: list[tuple[int, np.ndarray]]) -> None:
        nonlocal done
        batch = torch.from_numpy(np.stack([array for _, array in rows]))
        spots = [spot for spot, _ in rows]
        try:
            kept = [layer_features(module, batch.to(device))
                    for _, module in sides]
        except LayerError:
            # 層を選べないモデルは, どの件でも同じ理由で止まる
            raise
        except Exception as error:
            # まとめて計算できなかった件は, 1 件ずつ計算し直す
            if len(rows) > 1:
                for row in rows:
                    run([row])
                return
            found.reasons[spots[0]] = f"計算できません ({inner(error)})。"
            kept = []
        for (store, _), layers in zip(sides, kept):
            finite = finite_rows(layers)
            for number, value in layers.items():
                table = store.setdefault(str(number), np.zeros(
                    (count, value.shape[1]), dtype=np.float32
                ))
                table[spots] = value.float().cpu().numpy()
            for spot, fine in zip(spots, finite):
                if not fine:
                    found.reasons[spot] = NOT_FINITE
        done += len(rows)
        if progress is not None:
            progress(done, count)

    # 読みながら, 同じ形の件がたまったら計算する (全ての中身をメモリに並べない)
    for spot, place in enumerate(places):
        try:
            array = model.prepare(data.load_item(int(place)))
        except Exception as error:
            found.reasons[spot] = f"中身を読めません ({inner(error)})。"
            done += 1
            continue
        found.digests[spot] = item_digest(array)
        rows = waiting.setdefault(array.shape, [])
        rows.append((spot, array))
        if len(rows) >= batch_size:
            run(waiting.pop(array.shape))
    for rows in waiting.values():
        run(rows)

    return found
