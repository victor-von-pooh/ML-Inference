"""
公開のモデルに評価のデータを通し, 全ての層の, 1 件に 1 つの特徴を集める

層の番号と特徴のまとめ方は, 公開のモデルの部品 (hf.AudioFeatures など) に layer
を書いたときと同じ. ここで比べて選んだ番号は, そのままモデルの定義に書ける
"""
import re
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
from ml_eda import ITEM_STEPS, Data
from ml_modelcontrol import LayerError, build_model, layer_features

from ml_inference.items import match_channels
from ml_inference.learned import item_digest
from ml_inference.sentences import inner

# データの種類ごとの, 特徴を取り出す部品
FEATURE_UNITS = {
    "audio": "hf.AudioFeatures", "image": "hf.ImageFeatures",
    "text": "hf.TextFeatures",
}

# 同じ形の件がたまるのを待つ間に持つ, 件数 (1 回に渡す件数の何倍か) と値の数の
# 上限. 長さが全て違う音でも, 全ての中身をメモリに持たない
WAITING_TIMES = 4
WAITING_VALUES = 2 ** 26

# 1 件ごとの途中の値が数でないときの理由
NOT_FINITE = "層の値に、数でないもの (無限大など) があります。"

# モデルの音の設定を読めないときに, 部品の組み立てを試す標本化の周波数
DEFAULT_RATE = 16000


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
        self.name, self.kind, self.revision = name, kind, revision

        # 読んだ重みの, 配布元での変更の番号 (保存した場所から読むと None). 版の名
        # 前 main が指すものは, 後で変わることがある
        self.commit: Optional[str] = None

        # 前処理に要る値. 音は, モデルが学習した標本化の周波数にそろえる. 文は,
        # モデルが 1 度に読める長さまで使う
        self.rate: Optional[int] = None
        self.tokenizer: Any = None
        self.most: Optional[int] = None
        if kind == "image":
            return
        try:
            library = import_module("transformers")
            options = {"revision": revision, "trust_remote_code": False}
            if kind == "audio":
                self.rate = int(library.AutoFeatureExtractor.from_pretrained(
                    name, **options
                ).sampling_rate)
            else:
                self.tokenizer = library.AutoTokenizer.from_pretrained(
                    name, **options
                )
        except Exception as error:
            # 名前の間違いか, データに合わない種類のモデルか, 設定が無いかは, 部品
            # を組み立てると分かる
            self.build(pretrained=False)
            what = "音の特徴抽出" if kind == "audio" else "文を番号に直す手順"
            raise ValueError(
                f"公開のモデル {name} の、{what}の設定を読めないので、使えませ"
                "ん。別のモデルを選んでください。"
            ) from error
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
            重みの乱数の種

        Returns
        ----------
        module: Any
            評価の状態の部品

        Raises
        ----------
        ValueError
            モデルを読めない場合と, データの種類に合わないモデルの場合
        """
        # 番号を 1 つ書いておくと, 途中の層を選べないモデルは, 計算を始める前に止ま
        # る. 取り出すのは, 書いた番号に依らず全ての層
        params: dict = {"model_name": self.name, "revision": self.revision,
                        "pretrained": pretrained, "layer": 1}
        shape: list = [1, 1]
        if self.kind == "audio":
            params["sampling_rate"] = self.rate or DEFAULT_RATE
        elif self.kind == "image":
            params["resize"], shape = True, [1, 3, 1, 1]
        else:
            shape = [1, 2, 1]
        try:
            model = build_model({
                "format_version": 3, "inputs": {"x": {
                    "shape": shape,
                    "dtype": "int64" if self.kind == "text" else "float32"
                }}, "nodes": {"features": {
                    "unit": FEATURE_UNITS[self.kind], "params": params,
                    "inputs": "x"
                }}, "outputs": {"y": "features:summary"}
            }, seed=seed)
        except ValueError as error:
            # 定義の中の場所でなく, 部品が伝えた理由だけを見せる
            origin = getattr(error, "origin", error)
            if isinstance(origin, LayerError):
                raise origin
            reason = inner(origin) if is_japanese(origin) else (
                "設定か重みのファイルを読めません。保存した場所なら、ファイルが"
                "そろっていて壊れていないかを、Hugging Face の名前なら、インター"
                "ネットにつながっているかを確かめてください"
            )
            raise ValueError(
                f"公開のモデル {self.name} を使えません ({reason})。"
            ) from error
        module = model.nodes["features"].eval()
        if pretrained:
            self.commit = read_commit(self.name, self.revision)

        # 番号の並びを切る長さは, 部品が 1 度に読める長さまで
        limit = getattr(module, "limit", None)
        if self.kind == "text" and limit is not None:
            self.most = min(limit, self.most or limit)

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


def read_commit(name: str, revision: str) -> Optional[str]:
    """
    読んだ公開のモデルの, 配布元での変更の番号を返す関数

    Parameters
    ----------
    name: str
        Hugging Face の名前か, 保存した場所
    revision: str
        版の名前

    Returns
    ----------
    commit: Optional[str]
        番号 (保存した場所から読んだ場合と, 分からない場合は None)
    """
    if Path(name).is_dir():
        return None

    # 読んだファイルは, 変更の番号を名前にしたフォルダに置いてある
    found = import_module("huggingface_hub").try_to_load_from_cache(
        name, "config.json", revision=revision
    )
    commit = Path(found).parent.name if isinstance(found, str) else None

    return commit


def is_japanese(told: Any) -> bool:
    """
    エラーの文が, 画面にそのまま出せる日本語かを返す関数

    Parameters
    ----------
    told: Any
        文 (例外でもよい)

    Returns
    ----------
    fits: bool
        かなのある文なら True. 引用符の中と場所の名前のかなは数えない
    """
    words = re.sub(r"'[^']*'|\"[^\"]*\"|\S*[/\\]\S*", "", str(told))
    fits = any("ぁ" <= letter <= "ヶ" for letter in words)

    return fits


def unread_reason(error: Exception) -> str:
    """
    中身を読めなかった理由の文を返す関数

    Parameters
    ----------
    error: Exception
        読んだときのエラー

    Returns
    ----------
    reason: str
        理由. 画像や音を読むライブラリの英語の文は, 日本語に言い直す
    """
    reason = (
        f"中身を読めません ({inner(error)})。" if is_japanese(error) else
        "中身を読めません。ファイルが壊れているか、読めない形式です。"
    )

    return reason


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

    def tell() -> None:
        if progress is not None:
            progress(done, count)

    def run(rows: list[tuple[int, np.ndarray]]) -> None:
        nonlocal done
        batch = torch.from_numpy(np.stack([array for _, array in rows]))
        spots = [spot for spot, _ in rows]
        try:
            kept = [layer_features(module, batch.to(device))
                    for _, module in sides]
        except LayerError:
            # 層を選べないのは, どの件でも同じ
            raise
        except Exception as error:
            # まとめて計算できなかった件は, 1 件ずつの計算し直し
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
        tell()

    # 読みながら, 同じ形の件がたまるか, 待っている件が増えたら, 件の多い形から計算
    for spot, place in enumerate(places):
        try:
            array = model.prepare(data.load_item(int(place)))
        except Exception as error:
            found.reasons[spot] = unread_reason(error)
            done += 1
            tell()
            continue
        found.digests[spot] = item_digest(array)
        rows = waiting.setdefault(array.shape, [])
        rows.append((spot, array))
        if len(rows) >= batch_size:
            run(waiting.pop(array.shape))
        while waiting and (
            sum(map(len, waiting.values())) >= WAITING_TIMES * batch_size
            or sum(len(rows) * rows[0][1].size for rows in waiting.values())
            >= WAITING_VALUES
        ):
            run(waiting.pop(max(waiting, key=lambda key: len(waiting[key]))))
    for rows in waiting.values():
        run(rows)

    return found
