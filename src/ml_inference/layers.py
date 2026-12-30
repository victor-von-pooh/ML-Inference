"""
公開のモデルに評価のデータを通し, 全ての層の, 1 件に 1 つの特徴を集める

層の番号と特徴のまとめ方は, 公開のモデルの部品 (hf.AudioFeatures など) に layer
を書いたときと同じ. ここで比べて選んだ番号は, そのままモデルの定義に書ける
"""
import json
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
from ml_eda import ITEM_STEPS, Data
from ml_modelcontrol import (
    LayerError, ModelLayers, build_model, gated_error, hub_read_error,
    layer_features
)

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

# データの種類ごとの, 前処理の設定の呼び方
SETTING_NAMES = {
    "audio": "音の特徴抽出", "image": "画像の前処理",
    "text": "文を番号に直す手順"
}

# 組み立てる前にそろえるファイル. 重みは, transformers が選ぶ順で始めにあるもの
WEIGHT_FILES = (
    "model.safetensors", "model.safetensors.index.json",
    "pytorch_model.bin", "pytorch_model.bin.index.json"
)
SETTING_ENDS = (".json", ".txt", ".model")

# 配布元のファイルの一覧を待つ秒数
LIST_WAIT = 10


@dataclass
class LayerValues:
    # 層の名前から, 部品の名前 (公開のモデルそのものなら空) と, 中の層の番号 (部品
    # の出口なら None)
    parts: dict[str, tuple[str, Optional[int]]] = field(default_factory=dict)
    # 層の名前から, 件ごとの特徴 (渡した件の数, 特徴). 読めなかった件は 0
    trained: dict[str, np.ndarray] = field(default_factory=dict)
    # 同じ形で重みが乱数のモデルの, 層の名前から件ごとの特徴 (比べないなら空)
    untrained: dict[str, np.ndarray] = field(default_factory=dict)
    # 件ごとの, 読めなかった理由 (読めた件は空の文字)
    reasons: list[str] = field(default_factory=list)
    # 件ごとの, モデルに渡した値の指紋 (読めなかった件は None)
    digests: list[Optional[bytes]] = field(default_factory=list)
    # 特徴を取り出せなかった層の名前から, 理由
    skipped: dict[str, str] = field(default_factory=dict)


class LayerSide:
    def __init__(
        self, count: int, models: list, compute: Callable[..., ModelLayers],
        device: str = "cpu",
        progress: Optional[Callable[[int, int], None]] = None
    ):
        # 件数, 学習したモデルと (比べるなら) 重みが乱数のモデル, 特徴を取り出す関
        # 数, デバイス, 進み具合を受け取る関数を保存
        self.count = count
        self.models = [model.to(device) for model in models]
        self.compute = compute
        self.device = device
        self.progress = progress
        self.done = 0
        self.found = LayerValues(reasons=[""] * count, digests=[None] * count)

    def tell(self, count: int) -> None:
        """
        終わった件数を足して知らせる関数

        Parameters
        ----------
        count: int
            終わった件数

        Returns
        ----------
        None
        """
        self.done += count
        if self.progress is not None:
            self.progress(self.done, self.count)

    def refuse(self, spot: int, reason: str) -> None:
        """
        1 件を, 読めなかった理由を付けて飛ばす関数

        Parameters
        ----------
        spot: int
            件の位置
        reason: str
            理由

        Returns
        ----------
        None
        """
        self.found.reasons[spot] = reason
        self.tell(1)

    def run(self, spots: list[int], inputs: list[torch.Tensor]) -> None:
        """
        何件かを計算し, 層ごとの特徴を書き込む関数

        Parameters
        ----------
        spots: list[int]
            件の位置
        inputs: list[torch.Tensor]
            モデルの入力の順の, 先頭が件の軸の値

        Returns
        ----------
        None

        Raises
        ----------
        LayerError
            途中の層を選べないモデルの場合
        """
        given = [value.to(self.device) for value in inputs]
        try:
            kept = [self.compute(model, *given) for model in self.models]
        except LayerError:
            # 層を選べないのは, どの件でも同じ
            raise
        except Exception as error:
            # まとめて計算できなかった件は, 1 件ずつの計算し直し
            if len(spots) > 1:
                for row, spot in enumerate(spots):
                    self.run([spot], [value[row:row + 1] for value in inputs])
                return
            self.refuse(spots[0], f"計算できません ({inner(error)})。")
            return
        found = self.found
        for row, spot in enumerate(spots):
            arrays = tuple(value[row].numpy() for value in inputs)
            found.digests[spot] = item_digest(
                arrays[0] if len(arrays) == 1 else arrays
            )
        for store, layers in zip((found.trained, found.untrained), kept):
            found.skipped.update({
                layer_name(*place): reason
                for place, reason in layers.skipped.items()
            })
            for (part, number), value in layers.found.items():
                name = layer_name(part, number)
                found.parts[name] = (part, number)
                table = store.setdefault(name, np.zeros(
                    (self.count, value.shape[1]), dtype=np.float32
                ))
                table[spots] = value.float().cpu().numpy()
            for spot, fine in zip(spots, finite_rows(layers.found)):
                if not fine:
                    found.reasons[spot] = NOT_FINITE
        self.tell(len(spots))


def layer_name(part: str, number: Optional[int]) -> str:
    """
    層を 1 つに決める名前を返す関数

    Parameters
    ----------
    part: str
        部品の名前 (公開のモデルそのものなら空)
    number: Optional[int]
        中の層の番号 (部品の出口なら None)

    Returns
    ----------
    name: str
        名前
    """
    name = ":".join(filter(None, [
        part, None if number is None else str(number)
    ]))

    return name


def gathered_layers(side: LayerSide) -> LayerValues:
    """
    集め終えた特徴を, どの件でも取り出せた層だけにして返す関数

    Parameters
    ----------
    side: LayerSide
        全ての件を計算した後の入れ物

    Returns
    ----------
    found: LayerValues
        層ごとの特徴

    Raises
    ----------
    ValueError
        計算できた件があるのに, 特徴を取り出せる層が 1 つも無い場合
    """
    # 件を分けて渡した回の一部でだけ取り出せなかった層は, 数がそろわないので除く
    found = side.found
    for name in found.skipped:
        for store in (found.parts, found.trained, found.untrained):
            store.pop(name, None)
    if not found.parts and any(found.digests):
        told = "".join(sorted(set(found.skipped.values())))
        raise ValueError(
            f"{told}このモデルには、特徴を取り出せる層がありません。"
        )

    return found


class PublicModel:
    def __init__(
        self, name: str, kind: str, revision: str = "main",
        ready: Optional[Callable[[], None]] = None
    ):
        # モデルの名前, データの種類, リビジョンを保存. ready は, 配布元のファイル
        # がそろって, 組み立て始める前に呼ぶ関数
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

        # 設定で名前を決めてある, 重みのファイル (決めていなければ None)
        self.named: Optional[str] = None

        # 使えないモデルの大きな重みを取らないように, 設定だけを先に読む
        try:
            self.read_settings()
            problem = None
        except Exception as error:
            problem = error
        if self.rate is not None and self.rate < 1:
            raise ValueError(
                f"公開のモデル {name} の、{SETTING_NAMES[kind]}の周波数が 1 以"
                "上の整数ではないので、使えません。別のモデルを選んでください。"
            )
        if problem is None:
            fetch_files(name, revision, self.named)
        if ready is not None:
            ready()
        if problem is not None:
            # 名前の間違いか, データに合わない種類のモデルか, 設定が無いかは, 部品
            # を組み立てると分かる (理由だけが要るので, 重みの場所は取らない)
            with torch.device("meta"):
                self.build(pretrained=False)
            raise ValueError(
                f"公開のモデル {name} の、{SETTING_NAMES[kind]}の設定を読めな"
                "いので、使えません。別のモデルを選んでください。"
            ) from problem

    def read_settings(self) -> None:
        """
        モデルと前処理の設定を読み, 前処理に要る値を覚える関数

        Parameters
        ----------
        None

        Returns
        ----------
        None

        Raises
        ----------
        Exception
            設定を読めない場合 (読むライブラリの例外のまま)
        """
        library = import_module("transformers")
        options = {"revision": self.revision, "trust_remote_code": False}
        config = library.AutoConfig.from_pretrained(self.name, **options)
        self.named = getattr(config, "transformers_weights", None)
        if self.kind == "image":
            library.AutoImageProcessor.from_pretrained(self.name, **options)
        elif self.kind == "audio":
            # 1 以上の整数でない周波数は, 使えない印として 0 にする
            rate = library.AutoFeatureExtractor.from_pretrained(
                self.name, **options
            ).sampling_rate
            usable = isinstance(rate, (int, float)) and rate % 1 == 0
            self.rate = max(int(rate), 0) if usable else 0
        else:
            self.tokenizer = library.AutoTokenizer.from_pretrained(
                self.name, **options
            )
            # 語の表のファイルが無いと, 印だけ (語の頭の印 ▁ が入ることもある) の
            # 表ができて, どの語も同じ番号になる
            marks = set(self.tokenizer.all_special_tokens)
            if all(word in marks or not word.strip("▁")
                   for word in self.tokenizer.get_vocab()):
                raise ValueError("語の表がありません。")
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
                "設定か重みを読めないか、対応していない種類のモデルです。保存し"
                "た場所なら、ファイルがそろっていて壊れていないかを、Hugging "
                "Face の名前なら、インターネットにつながっているかを確かめてくだ"
                "さい。それでも使えなければ、別のモデルを選んでください"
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


def fetch_files(
    name: str, revision: str, named: Optional[str] = None
) -> None:
    """
    公開のモデルの設定と重みのファイルを, 組み立てる前に手元にそろえる関数

    重みが大きいと何分もかかる. 組み立てる間は, 計算に使う数の型と乱数の種がプロ
    グラム全体で変わるので, 呼ぶ側がほかの計算を止められるように分けておく. 重み
    が手元に無いまま組み立てると, ほかの計算を止めたまま取り直すことになるので, こ
    こで断る. 前に取った重みがあれば, 配布元につながらなくても使える

    Parameters
    ----------
    name: str
        Hugging Face の名前か, 保存した場所
    revision: str
        版の名前
    named: Optional[str] = None
        設定で名前を決めてある, 重みのファイル

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        重みを取れず, 手元にも無い場合
    """
    if Path(name).expanduser().is_dir():
        return
    hub = import_module("huggingface_hub")
    choices = WEIGHT_FILES if named is None else (named,)
    try:
        listed = hub.model_info(name, revision=revision, timeout=LIST_WAIT)
        files = [item.rfilename for item in listed.siblings]
        wanted = {file for file in files
                  if "/" not in file and file.endswith(SETTING_ENDS)}
        weights = next((file for file in choices if file in files), "")
        if weights.endswith(".index.json"):
            # 分けて保存した重みは, 一覧に書かれたファイルを全て
            index = Path(hub.hf_hub_download(name, weights, revision=revision))
            wanted.update(json.loads(index.read_text())["weight_map"].values())
        elif weights:
            wanted.add(weights)
        hub.snapshot_download(
            name, revision=revision, allow_patterns=sorted(wanted)
        )
    except Exception as error:
        config = hub.try_to_load_from_cache(
            name, "config.json", revision=revision
        )
        if not isinstance(config, str) or not has_weights(
            Path(config).parent, choices
        ):
            # 申請制か, 使わない設定か, つながらないかが分かれば, その直し方
            known = gated_error(error) or hub_read_error(error, name)
            if known is not None:
                raise ValueError(
                    f"公開のモデル {name} を使えません ({inner(known)})。"
                ) from error
            raise ValueError(
                f"公開のモデル {name} の重みを、配布元から取れませんでした。イン"
                "ターネットにつながっているかと、ディスクの空きを確かめて、もう一"
                "度試してください。"
            ) from error


def has_weights(folder: Path, choices: Sequence[str]) -> bool:
    """
    取ったファイルの置き場所に, モデルの重みがそろっているかを返す関数

    Parameters
    ----------
    folder: Path
        1 つの版のファイルの置き場所 (取り終えたファイルだけがある)
    choices: Sequence[str]
        重みのファイルの名前 (選ぶ順)

    Returns
    ----------
    ready: bool
        重みのファイルがそろっているか
    """
    file = next((folder / name for name in choices
                 if (folder / name).exists()), None)
    if file is None:
        ready = False
    elif file.suffix == ".json":
        # 分けて保存した重みは, 一覧に書かれたファイルが全てあるか (一覧が壊れてい
        # れば, そろっていない)
        try:
            parts = set(json.loads(file.read_text())["weight_map"].values())
        except (ValueError, TypeError, KeyError, AttributeError):
            return False
        ready = all((folder / part).exists() for part in parts)
    else:
        ready = True

    return ready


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
        句点のある文なら True. 英語の文にもファイルの名前のかなが入るので, かな
        では決めない
    """
    fits = "。" in str(told)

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
        層から (件数, 特徴) の値

    Returns
    ----------
    finite: np.ndarray
        件ごとの真偽値 (層が無ければ空)
    """
    if not found:
        return np.zeros(0, dtype=bool)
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
        終わった件数と全ての件数を受け取る関数. モデルを組み立て終えたときにも 0
        件と知らせる

    Returns
    ----------
    found: LayerValues
        places の順の, 層ごとの特徴と読めなかった理由

    Raises
    ----------
    LayerError
        途中の層を選べないモデルの場合
    """
    def compute(module: Any, batch: torch.Tensor) -> ModelLayers:
        layers = ModelLayers(found={
            ("", number): value
            for number, value in layer_features(module, batch).items()
        })
        return layers

    models = [model.build()]
    if untrained:
        models.append(model.build(False, seed))
    side = LayerSide(len(places), models, compute, device, progress)
    side.tell(0)
    waiting: dict[tuple, list[tuple[int, np.ndarray]]] = {}

    def run(rows: list[tuple[int, np.ndarray]]) -> None:
        side.run([spot for spot, _ in rows], [
            torch.from_numpy(np.stack([array for _, array in rows]))
        ])

    # 読みながら, 同じ形の件がたまるか, 待っている件が増えたら, 件の多い形から計算
    for spot, place in enumerate(places):
        try:
            array = model.prepare(data.load_item(int(place)))
        except Exception as error:
            side.refuse(spot, unread_reason(error))
            continue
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
    found = gathered_layers(side)

    return found
