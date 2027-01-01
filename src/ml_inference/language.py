"""
調整した言語モデルに, 渡した文の続き (問いへの返事など) を書かせる推論パッケージ

学習の後に書かせた文と同じ文になるように, 番号の付け方, 長さの上限, 終わりの印,
重みの型を, 学習のときのまま残す. 公開のモデルの重みと LoRA の重みは, 丸めの差で
違う文になるので足し合わせない
"""
import ast
import datetime as dt
import gc
import json
import shutil
from itertools import islice
from pathlib import Path
from typing import (
    Any, Callable, Iterable, Mapping, NamedTuple, Optional, Sequence, Union
)

import numpy as np
import pandas as pd
import torch
import yaml
from ml_eda import Dataset, is_conversation, read_conversation
from ml_modelcontrol import dump_spec, load_spec
from torch import nn

from ml_inference.bundle import (
    JOINED_LANGUAGE_VERSION, LANGUAGE_BUNDLE_VERSION, Bundle, bundle_notes,
    inside, load_bundle, plan_weights, run_summary
)
from ml_inference.hub_files import copy_hub_settings
from ml_inference.pretrained_steps import PRETRAINED_INSTALL
from ml_inference.units import check_units

# LoRA で足した重みのファイルと, tokenizer と文の書き方の設定を置く所
LORA_FILE, TOKENIZER_DIR = "lora.pt", "tokenizer"
SETTINGS_FILE = "generation_config.json"

# language の欄 (columns は, 2 つ以上の列をつなぐときだけ持つ)
LANGUAGE_KEYS = ("column", "columns", "chat", "system", "max_tokens",
                 "new_tokens", "ends", "lora", "tokenizer", "check")

# つなぐときに間に挟む空の行と, 列の名前の区切り
JOINT, NAME_JOINT = "\n\n", ", "

# 学習のコードが書いた文と比べる件数の上限 (CPU は 1 件に何分もかかる)
CHECKED_TEXTS, CPU_TEXTS = 8, 2

# 長さの上限で書き終えた行の目印を入れる, 結果の表の列
CUT = "cut"

# 続きを書かない行の理由
EMPTY_TEXT = "文が空です。"
BROKEN_TALK = (
    "発言の並びのように見えますが、読めません。role と content を持つ発言を、"
    "JSON の形で書いてください。"
)
TALK_FAULTS = {
    "tool": "道具 (tool) を使う発言があるので、続きを書けません。",
    "role": "役割の名前が user、assistant、system のどれでもない発言があります。",
    "media": "画像や音声など、文でない中身の発言があります。",
    "empty": "中身が空の発言があります。",
    "order": (
        "役割の順が違います。system は先頭だけに置き、その後は user から始めて、"
        "user と assistant を交互に並べてください。"
    )
}
TALK_REFUSED = (
    "モデルの対話の書き方が、この発言の並びを受け付けません (system の発言を持"
    "てないモデルなど)。"
)
NO_TALKS = (
    "このモデルは文の続きを書くように学習したので、発言の並びは渡せません。文"
    "だけを渡してください。"
)
NO_JOINED_TALKS = (
    "このモデルはいくつかの列をつないで 1 つの文として学習したので、発言の並"
    "びは渡せません。文だけを渡してください。"
)
NO_ROOM = (
    "文が長すぎます。モデルが受け取れる長さに届いているので、続きを書けません。"
)
STOPPED = "途中で止めたので、書いていません。"

# つなぐ列が足りない表を渡されたときの文
LOST_COLUMNS = (
    "列「{lost}」がありません。学習のときと同じ名前の列 ({columns}) を持つ表を"
    "渡してください。渡された表の列は、{given} です。"
)

# 進みを受け取れない推論パッケージに progress を渡したときの文
NOT_COUNTED = (
    "進みを受け取る関数 (progress) は、言語モデルの推論パッケージだけに渡せます。"
)


class WrittenText(NamedTuple):
    # text は書いた文, cut は長さの上限で書き終えたか
    text: str
    cut: bool


class LoraLayer(nn.Module):
    # 全結合の層に, 学習で足した 2 つの小さな行列の積を足す層 (元の重みに足し込
    # まず, 学習と同じ順に計算する)
    def __init__(
        self, base: nn.Module, down: torch.Tensor, up: torch.Tensor,
        scale: float
    ):
        # 親クラスのコンストラクタを呼び出す
        super(LoraLayer, self).__init__()

        # 元の層, 小さな行列, 倍率を保存
        self.base = base
        self.down = nn.Linear(down.shape[1], down.shape[0], bias=False,
                              device="meta")
        self.up = nn.Linear(up.shape[1], up.shape[0], bias=False,
                            device="meta")
        self.down.weight = nn.Parameter(down, requires_grad=False)
        self.up.weight = nn.Parameter(up, requires_grad=False)
        self.scale = scale

    @property
    def weight(self) -> torch.Tensor:
        """
        元の層の重みを返す関数 (モデルのコードが, 型や機器を見るために読む)

        Parameters
        ----------
        None

        Returns
        ----------
        weight: torch.Tensor
            元の層の重み
        """
        weight: torch.Tensor = self.base.weight

        return weight

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """
        元の層の値に, 足した行列の値を足す関数

        Parameters
        ----------
        values: torch.Tensor
            層の入力

        Returns
        ----------
        outputs: torch.Tensor
            元の層と同じ型の出力
        """
        outputs = self.base(values)
        added = self.up(self.down(values.to(self.down.weight.dtype)))
        outputs = (outputs + added * self.scale).to(outputs.dtype)

        return outputs


def make_language_bundle(
    path: Union[str, Path], spec: Union[str, Path, dict], network: nn.Module,
    tokenizer: Any, column: Union[str, Sequence[str]], chat: bool,
    max_tokens: int, new_tokens: int, system: Optional[str] = None,
    ends: Optional[Iterable[int]] = None,
    written: Iterable[Mapping[str, Any]] = (),
    run: Union[str, Path, None] = None, name: Optional[str] = None,
    pretrained: Optional[dict] = None, overwrite: bool = False
) -> dict:
    """
    言語モデルから, 続きの文を書かせる推論パッケージを作る関数

    Parameters
    ----------
    path: Union[str, Path]
        作るディレクトリ
    spec: Union[str, Path, dict]
        モデルの定義 (文を書ける部品を 1 つ持つもの) かそのファイル
    network: nn.Module
        定義から組み立てて学習したモデル (LoRA は足したまま渡す)
    tokenizer: Any
        学習に使った Hugging Face の tokenizer
    column: Union[str, Sequence[str]]
        学習で問いに使った列の名前 (2 つ以上つないだなら, つないだ順の並び)
    chat: bool
        文をユーザーの発言として渡すか (False なら文のすぐ後の続きを書く)
    max_tokens: int
        渡す文のトークンの数の上限
    new_tokens: int
        1 件に書かせるトークンの数の上限
    system: Optional[str] = None
        文だけを渡されたときに, 先頭に置く system の発言
    ends: Optional[Iterable[int]] = None
        出たら書き終えるトークンの番号 (省くと tokenizer の終わりの印)
    written: Iterable[Mapping[str, Any]] = ()
        学習の後に書かせた文 (text は渡した文, reply は書いた文). 先頭の何件か
        を書かせ直して比べる (違う文になっても, 注意に残して作る)
    run: Union[str, Path, None] = None
        ML-Found の実験のディレクトリ
    name: Optional[str] = None
        推論パッケージの名前
    pretrained: Optional[dict] = None
        ノードの名前ごとの重みのライセンスの情報
    overwrite: bool = False
        既にある推論パッケージを上書きするか

    Returns
    ----------
    info: dict
        書いた inference.yaml の中身

    Raises
    ----------
    FileExistsError
        ディレクトリが既にあり overwrite が False の場合と, 推論パッケージでな
        い場合
    ValueError
        文を書けるモデルが定義に無い場合と, 重みの形や設定の値が合わない場合
    """
    # 置き換えられるのは前に作った推論パッケージだけ
    final = Path(path).expanduser().resolve()
    if final.exists():
        if not overwrite:
            raise FileExistsError(f"{final} は既にあります。")
        if not (final / "inference.yaml").is_file():
            raise FileExistsError(
                f"{final} は推論パッケージではないので上書きしません。"
            )
    if chat and not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            "モデルの tokenizer に、対話の書き方 (chat_template) がありません。"
            "chat を False にすると、渡した文のすぐ後の続きを書きます。"
        )
    marks = [tokenizer.eos_token_id] if ends is None else ends
    columns = [column] if isinstance(column, str) else list(column)
    joined = len(columns) > 1
    language: dict[str, Any] = {
        "column": NAME_JOINT.join(map(str, columns)),
        **({"columns": columns} if joined else {}),
        "chat": bool(chat), "system": system,
        "max_tokens": int(max_tokens), "new_tokens": int(new_tokens),
        "ends": sorted({int(mark) for mark in marks if mark is not None}),
        "lora": None, "tokenizer": TOKENIZER_DIR, "check": None
    }
    errors = check_language(language, joined)
    if errors:
        raise ValueError("言語モデルの設定のエラー: " + "".join(errors))
    spec_dict = load_spec(spec)
    check_units(spec_dict)
    model = writing_model(network)
    state, layers = split_state(network)

    # 隣の一時ディレクトリに作り, 確かめてから入れ替える
    writing = final.with_name(f".{final.name}.writing")
    if writing.exists():
        shutil.rmtree(writing)
    writing.mkdir(parents=True)
    try:
        # 再配布できない公開の重みは写さず, 使うときに配布元から読む
        weights = writing / "final_model.pt"
        torch.save(state, weights)
        spec_dict, records, kept, notes, external = plan_weights(
            spec_dict, weights, pretrained, True
        )
        if kept is not None and len(kept) < len(state):
            torch.save({key: state[key] for key in kept}, weights)
        # 確かめるときに同じ重みのモデルをもう 1 つ読むので, 写しを先に手放す
        del state
        dump_spec(spec_dict, writing / "model_spec.yaml")
        if layers:
            language["lora"] = LORA_FILE
            torch.save(layers, writing / LORA_FILE)
        tokenizer.save_pretrained(writing / TOKENIZER_DIR)
        # 保存する関数は配られたままの設定でも, 使わない値があると断ることがある
        (writing / TOKENIZER_DIR / SETTINGS_FILE).write_text(
            model.generation_config.to_json_string(), encoding="utf-8"
        )
        notes += copy_hub_settings(spec_dict, None, writing)
        summary = None if run is None else run_summary(
            Path(run).expanduser().resolve()
        )
        info: dict[str, Any] = {
            "format_version": JOINED_LANGUAGE_VERSION if joined
            else LANGUAGE_BUNDLE_VERSION,
            "name": name or final.name,
            "created_at": dt.datetime.now().astimezone().isoformat(),
            "role": "generate",
            "output": {"form": "text"},
            "target": None,
            "procedure": None,
            "model": {
                "spec": "model_spec.yaml", "weights": weights.name,
                "output": None, "kind": "logits", "target_scale": None,
                "pretrained": records, "external": external
            },
            "inputs": {},
            "dataset": None,
            "run": summary,
            "conclusion": {},
            "decision": None,
            "check": None,
            "uncertainty": None,
            "language": language,
            "notes": bundle_notes(
                Dataset(path=writing, info={}, frames={}, recipe={}), summary
            ) + notes
        }
        write_info(writing, info)
        language["check"] = compared_texts(
            load_bundle(writing), written, next(network.parameters()).device
        )
        info["notes"] += check_notes(language["check"])
        write_info(writing, info)
    except Exception:
        shutil.rmtree(writing, ignore_errors=True)
        raise
    if final.exists():
        shutil.rmtree(final)
    writing.rename(final)

    return info


def write_info(place: Path, info: dict) -> None:
    """
    inference.yaml を書く関数

    Parameters
    ----------
    place: Path
        推論パッケージのディレクトリ
    info: dict
        中身

    Returns
    ----------
    None
    """
    (place / "inference.yaml").write_text(
        yaml.safe_dump(info, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )


def writing_model(network: nn.Module) -> Any:
    """
    モデルの中の, 続きの文を書ける transformers のモデルを返す関数

    Parameters
    ----------
    network: nn.Module
        定義から組み立てたモデル

    Returns
    ----------
    model: Any
        文を書けるモデル

    Raises
    ----------
    ValueError
        文を書けるモデルが無い場合
    """
    model = next((module for module in network.modules()
                  if callable(getattr(module, "generate", None))), None)
    if model is None:
        raise ValueError(
            "モデルの定義に、続きの文を書けるモデル (hf.AutoModelForCausalLM) "
            "がありません。"
        )

    return model


def is_lora(module: nn.Module) -> bool:
    """
    LoRA を足した層かを返す関数

    Parameters
    ----------
    module: nn.Module
        層

    Returns
    ----------
    lora: bool
        元の層と, 足した 2 つの行列と, 倍率を持てば True (推論の環境に peft が
        無いことがあるので, 型で比べない)
    """
    lora = all(hasattr(module, key) for key in (
        "base_layer", "lora_A", "lora_B", "scaling"
    ))

    return lora


def split_state(network: nn.Module) -> tuple[dict, dict]:
    """
    モデルの重みを, 元の層の重みと, LoRA で足した重みに分ける関数

    Parameters
    ----------
    network: nn.Module
        学習したモデル

    Returns
    ----------
    state: dict
        LoRA を足す前の名前から重み (cpu)
    layers: dict
        層の名前から, down と up (足した行列) と scale (倍率)

    Raises
    ----------
    ValueError
        1 つの層に LoRA が 2 つ以上あるか, 行列の積のほかの重みも足した場合
    """
    layers, added = {}, set()
    for name, module in network.named_modules():
        if not is_lora(module):
            continue
        names = list(module.lora_A.keys())
        parts = [*module.lora_A.values(), *module.lora_B.values()]
        own = {f"{name}.{key}" for key in module.state_dict()
               if not key.startswith("base_layer.")}
        expected = {f"{name}.{part}.{key}.weight" for key in names
                    for part in ("lora_A", "lora_B")}
        if len(names) != 1 or own != expected or not all(
            isinstance(part, nn.Linear) for part in parts
        ):
            raise ValueError(
                f"層 {name} の LoRA は 2 つの行列の積を 1 組だけ足す形ではあり"
                "ません。まだ推論パッケージにできません。"
            )
        layers[name] = {
            "down": module.lora_A[names[0]].weight.detach().cpu().clone(),
            "up": module.lora_B[names[0]].weight.detach().cpu().clone(),
            "scale": float(module.scaling[names[0]])
        }
        added |= own

    # 入力と出力で同じ重みを使うモデルは, 写した後も同じままにする (分けるとフ
    # ァイルが大きくなるため)
    state: dict[str, torch.Tensor] = {}
    copied: dict[tuple, torch.Tensor] = {}
    for key, value in network.state_dict().items():
        if key in added:
            continue
        mark = (value.data_ptr(), value.shape, value.stride(), value.dtype)
        if mark not in copied:
            copied[mark] = value.detach().cpu().clone()
        state[key.replace(".base_layer.", ".")] = copied[mark]

    return state, layers


def fit_vocabulary(network: nn.Module, state: Mapping) -> None:
    """
    組み立てたモデルの語彙の数を, 学習したモデルに合わせる関数

    Parameters
    ----------
    network: nn.Module
        定義から組み立てたモデル (このモデル自身を書き換える)
    state: Mapping
        重み (名前から値)

    Returns
    ----------
    None
    """
    model = writing_model(network)
    last = model.get_output_embeddings()
    name = next(name for name, module in network.named_modules()
                if module is last)
    weight = state.get(f"{name}.weight")
    if weight is not None and len(weight) != len(last.weight):
        model.resize_token_embeddings(len(weight))


def finish_model(bundle: Bundle, network: nn.Module) -> None:
    """
    組み立てたモデルに, LoRA で足した重みと, 文の書き方の設定を付ける関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    network: nn.Module
        元の重みを読んだモデル (このモデル自身を書き換える)

    Returns
    ----------
    None
    """
    language = bundle.info["language"]
    layers = {} if language["lora"] is None else torch.load(
        inside(bundle.path, language["lora"]), map_location="cpu",
        weights_only=True
    )
    for name, item in layers.items():
        parent, _, child = name.rpartition(".")
        setattr(network.get_submodule(parent), child, LoraLayer(
            network.get_submodule(name), item["down"], item["up"],
            item["scale"]
        ))
    settings = inside(bundle.path, language["tokenizer"])
    writing_model(network).generation_config = (
        tools().GenerationConfig.from_pretrained(settings)
    )


def tools() -> Any:
    """
    transformers を読む関数

    Parameters
    ----------
    None

    Returns
    ----------
    transformers: Any
        読んだライブラリ

    Raises
    ----------
    ImportError
        入っていない場合
    """
    try:
        import transformers
    except ImportError as error:
        raise ImportError(
            "言語モデルの推論パッケージを使うには transformers が必要です。"
            f"{PRETRAINED_INSTALL} で入れてください。"
        ) from error

    return transformers


def read_tokenizer(bundle: Bundle) -> Any:
    """
    推論パッケージの中の tokenizer を読む関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    tokenizer: Any
        tokenizer
    """
    if "tokenizer" not in bundle.cache:
        place = inside(bundle.path, bundle.info["language"]["tokenizer"])
        bundle.cache["tokenizer"] = tools().AutoTokenizer.from_pretrained(
            place, local_files_only=True
        )
    tokenizer = bundle.cache["tokenizer"]

    return tokenizer


def seems_talk(text: str) -> bool:
    """
    文字が, 発言の並びを書いたもののように見えるかを返す関数

    Parameters
    ----------
    text: str
        セルの文字

    Returns
    ----------
    seems: bool
        括弧で始まり, 役割と中身のキーがあれば True
    """
    plain = "".join(text.split()).replace("'", '"')
    seems = plain.startswith(("[{", "{")) and any(
        all(f'"{key}":' in plain for key in keys)
        for keys in (("role", "content"), ("from", "value"))
    )

    return seems


def asked_talk(value: Any) -> tuple[Optional[list[dict]], str]:
    """
    セルの値から, 返事を書く前までの発言の並びを取り出す関数

    Parameters
    ----------
    value: Any
        セルの値

    Returns
    ----------
    messages: Optional[list[dict]]
        役割の名前をそろえた発言. 最後の assistant の発言は, これから書く返事
        なので除く (使えなければ None)
    reason: str
        使えない理由
    """
    if not is_conversation(value):
        broken = isinstance(value, str) and seems_talk(value)
        return None, BROKEN_TALK if broken else ""

    # 決まりは学習のデータと同じにする. 読む関数は答えのある会話だけを受け取る
    # ので, 答えの無い会話には仮の答えを足す
    talk = read_conversation(value)
    if talk.cut or talk.fault == "answer":
        talk = read_conversation([
            *listed_talk(value), {"role": "assistant", "content": "-"}
        ])
    messages = None if talk.fault else talk.messages[:-1]
    reason = TALK_FAULTS.get(talk.fault, BROKEN_TALK) if talk.fault else ""

    return messages, reason


def listed_talk(value: Any) -> list[dict]:
    """
    発言の並びを書いたセルの値を, 書いてあるままの発言の並びにする関数

    Parameters
    ----------
    value: Any
        ML-EDA が発言の並びとして読める値

    Returns
    ----------
    talk: list[dict]
        発言の並び
    """
    if isinstance(value, str):
        # 表を CSV に書くと, 並びは Python の書き方の文字になる
        try:
            value = json.loads(value)
        except ValueError:
            value = ast.literal_eval(value.strip())
    if isinstance(value, dict):
        value = next(item for item in value.values()
                     if not isinstance(item, str) and is_conversation(item))
    talk = list(value)

    return talk


def number_text(
    tokenizer: Any, language: Mapping[str, Any], value: Any
) -> tuple[list[int], str]:
    """
    渡した文か発言の並びを, 学習と同じ決まりで番号の並びにする関数

    Parameters
    ----------
    tokenizer: Any
        tokenizer
    language: Mapping[str, Any]
        推論パッケージの language の欄
    value: Any
        セルの値

    Returns
    ----------
    ids: list[int]
        番号の並び (書かない行は空)
    reason: str
        書かない理由
    """
    talk, reason = asked_talk(value)
    if language.get("columns") and (talk is not None or reason):
        return [], NO_JOINED_TALKS
    if reason:
        return [], reason
    if talk is not None and not language["chat"]:
        return [], NO_TALKS
    if talk is None and (value is None or not str(value).strip()):
        return [], EMPTY_TEXT
    if language["chat"]:
        # 発言の前後の空白は学習と同じく除く. 文の続きは空白に意味があるので
        # 残す
        text = spoken_text(tokenizer, talk or asked_once(
            str(value).strip(), language["system"]
        ))
        if text is None:
            return [], TALK_REFUSED
    else:
        text = str(value)

    # 始まりの印は対話の書き方も付ける. 文の続きを書くときは文の終わりの印を
    # 除く (残すと次の文を書き始める)
    ids = list(tokenizer(
        text, add_special_tokens=not language["chat"]
    )["input_ids"])
    if not language["chat"] and ids[-1:] == [tokenizer.eos_token_id]:
        ids = ids[:-1]
    limit = language["max_tokens"]
    if len(ids) > limit:
        return [], (
            f"文が長すぎます。トークンの数が {len(ids):,} で、上限の {limit:,} "
            "を超えています。"
        )

    return ids, ""


def joined_text(cells: Iterable[Any]) -> str:
    """
    1 つの行の, いくつかの列の文を, 空の行を挟んで 1 つの文につなぐ関数

    学習のコードも同じつなぎ方をする. 変えると学習と違う文を渡してしまう

    Parameters
    ----------
    cells: Iterable[Any]
        つなぐ順に並べた, セルの値

    Returns
    ----------
    text: str
        前後の空白を除いてつないだ文 (欠けた値と空の文は飛ばす)
    """
    parts = ["" if pd.api.types.is_scalar(cell) and pd.isna(cell)
             else str(cell).strip() for cell in cells]
    text = JOINT.join(filter(None, parts))

    return text


def joined_texts(language: Mapping[str, Any], frame: pd.DataFrame
                 ) -> pd.Series:
    """
    渡された表から, 学習のときと同じつなぎ方をした文の列を作る関数

    Parameters
    ----------
    language: Mapping[str, Any]
        推論パッケージの language の欄 (columns を持つもの)
    frame: pd.DataFrame
        渡された表

    Returns
    ----------
    texts: pd.Series
        行ごとの文

    Raises
    ----------
    ValueError
        つなぐ列が足りない場合
    """
    columns = language["columns"]
    lost = [name for name in columns if name not in frame.columns]
    if lost and language["column"] in frame.columns:
        columns, lost = [language["column"]], []
    if lost:
        raise ValueError(LOST_COLUMNS.format(
            lost="」「".join(lost), columns="、".join(columns),
            given="、".join(map(str, frame.columns)) or "ありません"
        ))
    texts = pd.Series([
        joined_text(cells) for cells in zip(*(frame[name] for name in columns))
    ], index=frame.index, dtype=object)

    return texts


def asked_once(text: str, system: Optional[str]) -> list[dict]:
    """
    文 1 つを, ユーザーの発言にする関数

    Parameters
    ----------
    text: str
        文
    system: Optional[str]
        先頭に置く system の発言

    Returns
    ----------
    messages: list[dict]
        発言の並び
    """
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": text})

    return messages


def spoken_text(tokenizer: Any, messages: list[dict]) -> Optional[str]:
    """
    発言の並びを, モデルの対話の書き方の文字にする関数

    Parameters
    ----------
    tokenizer: Any
        tokenizer
    messages: list[dict]
        発言の並び

    Returns
    ----------
    text: Optional[str]
        返事の始まりまでの文字
    """
    # 受け付けない並びのエラーは, モデルごとの書き方の中で起きる
    from jinja2 import TemplateError

    try:
        text: Optional[str] = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except TemplateError:
        text = None

    return text


def write_text(bundle: Bundle, model: Any, ids: list[int]) -> WrittenText:
    """
    番号の並び 1 つの, 続きの文を書かせる関数

    まとめて計算すると丸めの差で違う文になることがあるので, 1 件ずつ書かせる

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    model: Any
        文を書けるモデル (使うデバイスに移したもの)
    ids: list[int]
        渡す番号の並び

    Returns
    ----------
    written: WrittenText
        書いた文と, 長さの上限で書き終えたか
    """
    language, tokenizer = bundle.info["language"], read_tokenizer(bundle)
    given = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        whole = model.generate(
            given, attention_mask=torch.ones_like(given), do_sample=False,
            temperature=None, top_p=None, top_k=None, use_cache=True,
            max_new_tokens=min(language["new_tokens"], room(model, ids)),
            eos_token_id=language["ends"], pad_token_id=language["ends"][0]
        )
    added = whole[0, len(ids):].tolist()
    written = WrittenText(
        tokenizer.decode(added, skip_special_tokens=True),
        added[-1] not in language["ends"]
    )

    return written


def room(model: Any, ids: list[int]) -> int:
    """
    モデルが受け取れる長さの残りを返す関数

    Parameters
    ----------
    model: Any
        文を書けるモデル
    ids: list[int]
        渡す番号の並び

    Returns
    ----------
    count: int
        書けるトークンの数
    """
    longest = getattr(model.config, "max_position_embeddings", None)
    count = 2 ** 31 if longest is None else int(longest) - len(ids)

    return count


def compared_texts(
    bundle: Bundle, written: Iterable[Mapping[str, Any]],
    device: torch.device
) -> Optional[dict]:
    """
    学習のコードが書いた文と, 推論パッケージが書く文を比べる関数

    CPU では丸めの差で違う文を書くことがあるので, 中身が正しいかは学習と同じ機
    器で, 使うときに同じ文になるかは CPU で確かめる

    Parameters
    ----------
    bundle: Bundle
        作った推論パッケージ
    written: Iterable[Mapping[str, Any]]
        make_language_bundle の written
    device: torch.device
        学習したモデルのある機器

    Returns
    ----------
    check: Optional[dict]
        device (学習と同じ機器), count (比べた件数), same (同じ文だった件数),
        cpu (CPU の count と same), reason (比べられなかった理由). 比べる件を渡
        さなければ None
    """
    rows = list(islice(written, CHECKED_TEXTS))
    if not rows:
        return None

    # 学習に使い終わったメモリを返してから, もう 1 つのモデルを載せる
    free_memory(device)
    if device.type == "cpu":
        count, same, reason = same_texts(bundle, rows[:CPU_TEXTS], "cpu")
        return {"device": "cpu", "count": count, "same": same, "cpu": None,
                "reason": reason}
    try:
        count, same, reason = same_texts(bundle, rows, str(device))
    except RuntimeError as error:
        # 学習したモデルがまだ GPU にあるので, もう 1 つは載らないことがある
        count, same, reason = 0, 0, (
            f"学習と同じ機器 ({device.type}) で書かせられませんでした "
            f"({type(error).__name__})"
        )
    given, equal, fault = same_texts(bundle, rows[:CPU_TEXTS], "cpu")
    check = {"device": device.type, "count": count, "same": same,
             "cpu": {"count": given, "same": equal}, "reason": reason or fault}

    return check


def same_texts(
    bundle: Bundle, rows: list[Mapping[str, Any]], device: str
) -> tuple[int, int, Optional[str]]:
    """
    推論パッケージが, 学習のコードと同じ文を書いた件数を数える関数

    Parameters
    ----------
    bundle: Bundle
        作った推論パッケージ
    rows: list[Mapping[str, Any]]
        比べる件 (make_language_bundle の written)
    device: str
        使うデバイス

    Returns
    ----------
    count: int
        比べた件数
    same: int
        同じ文だった件数
    reason: Optional[str]
        比べられなかった件の理由
    """
    texts = pd.Series([row["text"] for row in rows], dtype=object)
    columns, keep, reasons = write_rows(bundle, texts, device)
    expected = [row["reply"] for row, kept in zip(rows, keep) if kept]
    same = sum(text == reply for text, reply in zip(columns["prediction"],
                                                    expected))

    return len(expected), same, next(filter(None, reasons), None)


def check_notes(check: Optional[Mapping[str, Any]]) -> list[str]:
    """
    学習の後に書いた文と違ったときの, 注意の文を返す関数

    Parameters
    ----------
    check: Optional[Mapping[str, Any]]
        compared_texts の結果

    Returns
    ----------
    notes: list[str]
        注意の文
    """
    if check is None:
        return []
    notes, count, cpu = [], check["count"], check["cpu"]
    lost, moved = count - check["same"], cpu and cpu["count"] - cpu["same"]
    if lost:
        notes.append(
            f"学習と同じ機器 ({check['device']}) で書かせても、学習の後に書かせ"
            f"た文と比べた {count} 件のうち {lost} 件で、違う文になりました。使"
            "う前に、書いた文を読んで確かめてください。"
        )
    if moved:
        notes.append((
            f"学習と同じ機器 ({check['device']}) では、比べた {count} 件とも、学"
            "習の後に書かせた文と同じでした。" if count and not lost else ""
        ) + (
            f"CPU では、{cpu['count']} 件のうち {moved} 件が違う文になりました"
            "。学習の後と同じ文にするには、学習と同じ機器で推論してください。"
        ))
    if check["reason"]:
        notes.append(
            "学習の後に書かせた文と比べられない件がありました (理由: "
            f"{check['reason'].rstrip('。')})。"
        )

    return notes


def write_rows(
    bundle: Bundle, values: pd.Series, device: str,
    progress: Optional[Callable[[int, int], Any]] = None
) -> tuple[dict, np.ndarray, list[str]]:
    """
    行ごとに, 続きの文を書かせる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    values: pd.Series
        文か発言の並びの列
    device: str
        使うデバイス
    progress: Optional[Callable[[int, int], Any]] = None
        1 件を書き終えるたびに, 書き終えた件数と書く行の件数を渡して呼ぶ関数
        (False を返すと残りの行を飛ばす)

    Returns
    ----------
    columns: dict
        書いた行だけの, prediction (書いた文) と cut (長さの上限で書き終えたか)
    keep: np.ndarray
        行ごとの, 書いたか
    reasons: list[str]
        行ごとの, 書かなかった理由 (書いた行は空)
    """
    language, tokenizer = bundle.info["language"], read_tokenizer(bundle)
    network = bundle.model().to(device)
    model = writing_model(network)
    found = [number_text(tokenizer, language, value) for value in values]
    reasons = [reason or (NO_ROOM if room(model, ids) < 1 else "")
               for ids, reason in found]
    rows = [row for row, reason in enumerate(reasons) if not reason]
    written: list[WrittenText] = []
    for count, row in enumerate(rows):
        if progress is not None and progress(count, len(rows)) is False:
            for left in rows[count:]:
                reasons[left] = STOPPED
            break
        written.append(write_text(bundle, model, found[row][0]))
    else:
        if progress is not None:
            progress(len(rows), len(rows))
    network.to("cpu")
    free_memory(device)
    columns = {"prediction": [item.text for item in written],
               CUT: [item.cut for item in written]}
    keep = np.array([not reason for reason in reasons], dtype=bool)

    return columns, keep, reasons


def free_memory(device: Union[str, torch.device]) -> None:
    """
    使い終わった GPU のメモリを, OS に返す関数

    PyTorch はメモリを持ち続けるので, 返さないと推論パッケージを作る所で, 学習
    の間よりも多くのメモリが要る

    Parameters
    ----------
    device: Union[str, torch.device]
        使っていた機器 (cpu なら何もしない)

    Returns
    ----------
    None
    """
    kind = torch.device(device).type
    if kind == "cpu":
        return
    gc.collect()
    holder = {"cuda": torch.cuda, "mps": torch.mps}.get(kind)
    if holder is not None:
        holder.empty_cache()


def language_of_bundle(bundle: Bundle) -> dict:
    """
    言語モデルの推論パッケージの, 文の渡し方と書かせ方を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    language: dict
        inference.yaml の language と同じ column, chat, system, max_tokens,
        new_tokens, check と, 問いに使う列の並び (columns), 画面に出す説明の文
        (sentences)
    """
    keys = ("column", "chat", "system", "max_tokens", "new_tokens", "check")
    language = {key: bundle.info["language"][key] for key in keys}
    columns = bundle.info["language"].get("columns")
    language["columns"] = list(columns or [language["column"]])
    way = (
        "渡した文を、ユーザーの発言としてモデルに渡し、返事を書かせます。" + (
            "" if columns else "発言の並び (role と content) を渡すと、その続き"
            "の返事を書かせます。"
        ) if language["chat"] else
        "渡した文のすぐ後の続きを、モデルに書かせます。"
    )
    joint = [
        f"列「{'」「'.join(columns)}」を、この順に空の行を挟んでつなぎ、1 つの"
        "文にして渡します。空の列は飛ばします。"
    ] if columns else []
    sentences = joint + [way] + ([
        "文だけを渡したときは、学習した会話と同じ system の発言「"
        f"{language['system']}」を先頭に置きます。"
    ] if language["system"] else [])
    sentences.append(
        f"1 件に渡せる長さは {language['max_tokens']:,} トークンまで、書かせる長"
        f"さは {language['new_tokens']:,} トークンまでです。同じ文を渡すと、いつ"
        "も同じ文を書きます。"
    )
    language["sentences"] = sentences

    return language


def language_sentences(bundle: Bundle, prediction: pd.DataFrame) -> list[str]:
    """
    結果に添える, 途中で止めたかと切れた文があるかの文を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    prediction: pd.DataFrame
        predict の表

    Returns
    ----------
    sentences: list[str]
        画面の文
    """
    left = int((prediction["reason"] == STOPPED).sum())
    sentences = [
        f"途中で止めたので、残りの {left:,} 件は書いていません。"
    ] if left else []
    count = sum(value is True for value in prediction[CUT])
    limit = bundle.info["language"]["new_tokens"]
    sentences += [
        f"{count:,} 件の文は長さの上限の {limit:,} トークンに届いたので、途中"
        f"で切れています。その行は表の {CUT} の列が True です。"
    ] if count else []

    return sentences


def check_language(language: Any, joined: bool) -> list[str]:
    """
    推論パッケージの language の欄の形を確かめる関数

    Parameters
    ----------
    language: Any
        inference.yaml の language
    joined: bool
        2 つ以上の列をつなぐ推論パッケージか

    Returns
    ----------
    errors: list[str]
        エラーの一覧
    """
    if not isinstance(language, dict):
        return ["language は辞書にしてください。"]
    errors = []
    unknown = [str(key) for key in language if key not in LANGUAGE_KEYS]
    if unknown:
        errors.append(
            f"language に知らない項目があります: {'、'.join(unknown)}。"
        )
    for key in ("column", "tokenizer"):
        if not isinstance(language.get(key), str) or not language[key]:
            errors.append(f"language.{key} に文字が必要です。")
    columns = language.get("columns")
    if joined and not (
        isinstance(columns, list) and len(columns) > 1
        and all(isinstance(name, str) and name for name in columns)
        and len(set(columns)) == len(columns)
    ):
        errors.append(
            "language.columns に、つなぐ列の名前を、重ならないように 2 つ以上並"
            "べてください。"
        )
    elif not joined and "columns" in language:
        errors.append(
            "language.columns は 2 つ以上の列をつなぐ推論パッケージだけに"
            f"書いてください (バージョンは {JOINED_LANGUAGE_VERSION})。"
        )
    if not isinstance(language.get("chat"), bool):
        errors.append("language.chat は true か false にしてください。")
    for key in ("system", "lora"):
        if not isinstance(language.get(key), (str, type(None))):
            errors.append(f"language.{key} は文字か null にしてください。")
    for key in ("max_tokens", "new_tokens"):
        value = language.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            errors.append(f"language.{key} は 1 以上の整数にしてください。")
    ends = language.get("ends")
    if not isinstance(ends, list) or not ends or not all(
        isinstance(mark, int) and not isinstance(mark, bool) and mark >= 0
        for mark in ends
    ):
        errors.append(
            "language.ends に、書き終える所のトークンの番号が 1 つ以上必要です。"
        )

    return errors
