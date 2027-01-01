"""
式で求めた値を音として書き, 学習と違う周波数の音に気付くための部分

数の並びだけからは, 音かどうかもサンプリング周波数も分からない. ML-Found が, 学
習に使った音のデータから決めて実験に残すので, それを推論パッケージに写す
"""
from typing import TYPE_CHECKING, Any, Mapping, Optional

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 推論パッケージの出力の欄のうち, 求めた音の書き方の項目 (サンプリング周波数, サ
# ンプルの並ぶ軸, チャンネルを別々の音とみなすか)
SOUND_KEYS = ("rate", "axis", "apart")

# 予測の表の, 音が割れないように掛けた倍率の列
GAIN = "gain"


def is_count(value: Any, least: int) -> bool:
    """
    決まった数以上の整数かを返す関数

    Parameters
    ----------
    value: Any
        確かめる値
    least: int
        一番小さい数

    Returns
    ----------
    counted: bool
        整数で, least 以上なら True
    """
    counted = isinstance(value, int) and not isinstance(value, bool) and (
        value >= least
    )

    return counted


def add_sounds(
    output: dict, inputs: dict, item: tuple[tuple, str],
    sound: Optional[Mapping], rates: Optional[Mapping]
) -> tuple[dict, dict]:
    """
    推論パッケージの出力と入力の欄に, 音の決まりを足す関数

    Parameters
    ----------
    output: dict
        式の定義から決めた出力の欄
    inputs: dict
        式の定義から決めた入力の欄
    item: tuple[tuple, str]
        式の値の 1 件の形と型
    sound: Optional[Mapping]
        値を音として書く決まり (SOUND_KEYS の項目. 音でなければ None)
    rates: Optional[Mapping]
        入力の名前から, 学習に使った音のサンプリング周波数 (無ければ None)

    Returns
    ----------
    output: dict
        音として書く値なら, form が audio で shape と SOUND_KEYS を持つ欄
    inputs: dict
        周波数の分かる入力に rate を足した欄

    Raises
    ----------
    ValueError
        音の決まりが, 値の形か入力の名前と合わない場合
    """
    if sound is not None:
        output = sound_output(item, sound)
    rates = rates or {}
    if not all(name in inputs and is_count(rate, 1)
               for name, rate in rates.items()):
        raise ValueError(
            "学習に使った音のサンプリング周波数 (rates) は、式の入力の名前から "
            f"1 以上の整数にしてください (今は {dict(rates)})。"
        )
    inputs = {
        name: {**given, "rate": rates[name]} if name in rates else given
        for name, given in inputs.items()
    }

    return output, inputs


def sound_output(item: tuple[tuple, str], sound: Mapping) -> dict:
    """
    音として書く値の, 出力の欄を返す関数

    Parameters
    ----------
    item: tuple[tuple, str]
        式の値の 1 件の形と型
    sound: Mapping
        値を音として書く決まり

    Returns
    ----------
    output: dict
        form (audio), shape と, SOUND_KEYS の項目

    Raises
    ----------
    ValueError
        決まりが値の形と合わない場合
    """
    shape, dtype = item
    rate, axis, apart = (sound.get(key) for key in SOUND_KEYS)
    if not (
        dtype.startswith("float") and len(shape) in (1, 2)
        and is_count(rate, 1) and is_count(axis, 0) and axis < len(shape)
        and isinstance(apart, bool) and not (apart and len(shape) == 1)
    ):
        raise ValueError(
            "求めた値を音として書く決まり (sound) が、値の形と合いません。値は"
            "軸が 1 本か 2 本の実数、rate は 1 以上の整数、axis はサンプルの"
            "並ぶ軸の番号、apart は true か false にしてください "
            f"(値の形は {shape}、型は {dtype}、sound は {dict(sound)})。"
        )
    output = {"form": "audio", "shape": [*shape], "rate": rate, "axis": axis,
              "apart": apart}

    return output


def kept_sound(bundle: "Bundle") -> Optional[dict]:
    """
    推論パッケージの出力の欄から, 音として書く決まりを取り出す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    sound: Optional[dict]
        SOUND_KEYS の項目 (書いていなければ None)
    """
    output = bundle.output_info
    sound = {key: output.get(key) for key in SOUND_KEYS} if (
        bundle.from_formula and "rate" in output
    ) else None

    return sound


def kept_rates(inputs: Mapping) -> dict:
    """
    推論パッケージの入力の欄から, 学習に使った音の周波数を取り出す関数

    Parameters
    ----------
    inputs: Mapping
        入力の欄

    Returns
    ----------
    rates: dict
        入力の名前から周波数
    """
    rates = {name: given["rate"] for name, given in inputs.items()
             if "rate" in given}

    return rates


def track_count(bundle: "Bundle") -> Optional[int]:
    """
    1 件の音のファイルに, 別々の音がいくつ入るかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    count: Optional[int]
        音の数 (1 つの音か, 左右の音なら None)
    """
    sound = kept_sound(bundle)
    count = bundle.output_info["shape"][1 - sound["axis"]] if (
        sound is not None and sound["apart"]
    ) else None

    return count


def sound_columns(values: np.ndarray, output: Mapping) -> dict:
    """
    式で求めた値を, WAV に書ける 1 件ごとの波形の列にする関数

    WAV は -1 から 1 を超えると音が割れるので, 超えた件は全体を小さくする

    Parameters
    ----------
    values: np.ndarray
        件を先頭に並べた値
    output: Mapping
        出力の欄

    Returns
    ----------
    columns: dict
        output (1 件ごとの (チャンネル, サンプル) の波形), seconds (秒),
        gain (掛けた倍率. 小さくしなかった件は 1) の列

    Raises
    ----------
    ValueError
        値の形が出力の欄と違う場合
    """
    shape, axis = tuple(output["shape"]), output["axis"]
    if len(values) and values.shape[1:] != shape:
        raise ValueError(
            f"式の値の 1 件の形 {values.shape[1:]} が、推論パッケージに書いた"
            f"形 {shape} と違います。"
        )
    waves, gains = [], []
    for value in values:
        wave = np.moveaxis(np.asarray(value, dtype=np.float32), axis, -1)
        # 数でない値のある件は, 後で理由を付けて飛ばす
        with np.errstate(invalid="ignore"):
            gain = 1 / max(1.0, float(np.abs(wave).max()))
            waves.append(np.atleast_2d(wave) * np.float32(gain))
        gains.append(gain)
    columns = {"output": waves, "seconds": [
        shape[axis] / output["rate"]
    ] * len(waves), GAIN: gains}

    return columns


def sound_sentences(
    bundle: "Bundle", prediction: pd.DataFrame
) -> list[str]:
    """
    求めた音の結果に添える文を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    prediction: pd.DataFrame
        予測の表

    Returns
    ----------
    sentences: list[str]
        音を小さくした件の数と, 1 つのファイルに別々の音が入ることの文 (どちら
        も無ければ空)
    """
    if kept_sound(bundle) is None:
        return []
    sentences = []
    tracks = track_count(bundle)
    if tracks is not None:
        sentences.append(
            f"1 件の音のファイルには、別々の音が {tracks} つ、チャンネルに"
            "分かれて入っています。"
        )
    gains = pd.to_numeric(prediction[GAIN], errors="coerce")
    turned = int((gains < 1).sum())
    if turned:
        sentences.append(
            f"大きい値で音が割れないように、{turned:,} 件の音を小さくして"
            f"います。掛けた倍率は、結果の表の {GAIN} の列にあります。"
        )

    return sentences


def heard_rate(
    bundle: "Bundle", material: Optional[str] = None
) -> Optional[int]:
    """
    渡された音が, 学習と同じサンプリング周波数かを比べる相手を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    material: Optional[str] = None
        足した入力データの名前 (先頭の入力データなら None)

    Returns
    ----------
    rate: Optional[int]
        学習に使った音の周波数 (分からないときと, 学習と同じ前処理が周波数を
        そろえるときは None)
    """
    if not bundle.from_formula:
        return None
    recipe = bundle.dataset.recipe or {}
    part = recipe if material is None else next(
        part for part in recipe["materials"] if part["name"] == material
    )
    if any(step.get("op") == "resample"
           for step in part.get("item_steps") or []):
        return None
    rate = next((
        given["rate"] for given in bundle.info["inputs"].values()
        if "rate" in given and given.get("material") == material
    ), None)

    return rate


def rate_gap(item: Any, rate: Optional[int]) -> str:
    """
    音の周波数が学習と違うときの, 計算しない理由を返す関数

    長さが同じでも, 学習した音と高さも速さも違う音として読むことになる

    Parameters
    ----------
    item: Any
        読み込んだ 1 件 (音なら, samples と sample_rate の辞書)
    rate: Optional[int]
        学習に使った音の周波数 (比べなければ None)

    Returns
    ----------
    reason: str
        理由と直し方の文 (同じか, 比べられなければ空)
    """
    found = item.get("sample_rate") if isinstance(item, dict) else None
    reason = "" if None in (found, rate) or found == rate else (
        f"サンプリング周波数が {found:,} Hz で、学習の {rate:,} Hz と違います。"
        f"{rate:,} Hz に変えた音を渡してください。"
    )

    return reason
