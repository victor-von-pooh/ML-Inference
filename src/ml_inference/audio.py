"""
音声の出力. 出力の波形を正解と比べる SI-SDR と, 波形の wav への書き出し

SI-SDR は雑音の除去のように, 入力も出力も音声の課題の判定の数. 推論の
段階 (truth_metric) と学習のスクリプト (ML-Quest の音声の出力の部品) が
同じ関数で数える
"""
import wave
from pathlib import Path
from typing import Any, Union

import numpy as np

# 0 での割り算を避けるために, 正解と雑音の強さに足す小さな値
SI_SDR_EPS = 1e-8

# wav に書く 1 サンプルのバイトの数 (16 bit の PCM) と, 最大の値
WAV_WIDTH = 2
WAV_PEAK = 32767


def si_sdr(estimates: Any, targets: Any) -> np.ndarray:
    """
    同じ形の波形の並びから, 1 件ごとの SI-SDR (dB) を返す関数

    Parameters
    ----------
    estimates: Any
        (件数, ..., サンプル数) の推定の波形 (numpy の配列にできるもの.
        CPU のテンソルも)
    targets: Any
        estimates と同じ形の正解の波形

    Returns
    ----------
    values: np.ndarray
        (件数,) の float64 の SI-SDR (dB. 大きいほど正解に近い). 1 件の
        波形はチャンネルごとに平均を引いてから 1 本につなぎ, 正解を
        定数倍した成分の強さと残りの強さの比を dB にする (どちらにも小さな
        値を足すので, 推定が正解と同じでも有限の値)

    Raises
    ----------
    ValueError
        2 つの形が違う場合, 1 件が波形でない (次元が 2 より少ない) 場合,
        数でない値がある場合
    """
    # 同じ形の, 件の軸とサンプルの軸を持つ波形
    estimate = np.asarray(estimates, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    if estimate.shape != target.shape:
        raise ValueError(
            f"推定の波形の形 {estimate.shape} と正解の波形の形 "
            f"{target.shape} が違います。"
        )
    if estimate.ndim < 2:
        raise ValueError(
            "波形は (件数, サンプル数) か (件数, チャンネル数, サンプル数) "
            f"の並びにしてください (今は {estimate.shape})。"
        )
    if not (np.isfinite(estimate).all() and np.isfinite(target).all()):
        raise ValueError("波形に数でない値 (無限大や欠損) があります。")

    # チャンネルごとに平均を引き, 1 件を 1 本の波形に
    count = estimate.shape[0]
    estimate = estimate - estimate.mean(axis=-1, keepdims=True)
    target = target - target.mean(axis=-1, keepdims=True)
    estimate = estimate.reshape(count, -1)
    target = target.reshape(count, -1)

    # 正解を定数倍した成分と残りの強さの比
    scale = (estimate * target).sum(axis=1) / (
        (target ** 2).sum(axis=1) + SI_SDR_EPS
    )
    projected = scale[:, None] * target
    residual = estimate - projected
    values = 10.0 * np.log10(
        ((projected ** 2).sum(axis=1) + SI_SDR_EPS)
        / ((residual ** 2).sum(axis=1) + SI_SDR_EPS)
    )

    return values


def write_wav(path: Union[str, Path], waveform: Any, rate: int) -> Path:
    """
    (チャンネル数, サンプル数) の波形を 16 bit の PCM の wav に書く関数

    Parameters
    ----------
    path: Union[str, Path]
        書くファイル
    waveform: Any
        (チャンネル数, サンプル数) の -1 から 1 の値の波形 (範囲の外は
        端の値にする)
    rate: int
        サンプリング周波数

    Returns
    ----------
    path: Path
        書いたファイル

    Raises
    ----------
    ValueError
        波形が (チャンネル数, サンプル数) でない場合, 数でない値がある
        場合, サンプリング周波数が正の整数でない場合
    """
    # 2 次元の数の波形と, 正の整数の周波数
    samples = np.asarray(waveform, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] < 1:
        raise ValueError(
            "wav に書く波形は (チャンネル数, サンプル数) にしてください "
            f"(今は {samples.shape})。"
        )
    if not np.isfinite(samples).all():
        raise ValueError("波形に数でない値 (無限大や欠損) があります。")
    if isinstance(rate, bool) or not isinstance(rate, (int, np.integer)) or (
        rate < 1
    ):
        raise ValueError(
            f"サンプリング周波数は正の整数にしてください (今は {rate})。"
        )

    # 端で切って 16 bit の整数にし, チャンネルを交互に並べて書く
    pcm = np.round(np.clip(samples, -1.0, 1.0) * WAV_PEAK).astype("<i2")
    path = Path(path)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(int(samples.shape[0]))
        file.setsampwidth(WAV_WIDTH)
        file.setframerate(int(rate))
        file.writeframes(pcm.T.tobytes())

    return path
