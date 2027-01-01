"""
数値の配列の出力 (array) の, 軸の並び, 形の比べ, 正解との誤差

1 件が決まった形の数値の配列 (温度や流れの場, 計測した信号など) の課題で
使う. 配列は中では (チャンネル, 空間...) の並びで持ち, 書き出すときに元の
軸の並びに戻す. 誤差は推論の段階 (truth_metric) と学習のスクリプト
(ML-Quest の配列の出力の部品) が同じ関数で数える. 複素数の配列 (電波や光の
波など) は複素数のまま扱い, 誤差は差の大きさ (絶対値) で数える
"""
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

if TYPE_CHECKING:
    from ml_eda import Dataset

# 誤差の名前 (どれも元の単位の配列から求め, 小さいほど正解に近い)
ARRAY_METRICS = ("rmse", "mae", "relative_l2")

# チャンネルごとの値も出すチャンネルの数の上限 (多いと読み切れないため)
CHANNEL_LIMIT = 8

# 出力の欄の名前と, データセットの正解の配列の欄 (arrays.target) の名前
OUTPUT_KEYS = {"channel_axis": "channel_axis", "channels": "channels",
               "target_shape": "shape"}

# 複素数の配列の型. データセットの配列の欄 (arrays.input と arrays.target) と
# 出力の欄の dtype に, 複素数のときだけ書いてある
COMPLEX_DTYPE = "complex64"

# 平均の絶対値が標準偏差のこの倍を超えて 0 から離れた値では, 平均を返すだけ
# でも相対 L2 誤差が小さく見えることを添える
OFFSET_LIMIT = 3.0

# チャンネルの間で標準偏差がこの倍以上違えば, 全体の RMSE がばらつきの
# 大きいチャンネルでほぼ決まることを添える (二乗誤差では 100 倍の差になる)
SPREAD_LIMIT = 10.0


def shape_gap(
    found: tuple, expected: tuple, label: str, counted: bool = False
) -> str:
    """
    2 つの形の違いを, どの軸がどう違うかの文にする関数

    Parameters
    ----------
    found: tuple
        今の形 ((チャンネル, 空間...) の並び)
    expected: tuple
        合うはずの形 (found と同じ並び)
    label: str
        合うはずの形の呼び方 (正解, 学習のときなど)
    counted: bool = False
        2 つの形の先頭に件の軸があるか

    Returns
    ----------
    gap: str
        「チャンネルの数が 1 (正解は 2)、空間の 1 番目の軸の長さが 16
        (正解は 32)」の形の文 (「。」は付けない. 同じ形なら空)
    """
    # 軸の数が違えば, どの軸どうしを比べるかを決められない
    if len(found) != len(expected):
        head = 2 if counted else 1
        gap = (f"空間の軸の数が {max(len(found) - head, 0)} "
               f"({label}は {len(expected) - head})")
        return gap

    # 件の軸, チャンネルの軸, 空間の軸の順の呼び方
    names = [*(["件の数"] if counted else []), "チャンネルの数"]
    names += [f"空間の {place} 番目の軸の長さ"
              for place in range(1, len(expected) - len(names) + 1)]
    gap = "、".join(
        f"{name}が {ours} ({label}は {theirs})"
        for name, ours, theirs in zip(names, found, expected)
        if ours != theirs
    )

    return gap


def is_complex(side: Optional[dict]) -> bool:
    """
    配列の欄が, 複素数の配列のものかを返す関数

    Parameters
    ----------
    side: Optional[dict]
        dataset.yaml の arrays の input か target, または推論パッケージの出力の
        欄 (配列が無ければ None)

    Returns
    ----------
    found: bool
        dtype が complex64 なら True (実数の配列の欄には dtype が無い)
    """
    found = isinstance(side, dict) and side.get("dtype") == COMPLEX_DTYPE

    return found


def taken_shape(side: dict) -> tuple:
    """
    入力か正解の 1 件を, 元のファイルから受け取る形を返す関数

    Parameters
    ----------
    side: dict
        dataset.yaml の arrays の input か target. 前処理で格子を粗くした配列は,
        coarsened に粗くする前の形 (shape) を持つ

    Returns
    ----------
    shape: tuple
        (チャンネル, 空間...) の形. 格子を粗くした配列では, 粗くする前の形
    """
    shape = tuple(
        int(size) for size in (side.get("coarsened") or side)["shape"]
    )

    return shape


def raw_shape(side: dict) -> tuple:
    """
    配列の説明から, 1 件を元のファイルから受け取る形を返す関数

    Parameters
    ----------
    side: dict
        dataset.yaml の arrays の input か target (shape は (チャンネル,
        空間...), channel_axis は元の並びでのチャンネルの軸)

    Returns
    ----------
    shape: tuple
        元の軸の並びの形 (前処理で格子を粗くした配列では, 粗くする前の形)
    """
    # チャンネルの長さを元の位置に
    channels, *space = taken_shape(side)
    axis = side["channel_axis"]
    shape = tuple(space) if axis is None else (
        (channels, *space) if axis == 0 else (*space, channels)
    )

    return shape


def matching_side(info: dict, output: dict) -> dict:
    """
    答えと同じ形の, 学習の正解か入力の配列の説明を返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身
    output: dict
        数値の配列の出力の欄 (target_shape)

    Returns
    ----------
    side: dict
        dataset.yaml の arrays の target か input (どちらとも形が違えば空)
    """
    # 式の答えは, 正解でなく入力と同じ形のこともある
    arrays = info.get("arrays")
    arrays = arrays if isinstance(arrays, dict) else {}
    side = next((
        side for side in (arrays.get("target"), arrays.get("input"))
        if side and tuple(side["shape"]) == tuple(output["target_shape"])
    ), {})

    return side


def coarse_sentence(info: dict, output: dict) -> Optional[str]:
    """
    学習で格子を粗くしたので, 答えも粗い格子で出ることを述べる文を返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身
    output: dict
        数値の配列の出力の欄 (target_shape)

    Returns
    ----------
    sentence: Optional[str]
        文 (答えと同じ形の配列が, 粗くしたものでなければ None)
    """
    side = matching_side(info, output)
    coarsened = side.get("coarsened")
    if coarsened is None:
        return None
    cells = [int(cell) for cell in coarsened["cells"]]
    told = f"どの軸も {cells[0]} 点" if len(set(cells)) == 1 else (
        f"軸ごとに {'、'.join(map(str, cells))} 点"
    )
    sentence = (
        f"学習で格子を粗くしたので、答えは {tuple(side['shape'][1:])} の格子で"
        f"出ます。元の {tuple(coarsened['shape'][1:])} の格子の、{told}ずつが"
        "答えの 1 点です。"
    )

    return sentence


def complex_sides(info: dict) -> tuple[bool, bool]:
    """
    データセットの説明から, 入力と正解の配列が複素数かを返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    sides: tuple[bool, bool]
        入力と正解が複素数の配列か (数値の配列のデータセットでなければ
        どちらも False)
    """
    arrays = info.get("arrays")
    arrays = arrays if isinstance(arrays, dict) else {}
    sides = (is_complex(arrays.get("input")), is_complex(arrays.get("target")))

    return sides


def point_materials(dataset: "Dataset") -> list[str]:
    """
    点群の点と同じ順に並ぶ値の入力データの名前を返す関数

    Parameters
    ----------
    dataset: Dataset
        データセット

    Returns
    ----------
    names: list[str]
        入力データの名前 (点群のデータセットでなければ空)
    """
    materials = (dataset.recipe or {}).get("materials") or []
    names = [item["name"] for item in materials
             if item.get("align") and item.get("kind") == "array"
             ] if dataset.info.get("kind") == "pointcloud" else []

    return names


def item_shape(info: dict, material: Optional[str] = None) -> Optional[tuple]:
    """
    データセットの説明から, 1 件の中身の形を返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身
    material: Optional[str] = None
        足した入力データの名前 (省略すると先頭の入力データ)

    Returns
    ----------
    shape: Optional[tuple]
        1 件の形 (件のある分割の説明に形が無ければ None)
    """
    # 件のある最初の分割の形から件数を除いたもの
    splits = [
        split for split in (info.get("splits") or {}).values()
        if isinstance(split, dict) and split.get("rows")
    ]
    if material is not None:
        splits = [(split.get("materials") or {}).get(material) or {}
                  for split in splits]
    shape = next((
        tuple(int(v) for v in split["shape"][1:])
        for split in splits if split.get("shape")
    ), None)

    return shape


def target_info(info: dict) -> dict:
    """
    データセットの説明から, 正解の配列の欄 (arrays.target) を返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    target: dict
        name, shape ((チャンネル, 空間...) の 1 件の形), channel_axis (元の
        1 件のチャンネルの軸. 0 は先頭, -1 は最後, None は無し), channels
        (チャンネルの名前), 複素数の配列なら dtype (complex64)

    Raises
    ----------
    ValueError
        正解の配列の無いデータセットの場合
    """
    arrays = info.get("arrays")
    target = arrays.get("target") if isinstance(arrays, dict) else None
    if not isinstance(target, dict):
        raise ValueError(
            "数値の配列の出力の形 (array) は、正解も数値の配列のデータセット"
            "から作る推論パッケージだけに使えます (今のデータセットの種類は "
            f"{info.get('kind')} で、正解の配列がありません)。"
        )

    return target


def array_output(info: dict, options: Optional[dict]) -> dict:
    """
    数値の配列の出力の欄を, データセットの正解の配列から作る関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身
    options: Optional[dict]
        渡された出力の欄 (channel_axis, channels, target_shape, dtype は
        省ける)

    Returns
    ----------
    output: dict
        省いた欄を足した出力の欄 (dtype は, 正解が複素数のときだけ持つ)

    Raises
    ----------
    ValueError
        正解の配列の無いデータセットの場合と, 渡された欄がデータセットの
        正解の配列と違う場合
    """
    # 書いた欄が正解の配列と違うと, 別の軸の並びや名前で書き出してしまう
    target = target_info(info)
    output = {name: target.get(key) for name, key in OUTPUT_KEYS.items()}
    output["dtype"] = COMPLEX_DTYPE if is_complex(target) else None
    for name, value in (options or {}).items():
        if name in output and value != output[name]:
            raise ValueError(
                f"出力の欄の {name} が {value} で、データセットの正解の配列の"
                f" {output[name]} と違います。省くと、データセットの値を使い"
                "ます。"
            )
    output = {**(options or {}), **output}
    if output["dtype"] is None:
        del output["dtype"]

    return output


def check_array_output(output: dict, scale: Any) -> list[str]:
    """
    数値の配列の出力の欄と, チャンネルごとの標準化の値の数を確かめる関数

    Parameters
    ----------
    output: dict
        inference.yaml の output
    scale: Any
        inference.yaml の model.target_scale (標準化していなければ None)

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # 1 件の形は (チャンネル, 空間...)
    shape = output.get("target_shape")
    if not isinstance(shape, list) or len(shape) < 2 or not all(
        is_count(size) and size > 0 for size in shape
    ):
        errors = [
            "output.target_shape は、チャンネルの数の後に空間の軸の長さを"
            "並べた正の整数の並びにしてください。"
        ]
        return errors
    errors = []
    channels = output.get("channels")
    if not isinstance(channels, list) or len(channels) != shape[0] or (
        not all(isinstance(name, str) and name for name in channels)
        or len(set(channels)) != len(channels)
    ):
        errors.append(
            "output.channels は、output.target_shape のチャンネルの数 "
            f"({shape[0]}) と同じ数の、重ならない名前の並びにしてください。"
        )

    # 実数の配列には型を書かない
    if output.get("dtype") not in (None, COMPLEX_DTYPE):
        errors.append(
            f"output.dtype は、複素数の配列なら {COMPLEX_DTYPE} にし、実数の"
            "配列なら書かないでください。"
        )

    # チャンネルの軸の無い配列は 1 チャンネルだけ
    axis = output.get("channel_axis")
    if axis is None and shape[0] != 1:
        errors.append(
            f"チャンネルが {shape[0]} つある配列には、output.channel_axis "
            "(元の配列のチャンネルの軸) が必要です。"
        )
    elif axis is not None and not (is_count(axis) and axis in (0, -1)):
        errors.append(
            "output.channel_axis は、元の配列のチャンネルの軸を 0 (先頭) か "
            "-1 (最後) にし、チャンネルの軸が無ければ null にしてください。"
        )

    # 1 つの数や数の足りない並びは, 違うチャンネルにも同じ値で掛かる
    if isinstance(scale, dict) and any(
        not isinstance(scale.get(key), list) or len(scale[key]) != shape[0]
        for key in ("center", "scale")
    ):
        errors.append(
            "数値の配列の出力の model.target_scale は、center と scale を"
            f"チャンネルごとの {shape[0]} 個の数の並びにしてください。"
        )

    return errors


def by_channels(channels: list[str]) -> bool:
    """
    誤差と値の範囲を, チャンネルごとにも出すかを返す関数

    Parameters
    ----------
    channels: list[str]
        チャンネルの名前

    Returns
    ----------
    apart: bool
        2 つ以上で, 読み切れる数なら True
    """
    apart = 1 < len(channels) <= CHANNEL_LIMIT

    return apart


def is_count(value: Any) -> bool:
    """
    真偽値でない整数かを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    count: bool
        整数なら True
    """
    count = isinstance(value, int) and not isinstance(value, bool)

    return count


def channel_first(values: np.ndarray, axis: Optional[int]) -> np.ndarray:
    """
    元の軸の並びの 1 件を, (チャンネル, 空間...) の並びにする関数

    Parameters
    ----------
    values: np.ndarray
        元の軸の並びの 1 件
    axis: Optional[int]
        元の配列でのチャンネルの軸 (無ければ None)

    Returns
    ----------
    first: np.ndarray
        (チャンネル, 空間...) の配列 (チャンネルの軸の無い配列は, 長さ 1 の
        軸を先頭に足したもの)
    """
    first = values[None] if axis is None else np.moveaxis(values, axis, 0)

    return first


def raw_axes(values: np.ndarray, axis: Optional[int]) -> np.ndarray:
    """
    (チャンネル, 空間...) の並びの 1 件を, 元の軸の並びに戻す関数

    Parameters
    ----------
    values: np.ndarray
        (チャンネル, 空間...) の配列
    axis: Optional[int]
        元の配列でのチャンネルの軸 (無ければ None)

    Returns
    ----------
    raw: np.ndarray
        元の軸の並びの配列 (チャンネルの軸の無かった配列は, 先頭の長さ 1 の
        軸を除いたもの. 型はそのまま)
    """
    raw = values[0] if axis is None else np.moveaxis(values, 0, axis)

    return raw


def output_first(array: Any, output: dict) -> np.ndarray:
    """
    書き出す並びの 1 件の出力を, (チャンネル, 空間...) の並びにする関数

    Parameters
    ----------
    array: Any
        元の軸の並びの 1 件 (numpy の配列にできるもの)
    output: dict
        推論パッケージの出力の欄 (channel_axis と target_shape)

    Returns
    ----------
    first: np.ndarray
        (チャンネル, 空間...) の配列

    Raises
    ----------
    ValueError
        軸の数が違う場合
    """
    # チャンネルの軸の無い配列は, 軸が 1 つ少ない
    values, axis = np.asarray(array), output["channel_axis"]
    count = len(output["target_shape"]) - (1 if axis is None else 0)
    if values.ndim != count:
        raise ValueError(
            f"軸の数が {values.ndim} で、学習のときの {count} と違います。"
        )
    first = channel_first(values, axis)

    return first


def original_axes(array: np.ndarray, output: dict) -> np.ndarray:
    """
    (チャンネル, 空間...) の並びの 1 件の出力を, 書き出す配列にする関数

    Parameters
    ----------
    array: np.ndarray
        (チャンネル, 空間...) の配列
    output: dict
        推論パッケージの出力の欄 (channel_axis)

    Returns
    ----------
    original: np.ndarray
        元の軸の並びの float32 の配列 (複素数の配列は complex64)
    """
    # npy を読む側が並びを気にせずに読めるよう, メモリーの並びもそろえる
    original = np.ascontiguousarray(
        raw_axes(array, output["channel_axis"]),
        dtype=np.complex64 if is_complex(output) else np.float32
    )

    return original


def field_array(values: Any) -> np.ndarray:
    """
    配列の並びを倍精度の配列にする関数

    Parameters
    ----------
    values: Any
        numpy の配列にできるもの (勾配を持つテンソルと GPU のテンソルも)

    Returns
    ----------
    array: np.ndarray
        float64 の配列 (複素数なら, 虚部が消えないように complex128)
    """
    # テンソルは計算の記録を外して CPU に移してから
    if hasattr(values, "detach"):
        values = values.detach().cpu()
    array = np.asarray(values)
    array = np.asarray(
        array, dtype=np.complex128 if np.iscomplexobj(array) else np.float64
    )

    return array


def array_errors(
    estimates: Any, targets: Any, by_channel: bool = False
) -> dict[str, np.ndarray]:
    """
    同じ形の配列の並びから, 1 件ごとの RMSE, MAE, 相対 L2 誤差を返す関数

    Parameters
    ----------
    estimates: Any
        (件数, チャンネル, 空間...) の元の単位の予測 (numpy の配列にできる
        もの. テンソルも)
    targets: Any
        estimates と同じ形の元の単位の正解 (予測が複素数なら正解も複素数)
    by_channel: bool = False
        チャンネルごとに分けて求めるか

    Returns
    ----------
    errors: dict[str, np.ndarray]
        rmse, mae, relative_l2 (差の L2 ノルム ÷ 正解の L2 ノルム. 正解が
        全て 0 なら割れないので NaN) の, 件ごとの float64 の値. 形は
        (件数,) で, by_channel なら (件数, チャンネル). チャンネルの単位が
        違う配列では, 分けない値は大きな数のチャンネルでほぼ決まる.
        複素数の配列の誤差は, 差の大きさ (絶対値) から求める

    Raises
    ----------
    ValueError
        2 つの形が違う場合, 片方だけが複素数の場合, 件とチャンネルと空間の
        軸が無い場合, 件か位置が無い場合, 数でない値がある場合
    """
    # 同じ形の, 件とチャンネルと空間の軸を持つ配列
    estimate, target = field_array(estimates), field_array(targets)
    if estimate.shape != target.shape:
        gap = shape_gap(estimate.shape, target.shape, "正解", counted=True)
        raise ValueError(f"予測の配列の形が、正解の形と違います。{gap}です。")
    if np.iscomplexobj(estimate) != np.iscomplexobj(target):
        ours, theirs = ("複素数" if np.iscomplexobj(array) else "実数"
                        for array in (estimate, target))
        raise ValueError(
            f"予測は{ours}で、正解は{theirs}なので、誤差を求められません。"
            f"正解を{ours}の配列にしてください。"
        )
    if estimate.ndim < 3:
        raise ValueError(
            "誤差を求める配列は (件数, チャンネルの数, 空間...) の並びに"
            f"してください (今は {estimate.shape})。"
        )
    if estimate.size == 0:
        raise ValueError(
            f"配列に件か位置がありません (今の形は {estimate.shape})。"
        )
    if not (np.isfinite(estimate).all() and np.isfinite(target).all()):
        raise ValueError("配列に数でない値 (無限大や欠損) があります。")

    # 件 (とチャンネル) の軸を残して, 位置の軸でまとめる
    axes = tuple(range(2 if by_channel else 1, estimate.ndim))
    gaps = np.abs(estimate - target)
    squares = gaps ** 2
    norms = np.sqrt((np.abs(target) ** 2).sum(axis=axes))
    errors = {
        "rmse": np.sqrt(squares.mean(axis=axes)),
        "mae": gaps.mean(axis=axes),
        "relative_l2": np.divide(
            np.sqrt(squares.sum(axis=axes)), norms,
            out=np.full_like(norms, np.nan), where=norms > 0
        ),
    }

    return errors


def error_means(errors: dict[str, np.ndarray]) -> dict[str, Any]:
    """
    1 件ごとの誤差を, 全ての件の値にまとめる関数

    Parameters
    ----------
    errors: dict[str, np.ndarray]
        array_errors が返す 1 件ごとの誤差

    Returns
    ----------
    means: dict[str, Any]
        rmse は 2 乗の平均の平方根 (全ての件の全ての位置をまとめた RMSE と
        同じ), 他は件の平均. (件数,) の誤差なら数, (件数, チャンネル) なら
        チャンネルごとの配列. 相対 L2 誤差は, 求められた件だけの平均 (1 件も
        無ければ NaN)
    """
    means: dict[str, Any] = {}
    for name, values in errors.items():
        # RMSE は 2 乗誤差に戻してから平均
        numbers = values ** 2 if name == "rmse" else values
        known = np.isfinite(numbers)
        counts = known.sum(axis=0)
        total = np.where(known, numbers, 0.0).sum(axis=0)
        mean = np.where(counts > 0, total / np.maximum(counts, 1), np.nan)
        mean = np.sqrt(mean) if name == "rmse" else mean
        means[name] = mean if values.ndim > 1 else float(mean)

    return means


def listed_names(names: list[str]) -> str:
    """
    チャンネルの名前を, 画面の文に入れる長さで並べる関数

    Parameters
    ----------
    names: list[str]
        チャンネルの名前

    Returns
    ----------
    listed: str
        「、」でつないだ名前 (多ければ先の 8 つと「など」)
    """
    listed = "、".join(names[:CHANNEL_LIMIT]) + (
        "など" if len(names) > CHANNEL_LIMIT else ""
    )

    return listed


def spread_note(
    scale: Optional[dict], channels: list[str]
) -> Optional[str]:
    """
    単位の違うチャンネルで, 全体の RMSE に外れが表れにくいことを述べる文を
    返す関数

    Parameters
    ----------
    scale: Optional[dict]
        学習用の値の標準偏差 scale (チャンネルごとの数の並び) を持つ辞書
        (標準化していなければ None)
    channels: list[str]
        チャンネルの名前

    Returns
    ----------
    note: Optional[str]
        標準偏差がチャンネルの間で 10 倍以上違うときの文 (他は None).
        チャンネルごとの RMSE を出すときだけ, それを見るように述べる
    """
    if scale is None:
        return None
    widths = np.abs(np.asarray(scale["scale"], dtype=np.float64))
    if widths.max() < SPREAD_LIMIT * widths.min():
        return None
    large = [name for name, width in zip(channels, widths)
             if width * SPREAD_LIMIT > widths.max()]
    note = (
        "値のばらつきがチャンネルによって 10 倍以上違うので、全体の RMSE は、"
        f"ばらつきの大きいチャンネル ({listed_names(large)}) でほぼ決まります。"
        + ("他のチャンネルの当たり外れは、チャンネルごとの RMSE で見て"
           "ください。" if by_channels(channels) else
           "他のチャンネルが大きく外れていても、全体の RMSE はほとんど"
           "変わりません。")
    )

    return note


def zero_target_note(
    errors: np.ndarray, apart: Optional[np.ndarray], channels: list[str]
) -> Optional[str]:
    """
    正解が全て 0 で, 相対 L2 誤差の平均から除いた件の数を述べる文を返す
    関数

    Parameters
    ----------
    errors: np.ndarray
        1 件ごとの相対 L2 誤差 (求められない件は NaN)
    apart: Optional[np.ndarray]
        (件数, チャンネル) の相対 L2 誤差 (チャンネルごとの値を出さなければ
        None)
    channels: list[str]
        チャンネルの名前

    Returns
    ----------
    note: Optional[str]
        除いた件の数の文 (無ければ None)
    """
    # 全体では 0 でない件にも, 正解が全て 0 のチャンネルがありうる
    blank = np.isnan(errors)
    count = int(blank.sum())
    if count == len(errors):
        note = "正解が全ての件で 0 なので、相対 L2 誤差は計算できません。"
        return note
    parts = []
    if count:
        parts.append(f"正解が全て 0 の {count:,} 件は相対 L2 誤差を計算でき"
                     "ないので、平均に入れていません。")
    counts = np.zeros(0) if apart is None else np.isnan(apart).sum(axis=0)
    listed = "、".join(
        f"{name} は {number:,} 件"
        for name, number in zip(channels, counts) if number > count
    )
    if listed:
        parts.append("チャンネルごとの相対 L2 誤差の平均には、その"
                     "チャンネルの正解が全て 0 の件を入れていません "
                     f"({listed})。")
    note = "".join(parts) or None

    return note


def relative_l2_note(
    scale: Optional[dict], channels: list[str]
) -> Optional[str]:
    """
    0 から離れた値で相対 L2 誤差が小さく見えることを述べる文を返す関数

    Parameters
    ----------
    scale: Optional[dict]
        学習用の値の平均 center と標準偏差 scale (チャンネルごとの数の
        並び. 標準化していなければ None)
    channels: list[str]
        チャンネルの名前

    Returns
    ----------
    note: Optional[str]
        平均の絶対値が標準偏差の 3 倍を超えるチャンネルを挙げた文 (無ければ
        None)
    """
    if scale is None:
        return None
    names = [
        name for name, center, width in zip(
            channels, scale["center"], scale["scale"]
        ) if abs(center) > OFFSET_LIMIT * abs(width)
    ]
    if not names:
        return None
    note = (
        f"{listed_names(names)} の値は、平均がばらつきに比べて 0 から大きく離れています。"
        "相対 L2 誤差は、いつも平均を返すモデルでも小さくなるので、RMSE か "
        "MAE で比べてください。"
    )

    return note
