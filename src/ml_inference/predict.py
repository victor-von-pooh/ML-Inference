import copy
import hashlib
import json
import math
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

import numpy as np
import pandas as pd
import torch
from ml_eda import (
    Data, Dataset, ItemSplit, detect, load_data, load_dataset, load_items,
    read_audio, transform_entry
)

from ml_inference.actions import action_plan
from ml_inference.anomaly import anomaly_of_bundle, predict_anomaly
from ml_inference.array_sets import set_advice
from ml_inference.arrayinput import read_arrays, same_axes, shape_advice
from ml_inference.arrays import (
    COMPLEX_DTYPE, complex_sides, is_complex, item_shape, original_axes,
    point_materials, shape_gap, taken_shape
)
from ml_inference.bundle import Bundle, load_bundle
from ml_inference.calibrate import apply_calibration
from ml_inference.file_order import ORDER_TOLD, check_file_order, order_note
from ml_inference.formula_beside import (
    FOLDER_LOADERS, FOLDERS_OPTION, alone_options, check_kind, column_key,
    given_columns, goal_words, is_value_place, near_failed, near_sources,
    needed_materials,
    pair_advice, pair_kind, partner_data, partner_loader, read_columns,
    reads_other_pairs, reads_partner_first, require_columns, table_place,
    used_learned, with_pair_cells
)
from ml_inference.formula_columns import (
    UNCHECKED, column_values, is_filed, near_numbers, neighbor_reasons,
    numbered_rows, used_only, without_blanks
)
from ml_inference.formula_files import (
    MIXED_NOTES, TakenFile, taken_files
)
from ml_inference.formula_rows import ROWS, NearRows, near_reasons
from ml_inference.formula_numbers import number_reasons
from ml_inference.formula_points import (
    COLUMN, OUTSIDE, read_points, with_outside
)
from ml_inference.formula_sounds import (
    heard_rate, kept_sound, rate_gap, sound_columns
)
from ml_inference.formula_tables import (
    SKIPPED_TOLD, read_tables, skipped_sentences, table_order, table_rows
)
from ml_inference.formula_takes import (
    OUTSIDE_TOLD, TAKES, compare_takes, read_takes
)
from ml_inference.formulas import (
    formula_of_bundle, number_columns, run_formula
)
from ml_inference.graph_pictures import PICTURES, graph_pictures
from ml_inference.heard import HEARD_TOLD, tell_heard
from ml_inference.item_ranges import compare_items, read_ranges
from ml_inference.items import (
    captured, match_channels, prepare_item, restore_size, work_directory
)
from ml_inference.joined_sounds import (
    SPLIT_RECORD, lap_options, learned_recordings
)
from ml_inference.learned import (
    compared_by_rows, learned_files, learned_rows, learned_splits,
    material_rows, original_inputs, photo_table, read_learned,
    read_learned_columns
)
from ml_inference.procedures import (
    fixed_start, get_procedure, make_generator, run_procedure, start_noise
)
from ml_inference.demand import demand_of_bundle, predict_demand
from ml_inference.dropped import (
    MISSING_PREFIX, dropped_reason, history_reasons
)
from ml_inference.grouping import group_of_bundle, predict_group
from ml_inference.language import (
    CUT, NOT_COUNTED, joined_texts, language_of_bundle, write_rows
)
from ml_inference.point_answers import (
    EVERY_POINT, ITEMS, NO_POINTS, POINTS_AT_ONCE, PointParts, first_points,
    is_same, joined_inputs, placed_answers, point_advice, point_count,
    point_values, split_points, tell_points, turned_points
)
from ml_inference.price import predict_price, price_of_bundle
from ml_inference.ranking import predict_rank, rank_of_bundle
from ml_inference.ready import folder_options, read_images, weights_file
from ml_inference.runs import RUNS_KEY, split_runs
from ml_inference.search import predict_search, search_of_bundle
from ml_inference.segments import segments_from_logits
from ml_inference.sentences import inner
from ml_inference.shaped import (
    SHAPED, OldMlEda, copied_marks, note_copied, shape_table,
    transform_shaped
)
from ml_inference.table_ranges import (
    column_ranges, compare_columns, joined_names
)
from ml_inference.tables import decode_table_rows, table_width
from ml_inference.target_unit import original_unit, unrestorable_steps
from ml_inference.texts import (
    ctc_collapse, ids_to_text, target_texts, target_tokenizer_step,
    text_vocabulary
)
from ml_inference.uneven import same_lengths, tell_cut, trim_answers
from ml_inference.uplift import predict_uplift, uplift_of_bundle
from ml_inference.weights import weight_licenses
from ml_inference.written import (
    as_words, file_texts, listed_names, lost_words
)

# 予測しなかった行の目印
OK, SKIPPED = "ok", "skipped"

# 1 回にモデルへ渡す件数の既定と, 数値の配列で 1 回に渡す値の数の上限
# (1 件の値の数 × 件数). 大きい場をまとめて渡すと, 途中の特徴がメモリに
# 載りきらず, 1 件ずつより何倍も遅くなるため. 件数を変えても, 予測は丸めの
# 差を除いて同じ
BATCH_ITEMS = 256
BATCH_VALUES = 65536

# 時間の区間の予測の表で, 1 つの区間を 1 行にしたときに足す列 (渡したデータの
# 件の番号, 区間の始まりと終わりの秒, クラスの名前, 区間の確率の平均)
SEGMENT_COLUMNS = ("item", "start", "end", "label", "score")

# 予測の値が数でない行の理由
NOT_FINITE = "予測の値が数ではありません (入力に無限大などが無いか)。"

# 表の出力で, 予測の値を表に戻せない行の理由
NOT_DECODED = (
    "予測の値を表に戻せません (数でない値か、整数の列の値が Int64 の範囲"
    "の外)。"
)

# 音の波形の軸の呼び方と, かけた後も波形のままの前処理
WAVE_AXES = ("チャンネル", "サンプル")
WAVE_STEPS = {"resample", "mix_channels", "fix_length"}

# 表として前処理をかける種類
TABLE_KINDS = ("table", "timeseries")

# ロボットの実演の記録の, 全ての時刻を読む設定. 学習のときに行を間引くか, 先の
# 行動が足りない終わりの時刻を除いても, 予測ではどの時刻の行動も要るため
WHOLE_RECORDS = {"every": 1, "episode_end": "repeat"}

# 1 件の出力を配列のまま持つ出力の形 (書き出しは artifacts/)
ARRAY_FORMS = ("mask", "point_cloud", "vector", "image", "array")

# 繰り返しの手順の中身と時刻の入力 (データからは作らない入力)
STEP_SOURCES = ("state", "time")

# バージョン 2 のデータセットの入力の項目の種類ごとの, 元のファイルの読み込み
ITEM_LOADERS = {
    "image": "image_folder", "capture": "capture",
    "point_cloud": "pointcloud",
}

# 元のファイルを読んだ表に残す, 表の場所の元のディレクトリの名前 (attrs)
ROOT_ATTR = "item_root"

# 元の撮影に足した正規化の平行移動の列
SHIFT_COLUMNS = ("shift_x", "shift_y", "shift_z")

# 書き出したデータセットの分割を指す辞書の鍵 (データセットと分割の名前)
SPLIT_KEYS = ("dataset", "split")

# 前処理を済ませた分割の Data の目印 (Data.source の鍵)
PREPROCESSED = "preprocessed"

# 前処理を済ませた分割の Data の, 読んだデータセットの指紋 (Data.source
# の鍵. 説明の項目とレシピの sha256)
FINGERPRINT = "fingerprint"

# 分割を読むデータセットと推論パッケージのデータセットのコピーで同じであるべき説明の
# 項目 (前処理を済ませた値は, 同じレシピの当てはめでしか意味を持たない
# ため. レシピも比べる)
SPLIT_MATCH = ("kind", "task", "target", "features", "classes")


def lag_settings(bundle: Bundle) -> dict:
    """
    レシピの過去の値の手順が読む列, 系列を分ける列, 時刻の列を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    settings: dict
        columns (ずらす列), by (系列を分ける列), time (時刻でずらす場合の
        時刻の列) の集合
    """
    # lag の手順ごとの列を集める
    settings: dict = {"columns": set(), "by": set(), "time": set()}
    for spec in bundle.dataset.recipe.get("steps", []):
        if spec["op"] != "lag":
            continue
        settings["columns"].update(spec.get("state", {}).get("columns", []))
        by = spec.get("by") or []
        settings["by"].update([by] if isinstance(by, str) else by)
        if spec.get("time"):
            settings["time"].add(spec["time"])

    return settings


def lead_step(bundle: Bundle) -> Optional[dict]:
    """
    データセットのレシピの, 正解を先へずらす手順 (lead) を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    spec: Optional[dict]
        lead の手順 (horizon, time, freq など. 無ければ None)
    """
    # レシピの手順から 1 つ (ML-EDA は 1 つだけ書ける)
    dataset = bundle.dataset
    steps = dataset.recipe.get("steps", []) if dataset is not None else []
    spec = next((s for s in steps if s.get("op") == "lead"), None)

    return spec


def unused_columns(
    bundle: Bundle, columns: list
) -> Optional[list[str]]:
    """
    渡したデータの列のうち, 推論に使わない列を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    columns: list
        渡したデータの列の名前

    Returns
    ----------
    unused: Optional[list[str]]
        学習のデータに無かった列と, 学習のレシピで削除した列 (目的変数と,
        学習の手順が作った特徴量の列を除く). 表と時系列でないか, 学習の
        データの列が分からなければ None
    """
    # 学習のデータの元の列 (データセットの説明の source.columns)
    dataset = bundle.dataset
    if dataset is None or dataset.info.get("kind") not in (
        "table", "timeseries"
    ):
        return None
    known = (dataset.info.get("source") or {}).get("columns")
    if not isinstance(known, list):
        return None

    # 削除した列 (drop_columns の列) は, 他の手順が読まなければ使わない
    # (時刻の列や系列を分ける列は, 過去の値と先の値を作ってから削除する)
    dropped: set = set()
    read: set = set()
    for spec in dataset.recipe.get("steps", []):
        names = spec.get("state", {}).get("columns") or spec.get("columns")
        names = [names] if isinstance(names, str) else list(names or [])
        if spec.get("op") == "drop_columns":
            dropped.update(names)
            continue
        by = spec.get("by") or []
        read.update(names, [by] if isinstance(by, str) else by,
                    [spec[key] for key in ("column", "time")
                     if isinstance(spec.get(key), str)])
    target = dataset.info.get("target")
    used = {str(name) for name in known} - {
        str(name) for name in dropped - read
    }
    # 学習の手順が作った特徴量の列 (時系列の過去の値の列 temp_lag1 など)
    # もモデルが使う列 (書き出したデータセットの分割には作った後の列が
    # 入るため)
    used.update(
        str(feature["name"]) for feature in dataset.info.get("features") or []
        if isinstance(feature, dict) and "name" in feature
    )
    unused = [str(name) for name in columns
              if str(name) != target and str(name) not in used]

    return unused


def target_times(
    bundle: Bundle, frame: pd.DataFrame
) -> Optional[pd.Series]:
    """
    行ごとの予測の対象の時刻 (その行の時刻 + horizon × freq) を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    frame: pd.DataFrame
        渡したデータ

    Returns
    ----------
    times: Optional[pd.Series]
        予測の対象の時刻 (時刻の読めない行は欠損). 時刻でずらす lead が
        無いか, 時刻の列が無ければ None
    """
    # 時刻でずらす lead だけ (行でずらすと間隔が決まらない)
    spec = lead_step(bundle)
    if not spec or not spec.get("time") or spec["time"] not in frame.columns:
        return None
    try:
        step = pd.to_timedelta(spec.get("freq", "1D"))
    except ValueError:
        return None
    column = frame[spec["time"]]
    times = column if pd.api.types.is_datetime64_any_dtype(column) else (
        pd.to_datetime(column, errors="coerce", format="mixed")
    )
    times = (times + step * int(spec["horizon"])).reset_index(drop=True)

    return times


def series_keys(frame: pd.DataFrame, settings: dict) -> pd.Series:
    """
    行ごとの系列の名前を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        渡したデータ
    settings: dict
        lag_settings の結果

    Returns
    ----------
    keys: pd.Series
        系列を分ける列の値をつないだ文字 (列が無ければ 1 つの系列)
    """
    # 系列を分ける列の値のまま (表記のゆれはそろえて渡す)
    by = [c for c in settings["by"] if c in frame.columns]
    keys = frame[by].astype(str).agg("\u0000".join, axis=1) if by else (
        pd.Series("", index=frame.index)
    )

    return keys


def read_source(
    bundle: Bundle, source: Union[str, Path, pd.DataFrame, Data, dict],
    options: Optional[dict] = None, whole: bool = True
) -> Data:
    """
    推論するデータを, 学習のときと同じ読み込みで読む関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    source: Union[str, Path, pd.DataFrame, Data, dict]
        ファイルかディレクトリ, 表, ML-EDA で読んだデータ, 書き出した
        データセットの分割 ({"dataset": 場所, "split": 名前})
    options: Optional[dict] = None
        読み込みの設定 (学習のときの設定に上書きする. 場所を渡した場合
        だけ使う)
    whole: bool = True
        ロボットの実演の記録で, 学習のときに行を間引くか実演の終わりを除いた
        設定でも, 全ての時刻を読むか (options に書いた設定が先. 予測誤差の
        測り直しでは, 学習のときと同じ行で測るように False)

    Returns
    ----------
    data: Data
        読み込んだデータ (分割は前処理を済ませた目印付き. レシピに表を
        整える手順があれば, 整えた後の表と整えた記録 (source の shaped)
        付き)

    Raises
    ----------
    ValueError
        表で渡せない種類の場合と, 文の列が無い場合, 分割を読めない場合,
        表を整える手順が失敗した場合
    """
    # 実演の記録は, 正解の足りない終わりの時刻も, 間引いた時刻も予測する
    placed = isinstance(source, (str, Path))
    recorded = bundle.dataset.info.get("source") or {}
    if placed and whole and recorded.get("demonstrations"):
        options = {**WHOLE_RECORDS, **(options or {})}
    if placed and whole:
        # 区間ごとの答えを 1 本の音につなぐときに, 端の答えを使わずに済むように
        options = {**lap_options(bundle), **(options or {})}

    # 学習のときに文字だった列を, 書いてある文字に戻してから, レシピの表を整え
    # る手順をかける
    data = load_source(bundle, source, options)
    valued = placed and bundle.from_beside and (
        bundle.kind in TABLE_KINDS and is_filed(bundle.dataset.info)
        and is_value_place(Path(source).expanduser())
    )
    if placed and not valued and lost_words(bundle, data):
        merged = {**(recorded.get("options") or {}), **(options or {})}
        path = Path(source).expanduser()
        if bundle.from_beside and is_filed(bundle.dataset.info) and (
            bundle.kind in TABLE_KINDS
        ):
            # 写真などの読み込みの設定は, 表には使えない
            merged, path = options or {}, table_place(path)
        data = as_words(bundle, data, file_texts(path, data, merged))
    data = shaped_source(bundle, data)

    return data


def load_source(
    bundle: Bundle, source: Union[str, Path, pd.DataFrame, Data, dict],
    options: Optional[dict] = None
) -> Data:
    """
    推論するデータを, 学習のときと同じ読み込みで読み, 表を整える手順を
    かける前の形で返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    source: Union[str, Path, pd.DataFrame, Data, dict]
        read_source の source
    options: Optional[dict] = None
        読み込みの設定 (学習のときの設定に上書きする. 場所を渡した場合
        だけ使う)

    Returns
    ----------
    data: Data
        読み込んだデータ (分割は前処理を済ませた目印付き)

    Raises
    ----------
    ValueError
        表で渡せない種類の場合と, 文の列が無い場合, 分割を読めない場合
    """
    # 書き出したデータセットの分割は前処理を済ませた目印付き
    if is_split(source):
        data = read_split(bundle, source, options)
        return data

    # 読んだデータと表はそのまま (文は文の列を持つ表)
    kind = bundle.kind
    if isinstance(source, Data) and source.kind == kind == "array":
        # 画面で読んだデータも, 件の長さとチャンネルの軸は学習のときにそろえる
        info = bundle.dataset.info
        data = same_axes(same_lengths(source, info), info["arrays"]["input"])
        return data
    if isinstance(source, Data):
        check_kind(bundle, source)
        data = partner_data(bundle, source)
        return data
    if isinstance(source, pd.DataFrame):
        frame = source.reset_index(drop=True)
        if kind in TABLE_KINDS:
            data = Data(kind=kind, frame=frame)
            return data
        column = bundle.dataset.info.get("text_column")
        if kind != "text" or not column:
            raise ValueError(
                f"{kind} のデータは表では渡せません。ファイルかディレクトリの"
                "場所を渡してください。"
            )
        if column not in frame.columns:
            raise ValueError(f"文の列 {column} がありません。")
        # 欠損の文は空の文 (ML-EDA の読み込みと同じ. 空の文は予測しない)
        texts = frame[column].fillna("").astype(str)
        return Data(
            kind="text", frame=frame, roles={"text": column},
            item_loader=lambda i: texts.iloc[i]
        )

    # 場所は学習のときの読み込みと設定で. 読めなければ形式を判定し直す
    # (学習は csv で, 推論は parquet など)
    path = Path(source).expanduser()
    if not path.exists():
        raise ValueError(f"{path} がありません。")
    recorded = bundle.dataset.info.get("source") or {}
    if bundle.from_beside and kind in TABLE_KINDS and is_filed(
        bundle.dataset.info
    ):
        data = read_columns(bundle, path, options)
        return data
    if path.is_dir() and kind in TABLE_KINDS and (
        not recorded.get("demonstrations")
    ):
        raise ValueError(
            f"{path} はディレクトリです。{kind} の推論パッケージにはファイルを選んで"
            "ください。"
        )
    if kind == "array":
        data = read_arrays(path, bundle.dataset.info, options or {}, [
            item["column"] for item in bundle.added_materials.values()
        ])
        return data
    merged = {**(recorded.get("options") or {}), **(options or {})}

    # 式が組の片方だけを使うなら, その側のファイルだけのフォルダも読む
    alone = alone_options(bundle, merged)
    try:
        partner = bool(alone) and reads_partner_first(bundle)
        data = read_place(
            bundle, path, alone if partner else merged,
            partner_loader(bundle) if partner else None
        )
        if partner and (data.source.get("metadata") or {}).get("unlisted"):
            data = pair_cells(bundle, data, path, merged)
        if alone and not partner and reads_other_pairs(bundle, data):
            data = read_place(bundle, path, alone)
    except ValueError:
        if alone:
            merged = alone
            try:
                data = read_place(bundle, path, alone)
                check_kind(bundle, data)
                data = partner_data(bundle, data)
                return data
            except ValueError:
                if not merged.get("as_written"):
                    raise

        # 新しいデータには, 正解の列も, 予測に使わない列も無いことがある. 文字の
        # まま読む列を, 表にある列だけにして読み直す. 予測に使う列が足りないと
        # きは, 前処理が伝えて止まる
        if not merged.get("as_written"):
            raise
        data = read_place(bundle, path, {**merged, "as_written": None})
        names = list(map(str, data.frame.columns))
        written = written_names(merged["as_written"], names)
        kept = [name for name in written if name in names]
        if len(kept) == len(written):
            raise
        if kept:
            data = read_place(bundle, path, {**merged, "as_written": kept})
    check_kind(bundle, data)
    data = partner_data(bundle, data)

    return data


def read_place(
    bundle: Bundle, path: Path, options: dict, reader: Optional[str] = None
) -> Data:
    """
    ファイルかディレクトリを, 学習のときと同じ読み込みで読む関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    path: Path
        ファイルかディレクトリ
    options: dict
        読み込みの設定
    reader: Optional[str] = None
        読み込みの名前 (省略すると, 学習のときのもの)

    Returns
    ----------
    data: Data
        読み込んだデータ

    Raises
    ----------
    ValueError
        読めない場合
    """
    # 画像のディレクトリは置いた表をラベルに使わない (学習のときの設定
    # には混ぜず, 読むときだけ足す. 読み込みの名前が無ければ判定で決める)
    recorded = bundle.dataset.info.get("source") or {}
    loader = chosen_loader(path, reader or recorded.get("loader"), options)
    try:
        data = load_data(path, loader=loader, **{
            **options, **folder_options(path, loader),
            **pair_kind(bundle, options, loader)
        })
    except Exception as first:
        try:
            again = chosen_loader(path, None, options)
            data = load_data(path, loader=again, **{
                **options, **folder_options(path, again),
                **pair_kind(bundle, options, again)
            })
        except Exception:
            advice = pair_advice(bundle) if (
                options.get(FOLDERS_OPTION) and reads_apart(path, options)
            ) else ""
            raise ValueError(
                advice or f"{path.name} を読めません ({inner(first)})。"
            ) from first
    if bundle.kind in TABLE_KINDS:
        data = reread_table(path, data, recorded.get("columns"), options)

    return data


def pair_cells(
    bundle: Bundle, data: Data, path: Path, options: dict
) -> Data:
    """
    相手のファイルを件として読んだデータに, 組の行に書いた表の値を入れる関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        相手のファイルを件として読んだデータ
    path: Path
        ファイルかディレクトリ
    options: dict
        組にする読み込みの設定

    Returns
    ----------
    filled: Data
        値を入れたデータ (組が 1 つも無い場所では, 渡したまま)
    """
    try:
        pairs = read_place(bundle, path, options)
    except ValueError:
        return data
    filled = with_pair_cells(bundle, data, pairs)

    return filled


def reads_apart(path: Path, options: dict) -> bool:
    """
    組にしなければ読めるかを返す関数

    組の相手が無いことと, 読めるファイルが 1 つも無いことを見分ける

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ
    options: dict
        組にする読み込みの設定

    Returns
    ----------
    readable: bool
        組にしない設定で読めれば True
    """
    options = {name: value for name, value in options.items()
               if name not in (FOLDERS_OPTION, "as_written")}
    loader = chosen_loader(path, None, options)
    try:
        load_data(path, loader=loader,
                  **{**options, **folder_options(path, loader)})
    except Exception:
        return False

    return True


def written_names(value: Any, names: list[str]) -> list[str]:
    """
    文字のまま読む列の設定 (as_written) を, 列の名前の並びにする関数

    Parameters
    ----------
    value: Any
        設定の値 (名前の並びか, 画面の欄に書いた文字)
    names: list[str]
        表の列の名前

    Returns
    ----------
    written: list[str]
        列の名前 (表に無い名前も残す)
    """
    # 欄に書いた文字は, 1 つの列の名前か, カンマで区切った名前
    if isinstance(value, str) and value not in names:
        written = [name.strip() for name in value.split(",")]
    else:
        written = listed_names(value)

    return written


def reread_table(
    path: Path, data: Data, columns: Optional[list], options: dict
) -> Data:
    """
    学習のときの列が 1 つも無い表を, 判定した形式で読み直す関数

    小さな parquet を CSV として読むと, エラーにならずに崩れた表になることが
    ある. 学習のときの列が 1 つでもあれば, 学習のときの読み込みで読んだ表を
    そのまま使う

    Parameters
    ----------
    path: Path
        表のファイル
    data: Data
        学習のときの読み込みで読んだ表
    columns: Optional[list]
        学習のデータの列の名前 (記録に無ければ None)
    options: dict
        読み込みの設定

    Returns
    ----------
    table: Data
        読み直した表 (読み直しても学習のときの列が無いか, 読めなければ
        渡した表のまま)
    """
    known = {str(name) for name in columns or []}
    if not known or known & set(map(str, data.frame.columns)):
        return data
    try:
        again = load_data(path, loader=table_loader(path), **options)
    except Exception:
        return data
    table = again if known & set(map(str, again.frame.columns)) else data

    return table


def table_loader(path: Path) -> str:
    """
    ファイルを表として読む読み込みの名前を, ML-EDA の判定で決める関数

    Parameters
    ----------
    path: Path
        表のファイル

    Returns
    ----------
    loader: str
        表の読み込みのうち最も確からしいもの. 列が 1 つだけか値の中にカンマの
        ある .txt は文のファイルとしか判定されないので, 候補が無ければ csv
    """
    found = [item["loader"] for item in detect(path)
             if item["kind"] in TABLE_KINDS]
    loader = found[0] if found else "csv"

    return loader


def chosen_loader(
    path: Path, loader: Optional[str], options: dict
) -> Optional[str]:
    """
    ディレクトリを読む読み込みの名前を, 無ければ ML-EDA の判定で決める
    関数

    Parameters
    ----------
    path: Path
        推論で読むファイルかディレクトリ
    loader: Optional[str]
        記録にある読み込みの名前 (無ければ None)
    options: dict
        読み込みの設定

    Returns
    ----------
    loader: Optional[str]
        読み込みの名前 (ディレクトリでは load_data と同じ判定で最も
        確からしいもの. ファイルと, 判定で決まらない場合は渡した値. 画像
        と音声のファイルは, 中身の種類の読み込み)
    """
    # 画像の読み込みで音声を読むと, 中身を読むまで止まらず, 理由が英語の文になる
    if loader in FOLDER_LOADERS.values() and path.is_file():
        names = [item["loader"] for item in detect(path)[:1]]
        loader = names[0] if {*names} & {*FOLDER_LOADERS.values()} else loader
    # 名前が無いディレクトリだけ判定 (置いた表を使わない設定を, 画像の
    # ディレクトリに渡すため)
    if loader is None and path.is_dir():
        found = detect(path, **options)
        if found:
            loader = found[0]["loader"]

    return loader


def shaped_source(bundle: Bundle, data: Data) -> Data:
    """
    読んだ表に, レシピの表を整える手順 (行の集計, 記録の無い日の 0 埋め)
    をかける関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    data: Data
        表と時系列で, 手順があり, まだ整えていなければ, 整えた表と整えた
        記録 (source の shaped) を持つ Data. 他は渡した Data のまま
    """
    # 前処理を済ませた分割と整えた表は整え直さない (個数の集計が数え直し
    # になるため)
    if (
        data.kind not in TABLE_KINDS or bundle.dataset is None
        or data.source.get(PREPROCESSED) is True
        or data.source.get(SHAPED)
    ):
        return data
    frame, record = shape_table(bundle.dataset, data.frame)
    if record is None:
        return data
    data = replace(data, frame=frame, source={**data.source, SHAPED: record})

    return data


def rows_source(
    bundle: Bundle, data: Optional[Data], frame: pd.DataFrame
) -> Union[Data, pd.DataFrame]:
    """
    read_source で読んだデータの行から作り直した表を, predict に渡す形に
    する関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Optional[Data]
        read_source で読んだデータ
    frame: pd.DataFrame
        その表の行から作り直した表 (並べ替え, 値の書き換えなど)

    Returns
    ----------
    source: Union[Data, pd.DataFrame]
        整えた表なら整えた記録付きの Data (整え直さないように), 写真を足した
        推論パッケージなら読んだ場所の記録付きの Data (写真の場所の起点).
        他は表のまま
    """
    # 整えた記録と, 足した写真の場所の起点を引き継ぐ
    photos = any(item["kind"] == "image"
                 for item in bundle.added_materials.values())
    if data is None or not (data.source.get(SHAPED) or photos):
        return frame
    source = replace(data, frame=frame.reset_index(drop=True))

    return source


def is_split(source: Any) -> bool:
    """
    書き出したデータセットの分割を指す辞書かを返す関数

    Parameters
    ----------
    source: Any
        推論するデータ

    Returns
    ----------
    result: bool
        dataset か split の鍵を持つ辞書なら True (雑音だけの推論パッケージの件数と種
        の辞書は False)
    """
    # 鍵のどれかを持つ辞書
    result = isinstance(source, dict) and any(
        key in source for key in SPLIT_KEYS
    )

    return result


def is_preprocessed(source: Any) -> bool:
    """
    前処理を済ませた分割 (辞書か, 目印付きの Data) かを返す関数

    Parameters
    ----------
    source: Any
        推論するデータ

    Returns
    ----------
    result: bool
        分割を指す辞書か, read_source が分割から作った Data なら True
    """
    # 目印は真偽値の True だけ
    result = is_split(source) or (
        isinstance(source, Data) and source.source.get(PREPROCESSED) is True
    )

    return result


def split_request(source: dict) -> tuple[Path, str]:
    """
    分割を指す辞書を確かめ, データセットの場所と分割の名前を返す関数

    Parameters
    ----------
    source: dict
        {"dataset": データセットのディレクトリ, "split": 分割の名前}

    Returns
    ----------
    root: Path
        データセットのディレクトリ (~ を広げ, たどった後の絶対パス)
    name: str
        分割の名前

    Raises
    ----------
    ValueError
        知らない鍵がある場合と, 場所か名前が空でない文字でない場合
    """
    # 鍵は dataset と split だけ, 値は空でない文字
    unknown = [str(k) for k in source if k not in SPLIT_KEYS]
    if unknown:
        raise ValueError(
            f"{'、'.join(unknown)} は知らない項目です (dataset と split "
            "だけ)。"
        )
    place, name = source.get("dataset"), source.get("split")
    if not isinstance(place, (str, Path)) or not str(place).strip():
        raise ValueError("dataset (データセットのディレクトリ) を書いて"
                         "ください。")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("split (分割の名前) を書いてください。")
    root = Path(place).expanduser().resolve()

    return root, name


def split_record(source: Union[dict, Data]) -> dict:
    """
    結果に残す, 推論した分割の記録を返す関数

    Parameters
    ----------
    source: Union[dict, Data]
        分割を指す辞書か, read_source が分割から作った Data

    Returns
    ----------
    record: dict
        dataset (たどった後の絶対パス) と name (分割の名前)
    """
    # 読み直せるように絶対パスで (Data は読んだときの場所と名前)
    if isinstance(source, Data):
        source = {key: source.source.get(key) for key in SPLIT_KEYS}
    root, name = split_request(source)
    record = {"dataset": str(root), "name": name}

    return record


def require_split_bundle(bundle: Bundle) -> None:
    """
    書き出したデータセットの分割を推論できる推論パッケージかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        表と時系列の, バージョン 1 のデータセットの列の推論の推論パッケージでない場合
    """
    # 推論パッケージごとに読み方の違う推論パッケージと, 1 件の中身が列でない推論パッケージの除外
    special = (
        bundle.from_rank or bundle.from_search or bundle.from_group
        or bundle.from_anomaly or bundle.from_uplift or bundle.from_price
        or bundle.from_demand or bundle.from_items or bundle.from_ready
        or bundle.from_noise or bundle.from_points or bundle.from_takes
        or bundle.from_tables or bool(bundle.dataset.info.get("materials"))
    )
    if special or bundle.kind not in TABLE_KINDS:
        raise ValueError(
            "書き出したデータセットの分割は、表と時系列のバージョン 1 のデータ"
            "セットの推論パッケージだけに渡せます。"
        )


def read_split(
    bundle: Bundle, source: dict, options: Optional[dict] = None
) -> Data:
    """
    書き出したデータセットの分割を, 前処理を済ませた目印付きで読む関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    source: dict
        {"dataset": データセットのディレクトリ, "split": 分割の名前}
    options: Optional[dict] = None
        読み込みの設定 (分割には渡せない)

    Returns
    ----------
    data: Data
        分割の表 (前処理の後の列. 目的の列は元の値) と, source に
        dataset, split, preprocessed (True)

    Raises
    ----------
    ValueError
        渡せない推論パッケージの場合, 読み込みの設定を渡した場合, データセットを
        読めない場合, 無い分割の場合, 推論パッケージのデータセットと違う場合
    """
    # 推論パッケージと辞書の確認 (読み込みの設定は場所を読むときだけ)
    require_split_bundle(bundle)
    if options:
        raise ValueError(
            "書き出したデータセットの分割には、読み込みの設定 (options) は"
            "使えません。"
        )
    root, name = split_request(source)

    # データセットの中だけを読む (バージョン 2 と 3, 外を指す場所は ML-EDA のエラー.
    # 壊れた説明や分割のファイルのエラー (YAML, parquet など) も, 元の文を
    # 添えた ValueError に)
    try:
        dataset = load_dataset(root)
    except Exception as error:
        raise ValueError(
            f"{root} を読めません ({type(error).__name__}: {inner(error)})。"
        ) from error
    if name not in dataset.frames:
        names = "、".join(dataset.frames) or "無し"
        raise ValueError(
            f"{root} に {name} の分割はありません (分割: {names})。"
        )

    # 推論パッケージのデータセットのコピーと, 説明の項目とレシピが同じもの (欠損の値
    # も等しく比べるため, 書き出した文字で)
    own, theirs = match_items(bundle.dataset), match_items(dataset)
    different = [key for key in own if own[key] != theirs[key]]
    if different:
        raise ValueError(
            f"{root} は推論パッケージを作ったデータセットと違います "
            f"({'、'.join(different)} が違う)。前処理を済ませた分割は、同じ"
            "前処理のデータセットだけを推論できます。"
        )

    # 目的の列は元の値 (分類はクラスの名前, 数はレシピの変換を戻した値)
    frame = dataset.frames[name].reset_index(drop=True).copy()
    for target in bundle.targets:
        if target in frame.columns:
            frame[target] = original_target(bundle, frame[target], target)
    data = Data(
        kind=bundle.kind, frame=frame,
        source={"dataset": str(root), "split": name, PREPROCESSED: True,
                FINGERPRINT: fingerprint(bundle.dataset)}
    )

    return data


def original_target(
    bundle: Bundle, values: pd.Series, target: str
) -> pd.Series:
    """
    分割の目的の列 (前処理の後の値) を元の値に戻す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    values: pd.Series
        分割の目的の列
    target: str
        目的の列の名前

    Returns
    ----------
    result: pd.Series
        分類はクラスの名前 (番号でない行と範囲の外の番号は欠損), 回帰と
        予測はレシピの変換を戻した値
    """
    # 分類の番号はクラスの順
    if bundle.task == "classification":
        classes = bundle.classes
        codes = pd.to_numeric(values, errors="coerce")
        names = [
            classes[int(v)]
            if pd.notna(v) and float(v).is_integer()
            and 0 <= int(v) < len(classes) else None
            for v in codes
        ]
        result = pd.Series(names, index=values.index, dtype=object)
        return result
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(np.float64)
    result = pd.Series(
        inverse_column(bundle, numbers, target), index=values.index
    )

    return result


def match_items(dataset: Any) -> dict:
    """
    分割と推論パッケージで同じであるべき説明の項目とレシピを, 比べられる文字にする
    関数

    Parameters
    ----------
    dataset: Any
        ML-EDA のデータセット (説明 info とレシピ recipe を持つ)

    Returns
    ----------
    items: dict
        SPLIT_MATCH の項目と recipe から, 鍵の順をそろえた JSON の文字
        (欠損の値 NaN も同じ文字になる)
    """
    # 数と文字の他 (日時など) も文字にして比べる
    values = {key: dataset.info.get(key) for key in SPLIT_MATCH}
    values["recipe"] = dataset.recipe
    items = {
        key: json.dumps(value, sort_keys=True, ensure_ascii=False,
                        default=str)
        for key, value in values.items()
    }

    return items


def fingerprint(dataset: Any) -> str:
    """
    分割と推論パッケージで同じであるべき説明の項目とレシピの指紋を返す関数

    Parameters
    ----------
    dataset: Any
        ML-EDA のデータセット

    Returns
    ----------
    digest: str
        match_items の文字の sha256 (16 進)
    """
    # 鍵の順をそろえた文字の hash
    text = json.dumps(match_items(dataset), sort_keys=True)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return digest


def check_preprocessed(bundle: Bundle, data: Data) -> None:
    """
    目印付きの Data が, この推論パッケージと同じデータセットから読んだものかを
    確かめる関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    data: Data
        read_source が分割から作った Data

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        読んだデータセットの指紋が推論パッケージのデータセットと違う場合 (別の推論パッケージで
        読んだ Data と, 指紋の無い Data)
    """
    # 前処理を飛ばすので, 同じ前処理のデータセットの値だけ
    if data.source.get(FINGERPRINT) != fingerprint(bundle.dataset):
        raise ValueError(
            "前処理を済ませた分割は、この推論パッケージを作ったデータセットと説明か"
            "レシピが違います。この推論パッケージで分割を読み込み直してください。"
        )


def refuse_preprocessed(source: Any, what: str) -> None:
    """
    前処理の前の行が要る処理に, 前処理を済ませた分割を渡したら止める関数

    Parameters
    ----------
    source: Any
        渡したデータ
    what: str
        処理の名前 (エラーメッセージに使う)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        分割を指す辞書か, 分割から作った Data の場合
    """
    # 前処理の前の列から作り直す処理の拒否 (分割の列では動かないため)
    if is_preprocessed(source):
        raise ValueError(
            f"{what}は前処理の前の行が必要なので、書き出したデータセットの"
            "分割には使えません。"
        )


def refuse_rebuilt(bundle: Bundle, source: Any, what: str) -> None:
    """
    元の値に戻せない数の予測を, 元の値と比べようとしたら止める関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    source: Any
        渡したデータ
    what: str
        処理の名前 (エラーメッセージに使う)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        目的変数に前の値に戻せない手順をかけた回帰か予測の推論パッケージに,
        前処理の前の表を渡した場合
    """
    # 書き出した分割の正解は, 予測と同じ手順の後の値
    if bundle.task == "classification" or is_preprocessed(source):
        return
    steps = unrestorable_steps(bundle.dataset.recipe, bundle.targets)
    if steps:
        raise ValueError(
            f"この推論パッケージは、目的変数に「{'」と「'.join(steps)}」の手順"
            f"をかけた後の値を予測するので、元の値の表では{what}ができません。"
            "書き出したデータセットの分割を渡してください。"
        )


def features_of(
    bundle: Bundle, data: Data
) -> tuple[np.ndarray, list[str]]:
    """
    表の列に前処理をかけ, 学習に使う列の配列と行ごとの問題を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    data: Data
        読み込んだデータ

    Returns
    ----------
    x: np.ndarray
        (件数, 列の数) の float32 の配列
    reasons: list[str]
        行ごとの予測できない理由 (予測できる行は空の文字)
    """
    # 前処理を済ませた分割は学習に使う列のまま
    if data.source.get(PREPROCESSED) is True:
        check_preprocessed(bundle, data)
        lost = [c for c in bundle.dataset.features
                if c not in data.frame.columns]
        if lost:
            raise ValueError(
                "前処理を済ませた分割に学習に使う列がありません: "
                + "、".join(map(str, lost[:5]))
            )
        frame = data.frame[bundle.dataset.features]
        failed = [""] * len(frame)
    else:
        frame, failed = transformed(bundle, data)
    try:
        x = frame.to_numpy(dtype=np.float32, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"前処理の後に数でない列があります ({inner(error)})。レシピで数に"
            "してください。"
        ) from error
    reasons = []
    for row in frame.itertuples(index=False):
        lost = [name for name, value in zip(frame.columns, row)
                if pd.isna(value)]
        reasons.append(
            MISSING_PREFIX + "、".join(lost[:5])
            + (" など。" if len(lost) > 5 else "。") if lost else ""
        )
    reasons = [a or b for a, b in zip(failed, reasons)]
    # 前の行が足りずに過去の値の列を作れない行は, 足す行の長さを書く
    if data.source.get(PREPROCESSED) is not True:
        reasons = history_reasons(
            bundle.dataset.recipe.get("steps", []), data.frame, reasons
        )

    return x, reasons


def formula_values(
    bundle: Bundle, data: Data
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    """
    表に前処理をかけ, 式が使う列の値と行ごとの問題を返す関数

    Parameters
    ----------
    bundle: Bundle
        表の列の式の推論パッケージ
    data: Data
        読み込んだデータ

    Returns
    ----------
    values: dict[str, np.ndarray]
        式の入力の名前から, 入力の形と型の値
    numbers: dict[str, np.ndarray]
        写真などの前後の行の値を並べる入力の名前から, 並べる行の番号
    reasons: list[str]
        行ごとの計算できない理由 (計算できる行は空の文字)
    """
    # 前処理を済ませた分割は学習に使った列のまま
    if data.source.get(PREPROCESSED) is True:
        check_preprocessed(bundle, data)
        values, reasons = column_values(bundle, data.frame)
        return values, {}, number_reasons(bundle, values, reasons)
    # (ファイルの場所の列は, この後で行の番号に替わる)
    check_file_order(bundle, data)
    data = replace(data, frame=without_blanks(
        bundle, numbered_rows(bundle, data.frame)
    ))
    part, _ = used_only(bundle, data.frame)
    frame, failed = transformed(part, data)
    values, reasons = column_values(part, frame)
    reasons = history_reasons(
        part.dataset.recipe.get("steps") or [], data.frame,
        [a or b for a, b in zip(failed, reasons)]
    )
    reasons = neighbor_reasons(part.dataset, data.frame,
                               bool(data.source.get(SHAPED)), reasons)
    reasons = number_reasons(bundle, values, reasons)

    return values, near_numbers(bundle, frame), reasons


def transformed(
    bundle: Bundle, data: Data
) -> tuple[pd.DataFrame, list[str]]:
    """
    表の列に前処理をかけ, 学習に使う列の表と行ごとの失敗の理由を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    data: Data
        読み込んだデータ

    Returns
    ----------
    frame: pd.DataFrame
        学習に使う列の表
    failed: list[str]
        行ごとの前処理で除いたか失敗した理由 (他の行は空の文字)

    Raises
    ----------
    ValueError
        前処理に要る列が無い場合と, 重複を除く手順があり, ML-EDA が古くて
        別の行の値になる場合
    """
    # 当てはめた値のままの前処理 (行は増減しない. 表を整える手順は
    # read_source でかけた). 一部の行の値で全体が失敗した場合は, 行ごとに
    # かけて失敗した行を飛ばす (過去の値の列は前の行が要るので行ごとには
    # かけない)
    record = data.source.get(SHAPED)
    try:
        frame = transform_shaped(
            bundle.dataset, data.frame, bool(record)
        )
        failed = [""] * len(frame)
        # 行を落とす手順で落ちた行 (ML-EDA が手順の名前を返す場合)
        for row, op in (frame.attrs.get("dropped") or {}).items():
            failed[int(row)] = dropped_reason(str(op))
    except ValueError as error:
        steps = [s["op"] for s in bundle.dataset.recipe.get("steps", [])]
        if "lag" in steps or "前処理の後に、学習に使う列が足りません" in str(
            error
        ) or "にかける列がありません" in str(error):
            raise
        frame, failed = transform_rows(bundle, data.frame, record)

    return frame, failed


def transform_rows(
    bundle: Bundle, frame: pd.DataFrame, record: Optional[dict] = None
) -> tuple[pd.DataFrame, list[str]]:
    """
    1 行ずつ前処理をかけ, 失敗した行を欠損と理由にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    frame: pd.DataFrame
        元の表 (record があれば整えた後の表)
    record: Optional[dict] = None
        整えた記録 (あれば 1 行ずつも表を整える手順をかけ直さない)

    Returns
    ----------
    result: pd.DataFrame
        学習に使う列の表 (失敗した行は欠損)
    failed: list[str]
        行ごとの失敗の理由 (成功した行は空の文字)

    Raises
    ----------
    OldMlEda
        重複を除く手順があり, ML-EDA が古くて別の行の値になる場合
    """
    # 行ごとの前処理 (遅いので, 全体で失敗したときだけ使う)
    parts = []
    failed = []
    columns = bundle.dataset.features
    for index in range(len(frame)):
        try:
            part = transform_shaped(
                bundle.dataset, frame.iloc[[index]], bool(record)
            )
            failed.append("")
        except OldMlEda:
            # どの行にも同じ理由なので, 行ごとの理由にせずに止める
            raise
        except ValueError as error:
            part = pd.DataFrame(
                [[np.nan] * len(columns)], columns=columns,
                index=frame.index[[index]]
            )
            failed.append(f"前処理できません ({inner(error)})。")
        parts.append(part)
    result = pd.concat(parts) if parts else pd.DataFrame(columns=columns)

    return result, failed


def trained_shape(
    bundle: Bundle, material: Optional[str] = None
) -> Optional[tuple]:
    """
    学習のデータセットの 1 件の中身の形を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    material: Optional[str] = None
        足した入力データの名前 (省略すると先頭の入力データ)

    Returns
    ----------
    shape: Optional[tuple]
        1 件の形 (件のある分割の説明に形が無ければ None)
    """
    shape = item_shape(bundle.dataset.info, material)

    return shape


def trained_channels(
    bundle: Bundle, trained: Optional[tuple]
) -> Optional[int]:
    """
    画像のデータセットの推論パッケージで, 学習の入力のチャンネル数を返す関数

    学習の 1 件の形は (チャンネル, 高さ, 幅) が前提 (ML-EDA の画像の書き
    出しの形). 1 件を (高さ, 幅, チャンネル) で返す自前の手順では, 先頭の
    高さをチャンネル数と取り違える

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    trained: Optional[tuple]
        学習の 1 件の形 (trained_shape の値)

    Returns
    ----------
    channels: Optional[int]
        (チャンネル, 高さ, 幅) の先頭の数 (画像でないか形が分からなければ
        None)
    """
    # 画像の 1 件は (チャンネル, 高さ, 幅)
    kind = bundle.dataset.info.get("kind")
    channels = trained[0] if kind == "image" and trained is not None and (
        len(trained) == 3
    ) else None

    return channels


def items_of(
    bundle: Bundle, data: Data, file: Optional[TakenFile] = None,
    count: Optional[int] = None
) -> tuple[Optional[np.ndarray], list[str]]:
    """
    1 件ずつ中身の手順をかけて並べ, 行ごとの問題を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    data: Data
        読み込んだデータ
    file: Optional[TakenFile] = None
        途中の名前に渡すファイルの読み方 (学習と同じデータを渡すなら None)
    count: Optional[int] = None
        点群の全ての点に答えるときの, 1 回に渡す点の数 (答えないなら None)

    Returns
    ----------
    items: Optional[np.ndarray]
        (件数, ...) の配列 (読めなかった行は 0. 1 件も読めなければ None. 点の数が
        count と違う点群は, 1 回目に渡す点だけ)
    reasons: list[str]
        行ごとの予測できない理由 (予測できる行は空の文字)

    Raises
    ----------
    ValueError
        数値の配列で, 全ての件の形か型 (実数か複素数か) が学習と違う場合
    """
    # 読めない件と, 学習の形 (分からなければ他の件の形) と違う件は理由を
    # 付けて飛ばす
    arrays: list = []
    reasons = []
    misfits = 0
    numeric = bundle.kind == "array"
    complex_input = complex_sides(bundle.dataset.info)[0]
    trained = trained_shape(bundle)
    shape = trained if file is None else file.shape
    taken = taken_shape(bundle.dataset.info["arrays"]["input"]) if (
        numeric and trained is not None
    ) else None
    channels = trained_channels(bundle, trained)
    rate = heard_rate(bundle)
    for index in range(len(data.frame)):
        try:
            item = data.load_item(index)
            gap = rate_gap(item, rate)
            if gap:
                arrays.append(None)
                reasons.append(gap)
                continue
            if isinstance(item, str) and not item.strip():
                arrays.append(None)
                reasons.append("文が空です。")
                continue
            if numeric and np.iscomplexobj(item) != complex_input:
                # 学習と違う型のまま進むと, 虚部が消えるか, 位相の無い値で
                # 予測してしまう
                arrays.append(None)
                misfits += 1
                reasons.append(type_reason(complex_input))
                continue
            if numeric and taken not in (None, np.shape(item)):
                # 格子を粗くする前の形で受け取るので, 前処理をかける前に比べる
                # (どの軸がどう違うかを理由に書くため)
                arrays.append(None)
                misfits += 1
                gap = shape_gap(np.shape(item), taken, "学習")
                side = bundle.dataset.info["arrays"]["input"]
                reasons.append(f"入力の配列の形が、学習と違います。{gap}です。"
                               f"{shape_advice(data, side)}")
                continue
            # 手順の前に学習のチャンネル数へそろえる処理 (カラーや透明度の
            # ある PNG を飛ばさないため)
            if channels is not None:
                item = match_channels(item, channels)
            array, reason = (bundle.dataset.transform_item(item), "") if (
                file is None
            ) else file.read(partial(Dataset.transform_item, item=item))
        except Exception as error:
            arrays.append(None)
            reasons.append(f"中身を読めません ({inner(error)})。")
            continue
        if reason:
            arrays.append(None)
            reasons.append(reason)
            continue
        if count is not None and len(array) != count:
            array = first_points(array, count)
        if shape is not None and array.shape != shape:
            arrays.append(None)
            reasons.append(misfit_reason(
                bundle, array.shape, shape,
                "他の件" if trained is None else "学習"
            ))
            continue
        shape = array.shape
        arrays.append(array)
        reasons.append("")
    first = next((a for a in arrays if a is not None), None)
    if numeric and misfits and misfits == len(arrays):
        # 1 つのファイルの配列は全ての件が同じ形なので, 件ごとの理由にせず
        # 止める
        raise ValueError(reasons[0])
    if first is None:
        return None, reasons
    blank = np.zeros(shape, dtype=first.dtype)
    items = np.stack([blank if a is None else a for a in arrays])

    return items, reasons


def misfit_reason(
    bundle: Bundle, found: tuple, expected: tuple, label: str
) -> str:
    """
    1 件の形が合わないときの, 予測しない理由の文を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    found: tuple
        前処理をかけた 1 件の形
    expected: tuple
        合うはずの形
    label: str
        合うはずの形の呼び方 (学習, 他の件)

    Returns
    ----------
    reason: str
        音の波形なら, チャンネルとサンプルのどちらの数が違うかの文. ほかは,
        2 つの形を並べた文
    """
    steps = (bundle.dataset.recipe or {}).get("item_steps") or []
    waves = bundle.kind == "audio" and len(found) == len(expected) == 2 and (
        {step.get("op") for step in steps} <= WAVE_STEPS
    )
    gap = "、".join(
        f"{name}の数が {ours:,} ({label}は {theirs:,})"
        for name, ours, theirs in zip(WAVE_AXES, found, expected)
        if ours != theirs
    )
    reason = f"音の形が、{label}と違います。{gap}です。" if waves else (
        f"形が {found} で、{label}の {expected} と違います。"
    )

    return reason


def type_reason(complex_input: bool) -> str:
    """
    入力の配列の型 (実数か複素数か) が学習と違うときの, 理由と直し方の文を
    返す関数

    Parameters
    ----------
    complex_input: bool
        学習の入力が複素数の配列か

    Returns
    ----------
    reason: str
        理由と直し方の文
    """
    reason = (
        f"入力の配列が実数で、学習の複素数 ({COMPLEX_DTYPE}) と違います。"
        "大きさだけや実部だけでなく、大きさと位相の両方を持つ複素数の配列で"
        "保存し直してください。"
        if complex_input else
        "入力の配列が複素数で、学習の実数と違います。このモデルは位相を"
        "使えません。学習と同じ実数の値 (大きさなど) の配列で保存し直して"
        "ください。"
    )

    return reason


def material_of(
    bundle: Bundle, data: Data, material: dict,
    file: Optional[TakenFile] = None, count: Optional[int] = None
) -> tuple[Optional[np.ndarray], list[str]]:
    """
    足した入力データを 1 件ずつ読んで中身の手順をかけ, 行ごとの問題を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読み込んだデータ (入力データの列を持つ)
    material: dict
        データセットの説明の入力データ (name, kind, column)
    file: Optional[TakenFile] = None
        途中の名前に渡すファイルの読み方 (学習と同じデータを渡すなら None)
    count: Optional[int] = None
        点群の全ての点に答えるときの, 1 回に渡す点の数 (答えないなら None)

    Returns
    ----------
    values: Optional[np.ndarray]
        (件数, ...) の配列 (読めなかった行は 0. 1 件も読めなければ None. 点の数が
        count と違う値は, 1 回目に渡す点だけ)
    reasons: list[str]
        行ごとの予測できない理由 (予測できる行は空の文字)

    Raises
    ----------
    ValueError
        入力データの列がデータに無い場合
    """
    name, column = material["name"], material["column"]
    if column not in data.frame.columns:
        raise ValueError(
            pair_advice(bundle, column) or point_advice(bundle, column) or
            bundle.kind == "array" and set_advice(
                bundle.dataset.info, data.source,
                [item["column"] for item in bundle.added_materials.values()]
            ) or
            f"このモデルは「{column}」の列も使います。データに「{column}」の列を"
            f"足してください。{goal_words(bundle, column)}"
        )
    arrays: list = []
    reasons = []
    shape = trained_shape(bundle, name)
    rate = heard_rate(bundle, name)
    # 写真の場所の起点 (読み込んだフォルダか, 表のファイルのあるフォルダ)
    place = data.source.get("root") or data.source.get("path")
    root = None if place is None else Path(place)
    if root is not None and root.is_file():
        root = root.parent

    # 点ごとの値は, 点群の手順が選んだ点と同じ点のものを選ぶ
    pointed = name in point_materials(bundle.dataset)
    for index, value in enumerate(data.frame[column]):
        source = data.source
        # 渡された表 (DataFrame) は起点が無いが, 絶対パスはそのまま読める
        if material["kind"] == "image" and root is None and (
            isinstance(value, (str, Path)) and Path(value).is_absolute()
        ):
            source = {"root": str(Path(value).parent)}
        try:
            if material["kind"] == "text" and (
                pd.isna(value) or not str(value).strip()
            ):
                raise ValueError("文が空です。")
            if file is not None:
                array, reason = file.read(partial(
                    Dataset.transform_material, name=name, value=value,
                    source=source
                ))
            elif pointed:
                array, reason = point_values(
                    bundle.dataset, name, value, source, data.load_item(index),
                    count
                ), ""
            else:
                array = bundle.dataset.transform_material(name, value, source)
                reason = ""
            gap = "" if rate is None else rate_gap(
                read_audio(root / value), rate
            )
            if gap or file is not None:
                arrays.append(None if gap else array)
                reasons.append(gap or reason)
                continue
            if shape is not None and array.shape != shape:
                raise ValueError(
                    f"形が {array.shape} で、学習の {shape} と違います。"
                )
        except Exception as error:
            arrays.append(None)
            reasons.append(
                f"「{column}」を読めません ({inner(error)})。"
                + photo_hint(material, value, root)
            )
            continue
        arrays.append(array)
        reasons.append("")
    first = next((a for a in arrays if a is not None), None)
    if first is None:
        return None, reasons
    values = np.stack([np.zeros_like(first) if a is None else a
                       for a in arrays])

    return values, reasons


def photo_hint(material: dict, value: Any, root: Optional[Path]) -> str:
    """
    写真の場所が原因で読めないときの, 直し方の文を返す関数

    Parameters
    ----------
    material: dict
        データセットの説明の入力データ (kind を読む)
    value: Any
        入力データの列の値
    root: Optional[Path]
        写真の場所の起点 (分からなければ None)

    Returns
    ----------
    hint: str
        直し方の文 (場所が原因でなければ空の文字)
    """
    # 場所が書かれていない件と, 文の入力データは直し方を足さない
    if material["kind"] != "image" or not isinstance(value, (str, Path)):
        return ""
    if root is None:
        return "" if Path(value).is_absolute() else (
            "表のファイルの場所を渡してください。"
        )
    # 起点の中にあるファイルなら, 中身の問題
    path = root / value
    try:
        found = path.is_file() and path.resolve().is_relative_to(
            root.resolve()
        )
    except OSError:
        found = False
    hint = "" if found else (
        "写真のパスは、表のファイルのあるフォルダから書いてください。"
    )

    return hint


def shape_inputs(
    bundle: Bundle, sources: dict, count: Optional[int] = None
) -> list:
    """
    中身の出どころごとの配列を, モデルの入力の順のテンソルにする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    sources: dict
        features と items の配列 (あるものだけ)
    count: Optional[int] = None
        件数 (省略すると配列の件数. 繰り返しの手順の中身の入力の形に使う)

    Returns
    ----------
    tensors: list
        モデルの入力の順のテンソル (繰り返しの手順の中身は始まりの中身,
        時刻は件数の 0)

    Raises
    ----------
    ValueError
        データに無い出どころを使う入力がある場合
    """
    # 件数 (手順の雑音の形と時刻の保存場所に)
    if count is None:
        count = len(next(iter(sources.values()))) if sources else 0
    procedure = bundle.procedure

    # 文の番号の並びは整数, 複素数の配列は複素数のまま, 他は小数. 先頭に足す
    # 番号は文の並びだけ
    tensors = []
    for name, item in bundle.input_plan().items():
        if item["source"] in STEP_SOURCES:
            tensors.append(step_placeholder(
                bundle, item, sources, count, procedure
            ))
            continue
        if item["source"] in (COLUMN, TAKES):
            # 座標と表の列と測ったデータは, 式の入力の形と型にそろえてある
            key = column_key(name) if bundle.from_columns else name
            tensors.append(torch.from_numpy(np.array(sources[key])))
            continue
        # 前後の行の値を並べる入力は, 入力ごとの配列
        place = column_key(name) if item.get(ROWS) else (
            item.get("material") or item["source"]
        )
        if place not in sources:
            raise ValueError(
                f"入力 {name} の {item['source']} が {bundle.kind} のデータに"
                "ありません。"
            )
        # 足した入力データを受ける入力は, その入力データの配列
        material = bundle.added_materials.get(item.get("material"))
        array = np.asarray(sources[place])
        if item.get("row") is not None:
            # 1 件の配列の行 (学習済みのモデルの tokenizer の文の input_ids と
            # attention_mask)
            array = array[:, item["row"]]
        kind = bundle.kind if material is None else material["kind"]
        integer = item["source"] == "items" and kind == "text"
        dtype = (np.int64 if integer
                 else np.complex64 if np.iscomplexobj(array) else np.float32)
        tensor = torch.from_numpy(np.array(array, dtype=dtype))
        if item["prepend"]:
            if not integer:
                raise ValueError(
                    f"入力 {name} の prepend は文の番号の並びにだけ使えます。"
                )
            head = torch.tensor(item["prepend"], dtype=torch.long)
            tensor = torch.cat([head.expand(len(tensor), -1), tensor], dim=1)
        tensors.append(tensor)

    return tensors


def step_placeholder(
    bundle: Bundle, item: dict, sources: dict, count: int,
    procedure: Optional[dict]
) -> torch.Tensor:
    """
    繰り返しの手順の中身と時刻の入力の, 始まりのテンソルを作る関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    item: dict
        入力の出どころ (source と prepend)
    sources: dict
        features と items の配列 (あるものだけ)
    count: int
        件数
    procedure: Optional[dict]
        繰り返しの手順の設定

    Returns
    ----------
    tensor: torch.Tensor
        時刻は (件数,) の 0. 中身は, 雑音から始まる手順なら 1 件の形の 0
        (雑音は推論のときに引く). 番号の並びから始まる手順では, ほかに
        データの入力があれば始まりの番号 (prepend) だけ, 無ければ items の
        番号の並び (prepend を足したもの)

    Raises
    ----------
    ValueError
        始まりの番号から始める入力に prepend が無い場合, 続きを書く手順で
        items が無い場合
    """
    # 時刻は手順が渡すので保存場所だけ
    if item["source"] == "time" or procedure is None:
        tensor = torch.zeros(count)
        return tensor
    if get_procedure(str(procedure["name"])).start == "noise":
        shape = [int(v) for v in bundle.output_info["shape"]]
        tensor = torch.zeros((count, *shape))
        return tensor

    # 文を出す側の入力 (ほかにデータの入力がある) は, 決まった始まりの
    # 番号から (音声や文を条件に文を生成するときの, 学習済みのモデルの始まりの
    # 番号など. データの種類は問わない)
    if bundle.state_start == "prepend":
        if not item["prepend"]:
            raise ValueError(
                f"手順 {procedure['name']} は、state の入力に始まりの番号 "
                "(prepend) が必要です。"
            )
        tensor = fixed_start(item["prepend"], count)
        return tensor

    # state の入力がデータの入力そのものなら, 渡した番号の並びの続き
    if "items" not in sources:
        raise ValueError(
            f"手順 {procedure['name']} は始まりの番号の並び (items) が必要です。"
        )
    tensor = torch.from_numpy(np.array(sources["items"], dtype=np.int64))
    if item["prepend"]:
        head = torch.tensor(item["prepend"], dtype=torch.long)
        tensor = torch.cat([head.expand(len(tensor), -1), tensor], dim=1)

    return tensor


def pick_output(out: Any, chosen: Optional[str]) -> torch.Tensor:
    """
    モデルの出力が辞書なら, 使う出力を選ぶ関数

    Parameters
    ----------
    out: Any
        モデルの出力
    chosen: Optional[str]
        使う出力の名前 (1 つだけなら None で可)

    Returns
    ----------
    tensor: torch.Tensor
        使う出力

    Raises
    ----------
    ValueError
        使う出力が決まらない場合
    """
    # 書いた名前か 1 つだけの出力
    if not isinstance(out, dict):
        return out
    if chosen is None and len(out) != 1:
        raise ValueError(
            f"モデルの出力が {'、'.join(out)} の {len(out)} つ "
            "あります。使う出力を model.output に書いてください。"
        )
    if chosen is not None and chosen not in out:
        raise ValueError(
            f"出力 {chosen} がありません (出力: {'、'.join(out)})。"
        )
    tensor = out[chosen] if chosen is not None else next(iter(out.values()))

    return tensor


class StepModel:
    def __init__(
        self, model: Any, tensors: list, sources: list[str],
        chosen: Optional[str]
    ):
        # モデル, 条件の入力, 入力ごとの出どころ, 使う出力を保存
        self.model = model
        self.tensors = tensors
        self.sources = sources
        self.chosen = chosen

    def __call__(
        self, state: torch.Tensor, t: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        手順の中身と時刻を入力の順に置いてモデルを呼ぶ関数

        Parameters
        ----------
        state: torch.Tensor
            手順の中身
        t: Optional[torch.Tensor] = None
            時刻 (時刻を渡さない手順は None)

        Returns
        ----------
        output: torch.Tensor
            使う出力
        """
        # 中身と時刻の入力を差し替え, 他は条件のまま
        inputs = []
        for source, tensor in zip(self.sources, self.tensors):
            if source == "state":
                inputs.append(state)
            elif source == "time":
                inputs.append(t)
            else:
                inputs.append(tensor)
        output = pick_output(self.model(*inputs), self.chosen)

        return output


def run_steps(
    bundle: Bundle, tensors: list, batch_size: int, device: str,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    繰り返しの手順で, 決まった件数ずつ出力を作る関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    tensors: list
        モデルの入力の順のテンソル (shape_inputs の結果)
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス
    seed: Optional[int] = None
        乱数の種 (省略すると推論パッケージの手順の種)

    Returns
    ----------
    outputs: np.ndarray
        手順の出した中身を並べた配列
    """
    # 1 つの生成器から, 件数の順に雑音と乱数を引く (同じ入力と種なら同じ)
    config = bundle.procedure or {}
    name = str(config["name"])
    procedure = get_procedure(name)
    generator = make_generator(int(config["seed"] if seed is None else seed))
    sources = [item["source"] for item in bundle.input_plan().values()]
    index = sources.index("state")
    model = bundle.model().to(device)
    chosen = bundle.info["model"].get("output")
    noise = start_states(tensors[index], generator) if (
        procedure.start == "noise"
    ) else None
    parts = []
    for start in range(0, len(tensors[index]), batch_size):
        batch = [t[start:start + batch_size].to(device) for t in tensors]
        state = batch[index]
        if noise is not None:
            state = noise[start:start + batch_size].to(device)
        step_model = StepModel(model, batch, sources, chosen)
        out = run_procedure(
            name, step_model, state, int(config["steps"]), generator,
            **(config.get("options") or {})
        )
        out = out.detach().cpu()
        parts.append((plain_output(bundle, out) if out.is_floating_point()
                      or out.is_complex() else out).numpy())
    model.to("cpu")
    outputs = join_parts(parts, (config.get("options") or {}).get("eos"))

    return outputs


def plain_output(bundle: Bundle, out: torch.Tensor) -> torch.Tensor:
    """
    モデルの出力の桁を, 推論の計算で使う型にそろえる関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    out: torch.Tensor
        モデルの使う出力

    Returns
    ----------
    plain: torch.Tensor
        float32 の出力 (正解が複素数の推論パッケージは complex64)

    Raises
    ----------
    ValueError
        実数か複素数かが, 推論パッケージの出力と違う場合
    """
    # 実部だけを答えにすると, 位相が消えたことに誰も気付けないので止める
    complex_output = is_complex(bundle.output_info)
    if out.is_complex() and not complex_output:
        raise ValueError(
            "モデルの出力が複素数ですが、この推論パッケージの出力は実数です。"
            "実部だけを使うと位相が消えるので、推論しません。モデルの最後に "
            "complex.ToPolar (大きさと位相に分ける部品) などを足して、出力を"
            "実数にしてください。"
        )
    if complex_output and not out.is_complex():
        raise ValueError(
            "モデルの出力が実数ですが、正解は複素数です。モデルの最後に "
            "complex.FromChannels (実部と虚部のチャンネルから複素数を作る"
            "部品) などを足して、出力を複素数にしてください。"
        )
    plain = out.to(torch.complex64 if complex_output else torch.float32)

    return plain


def start_states(
    like: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """
    雑音から始まる手順の, 全ての件の始まりの雑音を件の順に引く関数

    件ごとに引くので, 1 回に渡す件数に依らず, 件数を増やしても前の件の
    雑音は変わらない

    Parameters
    ----------
    like: torch.Tensor
        (件数, 1 件の形) の保存場所
    generator: torch.Generator
        乱数の生成器

    Returns
    ----------
    noise: torch.Tensor
        (件数, 1 件の形) の雑音 (cpu)
    """
    # 1 件ずつ引いて並べる
    shape = (1, *like.shape[1:])
    rows = [start_noise(shape, generator) for _ in range(len(like))]
    noise = torch.cat(rows) if rows else torch.zeros(tuple(like.shape))

    return noise


def join_parts(parts: list, eos: Any) -> np.ndarray:
    """
    件数ずつの手順の出力を, 長さをそろえて並べる関数

    Parameters
    ----------
    parts: list
        件数ずつの出力
    eos: Any
        終わりの番号 (文の手順で早く止まった件の埋め. None なら 0)

    Returns
    ----------
    outputs: np.ndarray
        並べた出力
    """
    # 文の手順は件数ずつ止まる長さが違うので, 最も長いものに埋め
    if not parts:
        outputs = np.zeros((0,))
        return outputs
    if all(p.ndim == 2 for p in parts):
        width = max(p.shape[1] for p in parts)
        fill = 0 if eos is None else int(eos)
        parts = [
            np.pad(p, ((0, 0), (0, width - p.shape[1])),
                   constant_values=fill)
            for p in parts
        ]
    outputs = np.concatenate(parts)

    return outputs


def finite_raw(raw: np.ndarray) -> np.ndarray:
    """
    モデルの出力の行ごとに, 全ての値が数かを返す関数

    Parameters
    ----------
    raw: np.ndarray
        モデル (か繰り返しの手順) の出力

    Returns
    ----------
    finite: np.ndarray
        行ごとの真偽値
    """
    # 整数の出力 (番号の並び) は常に数
    values = np.asarray(raw)
    if not np.issubdtype(values.dtype, np.inexact) or values.ndim == 0:
        finite = np.ones(len(values) if values.ndim else 0, dtype=bool)
        return finite
    finite = np.isfinite(values.reshape(len(values), -1)).all(axis=1)

    return finite


def default_batch(bundle: Bundle) -> int:
    """
    1 回にモデルへ渡す件数の既定の値を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    count: int
        256. 数値の配列と音声の出力では, 入力と出力の 1 件の値の数の大きい
        方が多いほど減らした件数 (1 以上)
    """
    if bundle.form not in ("array", "audio"):
        return BATCH_ITEMS
    output = bundle.output_info
    shapes = (trained_shape(bundle),
              output.get("target_shape") or output.get("shape"))
    largest = max((math.prod(shape) for shape in shapes if shape), default=1)
    count = min(BATCH_ITEMS, max(1, BATCH_VALUES // largest))

    return count


def run_model(
    bundle: Bundle, tensors: list, batch_size: int, device: str,
    seed: Optional[int] = None, count: Optional[int] = None
) -> np.ndarray:
    """
    モデルを推論のモードで決まった件数ずつ動かす関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    tensors: list
        モデルの入力の順のテンソル
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス
    seed: Optional[int] = None
        繰り返しの手順か式の乱数の種 (省略すると推論パッケージの種)
    count: Optional[int] = None
        件数 (入力の無い式だけで要る. ほかは入力の件数)

    Returns
    ----------
    outputs: np.ndarray
        使う出力を並べた配列

    Raises
    ----------
    ValueError
        出力が辞書で, 使う出力が決まらない場合と, 出力の型 (実数か複素数か)
        が推論パッケージと違う場合
    """
    # 繰り返しの手順の推論パッケージは手順で, 式の推論パッケージは式で
    if bundle.procedure:
        outputs = run_steps(bundle, tensors, batch_size, device, seed)
        return outputs
    if bundle.from_formula:
        count = len(tensors[0]) if tensors else int(count or 0)
        outputs = np.concatenate([
            plain_output(bundle, part).cpu().numpy() for part in run_formula(
                bundle, tensors, count, batch_size, device, seed
            )
        ])
        return outputs

    # 出力が辞書なら, 書いた名前か 1 つだけの出力
    model = bundle.model().to(device)
    chosen = bundle.info["model"].get("output")
    parts = []
    with torch.no_grad():
        for start in range(0, len(tensors[0]), batch_size):
            batch = [t[start:start + batch_size].to(device) for t in tensors]
            out = pick_output(model(*batch), chosen)
            parts.append(plain_output(bundle, out.detach()).cpu().numpy())
    model.to("cpu")
    outputs = np.concatenate(parts) if parts else np.zeros((0,))

    return outputs


def inverse_target(bundle: Bundle, values: np.ndarray) -> np.ndarray:
    """
    レシピで変換した目的の列の値を, 元の単位に戻す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    values: np.ndarray
        モデルの出力の値

    Returns
    ----------
    result: np.ndarray
        元の単位の値
    """
    # 正解の列が複数なら, 列ごとに戻す
    names = bundle.targets
    if len(names) > 1 and np.ndim(values) == 2:
        result = np.column_stack([
            inverse_column(bundle, np.asarray(values)[:, index], name)
            for index, name in enumerate(names)
        ])
        return result
    result = inverse_column(bundle, values, bundle.dataset.info.get("target"))

    return result


def inverse_column(
    bundle: Bundle, values: np.ndarray, target: Any
) -> np.ndarray:
    """
    レシピで変換した 1 つの正解の列の値を, 元の単位に戻す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    values: np.ndarray
        モデルの出力の値
    target: Any
        正解の列の名前

    Returns
    ----------
    result: np.ndarray
        元の単位の値
    """
    result = original_unit(bundle.dataset.recipe, values, target)

    return result


def decode(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    モデルの出力を, 出力の形に合わせて元の形の列にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        モデルの出力

    Returns
    ----------
    columns: dict
        出力の形ごとの列 (分類は prediction, confidence, p:<クラス>, 値は
        prediction, 分布は prediction と q:<水準>, 配列の形は output, 文は
        prediction, 表は列の符号化の列の名前, 時間の区間は segments)

    Raises
    ----------
    ValueError
        出力の形が合わない場合
    """
    # 出力の形ごとの読み方
    columns = DECODERS[bundle.form](bundle, np.asarray(outputs))

    return columns


def scale_back(bundle: Bundle, outputs: np.ndarray) -> np.ndarray:
    """
    目的の値の標準化とレシピの変換を戻して, 元の単位にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        モデルの出力の値 (どの形でも)

    Returns
    ----------
    values: np.ndarray
        元の単位の値
    """
    # 前処理の外の標準化を戻してから, レシピの変換を逆の順に
    scale = bundle.info["model"].get("target_scale")
    if scale:
        # 正解の列が複数なら列ごと, 数値の配列ならチャンネルごとの数の並び
        # (列は最後の軸, チャンネルは件の次の軸に掛ける)
        width = np.asarray(scale["scale"], dtype=float)
        center = np.asarray(scale["center"], dtype=float)
        if bundle.form == "array":
            axes = (-1, *[1] * (outputs.ndim - 2))
            width, center = width.reshape(axes), center.reshape(axes)
        outputs = outputs * width + center
    values = inverse_target(bundle, outputs)

    return values


def decode_value(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    値と座標の出力を元の単位の列にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数,) か (件数, 1) の出力. 正解の列が複数なら (件数, 列の数)

    Returns
    ----------
    columns: dict
        prediction の列

    Raises
    ----------
    ValueError
        出力の形が合わない場合
    """
    # 正解の列が複数なら列ごとの値 (prediction は最初の列)
    names = bundle.targets
    if len(names) > 1:
        if outputs.ndim != 2 or outputs.shape[1] != len(names):
            raise ValueError(
                f"{bundle.task} の出力は (件数, {len(names)}) にしてください "
                f"(正解の列が {len(names)} 個、今は {tuple(outputs.shape)})。"
            )
        values = scale_back(bundle, outputs)
        columns = {"prediction": values[:, 0]}
        columns.update({f"prediction:{name}": values[:, index]
                        for index, name in enumerate(names)})
        return columns

    # 回帰と予測は 1 つの値
    if outputs.ndim == 2 and outputs.shape[1] == 1:
        outputs = outputs[:, 0]
    if outputs.ndim != 1:
        raise ValueError(
            f"{bundle.task} の出力は (件数,) か (件数, 1) にしてください "
            f"(今は {tuple(outputs.shape)})。"
        )
    columns = {"prediction": scale_back(bundle, outputs)}

    return columns


def decode_distribution(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    分位点の出力を, 元の単位の分位点の列と真ん中の予測にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数, 分位点の数) の出力

    Returns
    ----------
    columns: dict
        prediction (0.5 の点. 無ければ真ん中の点) と q:<水準> の列

    Raises
    ----------
    ValueError
        出力の形が分位点の数と合わない場合
    """
    # 元の単位への戻しと, 行ごとの小さい順の並べ直し (分位点の交差の直し)
    levels = [float(q) for q in bundle.output_info["quantiles"]]
    if outputs.ndim != 2 or outputs.shape[1] != len(levels):
        raise ValueError(
            f"分布の出力は (件数, {len(levels)}) にしてください "
            f"(今は {tuple(outputs.shape)})。"
        )
    values = np.sort(scale_back(bundle, outputs), axis=1)
    columns: dict = {"prediction": median_of(levels, values)}
    for index, level in enumerate(levels):
        columns[f"q:{level:g}"] = values[:, index]

    return columns


def median_of(levels: list[float], values: np.ndarray) -> np.ndarray:
    """
    分位点の並びから 0.5 の点を求める関数

    Parameters
    ----------
    levels: list[float]
        分位点の水準 (小さい順)
    values: np.ndarray
        (件数, 分位点の数) の値 (行ごとに小さい順)

    Returns
    ----------
    median: np.ndarray
        0.5 の点 (無ければ前後の水準の間を線形に補う. 0.5 が水準の外なら
        最も近い端の点)
    """
    # 0.5 があればその点, 無ければ水準の間の線形の補い
    if 0.5 in levels:
        median = values[:, levels.index(0.5)]
        return median
    median = np.array(
        [np.interp(0.5, levels, row) for row in values], dtype=float
    )

    return median


def decode_mask(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    領域の出力を, 1 件ごとの画素のクラスの番号の配列にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数, クラスの数, 高さ, 幅) か (件数, [1,] 高さ, 幅) の出力

    Returns
    ----------
    columns: dict
        output (1 件ごとの (高さ, 幅) の整数の配列) の列

    Raises
    ----------
    ValueError
        出力の次元が合わない場合
    """
    # クラスの次元があれば最も大きいクラス, 1 チャンネルは 2 値
    if outputs.ndim == 4 and outputs.shape[1] > 1:
        masks = outputs.argmax(axis=1)
    elif outputs.ndim in (3, 4):
        single = outputs[:, 0] if outputs.ndim == 4 else outputs
        cut = 0.0 if bundle.output_kind == "logits" else 0.5
        masks = (single > cut) if cut == 0.0 else (single >= cut)
    else:
        raise ValueError(
            "領域の出力は (件数, クラスの数, 高さ, 幅) か (件数, 高さ, 幅) "
            f"にしてください (今は {tuple(outputs.shape)})。"
        )
    # バージョン 2 のデータセットの推論パッケージは, クラスの番号を領域の値に
    values = getattr(bundle, "mask_values", None)
    if values:
        masks = np.asarray(values, dtype=np.int64)[masks.astype(np.int64)]
    columns = {"output": [m.astype(np.int64) for m in masks]}

    return columns


def decode_array(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    点群, ベクトル, 画像の出力を, 1 件ごとの配列にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数, ...) の出力

    Returns
    ----------
    columns: dict
        output (1 件ごとの配列) の列. 式の推論パッケージの数の並びは, 数ごと
        の列も (個数が多くなければ)

    Raises
    ----------
    ValueError
        出力の次元が出力の形と合わない場合
    """
    # 形ごとの 1 件の次元の数 (画像は不問)
    dims = {"vector": 1, "point_cloud": 2}.get(bundle.form)
    if outputs.ndim < 2 or (dims is not None and outputs.ndim != dims + 1):
        expected = {"vector": "(件数, 次元)",
                    "point_cloud": "(件数, 点の数, 次元)"}.get(
            bundle.form, "(件数, ...)"
        )
        raise ValueError(
            f"{bundle.form} の出力は {expected} にしてください "
            f"(今は {tuple(outputs.shape)})。"
        )
    columns = {"output": [np.asarray(o, dtype=np.float32) for o in outputs]}
    if bundle.form == "vector" and bundle.from_formula:
        columns.update(number_columns(bundle, outputs))

    return columns


def decode_table(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    表の出力 (符号化した行) を, 列の名前ごとの値にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数, 幅) の符号化した行

    Returns
    ----------
    columns: dict
        列の符号化の列の名前ごとの値 (数の列は元の単位で, 整数の列は
        丸めた値. 種類の列は区間で最も大きい値の種類)

    Raises
    ----------
    ValueError
        出力が (件数, 幅) でない場合
    """
    # 推論パッケージに写した列の符号化で戻す
    columns = decode_table_rows(bundle.output_info["columns"], outputs)

    return columns


def text_settings(bundle: Bundle) -> tuple[Optional[dict], list[int], Any]:
    """
    文の出力を戻すための語彙と, 除く先頭の番号と終わりの番号を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    decoding: Optional[dict]
        レシピの語彙と分け方 (当てはめた語彙が無ければ None)
    prepend: list[int]
        繰り返しの手順の中身の入力の先頭に足した番号 (手順の無い推論パッケージは空)
    eos: Any
        繰り返しの手順の終わりの番号 (無ければ None)
    """
    # 先頭に足した番号と終わりの番号は手順の出した並びだけ
    decoding = text_vocabulary(bundle.dataset.recipe)
    prepend: list[int] = []
    eos = None
    if bundle.procedure:
        eos = (bundle.procedure.get("options") or {}).get("eos")
        for item in bundle.input_plan().values():
            if item["source"] == "state":
                prepend = list(item["prepend"])

    return decoding, prepend, eos


def decode_text(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    文の出力を, 語彙で戻した文と番号を空白でつないだ文字にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数, 長さ, 語彙) の logits か (件数, 長さ) の番号の並び

    Returns
    ----------
    columns: dict
        prediction (文. 戻す語彙と tokenizer が無ければ番号. output.blank
        があれば CTC の縮め方で縮めてから戻す) と tokens (番号を空白で
        つないだ文字. 縮めない) の列

    Raises
    ----------
    ValueError
        出力の次元が合わない場合
    """
    # logits は位置ごとに最も大きい番号
    if outputs.ndim == 3:
        outputs = outputs.argmax(axis=2)
    if outputs.ndim != 2:
        raise ValueError(
            "文の出力は (件数, 長さ, 語彙) か (件数, 長さ) にしてください "
            f"(今は {tuple(outputs.shape)})。"
        )
    rows = [[int(v) for v in row] for row in outputs]
    tokens = [" ".join(str(v) for v in row) for row in rows]

    # 渡した番号の並びの続きはレシピの語彙で文に. 他は正解の文の手順が
    # あれば, その学習済みの tokenizer で文に. 無ければレシピの語彙で文に.
    # ただし文を出す側の入力から出した並びは正解の文の番号なので, 入力の
    # 語彙では戻さない (戻せなければ番号のまま). 出力の設定に CTC の空白の
    # 番号があれば, 刻みごとの番号を縮めてから文に (番号の列は縮めない)
    decoding, prepend, eos = text_settings(bundle)
    blank = bundle.output_info.get("blank")
    start = bundle.state_start
    step = target_tokenizer_step(bundle.dataset.recipe or {}) if (
        start != "items"
    ) else None
    if step is not None:
        texts = target_texts(rows, step, prepend, eos, blank)
    elif decoding is not None and start != "prepend":
        kept = rows if blank is None else [
            ctc_collapse(row, int(blank)) for row in rows
        ]
        texts = [ids_to_text(row, decoding, prepend, eos) for row in kept]
    else:
        texts = tokens
    columns = {"prediction": texts, "tokens": tokens}

    return columns


def decode_class(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    分類の出力を, クラスの名前と確率の列にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数, クラスの数) か 2 クラスで 1 列の出力

    Returns
    ----------
    columns: dict
        prediction, confidence, p:<クラス> の列

    Raises
    ----------
    ValueError
        出力の形がクラスの数と合わない場合
    """
    # 分類はクラスごとの確率 (2 クラスで 1 列なら 2 つ目のクラス)
    count = len(outputs)
    classes = bundle.classes
    kind = bundle.output_kind
    single = outputs.ndim == 1 or (
        outputs.ndim == 2 and outputs.shape[1] == 1
    )
    if single and len(classes) == 2:
        column = outputs.reshape(count).astype(np.float64)
        positive = 1 / (1 + np.exp(-column)) if kind == "logits" else column
        probability = np.stack([1 - positive, positive], axis=1)
    elif outputs.ndim == 2 and outputs.shape[1] == len(classes):
        probability = outputs.astype(np.float64)
        if kind == "logits":
            shifted = np.exp(probability - probability.max(axis=1,
                                                           keepdims=True))
            probability = shifted / shifted.sum(axis=1, keepdims=True)
    else:
        raise ValueError(
            f"分類の出力の形 {tuple(outputs.shape)} がクラスの数 "
            f"{len(classes)} と合いません。"
        )
    # 推論パッケージの確率の補正 (予測したクラスも補正した確率から)
    if bundle.info.get("calibrate"):
        probability = apply_calibration(
            bundle.info["calibrate"], classes, probability
        )
    best = probability.argmax(axis=1) if count else np.zeros(0, dtype=int)
    columns = {
        "prediction": [classes[i] for i in best],
        "confidence": probability[np.arange(count), best],
    }
    for index, name in enumerate(classes):
        columns[f"p:{name}"] = probability[:, index]

    return columns


def decode_segments(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    時間の区間の出力を, 1 件ごとの区間の並びにする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数, 刻みの数, クラスの数) の logits

    Returns
    ----------
    columns: dict
        segments (1 件ごとの, start, end, label, score の辞書の並び) の列

    Raises
    ----------
    ValueError
        出力の形がクラスの数と合わない場合
    """
    # 出力の設定 (クラス, 1 刻みの秒, 境目, 除く秒) で 1 件ずつ区間に戻す.
    # 数でない値のある件は空にし, 後で予測しなかった行にする
    info = bundle.output_info
    classes = [str(name) for name in info["classes"]]
    if outputs.ndim != 3 or outputs.shape[2] != len(classes):
        raise ValueError(
            "時間の区間の出力は (件数, 刻みの数, クラスの数) にしてください "
            f"(クラスの数は {len(classes)}、今の形は {tuple(outputs.shape)})。"
        )
    columns = {"segments": [
        segments_from_logits(
            row, classes, info["step"], info["threshold"],
            info["min_seconds"]
        ) if np.isfinite(row).all() else []
        for row in outputs
    ]}

    return columns


def decode_audio(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    音声の出力を, 1 件ごとの波形と秒にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数, チャンネル数, サンプル数) の波形

    Returns
    ----------
    columns: dict
        output (1 件ごとの (チャンネル数, サンプル数) の波形) と seconds
        (1 件の秒. サンプル数 ÷ レシピの resample の周波数) の列. 式で求め
        た音は gain (掛けた倍率) の列も

    Raises
    ----------
    ValueError
        出力が (件数, チャンネル数, サンプル数) でない場合と, 1 件の形が
        学習の入力の 1 件の形と違う場合
    """
    if kept_sound(bundle) is not None:
        columns = sound_columns(outputs, bundle.output_info)
        return columns

    # 出力の 1 件は, 学習の正解と同じく入力の 1 件と同じ形
    if outputs.ndim != 3:
        raise ValueError(
            "音声の出力は (件数, チャンネル数, サンプル数) にしてください "
            f"(今は {tuple(outputs.shape)})。"
        )
    trained = trained_shape(bundle)
    if len(outputs) and trained is not None and (
        tuple(outputs.shape[1:]) != trained
    ):
        raise ValueError(
            f"音声の出力の 1 件の形 {tuple(outputs.shape[1:])} が、入力の 1 件"
            f"の形 {trained} と違います。入力と同じ (チャンネル数, サンプル数)"
            " の波形を出すモデルにしてください。"
        )

    # 1 件の波形の秒は, 入力をそろえた周波数での長さ
    seconds = outputs.shape[2] / float(bundle.audio_rate)
    columns = {
        "output": [np.asarray(o, dtype=np.float32) for o in outputs],
        "seconds": [seconds] * len(outputs),
    }

    return columns


def decode_channels(bundle: Bundle, outputs: np.ndarray) -> dict:
    """
    数値の配列の出力を, 元の単位と元の軸の並びの 1 件ごとの配列にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    outputs: np.ndarray
        (件数, チャンネル, 空間...) の出力

    Returns
    ----------
    columns: dict
        output (1 件ごとの, 元の軸の並びの float32 の配列. 複素数の出力は
        complex64) の列

    Raises
    ----------
    ValueError
        1 件の形が正解の形 (target_shape) と違う場合
    """
    # モデルの出力の 1 件は, 正解の 1 件と同じ形
    output = bundle.output_info
    expected = tuple(output["target_shape"])
    if outputs.shape[1:] != expected:
        gap = shape_gap(outputs.shape[1:], expected, "正解")
        sizes = "、".join(map(str, expected))
        raise ValueError(
            f"モデルの出力の形が、正解の形と違います。{gap}です。(件数、"
            f"{sizes}) の配列を出すモデルにしてください。"
        )

    # 元の単位の計算は桁を落とさない倍精度なので, 1 件ずつ
    columns = {
        "output": [
            original_axes(scale_back(bundle, item[None])[0], output)
            for item in outputs
        ]
    }

    return columns


def segment_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """
    1 件を 1 行にした時間の区間の予測の表を, 1 つの区間を 1 行にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        元の列, status, reason と segments (1 件ごとの区間の並び) の列を
        持つ表

    Returns
    ----------
    result: pd.DataFrame
        元の列, status, reason と, item (渡したデータの件の番号. 0 から),
        start, end, label, score の列を持つ, 1 行が 1 つの区間の表. 区間の
        無い件と予測しなかった件は, 区間の列が空の 1 行にする (件ごとの
        区間の数を数えられるように)
    """
    # 区間の列と同じ名前の元の列は「(入力)」を付けて残す
    renamed = frame.rename(columns={
        c: f"{c} (入力)" for c in frame.columns if c in SEGMENT_COLUMNS
    })

    # 件ごとに区間の数だけ行を並べる (区間が無ければ空の区間の 1 行)
    positions: list[int] = []
    found: list[Optional[dict]] = []
    for position, segments in enumerate(renamed["segments"]):
        for segment in segments or [None]:
            positions.append(position)
            found.append(segment)
    result = renamed.drop(columns="segments").iloc[positions].reset_index(
        drop=True
    )
    result["item"] = np.asarray(positions, dtype=np.int64)
    for name in ("start", "end"):
        result[name] = pd.Series(
            [np.nan if s is None else s[name] for s in found],
            dtype="float64"
        )
    result["label"] = pd.Series(
        [None if s is None else s["label"] for s in found], dtype=object
    )
    result["score"] = pd.Series(
        [np.nan if s is None else s["score"] for s in found], dtype="float64"
    )

    return result


# 出力の形ごとの読み方
DECODERS = {
    "class": decode_class,
    "value": decode_value,
    "position": decode_value,
    "distribution": decode_distribution,
    "mask": decode_mask,
    "point_cloud": decode_array,
    "vector": decode_array,
    "image": decode_array,
    "text": decode_text,
    "table": decode_table,
    "segments": decode_segments,
    "audio": decode_audio,
    "array": decode_channels,
}


def read_inputs(
    bundle: Bundle, data: Data,
    files: Optional[Mapping[Optional[str], TakenFile]] = None,
    count: Optional[int] = None
) -> tuple[dict, list[str], Optional[list[str]]]:
    """
    読んだデータに前処理をかけ, モデルに渡す中身と行ごとの状態を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読み込んだデータ (表を整えた後)
    files: Optional[Mapping[Optional[str], TakenFile]] = None
        途中の名前に渡すファイルの読み方 (taken_files の結果. 省略すると作る)
    count: Optional[int] = None
        点群の全ての点に答えるときの, 1 回に渡す点の数 (point_count の結果. 点の数の
        違う点群も, 1 回目に渡す点を並べる. 省略すると, 形の違う件として飛ばす)

    Returns
    ----------
    inputs: tuple[dict, list[str], Optional[list[str]]]
        出どころ (features か items) ごとの配列, 行ごとの予測できない理由
        (予測できる行は空の文字), 行ごとの学習に使った分割の名前 (使って
        いない行は空の文字. 照らし合わせる記録が無ければ None)
    """
    # 出どころごとの中身と, 行ごとの問題
    files = taken_files(bundle) if files is None else files
    total = len(data.frame)
    sources: dict = {}
    reasons = [""] * total
    numbers: dict[str, np.ndarray] = {}
    failed: dict[str, list[str]] = {}
    plan = {item["source"] for item in bundle.input_plan().values()
            if item.get("material") is None}
    if bundle.state_start == "items":
        # 続きを書く手順の始まりは渡した番号の並び
        plan.add("items")
    learned = None
    if "features" in plan:
        sources["features"], found = features_of(bundle, data)
        reasons = [a or b for a, b in zip(reasons, found)]
    if bundle.from_columns:
        # 式が使う列だけに前処理をかける
        if (bundle.from_beside or bundle.from_near) and (
            bundle.kind not in TABLE_KINDS
        ):
            require_columns(bundle, data)
        values, numbers, found = formula_values(bundle, data)
        sources.update({column_key(name): value
                        for name, value in values.items()})
        reasons = [a or b for a, b in zip(reasons, found)]
    if "features" in plan or bundle.from_columns:
        # 表と時系列は元の行で比べる (比べる列が無いデータでは比べない)
        compared = read_learned_columns(bundle.dataset.path)
        known = read_learned(bundle.dataset.path)
        if compared is not None and known is not None:
            learned = learned_rows(known, data.frame, compared)
    for material in bundle.added_materials.values():
        values, found = material_of(
            bundle, data, material, files.get(material["name"]), count
        )
        if values is not None:
            sources[material["name"]] = values
        failed[material["name"]] = found
        reasons = [a or b for a, b in zip(reasons, found)]
    reasons = unlisted_reasons(bundle, data, reasons)
    # 表が先頭で写真を足した推論パッケージは, 列の値と写真の中身で比べる
    # (元の行の列で比べる指紋を持つものは, その指紋で比べる)
    if photo_table(bundle.dataset.info) and not compared_by_rows(
        bundle.dataset.path
    ):
        known = read_learned(bundle.dataset.path)
        if known is not None:
            learned = learned_splits(
                known, material_rows(bundle.dataset.info, sources), reasons
            )
    if "items" in plan:
        items, found = items_of(bundle, data, files.get(None), count)
        if items is not None:
            sources["items"] = items
        failed["items"] = found
        reasons = [a or b for a, b in zip(reasons, found)]
        # 学習に使った件 (指紋を持つ推論パッケージだけ)
        known = read_learned(bundle.dataset.path)
        if known is not None and not bundle.from_beside:
            learned = [""] * total if items is None else learned_splits(
                known, material_rows(bundle.dataset.info, sources),
                reasons if bundle.dataset.info.get("materials") else found
            )
    if bundle.from_near:
        # 並べる前後の行の値を引く
        reasons = near_reasons(
            numbers, near_failed(bundle, numbers, failed), reasons
        )
        sources = near_sources(bundle, sources, numbers)
    if bundle.from_beside:
        # 式が使う値だけで取った指紋と比べる
        learned = used_learned(bundle, sources, reasons)

    return sources, reasons, learned


def unlisted_reasons(
    bundle: Bundle, data: Data, reasons: list[str]
) -> list[str]:
    """
    正解の表に行が無い画像の理由を, 行が無いと分かる文にする関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読み込んだデータ
    reasons: list[str]
        行ごとの予測できない理由 (予測できる行は空の文字)

    Returns
    ----------
    reasons: list[str]
        行ごとの理由
    """
    # 読み込みは, 表に行が無い画像の列を全て欠損にする
    record = data.source.get("metadata") or {}
    columns = [name for name in record.get("columns") or []
               if name in data.frame.columns]
    if not (bundle.dataset.info.get("materials") and record.get("unlisted")
            and columns):
        return reasons
    blank = data.frame[columns].isna().all(axis=1).to_numpy()
    # 値が全て空の行も同じ形になるので, 数が合わなければ両方を挙げる
    missing = "この画像の行がありません"
    if int(blank.sum()) != int(record["unlisted"]):
        missing = "この画像の行が無いか、行の値が全て空です"
    written = [
        f"表の metadata.csv に{missing}。" if reason and empty else reason
        for reason, empty in zip(reasons, blank)
    ]

    return written


def copied_lines(bundle: Bundle, data: Data) -> np.ndarray:
    """
    読んだデータの行ごとに, 重複とみなされて別の行の値で予測するかを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読み込んだデータ (表を整えた後)

    Returns
    ----------
    marks: np.ndarray
        行ごとの真偽値 (表の列を使わない推論パッケージと, 前処理を済ませた
        分割では全て偽)
    """
    plan = {item["source"] for item in bundle.input_plan().values()}
    if is_preprocessed(data) or not (
        "features" in plan or bundle.from_columns
    ):
        marks = np.zeros(len(data.frame), dtype=bool)
        return marks
    marks = copied_marks(
        bundle.dataset, data.frame, bool(data.source.get(SHAPED))
    )

    return marks


def predict(
    bundle: Union[str, Path, Bundle],
    source: Union[str, Path, pd.DataFrame, Data, dict, list],
    options: Optional[dict] = None, batch_size: Optional[int] = None,
    device: str = "cpu", k: Optional[int] = None,
    seen: Union[str, Path, pd.DataFrame, None] = None,
    progress: Optional[Callable[[int, int], Any]] = None
) -> pd.DataFrame:
    """
    新しいデータを前処理して推論し, 行ごとの予測を返す関数

    Parameters
    ----------
    bundle: Union[str, Path, Bundle]
        推論の推論パッケージかそのディレクトリ
    source: Union[str, Path, pd.DataFrame, Data, dict, list]
        推論するデータ. 学習のときと同じ列を持つファイルか表 (目的の列は
        無くてよい) か, 画像, 点群, 音声, 数値の配列のファイルか
        ディレクトリ (数値の配列は, 学習の 1 件と同じ形の .npy も. 雑音
        だけの推論パッケージは件数と種の辞書 {"count": n, "seed": s}.
        ランキングの推論パッケージはユーザーの値の並びかユーザーの列を持つ表.
        書き出したデータセットの分割は {"dataset": 場所, "split": 名前}
        で, 前処理をかけずに推論する. 分割を渡せるのは表と時系列の推論
        パッケージだけで, 作ったときと同じ前処理のデータセットに限る.
        測ったデータから計算する式は, 1 行が 1 件の表か, 1 件目の軸が
        件数の .npy か, 名前ごとの配列の .npz. グラフを 1 枚ずつ使う式は,
        頂点の表と辺の表のフォルダか, 名前から表の辞書. 言語モデルは, 文
        か発言の並びの列を持つファイルか表)
    options: Optional[dict] = None
        読み込みの設定 (学習のときの設定に上書きする. 測ったデータの表の
        列の名前が違うときは {"takes": {"波": ["a", "b"]}} で選ぶ. グラフ
        の表の列の名前が違うときは, from_column, to_column, node_column,
        graph_column で選ぶ)
    batch_size: Optional[int] = None
        1 回に渡す件数 (省くと 256. 数値の配列は, 1 件の値の数が多いほど
        減らす)
    device: str = "cpu"
        使うデバイス
    k: Optional[int] = None
        ランキングの推論パッケージの, ユーザーごとに並べる件数 (省くとパッケージの rank.k). 検索
        の推論パッケージの, 問いごとに返す件数 (省くとパッケージの search.k)
    seen: Union[str, Path, pd.DataFrame, None] = None
        ランキングの推論パッケージの, 前に反応した品物の表 (渡すと除いて並べる)
    progress: Optional[Callable[[int, int], Any]] = None
        言語モデルの推論パッケージで, 書き始める前と 1 件を書き終えるたびに, 書
        き終えた件数と, 書く行の件数を渡して呼ぶ関数. False を返すと書くのを
        止め, 残りの行は理由を付けて飛ばす. ほかの推論パッケージには渡せない

    Returns
    ----------
    result: pd.DataFrame
        元の列 (雑音だけの推論パッケージは sample と seed) と, status, reason
        (予測しなかった理由. 学習でそろえた長さより長い音では, 予測した行でも,
        どの部分だけから答えたか),
        prediction (分類は confidence と p:<クラス> も) か output の列
        (領域の output はデータセットと同じ領域の値で, 元の画像を渡すと
        元の画像の大きさに戻す. 点群の output は元の撮影の座標.
        表の出力は列の符号化の列. ランキングの推論パッケージはユーザーと順位ごとの user,
        status, reason, rank, item, score. 群分けの推論パッケージは元の列と status,
        reason, group, distance と, 遠さの上限を持つ推論パッケージは far
        (群の中心から学習のときの上限より遠い行の目印). 異常の度合いの推論パッケージは元の列と status,
        reason, score, rank, column, column_share. 効果の推論パッケージは元の列と
        status, reason, effect, treated, control, rank. 値段の推論パッケージは元の列
        と status, reason, current_price, cost, units, current_profit,
        elasticity. 需要の推論パッケージは商品ごとの発注を決める日の行の元の列と
        status, reason, order_date, on_hand, previous_demand, prediction,
        q:<水準>. 検索の推論パッケージは問いと順位ごとの画像の読み込みの表の列と
        status, reason, rank, item, label, similarity, latency_ms (問いと
        中身が同じ索引の写真は並べない). 時間の区間の
        推論パッケージは区間ごとの元の列と status, reason, item, start, end,
        label, score (区間の無い件と予測しなかった件も, 区間の列が空の
        1 行で残る). 音声の推論パッケージは元の列と status, reason, output
        (1 件ごとの波形), seconds. 数値の配列の output は元の単位と元の軸の
        並び (長さの違う件をそろえて学習したときは, 埋めた所への答えを除くので, 件ご
        とに長さが違う). グラフを 1 枚ずつ使う式は, 答えの並ぶ表 (頂点, 辺, グラフのど
        れか) の行の順のまま. 言語モデルの prediction は書いた文で, 長さの
        上限で書き終えたかの cut も並べる)

    Raises
    ----------
    ValueError
        前処理できない場合と, 出力の形が合わない場合と, 言語モデルでない推論パ
        ッケージに progress を渡した場合
    """
    # データの読み込みと, 種類に合わせた中身 (バージョン 2 のデータセットの推論パッケージは
    # 1 件の扱いで)
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size は 1 以上にしてください。")
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    if batch_size is None:
        batch_size = default_batch(bundle)
    if progress is not None and not bundle.from_language:
        raise ValueError(NOT_COUNTED)
    if is_preprocessed(source):
        require_split_bundle(bundle)
        if isinstance(source, Data):
            check_preprocessed(bundle, source)
        if options:
            raise ValueError(
                "書き出したデータセットの分割には、読み込みの設定 (options)"
                " は使えません。"
            )
    if bundle.from_rank:
        if options:
            raise ValueError(
                "ランキングの推論パッケージはユーザーの値を受け取るので、読み込みの設定 "
                "(options) は使えません。"
            )
        result = predict_rank(bundle, source, k, seen, batch_size, device)
        return result
    if bundle.from_search:
        if options or seen is not None:
            raise ValueError(
                "検索の推論パッケージはクエリの写真を推論パッケージの前処理で読むので、読み込みの"
                "設定 (options) と前に反応したアイテムの表 (seen) は使えません。"
            )
        result = predict_search(bundle, source, k, device)
        return result
    if k is not None or seen is not None:
        raise ValueError(
            "並べる件数 (k) と前に反応したアイテムの表 (seen) は、ランキングの推論パッケージ"
            "と検索の推論パッケージ (k だけ) だけに渡せます。"
        )
    if bundle.from_group:
        result = predict_group(bundle, source, options, batch_size, device)
        return result
    if bundle.from_anomaly:
        result = predict_anomaly(bundle, source, options, batch_size,
                                 device)
        return result
    if bundle.from_uplift:
        result = predict_uplift(bundle, source, options, batch_size, device)
        return result
    if bundle.from_price:
        result = predict_price(bundle, source, options, batch_size, device)
        return result
    if bundle.from_demand:
        result = predict_demand(bundle, source, options, batch_size, device)
        return result
    if bundle.from_items:
        result = predict_items(bundle, source, batch_size, device)
        return result
    if bundle.from_ready:
        if options:
            raise ValueError(
                "学習済みのモデルの推論パッケージは画像を推論パッケージの前処理で読むので、読み込み"
                "の設定 (options) は使えません。"
            )
        result = predict_ready(bundle, source, batch_size, device)
        return result
    if bundle.from_points:
        result = predict_points(bundle, source, options, batch_size, device)
        return result
    if bundle.from_takes:
        result = predict_takes(bundle, source, options, batch_size, device)
        return result
    if bundle.from_tables:
        result = predict_tables(bundle, source, options, batch_size, device)
        return result
    if bundle.from_language:
        result = predict_language(bundle, source, options, device, progress)
        return result
    if bundle.from_noise:
        if options:
            raise ValueError(
                "ノイズだけの推論パッケージはデータを読まないので、読み込みの設定 "
                "(options) は使えません。"
            )
        result = predict_noise(bundle, source, batch_size, device)
        return result
    if isinstance(source, dict) and not is_split(source):
        raise ValueError(
            "件数と種 (count、seed) はノイズだけの推論パッケージ (データセットが無い"
            "推論パッケージ) だけに渡せます。この推論パッケージにはデータを渡してください。"
        )
    data = read_source(bundle, source, options)
    files = taken_files(bundle)
    count = None if files else point_count(bundle)
    sources, reasons, learned = read_inputs(bundle, data, files, count)
    if count is not None and not follows_points(
        bundle, sources, reasons, count, device
    ):
        # 渡した点と並びの合わない答えは, 点に戻せない
        count = None
        sources, reasons, learned = read_inputs(bundle, data, files)
    apart = data.source.get(SPLIT_RECORD) or {}
    if apart and learned is not None:
        sound_names = ["items", *[
            item["name"] for item in bundle.added_materials.values()
            if item["kind"] == "audio"
        ]]
        learned = learned_recordings(
            data.frame, apart, learned,
            [sources[name] for name in sound_names if name in sources]
        )

    # 予測できる行だけ推論し, 元の列に予測の列を並べる
    keep = np.array([not r for r in reasons], dtype=bool)
    partial = [""] * len(keep)
    heard: list[str] = []
    if count is None:
        columns = infer_kept(bundle, sources, keep, reasons, batch_size,
                             device)
    else:
        columns, partial, heard = infer_points(
            bundle, data, sources, keep, reasons, count, batch_size, device
        )
    if bundle.form == "array" and count is None:
        columns["output"], heard = trim_answers(
            bundle, data, columns["output"], keep
        )
    result = attach_columns(bundle, data.frame, columns, keep, reasons)
    result["reason"] += partial
    for tell in (tell_heard, tell_cut):
        partial, told_parts = tell(bundle, data, keep)
        if told_parts:
            result["reason"] += partial
            heard = [*told_parts, *heard]
    told: dict = {} if count is None else {EVERY_POINT: True}
    marks = []
    if files:
        outside, told = compare_files(bundle, files, sources, keep)
        marks.append(outside)

    # 前処理を済ませた分割の値は, 前処理の前の表の範囲と比べられない
    ranges = {} if is_preprocessed(data) else column_ranges(bundle)
    if ranges:
        found, beyond = compare_columns(ranges, data.frame, keep)
        told[OUTSIDE_TOLD] = [*told.get(OUTSIDE_TOLD, []), *beyond]
        marks += [joined_names(found)] if beyond else []
    if read_ranges(bundle):
        outside, beyond = compare_items(bundle, sources, keep)
        told[OUTSIDE_TOLD] = [*told.get(OUTSIDE_TOLD, []), *beyond]
        marks += [outside] if beyond else []
    if marks:
        # 範囲の中の件だけなら, 空の列は増やさない (途中の名前に渡す式を除く)
        result = with_outside(result, [
            "、".join(filter(None, names)) for names in zip(*marks)
        ])
    if learned is not None:
        result = result.rename(columns={"learned": "learned (入力)"})
        result["learned"] = learned

    # 予測の対象の時刻 (正解を先へずらしたデータセット) と, 推論に使わない
    # 列
    times = target_times(bundle, data.frame)
    if times is not None:
        result = result.rename(columns={"target_time": "target_time (入力)"})
        result["target_time"] = times

    # 時間の区間は 1 つの区間を 1 行に
    if bundle.form == "segments":
        result = segment_rows(result)
    result.attrs["unused_columns"] = unused_columns(
        bundle, list(data.frame.columns)
    )
    if split_runs(data.source):
        result.attrs[RUNS_KEY] = True
    if apart:
        result.attrs[SPLIT_RECORD] = dict(apart)
    result.attrs.update({**told, HEARD_TOLD: heard})
    if data.source.get(SHAPED):
        result.attrs[SHAPED] = dict(data.source[SHAPED])
    if bundle.from_columns and not is_preprocessed(data):
        result.attrs[UNCHECKED] = used_only(bundle, data.frame)[1]
        result.attrs[ORDER_TOLD] = order_note(bundle, data)

    # 前処理をかけた行のうち, 重複とみなされて残した行の値で予測した行の数
    if "features" in sources or bundle.from_columns:
        note_copied(result, copied_lines(bundle, data))

    return result


def follows_points(
    bundle: Bundle, sources: dict, reasons: list[str], count: int,
    device: str
) -> bool:
    """
    答えが, 渡した点の順に並ぶかを, 点を入れ替えて計算して確かめる関数

    Parameters
    ----------
    bundle: Bundle
        点ごとの値で学習した式の推論パッケージ
    sources: dict
        出どころの名前から, 先頭の軸が件の配列
    reasons: list[str]
        行ごとの予測できない理由 (予測できる行は空の文字)
    count: int
        1 回に渡す点の数
    device: str
        使うデバイス

    Returns
    ----------
    follows: bool
        答えも同じように入れ替われば True (予測できる件が無くても True)
    """
    row = next((row for row, reason in enumerate(reasons) if not reason),
               None)
    if row is None:
        return True
    order = np.random.default_rng(0).permutation(count)
    given = {name: np.asarray(values)[row:row + 1]
             for name, values in sources.items()}
    answer, turned = [
        run_model(bundle, shape_inputs(bundle, held, 1), 1, device,
                  count=1).reshape(count, -1)
        for held in (given, turned_points(bundle, given, order))
    ]
    follows = is_same(answer[order], turned)

    return follows


def infer_points(
    bundle: Bundle, data: Data, sources: dict, keep: np.ndarray,
    reasons: list, count: int, batch_size: int, device: str
) -> tuple[dict, list[str], list[str]]:
    """
    点群の全ての点を, 学習と同じ数ずつ順に渡し, 答えを渡した点の順に並べて返す関数

    Parameters
    ----------
    bundle: Bundle
        点ごとの値を求める式の推論パッケージ
    data: Data
        読み込んだデータ
    sources: dict
        出どころの名前から, 先頭の軸が件の配列
    keep: np.ndarray
        行ごとの予測するか (答えを出せない行を False に書き換える)
    reasons: list
        行ごとの予測しなかった理由 (答えを出せない行に理由を書き足す)
    count: int
        1 回に渡す点の数
    batch_size: int
        1 回に渡す組の数
    device: str
        使うデバイス

    Returns
    ----------
    columns: dict
        予測した行だけの output の列 (1 件は (渡した点の数, 値の数))
    partial: list[str]
        行ごとの, 答えの無い点のあることを伝える文
    told: list[str]
        結果に添える文
    """
    answers: dict[int, np.ndarray] = {}
    sizes: dict[int, tuple[int, int]] = {}
    held: list[PointParts] = []
    chosen = np.flatnonzero(keep)
    for row in chosen:
        parts = split_points(bundle, data, int(row), count)
        if len(parts.rows):
            held.append(parts)
            sizes[parts.row] = parts.total, len(parts.rows)
        else:
            keep[row], reasons[row] = False, NO_POINTS
        if held and (row == chosen[-1] or POINTS_AT_ONCE <= sum(
            parts.inputs[ITEMS].shape[0] * count for parts in held
        )):
            answers |= answer_parts(bundle, held, sources, keep, reasons,
                                    batch_size, device)
            held = []
    columns = decode(bundle, empty_output(bundle)) if not answers else {
        "output": [answers[row] for row in np.flatnonzero(keep)]
    }
    partial, told = tell_points(
        {row: sizes[row] for row in answers}, count, len(keep)
    )

    return columns, partial, told


def answer_parts(
    bundle: Bundle, held: list[PointParts], sources: dict, keep: np.ndarray,
    reasons: list, batch_size: int, device: str
) -> dict[int, np.ndarray]:
    """
    何件かの点群の組をまとめて計算し, 件ごとの答えにする関数

    Parameters
    ----------
    bundle: Bundle
        点ごとの値を求める式の推論パッケージ
    held: list[PointParts]
        分けた点群 (1 つ以上)
    sources: dict
        出どころの名前から, 先頭の軸が件の配列
    keep: np.ndarray
        行ごとの予測するか (数でない答えのある行を False に書き換える)
    reasons: list
        行ごとの予測しなかった理由 (数でない答えのある行に理由を書き足す)
    batch_size: int
        1 回に渡す組の数
    device: str
        使うデバイス

    Returns
    ----------
    answers: dict[int, np.ndarray]
        件の番号から, 渡した点の順に並べた答え (数でない答えのある件は除く)
    """
    inputs, owners = joined_inputs(held, sources)
    kept, found = np.ones(len(owners), dtype=bool), [""] * len(owners)
    outputs = iter(infer_kept(bundle, inputs, kept, found, batch_size,
                              device)["output"])
    made: dict[int, list] = {parts.row: [] for parts in held}
    for owner, ok, reason in zip(owners.tolist(), kept, found):
        if ok:
            made[owner].append(next(outputs))
        else:
            keep[owner], reasons[owner] = False, reason
    answers = {parts.row: placed_answers(parts, made[parts.row])
               for parts in held if keep[parts.row]}

    return answers


def infer_kept(
    bundle: Bundle, sources: dict, keep: np.ndarray, reasons: list,
    batch_size: int, device: str, seed: Optional[int] = None
) -> dict:
    """
    予測できる行だけを推論し, 数でない予測の行を予測しなかった行にする
    関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    sources: dict
        features と items の全ての行の配列 (あるものだけ)
    keep: np.ndarray
        行ごとの予測するか (数でない予測の行を False に書き換える)
    reasons: list
        行ごとの予測しなかった理由 (数でない予測の行に理由を書き足す)
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス
    seed: Optional[int] = None
        繰り返しの手順か式の乱数の種 (省略すると推論パッケージの種)

    Returns
    ----------
    columns: dict
        予測した行だけの decode の列
    """
    # 予測する行が無ければ 0 件の列
    if not keep.any():
        columns = decode(bundle, empty_output(bundle))
        return columns
    tensors = shape_inputs(
        bundle, {
            k: (v if isinstance(v, NearRows) else np.asarray(v))[keep]
            for k, v in sources.items()
        },
        int(keep.sum())
    )
    raw = run_model(bundle, tensors, batch_size, device, seed,
                    int(keep.sum()))
    columns = decode_kept(bundle, raw, keep, reasons)

    return columns


def decode_kept(
    bundle: Bundle, raw: np.ndarray, keep: np.ndarray, reasons: list
) -> dict:
    """
    計算した行の出力を読み, 数でない予測の行を予測しなかった行にする関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    raw: np.ndarray
        予測する行だけの, 読む前のモデルの出力
    keep: np.ndarray
        行ごとの予測するか (数でない予測の行を False に書き換える)
    reasons: list
        行ごとの予測しなかった理由 (数でない予測の行に理由を書き足す)

    Returns
    ----------
    columns: dict
        予測した行だけの decode の列
    """
    columns = decode(bundle, raw)

    # 数でない予測 (入力の無限大など) の行は予測しなかった行に (整数に
    # 変える形があるので, 読む前のモデルの出力でも確認)
    finite = finite_rows(bundle, columns) & finite_raw(raw)
    if not finite.all():
        rows = np.flatnonzero(keep)[~finite]
        reason = NOT_DECODED if bundle.form == "table" and (
            not bundle.from_formula
        ) else NOT_FINITE
        for row in rows:
            reasons[row] = reason
        keep[rows] = False
        columns = {
            name: [v for v, ok in zip(values, finite) if ok]
            for name, values in columns.items()
        }

    return columns


def attach_columns(
    bundle: Bundle, frame: pd.DataFrame, columns: dict, keep: np.ndarray,
    reasons: list
) -> pd.DataFrame:
    """
    元の列に, status, reason と予測の列を並べる関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    frame: pd.DataFrame
        元の列の表
    columns: dict
        予測した行だけの decode の列
    keep: np.ndarray
        行ごとの予測したか
    reasons: list
        行ごとの予測しなかった理由

    Returns
    ----------
    result: pd.DataFrame
        予測の表 (予測しなかった行は空)
    """
    # 予測の列と同じ名前の元の列は「(入力)」を付けて残す
    count = len(frame)
    result = frame.copy().reset_index(drop=True)
    result.columns = [str(c) for c in result.columns]
    added = {"status", "reason", "decision", "output", "artifact",
             "tokens", *columns}
    result = result.rename(
        columns={c: f"{c} (入力)" for c in result.columns if c in added}
    )
    result["status"] = np.where(keep, OK, SKIPPED)
    result["reason"] = reasons
    texts = ("output", "tokens", "segments", CUT) + (
        ("prediction",) if bundle.form in ("class", "text") else ()
    )
    types = table_types(bundle)
    added_columns = {}
    for name, values in columns.items():
        full = pd.Series([None] * count, dtype=object)
        full[keep] = pd.Series(list(values), dtype=object).to_numpy()
        if name in types:
            added_columns[name] = full if types[name] == "category" else (
                pd.to_numeric(full).astype(types[name])
            )
            continue
        added_columns[name] = full if name in texts else pd.to_numeric(full)

    # 種類の多い分類 (1000 の種類など) の確率の列は 1 度に並べる
    if added_columns:
        result = pd.concat(
            [result, pd.DataFrame(added_columns, index=result.index)], axis=1
        )

    return result


def noise_request(bundle: Bundle, source: Any) -> tuple[int, int]:
    """
    雑音だけの推論パッケージに渡した件数と種を確かめる関数

    Parameters
    ----------
    bundle: Bundle
        雑音だけの推論パッケージ
    source: Any
        件数と種の辞書 ({"count": n, "seed": s}. seed は省略可)

    Returns
    ----------
    count: int
        作る件数
    seed: int
        乱数の種 (省略すると推論パッケージの手順か式の種)

    Raises
    ----------
    ValueError
        辞書でない場合, 知らない項目がある場合, 件数が 1 以上の整数でない
        場合, 種が範囲の中の整数でない場合
    """
    # 件数と種だけの辞書
    if not isinstance(source, dict):
        raise ValueError(
            "ノイズだけの推論パッケージには、データの代わりに件数と種の辞書 "
            '{"count": 件数, "seed": 種} を渡してください。'
        )
    unknown = [str(k) for k in source if k not in ("count", "seed")]
    if unknown:
        raise ValueError(
            f"{'、'.join(unknown)} は知らない項目です (count と seed だけ)。"
        )

    # 件数は 1 以上の整数, 種は整数 (省くと推論パッケージの手順の種)
    count = source.get("count")
    if not is_integer(count) or int(count) < 1:
        raise ValueError("count (作る件数) は 1 以上の整数にしてください。")
    seed = source.get("seed")
    if seed is None:
        seed = (bundle.info["model"] if bundle.from_formula
                else bundle.procedure or {})["seed"]
    if not is_integer(seed) or not -(2 ** 63) <= int(seed) < 2 ** 64:
        raise ValueError(
            "seed (乱数の種) は整数 (-2^63 以上 2^64 未満) にしてください。"
        )

    return int(count), int(seed)


def is_integer(value: Any) -> bool:
    """
    真偽値でない整数 (numpy の整数も) かを確かめる関数

    Parameters
    ----------
    value: Any
        確かめる値

    Returns
    ----------
    result: bool
        整数なら True
    """
    # True と False は整数にしない
    result = isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )

    return result


def predict_noise(
    bundle: Bundle, source: Any, batch_size: int, device: str
) -> pd.DataFrame:
    """
    雑音だけの推論パッケージで, 件数と種から件ごとの出力を作る関数

    Parameters
    ----------
    bundle: Bundle
        雑音だけの推論パッケージ
    source: Any
        件数と種の辞書
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    result: pd.DataFrame
        sample (0 からの番号), seed, status, reason, output の列
    """
    # データの入力は無く, 手順の中身と時刻だけ
    count, seed = noise_request(bundle, source)
    keep = np.ones(count, dtype=bool)
    reasons = [""] * count
    columns = infer_kept(
        bundle, {}, keep, reasons, batch_size, device, seed
    )
    frame = pd.DataFrame({"sample": np.arange(count), "seed": seed})
    result = attach_columns(bundle, frame, columns, keep, reasons)

    return result


def predict_points(
    bundle: Bundle, source: Any, options: Optional[dict], batch_size: int,
    device: str
) -> pd.DataFrame:
    """
    座標の式の推論パッケージで, 表の行ごとの座標の値を求める関数

    Parameters
    ----------
    bundle: Bundle
        座標の式の推論パッケージ
    source: Any
        座標の表かファイルの場所
    options: Optional[dict]
        読み込みの設定と, points (座標の名前から, 使う列の名前)
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    result: pd.DataFrame
        渡した表の列と, status, reason, 求めた値の列, outside (学習した範囲の
        外の座標の名前. 計算しなかった行と, 範囲の中の行は空)
    """
    frame, points, reasons, outside = read_points(bundle, source, options)
    keep = np.array([not reason for reason in reasons], dtype=bool)
    columns = infer_kept(bundle, points, keep, reasons, batch_size, device)
    result = attach_columns(bundle, frame, columns, keep, reasons)
    result = with_outside(result, [
        names if kept else "" for names, kept in zip(outside, keep)
    ])

    return result


def predict_takes(
    bundle: Bundle, source: Any, options: Optional[dict], batch_size: int,
    device: str
) -> pd.DataFrame:
    """
    測ったデータを渡す式の推論パッケージで, 件ごとの値を求める関数

    Parameters
    ----------
    bundle: Bundle
        測ったデータを渡す式の推論パッケージ
    source: Any
        配列のファイルか表のファイルの場所, 配列, 名前から配列の辞書, 表
    options: Optional[dict]
        表の読み込みの設定と, takes (渡す名前から, 使う列の名前の並び)
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    result: pd.DataFrame
        渡した表の列 (配列なら件の名前の path) と, status, reason, 求めた値の
        列, outside (学習で見た値の範囲の外の名前. 計算しなかった件と, 範囲の中
        の件は空). attrs の outside_sentences に範囲を外れたことを伝える文,
        takes に値の読み方などのほかの文
    """
    frame, values, reasons, notes = read_takes(bundle, source, options)
    keep = np.array([not reason for reason in reasons], dtype=bool)
    columns = infer_kept(bundle, values, keep, reasons, batch_size, device)
    outside, told, within = compare_takes(bundle, values, keep)
    result = attach_columns(bundle, frame, columns, keep, reasons)
    result = with_outside(result, outside)
    result.attrs.update({OUTSIDE_TOLD: told, TAKES: within + notes})

    return result


def predict_tables(
    bundle: Bundle, source: Any, options: Optional[dict], batch_size: int,
    device: str
) -> pd.DataFrame:
    """
    1 件が表の何行かになる値を渡す式の推論パッケージで, 表の行ごとの値を求める関数

    Parameters
    ----------
    bundle: Bundle
        頂点の表と辺の表などを渡す式の推論パッケージ
    source: Any
        表のフォルダか, 辺の表のファイルか, 名前から表の辞書か, 辺の表
    options: Optional[dict]
        学習のときと違う列の名前
    batch_size: int
        1 回に渡す件数の上限
    device: str
        使うデバイス

    Returns
    ----------
    result: pd.DataFrame
        答えの表の, 渡した行の順と列と, status, reason, 求めた値の列. attrs の
        skipped_sentences に, 計算しなかった件のうち答えの表に行の無いものを伝
        える文, graph_pictures に, 始めの何枚かのグラフの図

    Raises
    ----------
    ValueError
        表を読めない場合と, 答えの行の数が表の行の数と違う場合
    """
    given = read_tables(bundle, source, options)
    table = bundle.output_info["table"]
    reasons = [given.reasons[owner] for owner in given.owners[table]]
    keep = np.array([not reason for reason in reasons], dtype=bool)
    if not keep.any():
        columns = decode(bundle, empty_output(bundle))
    else:
        raw = run_model(bundle, table_rows(
            bundle.spec, bundle.info["inputs"], given.values
        ), batch_size, device)
        if len(raw) != keep.sum():
            raise ValueError(
                f"式「{bundle.spec['formula']}」の答えは {len(raw):,} 行で、渡し"
                f"た表の {int(keep.sum()):,} 行と違います。1 行ごとの答えを求め"
                "る式ではないので、計算できません。"
            )
        columns = decode_kept(bundle, raw[table_order(given, table)], keep,
                              reasons)
    result = attach_columns(bundle, given.tables[table], columns, keep,
                            reasons)
    result.attrs.update({
        SKIPPED_TOLD: skipped_sentences(given, table),
        PICTURES: graph_pictures(given, table, bundle.dataset.info,
                                 options or {})
    })

    return result


def compare_files(
    bundle: Bundle, files: Mapping[Optional[str], TakenFile], sources: dict,
    keep: np.ndarray
) -> tuple[list[str], dict]:
    """
    途中の名前に渡したファイルの値を, 学習で見た値の範囲と比べる関数

    Parameters
    ----------
    bundle: Bundle
        測った値をファイルで渡す式の推論パッケージ
    files: Mapping[Optional[str], TakenFile]
        読み終えた, ファイルの読み方
    sources: dict
        出どころごとの, 全ての行の値 (1 件も読めなかったものは無い)
    keep: np.ndarray
        行ごとの, 計算したか

    Returns
    ----------
    outside: list[str]
        行ごとの, 範囲の外の名前 (無ければ空)
    told: dict
        予測の表の attrs に足す, outside_sentences (範囲を外れたことを伝える文)
        と takes (値の読み方などのほかの文)
    """
    outside, beyond, within = compare_takes(bundle, {
        file.name: sources[material or "items"]
        for material, file in files.items()
        if (material or "items") in sources
    }, keep)
    mixed = [MIXED_NOTES[file.kind] for file in files.values() if file.mixed]
    told = {OUTSIDE_TOLD: beyond, TAKES: within + mixed}

    return outside, told


def predict_language(
    bundle: Bundle, source: Any, options: Optional[dict], device: str,
    progress: Optional[Callable[[int, int], Any]] = None
) -> pd.DataFrame:
    """
    言語モデルの推論パッケージで, 行ごとに続きの文を書かせる関数

    Parameters
    ----------
    bundle: Bundle
        言語モデルの推論パッケージ
    source: Any
        文か発言の並びの列を持つファイルの場所か表
    options: Optional[dict]
        読み込みの設定 (text_column で, 使う列を選ぶ. 2 つ以上の列をつなぐ推
        論パッケージでは, いつも学習のときと同じ名前の列を使う)
    device: str
        使うデバイス
    progress: Optional[Callable[[int, int], Any]] = None
        1 件を書き終えるたびに呼ぶ関数 (predict の progress)

    Returns
    ----------
    result: pd.DataFrame
        元の列と, status, reason, prediction (書いた文), cut (長さの上限で書き
        終えたか)

    Raises
    ----------
    ValueError
        読めない場合と, 文の列が無い場合
    """
    if isinstance(source, dict):
        raise ValueError(
            "言語モデルの推論パッケージには、文の列を持つファイルか表を渡してくだ"
            "さい。"
        )
    if bundle.info["language"].get("columns"):
        frame = read_joined(bundle, source, options)
        texts = joined_texts(bundle.info["language"], frame)
        columns, keep, reasons = write_rows(bundle, texts, device, progress)
        result = attach_columns(bundle, frame, columns, keep, reasons)
        return result
    try:
        data = read_source(bundle, source, options)
    except ValueError as error:
        raise ValueError(
            f"{error}文の列の名前が学習のとき ("
            f"{bundle.info['language']['column']}) と違うときは、読み込みの設定"
            "の「文の列」に、使う列の名前を書いてください。"
        ) from error
    column = data.roles["text"]

    # ファイルの読み込みが足す, 文字と単語の数の列は結果に要らない
    made = [] if isinstance(source, pd.DataFrame) else [
        data.roles.get(key, key) for key in ("length", "words")
    ]
    frame = data.frame.drop(columns=made)
    columns, keep, reasons = write_rows(
        bundle, data.frame[column], device, progress
    )
    result = attach_columns(bundle, frame, columns, keep, reasons)

    return result


def read_joined(
    bundle: Bundle, source: Any, options: Optional[dict]
) -> pd.DataFrame:
    """
    つなぐ列を持つ表を, 書いてある文字のまま読む関数

    Parameters
    ----------
    bundle: Bundle
        2 つ以上の列をつなぐ, 言語モデルの推論パッケージ
    source: Any
        ファイルの場所か, 表か, ML-EDA で読んだデータ
    options: Optional[dict]
        読み込みの設定

    Returns
    ----------
    frame: pd.DataFrame
        表 (列が足りるかは, まだ確かめていない)

    Raises
    ----------
    ValueError
        ファイルが無い場合と, 読めない場合
    """
    if isinstance(source, pd.DataFrame):
        frame: pd.DataFrame = source.reset_index(drop=True)
        return frame
    if not isinstance(source, Data):
        path = Path(source).expanduser()
        if not path.exists():
            raise ValueError(f"{path} がありません。")

        # 学習のデータと同じく, 数や欠損に見える文字も, 書いてあるまま読む. 無い
        # 列は選べないので, 列の名前だけを先に見る
        given = {**(options or {}), "text_column": None, "kind": "table"}
        source = read_place(bundle, path, given)
        written = [name for name in bundle.info["language"]["columns"]
                   if name in source.frame.columns]
        if written:
            source = read_place(bundle, path, {**given, "as_written": written})

    # 文の列を選んで読んだデータには, 文字と単語の数の列が足してある
    made = [source.roles.get(key) for key in ("length", "words")]
    frame = source.frame.drop(columns=[name for name in made if name])

    return frame


def predict_ready(
    bundle: Bundle, source: Any, batch_size: int, device: str
) -> pd.DataFrame:
    """
    学習済みのモデルの推論パッケージで, 画像ごとの種類の予測か埋め込みを返す関数

    Parameters
    ----------
    bundle: Bundle
        学習済みのモデルの推論パッケージ
    source: Any
        画像のファイルかディレクトリ
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    result: pd.DataFrame
        読み込みの表 (path など) と, status, reason と, 種類の予測は
        prediction, confidence, p:<種類>, 埋め込みは output の列

    Raises
    ----------
    ValueError
        画像のファイルかディレクトリでない場合と, 読めない場合
    """
    # 画像の読み込みと 1 枚ずつの前処理 (読めない画像は理由付きで予測の外)
    frame, images, reasons = read_images(source,
                                         bundle.info["ready"]["preprocess"])
    keep = np.array([not r for r in reasons], dtype=bool)
    columns = infer_kept(
        bundle, {"items": images}, keep, reasons, batch_size, device
    )
    result = attach_columns(bundle, frame, columns, keep, reasons)

    return result


def finite_rows(bundle: Bundle, columns: dict) -> np.ndarray:
    """
    予測の値が数 (無限大や欠損でない) の行を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    columns: dict
        decode の列

    Returns
    ----------
    finite: np.ndarray
        行ごとの真偽値
    """
    # 配列と音声の出力は全ての値, 他は確信か値. 文は番号の並びから作るので
    # 数でない値は無い (戻した文が空でも予測した行)
    if bundle.form in ARRAY_FORMS or bundle.form == "audio":
        finite = np.array(
            [bool(np.isfinite(a).all()) for a in columns["output"]],
            dtype=bool
        )
    elif bundle.form == "table":
        # 表は全ての列が戻せた行 (戻せない値は None)
        finite = np.array(
            [all(v is not None for v in row)
             for row in zip(*columns.values())], dtype=bool
        )
    elif bundle.form == "text":
        finite = np.ones(len(columns["prediction"]), dtype=bool)
    elif bundle.form == "segments":
        # 区間は数でない値の無い件だけから作る (読む前の出力で確認する)
        finite = np.ones(len(columns["segments"]), dtype=bool)
    elif len(bundle.targets) > 1 and bundle.form in ("value", "position"):
        # 正解の列が複数なら全ての列が数の行 (座標の成分が 1 つでも欠けた
        # 行は予測しなかった行)
        finite = np.column_stack([
            np.isfinite(
                np.asarray(columns[f"prediction:{name}"], dtype=float)
            )
            for name in bundle.targets
        ]).all(axis=1)
    else:
        check = "confidence" if bundle.form == "class" else "prediction"
        finite = np.isfinite(np.asarray(columns[check], dtype=float))

    return finite


def empty_output(bundle: Bundle) -> np.ndarray:
    """
    予測する行が無い場合の, 0 件の出力を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    outputs: np.ndarray
        0 件の出力
    """
    # 分類はクラスの数, 分布は分位点の数, 表は符号化した行の幅, 学習済みの
    # モデルの埋め込みは幅の列. 配列の形は次元の数だけ
    form = bundle.form
    if form == "class":
        shape: tuple = (0, len(bundle.classes))
    elif form == "distribution":
        shape = (0, len(bundle.output_info["quantiles"]))
    elif form in ("point_cloud", "mask", "audio"):
        shape = (0, 1, 1)
    elif form == "array":
        shape = (0, *bundle.output_info["target_shape"])
    elif form == "segments":
        shape = (0, 1, len(bundle.classes))
    elif form == "table":
        shape = (0, table_width(bundle.output_info["columns"]))
    elif bundle.embedding_width is not None:
        shape = (0, bundle.embedding_width)
    elif form in ("value", "position") and len(bundle.targets) > 1:
        shape = (0, len(bundle.targets))
    else:
        shape = (0, 1)
    outputs = np.zeros(shape, dtype=np.float32)

    return outputs


def options_of(bundle: Bundle) -> dict:
    """
    学習のときの読み込みの名前と設定を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    reading: dict
        loader と options
    """
    # データセットの説明の source から
    recorded = bundle.dataset.info.get("source") or {}
    reading = {
        "loader": recorded.get("loader"),
        "options": dict(recorded.get("options") or {}),
    }

    return reading


def uncertainty_summary(uncertainty: Optional[dict]) -> Optional[dict]:
    """
    予測誤差の記録から, 分位点の並びを除いた要約を返す関数

    Parameters
    ----------
    uncertainty: Optional[dict]
        推論パッケージの uncertainty

    Returns
    ----------
    summary: Optional[dict]
        split, rows, kind, measured_at, coverage, ece, restorable
        (作ったときの記録に戻せるか), horizon と steps_measured (期ごとの
        予測誤差を測った期の数と, 測れた最も先の期), groups (予測誤差を種類
        ごとに測った列と種類の数. 測っていなければ None). 記録が無ければ
        None
    """
    # 画面に出す値だけ (分位点と区間ごとの表は大きいので除く)
    if not uncertainty:
        return None
    calibration = uncertainty.get("calibration") or {}
    groups = uncertainty.get("groups") or {}
    summary = {
        "split": uncertainty.get("split"),
        "rows": uncertainty.get("rows"),
        "kind": uncertainty.get("kind"),
        "measured_at": uncertainty.get("measured_at"),
        "coverage": uncertainty.get("coverage"),
        "ece": uncertainty.get("test_ece", calibration.get("ece")),
        "restorable": bool(uncertainty.get("original")),
        "horizon": uncertainty.get("horizon"),
        "steps_measured": max(
            (int(k) for k in (uncertainty.get("steps") or {})
             if k != "rows"), default=0
        ),
        "groups": {
            "column": groups.get("column"),
            "count": len(groups.get("values") or {}),
        } if groups else None,
    }

    return summary


def calibrate_summary(calibrate: Optional[dict]) -> Optional[dict]:
    """
    確率の補正の記録から, 当てはめた値を除いた要約を返す関数

    Parameters
    ----------
    calibrate: Optional[dict]
        推論パッケージの calibrate

    Returns
    ----------
    summary: Optional[dict]
        method, split, rows, before と after (補正の前と後のずれ ece と
        test_ece).
        補正していなければ None
    """
    # 当てはめた値 (isotonic の点の並び) は大きいので除く
    if not calibrate:
        return None
    summary = {
        "method": calibrate.get("method"),
        "split": calibrate.get("split"),
        "rows": calibrate.get("rows"),
        "before": dict(calibrate.get("before") or {}),
        "after": dict(calibrate.get("after") or {}),
    }

    return summary


def table_types(bundle: Bundle) -> dict:
    """
    表の出力の列ごとの予測の表の型を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    types: dict
        列の名前ごとの型 (数の列は float64, 整数の列は欠損を持てる Int64,
        種類の列は category で, 値のまま object の列にする). 表の出力で
        なければ空
    """
    # 列の符号化の type と integer
    if bundle.form != "table":
        return {}
    types = {
        c["name"]: "category" if c["type"] == "category" else (
            "Int64" if c["integer"] else "float64"
        )
        for c in bundle.output_info["columns"]
    }

    return types


def describe_bundle(bundle: Union[str, Path, Bundle]) -> dict:
    """
    推論の推論パッケージの説明を JSON にできる辞書で返す関数

    Parameters
    ----------
    bundle: Union[str, Path, Bundle]
        推論の推論パッケージかそのディレクトリ

    Returns
    ----------
    description: dict
        名前, 種類, タスク, 目的の列, クラス, 学習に使う列, 読み込み,
        前処理の手順, モデルの入力, 実験, 結論の既定値, 何期も先まで
        予測できるか, 実験の記録との比べ (check), 予測誤差の記録の要約
        (uncertainty), 確率の補正の前と後のずれ (calibrate. 補正して
        いなければ None), 注意 (notes), 学習済みの重みのライセンス
        (licenses). 入力データを 2 つ以上持つデータセットの推論パッケージだけ, 推論
        するデータに要る入力データ (materials. 名前, 種類, 列) も入る. 実演を
        まねて行動を出す推論パッケージだけ, 行動の名前と 1 度に出す歩数
        (actions. names と steps) も入る. 式でつないだモデルの推論パッケージ
        だけ, 式の説明 (formula. formula_of_bundle の形) も入る. 言語モデル
        の推論パッケージだけ, 文の渡し方と書かせ方 (language.
        language_of_bundle の形) も入る.
        種類ごとの欄 (items, ready, rank, group, anomaly,
        uplift, price, demand, search) は, その種類の推論パッケージで
        なければ None. ready には, 重みのファイルを置く場所
        (weights_file) とそこにあるか (weights_cached) も入る
    """
    # 画面が推論パッケージを選ぶときに要ること (バージョン 2 のデータセットの target は
    # 正解の種類の辞書なので, 目的の列の名前は無し)
    if not isinstance(bundle, Bundle):
        bundle = load_bundle(bundle)
    info = bundle.info
    model = info.get("model") or {}
    # (異常の度合いの推論パッケージと効果の推論パッケージと値段の推論パッケージと需要の推論パッケージは前処理だけ
    # のデータセット. 目的の列は推論で使わない異常の正解か結果か売れた数か
    # 先の期間の合計なので除外)
    prepared = bundle.cache["anomaly_dataset"] if bundle.from_anomaly else (
        bundle.cache["uplift_dataset"] if bundle.from_uplift
        else bundle.cache["price_dataset"] if bundle.from_price
        else bundle.cache["demand_dataset"] if bundle.from_demand
        else bundle.dataset
    )
    dataset = prepared.info
    column = None if (
        bundle.from_anomaly or bundle.from_uplift or bundle.from_price
        or bundle.from_demand
    ) else dataset.get("target")
    description: dict[str, Any] = {
        "path": str(bundle.path),
        "name": info.get("name"),
        "created_at": info.get("created_at"),
        "kind": bundle.kind,
        "task": bundle.task,
        "target": column if isinstance(column, str) and (
            not bundle.from_formula
        ) else None,
        "classes": bundle.classes,
        "features": given_columns(bundle) if (
            bundle.from_beside or bundle.from_near
        ) else [
            item["name"] for item in dataset.get("features", [])
        ],
        "text_column": dataset.get("text_column"),
        "reading": options_of(bundle),
        "steps": [s["op"] for s in prepared.recipe.get("steps", [])],
        "item_steps": [
            s["op"] for s in prepared.recipe.get("item_steps", [])
        ],
        "model": {
            "name": bundle.spec.get("name"),
            "inputs": bundle.input_plan(),
            "output": model.get("output"),
            "kind": bundle.output_kind,
        },
        "run": info.get("run"),
        "conclusion": info.get("conclusion") or {},
        "decision": info.get("decision"),
        "targets": bundle.targets,
        "forecastable": bundle.column_output and (
            bundle.task != "classification"
        ) and lead_step(bundle) is None and (
            bundle.dataset.info.get("target") in lag_settings(bundle)[
                "columns"
            ]
        ),
        "check": info.get("check"),
        "uncertainty": uncertainty_summary(info.get("uncertainty")),
        "calibrate": calibrate_summary(info.get("calibrate")),
        "notes": list(info.get("notes") or []),
        "format_version": info.get("format_version"),
        "role": bundle.role,
        "output": bundle.output_info,
        "column_output": bundle.column_output,
        "target_info": target_of(bundle),
        "procedure": bundle.procedure,
        "pretrained": list(model.get("pretrained") or []),
        "pretrained_warnings": list(
            bundle.cache.get("pretrained_warnings") or []
        ),
        "licenses": weight_licenses(info),
        "items": items_of_bundle(bundle),
        "ready": ready_of_bundle(bundle),
        "rank": rank_of_bundle(bundle),
        "group": group_of_bundle(bundle),
        "anomaly": anomaly_of_bundle(bundle),
        "uplift": uplift_of_bundle(bundle),
        "price": price_of_bundle(bundle),
        "demand": demand_of_bundle(bundle),
        "search": search_of_bundle(bundle),
    }
    # 推論するデータに要る入力データ (入力データが 1 つの推論パッケージと, 表だけを渡す式の推
    # 論パッケージには足さない)
    if bundle.from_beside:
        if bundle.kind not in TABLE_KINDS:
            description["materials"] = needed_materials(bundle)
    elif dataset.get("materials"):
        description["materials"] = [
            dict(item) for item in dataset["materials"]
        ]

    # 式でつないだモデルの, 求める値と計算の仕方
    if bundle.from_formula:
        description["formula"] = formula_of_bundle(bundle)

    # 言語モデルの, 文の渡し方と書かせ方
    if bundle.from_language:
        description["language"] = language_of_bundle(bundle)

    # 1 度に出す行動 (歩ごとの行動に戻すのは actions_of)
    plan = action_plan(bundle)
    if plan is not None:
        description["actions"] = plan

    return description


def ready_of_bundle(bundle: Bundle) -> Optional[dict]:
    """
    学習済みのモデルの推論パッケージの出どころと前処理を, 説明の形で返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    ready: Optional[dict]
        ready の欄と, 重みのファイルを置く場所 (weights_file) と, そこに
        あるか (weights_cached). 学習済みのモデルの推論パッケージでなければ None
    """
    # 画面がライセンスの警告と, 初回に取りに行くかを出すため
    if not bundle.from_ready:
        return None
    found = bundle.info["ready"]
    path = weights_file(found)
    ready = {
        **found,
        "weights_file": str(path),
        "weights_cached": bool(found.get("file")) and path.is_file(),
    }

    return ready


def items_of_bundle(bundle: Bundle) -> Optional[dict]:
    """
    バージョン 2 のデータセットの推論パッケージの 1 件の扱いを, 説明の形で返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    items: Optional[dict]
        items の欄と入力の項目の種類 (input_kind). バージョン 1 のデータセットの
        推論パッケージは None
    """
    # 画面が入力の選び方 (画像か撮影か点群か) を決めるため
    if not bundle.from_items:
        return None
    entries = bundle.dataset.info.get("entries") or {}
    found = bundle.info["items"]
    items = {**found,
             "input_kind": (entries.get(found["input"]) or {}).get("kind")}

    return items


def target_of(bundle: Bundle) -> Optional[dict]:
    """
    推論パッケージの正解の種類と出どころを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    target: Optional[dict]
        kind と origin (バージョン 2 までの推論パッケージは kind: column. 分からなければ
        None). 写しなので, 書き換えても推論パッケージは変わらない
    """
    # バージョン 3 は書いたままのコピーし, バージョン 2 までは列の予測
    if "target" in bundle.info:
        target = copy.deepcopy(bundle.info.get("target"))
        return target
    target = {"kind": "column"}

    return target


def infer_arrays(
    bundle: Bundle, arrays: list, batch_size: int, device: str
) -> tuple[list, np.ndarray]:
    """
    件ごとの入力の配列を, 形ごとにまとめて推論して読む関数

    Parameters
    ----------
    bundle: Bundle
        バージョン 2 のデータセットの推論パッケージ
    arrays: list
        件ごとのモデルの入力の配列 (大きさの違う画像も混ざってよい)
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    result: tuple[list, np.ndarray]
        件ごとの出力 (出力の形で読んだもの. 渡した順) と, 件ごとにモデル
        の出力が全て数か
    """
    # 同じ形の件をまとめて推論 (大きさの違う画像を 1 つに積めないため)
    groups: dict = {}
    for index, array in enumerate(arrays):
        groups.setdefault(tuple(np.shape(array)), []).append(index)
    outputs: list = [None] * len(arrays)
    finite = np.ones(len(arrays), dtype=bool)
    for indexes in groups.values():
        stacked = np.stack([np.asarray(arrays[i]) for i in indexes])
        tensors = shape_inputs(bundle, {"items": stacked}, len(indexes))
        raw = run_model(bundle, tensors, batch_size, device)
        decoded = decode(bundle, raw)["output"]
        ok = finite_raw(raw)
        for position, index in enumerate(indexes):
            outputs[index] = decoded[position]
            finite[index] = bool(ok[position]) and bool(
                np.isfinite(decoded[position]).all()
            )
    result = (outputs, finite)

    return result


def item_rows(
    bundle: Bundle, source: Union[str, Path]
) -> tuple[pd.DataFrame, list, Optional[np.ndarray], list, list]:
    """
    バージョン 2 のデータセットの推論パッケージで推論するデータを読み, 件ごとの入力を返す
    関数

    Parameters
    ----------
    bundle: Bundle
        バージョン 2 のデータセットの推論パッケージ
    source: Union[str, Path]
        バージョン 2 のデータセットのディレクトリか, 入力の項目と同じ種類の元の
        ファイル (画像, 撮影, 点群) の場所

    Returns
    ----------
    rows: tuple[pd.DataFrame, list, Optional[np.ndarray], list, list]
        元の列の表, 件ごとのモデルの入力 (扱えなかった件は None), 件ごと
        の正規化の平行移動 ((件数, 3). 戻さない推論パッケージは None), 件ごとの
        予測できない理由, 件ごとの領域を戻す元の画像の (高さ, 幅) (戻さ
        ない件は None)

    Raises
    ----------
    ValueError
        場所でない場合, 無い場合, 読めない場合, データセットに入力の項目
        が無い場合
    """
    # 場所だけ (表と ML-EDA の Data は 1 件の扱いを決められない)
    if not isinstance(source, (str, Path)):
        raise ValueError(
            "バージョン 2 のデータセットの推論パッケージには、バージョン 2 のデータセットか元の"
            "ファイルの場所を渡してください。"
        )
    path = Path(source).expanduser()
    if not path.exists():
        raise ValueError(f"{path} がありません。")
    if (path / "dataset.yaml").is_file():
        rows = dataset_rows(bundle, path)
        return rows
    rows = raw_rows(bundle, path)

    return rows


def dataset_rows(
    bundle: Bundle, path: Path
) -> tuple[pd.DataFrame, list, Optional[np.ndarray], list, list]:
    """
    バージョン 2 のデータセットの全ての件に, 学習と同じ扱いをかける関数

    Parameters
    ----------
    bundle: Bundle
        バージョン 2 のデータセットの推論パッケージ
    path: Path
        バージョン 2 のデータセットのディレクトリ

    Returns
    ----------
    rows: tuple[pd.DataFrame, list, Optional[np.ndarray], list, list]
        件の表, 件ごとの入力, 件ごとの平行移動, 件ごとの理由, 件ごとの
        元の画像の大きさ (書き出しでそろえた後なので全て None)

    Raises
    ----------
    ValueError
        入力の項目が無いか種類が違う場合
    """
    # 入力の項目は推論パッケージと同じ名前と種類
    items = bundle.info["items"]
    dataset = load_items(path)
    name = items["input"]
    expected = bundle.dataset.info["entries"][name].get("kind")
    found = (dataset.entries.get(name) or {}).get("kind")
    if found != expected:
        raise ValueError(
            f"データセットに入力の項目 {name} (種類 {expected}) がありません。"
        )

    # 件は書き出しで手順をかけた後なので, 推論パッケージと同じ手順のものだけ
    steps = bundle.dataset.info["entries"][name].get("steps") or []
    if (dataset.entries[name].get("steps") or []) != steps:
        raise ValueError(
            f"データセットの項目 {name} の 1 件ごとの前処理が推論パッケージと違います。元の"
            "ファイルを渡すと、推論パッケージと同じ手順をかけて推論します。"
        )
    frame = dataset.items.reset_index(drop=True)
    part = ItemSplit(root=dataset.path, entries={name: dataset.entries[name]},
                     rows=frame)

    # 撮影は正規化した後なので, 表の列の平行移動で戻す
    shifts = None
    if items.get("restore") == "shift":
        columns = list((dataset.info.get("normalization") or {}).get(
            "columns"
        ) or [])
        if len(columns) != 3 or any(c not in frame for c in columns):
            raise ValueError("データセットの表に正規化の平行移動の列が"
                             "ありません。")
        shifts = frame[columns].to_numpy(dtype=np.float64)
    arrays, reasons = [], []
    for index in range(len(frame)):
        array, reason = prepared(bundle, part, index)
        arrays.append(array)
        reasons.append(reason)
    rows = (frame, arrays, shifts, reasons, [None] * len(frame))

    return rows


def prepared(
    bundle: Bundle, part: Any, index: int
) -> tuple[Optional[np.ndarray], str]:
    """
    1 件を読んで学習と同じ扱いをかけ, 扱えなければ理由を返す関数

    Parameters
    ----------
    bundle: Bundle
        バージョン 2 のデータセットの推論パッケージ
    part: Any
        番号で 1 件 (辞書) か中身を返す並び (ItemSplit か読み込みの関数)
    index: int
        件の位置

    Returns
    ----------
    result: tuple[Optional[np.ndarray], str]
        モデルの入力 (扱えなければ None) と理由 (扱えれば空)
    """
    # 読めない件, 扱えない件, 画像のチャンネルの数が違う件は飛ばす
    items = bundle.info["items"]
    try:
        content = part[index]
        if isinstance(part, ItemSplit):
            content = content[items["input"]]
        array, _ = prepare_item(items, content, index)
    except Exception as error:
        result = (None, f"中身を読めません ({inner(error)})。")
        return result
    shape = bundle.dataset.info["entries"][items["input"]].get("shape")
    channels = shape[2] if isinstance(shape, list) and len(shape) == 3 else (
        None
    )
    if items["prepare"] == "image" and isinstance(channels, int) and (
        array.shape[0] != channels
    ):
        result = (None, f"画像のチャンネルの数が {array.shape[0]} で、学習の"
                        f" {channels} と違います。")
        return result
    result = (array, "")

    return result


def raw_rows(
    bundle: Bundle, path: Path
) -> tuple[pd.DataFrame, list, Optional[np.ndarray], list, list]:
    """
    元のファイル (画像, 撮影, 点群) を読み, 学習と同じ扱いをかける関数

    Parameters
    ----------
    bundle: Bundle
        バージョン 2 のデータセットの推論パッケージ
    path: Path
        元のファイルかディレクトリ

    Returns
    ----------
    rows: tuple[pd.DataFrame, list, Optional[np.ndarray], list, list]
        読み込みの表, 件ごとの入力, 件ごとの平行移動, 件ごとの理由, 件
        ごとの領域を戻す元の画像の (高さ, 幅) (戻さない件は None)

    Raises
    ----------
    ValueError
        入力の項目の種類の読み込みで読めない場合
    """
    # 入力の項目の種類の読み込み
    items = bundle.info["items"]
    kind = bundle.dataset.info["entries"][items["input"]].get("kind")
    try:
        data = load_data(
            path, loader=ITEM_LOADERS[kind],
            **folder_options(path, ITEM_LOADERS[kind])
        )
    except Exception as error:
        raise ValueError(f"{path.name} を読めません ({inner(error)})。") from error
    frame = data.frame.reset_index(drop=True)
    # 学習に使った件を元のファイルで比べるため, 表の場所の元のディレクトリ
    frame.attrs[ROOT_ATTR] = data.source.get("root")
    if kind != "capture":
        arrays, reasons = [], []
        reader = ItemReader(data, bundle.dataset.info, items["input"])
        for index in range(len(frame)):
            array, reason = prepared(bundle, reader, index)
            arrays.append(array)
            reasons.append(reason)
        sizes = [reader.sizes.get(i) for i in range(len(frame))]
        rows = (frame, arrays, None, reasons, sizes)
        return rows

    # 撮影は学習と同じ正規化と中身の手順をかけて (一時の場所に写して)
    # 読み, 足した量を表に残す
    normalize = bool(bundle.dataset.info.get("normalization"))
    steps = bundle.dataset.info["entries"][items["input"]].get("steps")
    root = Path(data.source["root"])
    shifts = np.full((len(frame), 3), np.nan)
    arrays, reasons = [], []
    with work_directory() as work:
        for index in range(len(frame)):
            try:
                capture, shift = captured(
                    root / str(frame["path"].iloc[index]), normalize,
                    Path(work), f"{index:06d}", steps
                )
            except Exception as error:
                arrays.append(None)
                reasons.append(f"撮影を読めません ({inner(error)})。")
                continue
            shifts[index] = shift
            array, reason = prepared(bundle, {index: capture}, index)
            arrays.append(array)
            reasons.append(reason)
    frame = frame.copy()
    for axis, column in enumerate(SHIFT_COLUMNS):
        frame[column] = shifts[:, axis]
    restore = shifts if items.get("restore") == "shift" else None
    rows = (frame, arrays, restore, reasons, [None] * len(frame))

    return rows


class ItemReader:
    def __init__(self, data: Data, info: dict, name: str):
        # ML-EDA で読んだデータ, データセットの説明, 入力の項目の名前を保存
        self.data = data
        self.info = info
        self.name = name
        # 中身の手順のある画像の, 件ごとの元の (高さ, 幅)
        entry = (info.get("entries") or {}).get(name) or {}
        self.remember = entry.get("kind") == "image" and bool(
            entry.get("steps")
        )
        self.sizes: dict = {}
        # 画像は学習のチャンネル数にそろえる (透明度のある PNG や灰色の
        # 画像を飛ばさないため)
        shape = entry.get("shape")
        self.channels = shape[2] if entry.get("kind") == "image" and (
            isinstance(shape, list) and len(shape) == 3
        ) else None

    def __getitem__(self, index: int) -> Any:
        """
        1 件の中身に書き出しと同じ中身の手順をかけ, load_items と同じ形で
        返す関数

        Parameters
        ----------
        index: int
            件の位置

        Returns
        ----------
        content: Any
            (高さ, 幅, チャンネル) の画像の配列か (点の数, 3) の点
        """
        # 手順は項目の steps から (バージョン 2 のデータセットは手順無し). 領域
        # を戻すため, 手順の前の大きさ
        item = self.data.load_item(index)
        if self.channels is not None:
            item = match_channels(item, self.channels)
        if self.remember:
            shape = np.shape(item)
            self.sizes[index] = (int(shape[0]), int(shape[1]))
        content = transform_entry(self.info, self.name, item)

        return content


def item_places(
    bundle: Bundle, source: Union[str, Path], frame: pd.DataFrame
) -> Optional[list[Optional[list[Path]]]]:
    """
    推論する件ごとに, 入力の元のファイルの場所を返す関数 (学習に使った件を
    元のファイルの中身で比べるため)

    Parameters
    ----------
    bundle: Bundle
        バージョン 2 のデータセットの推論パッケージ
    source: Union[str, Path]
        バージョン 2 のデータセットか元のファイルの場所
    frame: pd.DataFrame
        item_rows が返した件の表

    Returns
    ----------
    places: Optional[list[Optional[list[Path]]]]
        件ごとの入力の項目の場所 (入力の項目の名前の順. 場所を求められ
        ない件は None). 元のファイルで比べられない推論パッケージか, 渡した
        データに入力の項目が揃わない場合は None
    """
    # 比べる入力の項目 (推論パッケージを作ったときのデータセットと同じ)
    names = original_inputs(bundle.dataset.info)
    if names is None:
        return None
    path = Path(source).expanduser()
    if (path / "dataset.yaml").is_file():
        # データセットは表の場所を ML-EDA の読み方で (外を指す場所は読まない)
        dataset = load_items(path)
        if any(name not in dataset.entries for name in names):
            return None
        part = ItemSplit(
            root=dataset.path,
            entries={name: dataset.entries[name] for name in names},
            rows=dataset.items.reset_index(drop=True), read=False,
            follow_links=dataset.follow_links
        )
        places: list[Optional[list[Path]]] = []
        for index in range(len(part)):
            try:
                item = part[index]
            except ValueError:
                places.append(None)
                continue
            places.append([Path(item[name]) for name in names])
        return places

    # 元のファイルは 1 つの入力の項目だけ (読み込みの表の path の列)
    root = frame.attrs.get(ROOT_ATTR)
    if len(names) != 1 or root is None or "path" not in frame.columns:
        return None
    places = [[Path(root) / str(value)] for value in frame["path"]]

    return places


def predict_items(
    bundle: Bundle, source: Union[str, Path], batch_size: int, device: str
) -> pd.DataFrame:
    """
    バージョン 2 のデータセットの推論パッケージで, 件ごとの予測を返す関数

    Parameters
    ----------
    bundle: Bundle
        バージョン 2 のデータセットの推論パッケージ
    source: Union[str, Path]
        バージョン 2 のデータセットか元のファイルの場所
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    result: pd.DataFrame
        元の列と, status, reason, output (領域の値か, 元の座標の点) の列.
        中身の手順をかけた元の画像の領域は, 元の画像の大きさ
    """
    # 読んで扱いをかけ, 扱えた件だけ推論
    frame, arrays, shifts, reasons, sizes = item_rows(bundle, source)
    count = len(frame)
    # 学習に使った件 (指紋を持つ推論パッケージだけ. 読めない件は比べない)
    learned = None
    known = read_learned(bundle.dataset.path)
    if known is not None:
        places = item_places(bundle, source, frame)
        if places is not None and len(places) == count:
            learned = learned_files(known, places, list(reasons))
    keep = np.array([not r for r in reasons], dtype=bool)
    outputs: list = [None] * count
    if keep.any():
        rows = np.flatnonzero(keep)
        decoded, finite = infer_arrays(
            bundle, [arrays[i] for i in rows], batch_size, device
        )
        for row, output, ok in zip(rows, decoded, finite):
            if not ok:
                reasons[row] = NOT_FINITE
                keep[row] = False
                continue
            # 点群は正規化の平行移動を引いて元の座標に
            if shifts is not None:
                output = output - shifts[row].astype(np.float32)
            # 領域は最も近い画素の値で元の画像の大きさに
            size = sizes[row]
            if bundle.form == "mask" and size is not None and (
                np.shape(output) != size
            ):
                output = restore_size(output, size)
            outputs[row] = output

    # 元の列に予測の列を並べる (予測の列と同じ名前の元の列は「(入力)」)
    result = frame.copy()
    result.columns = [str(c) for c in result.columns]
    added = {"status", "reason", "decision", "output", "artifact",
             "tokens"}
    result = result.rename(
        columns={c: f"{c} (入力)" for c in result.columns if c in added}
    )
    result["status"] = np.where(keep, OK, SKIPPED)
    result["reason"] = reasons
    result["output"] = pd.Series(outputs, dtype=object)
    result.attrs.pop(ROOT_ATTR, None)
    if learned is not None:
        result = result.rename(columns={"learned": "learned (入力)"})
        result["learned"] = learned

    return result
