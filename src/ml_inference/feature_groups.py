"""
公開のモデルの特徴で分けたグループを, 新しい件にも使える推論パッケージにする

画像, 音声, 文を扱う. 学習に使った件の特徴も入れておき, 同じ件をもう一度推論する
ときは計算し直さない
"""
import datetime as dt
import json
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
import yaml
from ml_eda import Data
from ml_modelcontrol import dump_spec, load_spec

from ml_inference.bundle import (
    FEATURE_GROUP_BUNDLE_VERSION, Bundle, check_sourced, inside, load_bundle
)
from ml_inference.clusters import FRACTION, LEFT_OUT, REPEATS, Clusters
from ml_inference.conclude import plain
from ml_inference.formula_beside import KIND_WORDS
from ml_inference.grouping import (
    AGREEMENT, ALL_ROWS, FAR_COLUMN, GROUP_FRAME_COLUMNS, MISSING, READY_ID,
    STABILITY_NAMES, SUMMARY_KEYS, far_of, frame_column, frame_columns,
    is_number, is_whole, plain_value
)
from ml_inference.item_features import (
    ItemFeatures, ItemSource, digest_of, file_stamp, model_files,
    read_features, write_features
)
from ml_inference.layers import (
    FEATURE_NODE, FEATURE_UNITS, PublicModel, passed_layers, unread_reason
)
from ml_inference.units import check_units
from ml_inference.weights import (
    INFO_KEYS, license_notes, lookup_pretrained, made_values, node_keys,
    state_hash
)

# 推論パッケージの中の, 中心, 学習の件の特徴, 件ごとの情報の表のファイル
POINTS_FILE = "group_centers.npz"
ITEMS_FILE = "item_features.npz"
TABLE_FILE = "item_table.json"

# group の欄のうち, 公開のモデルの特徴で分けたものだけが持つ欄
FEATURE_GROUP_KEYS = ("extract", "reading", "items", "table", "shown",
                      "compared")

# group.extract の欄
EXTRACT_KEYS = ("kind", "name", "revision", "commit", "layer", "rate",
                "seconds")

# 表の列に使えない名前 (予測の表と要約の列と同じになるため)
RESERVED = (*GROUP_FRAME_COLUMNS, FAR_COLUMN, *SUMMARY_KEYS, "decision")

# 値の種類がこれより多い割合の列は, 最も多い値に意味が無いので要約しない
MANY_VALUES = 0.5

# 文のフォルダを読んだ表の, ファイルの場所の列
FILE_COLUMN = "file"

# 特徴を取り出し直したときに, 同じ値とみなす差の割合
CLOSE = 0.01


def make_feature_group(
    path: Union[str, Path], features: ItemFeatures, clusters: Clusters,
    data: Data, table: Optional[pd.DataFrame] = None,
    compared: Optional[dict] = None, name: Optional[str] = None,
    overwrite: bool = False
) -> dict:
    """
    公開のモデルの特徴で分けたグループから, 推論パッケージを作る関数

    Parameters
    ----------
    path: Union[str, Path]
        作るディレクトリ
    features: ItemFeatures
        extract_features の結果
    clusters: Clusters
        split_clusters の結果
    data: Data
        特徴を取り出したデータ
    table: Optional[pd.DataFrame] = None
        data の行と同じ順の, 件ごとの情報 (曲名, 年など). 代表と要約に出す
    compared: Optional[dict] = None
        compare_sets の結果に, 組の名前 first, second と, 名前を持つ列 column を足
        したもの
    name: Optional[str] = None
        推論パッケージの名前 (省略するとディレクトリの名前)
    overwrite: bool = False
        既にある推論パッケージを上書きするか

    Returns
    ----------
    info: dict
        書き出した inference.yaml の中身

    Raises
    ----------
    FileExistsError
        ディレクトリが既にあり overwrite が False の場合と, 推論パッケージ
        でない場合
    ValueError
        渡した値どうしが合わない場合と, モデルを読めない場合
    """
    # 置き換えられるのは前に作った推論パッケージだけ
    final = Path(path).expanduser().resolve()
    if final.exists():
        if not overwrite:
            raise FileExistsError(f"{final} は既にあります。")
        if not (final / "inference.yaml").is_file():
            raise FileExistsError(f"{final} は推論パッケージではないので上書きしません。")

    # 渡した値の確認と, モデルの定義と重みの記録
    source = check_given(features, clusters, data)
    table = plain_table(table, len(data.frame))
    told = plain(compared)
    errors = check_compared(told)
    if errors:
        raise ValueError("".join(errors))
    public, model, spec, record, notes = prepared_model(features.settings)
    check, more = check_again(public, model, source, features, clusters)
    notes += more

    # 隣の一時ディレクトリでの作成と, 確かめた後の入れ替え (重みは空)
    writing = final.with_name(f".{final.name}.writing")
    if writing.exists():
        shutil.rmtree(writing)
    writing.mkdir(parents=True)
    try:
        dump_spec(spec, writing / "model_spec.yaml")
        torch.save({}, writing / "final_model.pt")
        np.savez(writing / POINTS_FILE, centers=clusters.centers,
                 mean=clusters.mean, scale=clusters.scale)
        write_features(writing / ITEMS_FILE, features)
        if table is not None:
            (writing / TABLE_FILE).write_text(
                json.dumps(table.to_dict("split", index=False),
                           ensure_ascii=False), encoding="utf-8"
            )
        if table is not None and data.kind != "text":
            notes.append(
                "件ごとの情報が付くのは、学習で読んだフォルダの中の件だけです。フォルダ"
                "を移すか名前を変えると、付かなくなります。"
            )
        notes.append(
            f"学習に使った {len(features.values):,} 件の特徴"
            f"{'' if table is None else 'と、件ごとの情報の表'}が、推論パッケージに"
            "入っています。人に渡す前に、渡してよい情報かを確認してください。"
        )
        info = {
            "format_version": FEATURE_GROUP_BUNDLE_VERSION,
            "name": name or final.name,
            "created_at": dt.datetime.now().astimezone().isoformat(),
            "role": "group",
            "output": {"form": "cluster"},
            "target": None,
            "procedure": None,
            "model": {
                "spec": "model_spec.yaml",
                "weights": "final_model.pt",
                "output": None,
                "kind": "value",
                "target_scale": None,
                "pretrained": [record],
            },
            "inputs": {},
            "dataset": None,
            "run": None,
            "conclusion": {},
            "decision": None,
            "check": None,
            "uncertainty": None,
            "notes": notes,
            "group": {
                **group_fields(features, clusters, data, table,
                               public.name),
                "check": check,
                "compared": told,
            },
        }
        (writing / "inference.yaml").write_text(
            yaml.safe_dump(info, allow_unicode=True, sort_keys=False),
            encoding="utf-8"
        )
        load_bundle(writing)
    except Exception:
        shutil.rmtree(writing, ignore_errors=True)
        raise
    if final.exists():
        shutil.rmtree(final)
    writing.rename(final)

    return info


def group_fields(
    features: ItemFeatures, clusters: Clusters, data: Data,
    table: Optional[pd.DataFrame], model: str
) -> dict:
    """
    特徴の取り出し方とグループから, group の欄を作る関数

    Parameters
    ----------
    features: ItemFeatures
        特徴
    clusters: Clusters
        グループ
    data: Data
        特徴を取り出したデータ
    table: Optional[pd.DataFrame]
        plain_table の結果
    model: str
        公開のモデルの名前かフォルダの場所

    Returns
    ----------
    fields: dict
        group の欄 (check と compared は除く)
    """
    settings, k = features.settings, len(clusters.centers)
    summary = summarize_clusters(clusters, table)
    column = data.roles.get("text") if data.kind == "text" else None
    shown = column or READY_ID
    if shown in RESERVED:
        shown = f"{shown} (入力)"
    place = data.source.get("root") or data.source.get("path")
    fields = {
        "centers": POINTS_FILE,
        "k": k,
        "columns": [key for key in summary[-1] if key not in SUMMARY_KEYS],
        "features": None,
        "width": int(clusters.centers.shape[1]),
        "id": shown,
        "rows": len(features.values),
        "stability": stability_fields(clusters),
        "summary": summary,
        "far": far_of(clusters.labels, clusters.distance, k),
        "extract": {**{key: settings.get(key) for key in EXTRACT_KEYS},
                    "name": model},
        "reading": {
            "loader": data.source.get("loader"),
            "options": plain(dict(data.source.get("options") or {})),
            "root": None if data.kind == "text" or place is None
            else os.path.realpath(place),
            "text_column": column,
            "columns": read_columns(table, data.frame),
        },
        "items": ITEMS_FILE,
        "table": None if table is None else TABLE_FILE,
        "shown": [] if table is None else [
            key for key in table.columns if key != shown
        ],
    }

    return fields


def check_given(
    features: ItemFeatures, clusters: Clusters, data: Data
) -> ItemSource:
    """
    特徴, グループ, データが同じ件のものかを確かめる関数

    Parameters
    ----------
    features: ItemFeatures
        特徴
    clusters: Clusters
        グループ
    data: Data
        特徴を取り出したデータ

    Returns
    ----------
    source: ItemSource
        データの中身を読む部品

    Raises
    ----------
    ValueError
        件数, 特徴の数, 件の並びのどれかが合わない場合
    """
    settings, count = features.settings, len(features.values)
    if data.kind != settings["kind"]:
        raise ValueError(
            f"特徴は{KIND_WORDS[settings['kind']]}から取り出したものですが、渡した"
            "データの種類が違います。特徴を取り出したデータを渡してください。"
        )
    if len(data.frame) != count:
        raise ValueError(
            f"データは {len(data.frame):,} 件ですが、特徴は {count:,} 件です。全ての"
            "件から特徴を取り出してください。"
        )
    if len(clusters.labels) != count or (
        clusters.centers.shape[1] != features.values.shape[1]
    ) or (clusters.assign(features.values)[0] == clusters.labels).mean() < (
        AGREEMENT
    ):
        raise ValueError(
            "渡したグループは、この特徴を分けたものではありません。同じ特徴から分けた"
            "グループを渡してください。"
        )

    # 並びの違いと, 1 件も合わないことの確認 (更新しただけのファイルも印が変わるの
    # で, 一部の違いは断らない)
    source = ItemSource(data, settings["seconds"])
    marks = [source.mark(index) for index in range(count)]
    same = [mark == given for mark, given in zip(marks, features.marks)]
    known = set(marks)
    if not any(same) or any(
        given in known for given, fits in zip(features.marks, same)
        if not fits
    ):
        raise ValueError(
            "データの件の並びが、特徴を取り出したときと違います。同じデータから取り"
            "出した特徴を渡してください。"
        )

    return source


def prepared_model(
    settings: dict
) -> tuple[PublicModel, Any, dict, dict, list[str]]:
    """
    特徴を取り出した公開のモデルを組み立て, 定義と重みの記録を作る関数

    重みは数百 MB になるので写さない. リビジョンと hash を残し, 使うときに同じ重みか
    を確かめる

    Parameters
    ----------
    settings: dict
        特徴の取り出し方の記録

    Returns
    ----------
    prepared: tuple[PublicModel, Any, dict, dict, list[str]]
        公開のモデル, 組み立てたモデル, 定義, model.pretrained の記録, 注意の文

    Raises
    ----------
    ValueError
        モデルを読めない場合と, 手元のフォルダのモデルが変わった場合
    """
    name = settings["name"]
    if model_files(name) != settings["files"]:
        raise ValueError(
            f"特徴を取り出したモデルのフォルダ {name} が無いか、中身が変わっています。"
            "特徴を取り出し直してから、推論パッケージを作ってください。"
        )
    local = settings["files"] is not None
    if local:
        name = str(Path(name).expanduser().resolve())
    commit = settings.get("commit")
    public = PublicModel(name, settings["kind"],
                         commit or settings["revision"])
    spec = load_spec({
        **public.definition(layer=settings["layer"]),
        "name": Path(name).name if local else name
    })
    check_units(spec)
    model = public.assemble(spec).eval()
    public.fit_length(model.nodes[FEATURE_NODE])

    # ライセンスの情報と, 同じ重みかを確かめる hash
    infos, notes = lookup_pretrained(spec, None)
    info = infos.get(FEATURE_NODE) or {
        "unit": FEATURE_UNITS[settings["kind"]], "status": "unknown",
        "source": "読めなかった (ライセンスの情報を読めない)",
        "unknown_reason": "not_read",
    }
    state = model.state_dict()
    keys = node_keys(state, FEATURE_NODE)
    record = {
        "node": FEATURE_NODE, **{key: info.get(key) for key in INFO_KEYS},
        "model": name, "revision": settings["revision"],
        "pinned_revision": commit or info.get("pinned_revision"),
        "redistributable": bool(info.get("redistributable")),
        "place": "source", "sha256": state_hash(state, keys),
        "keys": len(keys),
    }
    made = made_values(state, FEATURE_NODE, FEATURE_UNITS[settings["kind"]])
    if made:
        record["made"] = made
    told = f" のリビジョン {commit}" if commit else ""
    notes = [
        *notes, f"重みは推論パッケージにコピーせず、使うときに {name}{told} を出どころ"
        f"から読み、hash ({record['sha256'][:12]}…) で確認します。",
        *license_notes(info)
    ]
    if local:
        notes.append(
            f"モデルは手元のフォルダ {name} から読みます。フォルダを動かすか消すと、"
            "新しい件を推論できなくなります。"
        )
    prepared = (public, model, spec, record, notes)

    return prepared


def check_again(
    public: PublicModel, model: Any, source: ItemSource,
    features: ItemFeatures, clusters: Clusters
) -> tuple[Optional[dict], list[str]]:
    """
    学習の件の一部から特徴を取り出し直し, 同じグループに入るかを確かめる関数

    Parameters
    ----------
    public: PublicModel
        公開のモデル
    model: Any
        組み立てたモデル
    source: ItemSource
        データの中身を読む部品
    features: ItemFeatures
        保存した特徴
    clusters: Clusters
        グループ

    Returns
    ----------
    found: tuple[Optional[dict], list[str]]
        rows と agreement (読み直せる件が無ければ None) と注意の文
    """
    # グループに入れた始めと終わりの件
    usable = np.flatnonzero(clusters.labels != LEFT_OUT)
    rows = [int(usable[0]), int(usable[-1])]
    values, reasons = passed_values(
        public, model, source, rows, features.settings["layer"],
        features.values.shape[1], len(rows), "cpu"
    )
    fine = [spot for spot, reason in enumerate(reasons) if not reason]
    if not fine:
        return None, []
    kept = np.array(rows)[fine]
    before, after = features.values[kept], values[fine]
    same = clusters.assign(after)[0] == clusters.labels[kept]
    gap = np.linalg.norm(after - before, axis=1) / np.maximum(
        np.linalg.norm(before, axis=1), 1e-12
    )
    notes = []
    if not same.all() or (gap > CLOSE).any():
        notes.append(
            f"作るときに {len(fine)} 件の特徴を取り出し直すと、保存した特徴と違う値に"
            "なりました。新しい件は、学習と違うグループに割り当てられることがあります。"
        )
    found = ({"rows": len(fine), "agreement": float(same.mean())}, notes)

    return found


def plain_table(
    table: Optional[pd.DataFrame], count: int
) -> Optional[pd.DataFrame]:
    """
    件ごとの情報の表を, ファイルに書ける値だけの表にする関数

    Parameters
    ----------
    table: Optional[pd.DataFrame]
        渡された表
    count: int
        件数

    Returns
    ----------
    result: Optional[pd.DataFrame]
        欠けた値を None にした表 (予測の列と同じ名前の列は「(入力)」付き)

    Raises
    ----------
    ValueError
        表でない場合, 行の数が件数と違う場合, 同じ名前の列がある場合
    """
    if table is None:
        return None
    if not isinstance(table, pd.DataFrame):
        raise ValueError("件ごとの情報は、pandas の表で渡してください。")
    if len(table) != count:
        raise ValueError(
            f"件ごとの情報の表は {len(table):,} 行ですが、データは {count:,} 件です。"
            "データと同じ順の、1 件に 1 行の表を渡してください。"
        )
    result = apart_names(table.rename(columns=str)).reset_index(drop=True)
    twice = result.columns[result.columns.duplicated()].unique().tolist()
    if twice:
        raise ValueError(
            f"件ごとの情報の表に、同じ名前の列 {'、'.join(twice)} があります。"
        )
    result = pd.DataFrame({
        key: pd.Series([finite_value(value) for value in column],
                       dtype=object, index=result.index)
        for key, column in result.items()
    }, index=result.index)

    return result


def read_columns(
    table: Optional[pd.DataFrame], frame: pd.DataFrame
) -> list[str]:
    """
    件ごとの情報のうち, 読み込みの表と同じ値の列の名前を返す関数

    音声の読み込みの表は label (フォルダの名前) や duration (秒) を持つ. 曲の表にあ
    る同じ名前の列 (レーベルなど) と取り違えないように, 値で見分ける

    Parameters
    ----------
    table: Optional[pd.DataFrame]
        plain_table の結果
    frame: pd.DataFrame
        読み込みの表

    Returns
    ----------
    names: list[str]
        全ての件で値が同じ列
    """
    if table is None:
        return []
    frame = apart_names(frame)
    names = [
        key for key in table.columns if key in frame.columns and all(
            same_value(value, finite_value(given))
            for value, given in zip(table[key], frame[key])
        )
    ]

    return names


def same_value(value: Any, given: Any) -> bool:
    """
    2 つの値が同じかを返す関数

    Parameters
    ----------
    value: Any
        finite_value の値
    given: Any
        比べる値

    Returns
    ----------
    same: bool
        数どうしは数で, ほかは前後の空白を除いた文字で比べた結果 (欠けた値と空の文字
        は同じとみなす)
    """
    if is_number(value) and is_number(given):
        same = bool(value == given)
        return same
    left, right = ("" if item is None else str(item).strip()
                   for item in (value, given))
    same = left == right

    return same


def finite_value(value: Any) -> Any:
    """
    表の値を, 欠けと無限大を None にしてファイルに書ける値にする関数

    Parameters
    ----------
    value: Any
        表の 1 つの値

    Returns
    ----------
    result: Any
        書ける値
    """
    result = plain_value(value)
    if isinstance(result, float) and not np.isfinite(result):
        result = None

    return result


def apart_names(frame: pd.DataFrame) -> pd.DataFrame:
    """
    予測の列と同じ名前の列に「(入力)」を付ける関数

    Parameters
    ----------
    frame: pd.DataFrame
        表

    Returns
    ----------
    result: pd.DataFrame
        名前を替えた表
    """
    result = frame.rename(columns={
        key: f"{key} (入力)" for key in frame.columns if key in RESERVED
    })

    return result


def summarize_clusters(
    clusters: Clusters, table: Optional[pd.DataFrame] = None
) -> list[dict]:
    """
    グループごとの件数と, 表の列の要約を返す関数

    Parameters
    ----------
    clusters: Clusters
        split_clusters の結果
    table: Optional[pd.DataFrame] = None
        件ごとの情報 (件と同じ順)

    Returns
    ----------
    rows: list[dict]
        番号の順のグループと最後に「全体」の, group, rows, share と, 数の列の平均
        か最も多い値. 曲名のように件ごとにほぼ違う列と, 全ての件が同じ値の列は
        除く

    Raises
    ----------
    ValueError
        表の行の数が件数と違う場合
    """
    table = plain_table(table, len(clusters.labels))
    used = clusters.labels != LEFT_OUT
    frame = pd.DataFrame(index=range(int(used.sum())))
    numeric = []
    if table is not None:
        frame = table[used].reset_index(drop=True)
        frame = frame[[key for key in frame if tells_group(frame[key])]]
        numeric = [key for key in frame if holds_numbers(frame[key])]
    rows = summary_rows(
        frame, clusters.labels[used], len(clusters.centers), numeric
    )

    return rows


def holds_numbers(column: pd.Series) -> bool:
    """
    欠けていない値が全て数の列かを返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    numeric: bool
        数の列か (値の無い列は False)
    """
    given = column.dropna()
    numeric = bool(len(given)) and all(is_number(value) for value in given)

    return numeric


def tells_group(column: pd.Series) -> bool:
    """
    グループごとに要約して意味のある列かを返す関数

    Parameters
    ----------
    column: pd.Series
        グループに入った件の値

    Returns
    ----------
    useful: bool
        次のどれでもなければ True
        - 値の無い列と, 全ての件が同じ値の列
        - 件ごとにほぼ違う文字の列
        - 通し番号の列
    """
    given = column.dropna()
    kinds = given.map(str).nunique()
    if not holds_numbers(column):
        # 欠けた件があれば, 1 種類の値でもグループごとの割合が違う
        varied = kinds > 1 or 0 < len(given) < len(column)
        useful = varied and kinds <= len(column) * MANY_VALUES
        return useful
    numbers = given.astype(float)
    serial = len(given) > 1 and kinds == len(given) and (
        (numbers % 1 == 0).all()
        and numbers.max() - numbers.min() == len(given) - 1
    )
    useful = not serial and numbers.nunique() > 1

    return useful


def summary_rows(
    frame: pd.DataFrame, labels: np.ndarray, k: int, numeric: Sequence[str]
) -> list[dict]:
    """
    グループごとの件数, 割合, 列の要約を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        割り当てた件の, 要約する列
    labels: np.ndarray
        件ごとのグループの番号
    k: int
        グループの数
    numeric: Sequence[str]
        平均を求める列 (他の列は最も多い値)

    Returns
    ----------
    rows: list[dict]
        番号の順の行と, 最後に「全体」の行
    """
    rows = []
    for key in [*range(k), ALL_ROWS]:
        part = frame if key == ALL_ROWS else frame[labels == key]
        row = {"group": key, "rows": len(part),
               "share": len(part) / len(frame) if len(frame) else 0.0}
        for name in frame.columns:
            row[name] = column_summary(part[name], name in numeric)
        rows.append(row)

    return rows


def column_summary(
    column: pd.Series, numeric: bool
) -> Union[float, str, None]:
    """
    1 つの列の, 平均か最も多い値を返す関数

    Parameters
    ----------
    column: pd.Series
        1 つのグループの値
    numeric: bool
        数の列か

    Returns
    ----------
    value: Union[float, str, None]
        平均か「値 (割合)」 (分かる値が無ければ None)
    """
    if numeric:
        mean = pd.to_numeric(column, errors="coerce").astype(float).mean()
        value = None if pd.isna(mean) else float(mean)
        return value
    if not column.notna().any():
        return None

    # 値ごとの件数. 1999 のような文字の列は, 表を書いて読み直すと 1999.0 になるこ
    # とがあるので, 整数にそろえる
    counts = Counter(
        MISSING if pd.isna(item) else str(
            int(item) if isinstance(item, float) and item.is_integer()
            else item
        ) for item in column
    )
    most, count = counts.most_common(1)[0]
    value = f"{most} ({count / len(column) * 100:.0f} %)"

    return value


def stability_fields(clusters: Clusters) -> dict:
    """
    選んだ数で分け直したときの一致を, group.stability の形で返す関数

    Parameters
    ----------
    clusters: Clusters
        グループ

    Returns
    ----------
    stability: dict
        k, method, repeats, fraction, ari, silhouette, stable (分け直しても同じ
        分け方になるか)
    """
    k = len(clusters.centers)
    chosen = next(item for item in clusters.tried if item["count"] == k)
    stability = {
        "k": k, "method": "sample", "repeats": REPEATS,
        "fraction": FRACTION, "ari": float(chosen["stability"]),
        "silhouette": float(chosen["silhouette"]),
        "stable": clusters.stable,
    }

    return stability


def check_compared(compared: Any) -> list[str]:
    """
    挙げた 2 組を比べた結果の形を確かめる関数

    Parameters
    ----------
    compared: Any
        group.compared

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無いか正しければ空)
    """
    if compared is None:
        return []
    if not isinstance(compared, dict) or not all(
        isinstance(compared.get(key), str) for key in ("first", "second")
    ):
        return ["2 組を比べた結果 (compared) には、組の名前 first と second を文字で"
                "書いてください。"]
    errors = []
    if not isinstance(compared.get("column"), (str, type(None))):
        errors.append("2 組を比べた結果の column は列の名前にしてください。")
    if not all(is_number(compared.get(key)) for key in ("same", "chance")):
        errors.append("2 組を比べた結果の same と chance は数にしてください。")
    if "apart" not in compared or not isinstance(
        compared["apart"], (bool, type(None))
    ):
        errors.append("2 組を比べた結果の apart は true、false、null のどれかに"
                      "してください。")
    for key in ("counts", "units"):
        counts = compared.get(key)
        if counts is not None and not (
            isinstance(counts, list) and len(counts) == 2
            and all(is_whole(count, 0) for count in counts)
        ):
            errors.append(f"2 組を比べた結果の {key} は組ごとの数にしてください。")

    return errors


def check_feature_group(info: dict) -> list[str]:
    """
    公開のモデルの特徴のグループ分けだけが持つ group の欄を確かめる関数

    Parameters
    ----------
    info: dict
        inference.yaml の中身

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    group = info["group"]
    model = info.get("model") if isinstance(info.get("model"), dict) else {}
    errors = [*check_sourced(model), *check_compared(group.get("compared"))]
    if group.get("features") is not None:
        errors.append("公開のモデルの特徴のグループ分けの推論パッケージの group.features は "
                      "null にしてください。")
    if not isinstance(group.get("id"), str):
        errors.append("group.id は列の名前にしてください。")
    for key in ("items", "table"):
        name = group.get(key)
        if name is None and key == "table":
            continue
        if not isinstance(name, str) or not name or Path(name).name != name:
            errors.append(f"group.{key} は推論パッケージの中のファイルの名前にして"
                          "ください。")
    shown = group.get("shown")
    if not isinstance(shown, list) or not all(
        isinstance(key, str) for key in shown
    ) or not set(group.get("columns") or []) <= {*shown, group.get("id")}:
        errors.append("group.shown は group.columns を含む列の名前の並びにして"
                      "ください。")

    # 特徴の取り出し方
    extract = group.get("extract")
    if not isinstance(extract, dict) or set(extract) != {*EXTRACT_KEYS}:
        errors.append(f"group.extract は {'、'.join(EXTRACT_KEYS)} の辞書にして"
                      "ください。")
        return errors
    seconds = extract["seconds"]
    if not all(
        isinstance(extract[key], str) for key in ("kind", "name", "revision")
    ) or extract["kind"] not in FEATURE_UNITS or not (
        is_whole(extract["layer"], 0)
    ) or not (
        seconds is None or (is_number(seconds) and seconds > 0)
    ):
        errors.append("group.extract の種類、モデルの名前、リビジョン、層、読む長さの"
                      "どれかが正しくありません。")

    # 中身の読み方
    reading = group.get("reading")
    if not isinstance(reading, dict) or not isinstance(
        reading.get("options"), dict
    ) or not all(
        isinstance(reading.get(key), (str, type(None)))
        for key in ("loader", "root", "text_column")
    ) or not isinstance(reading.get("columns"), list) or not all(
        isinstance(key, str) for key in reading["columns"]
    ) or (extract["kind"] == "text") != (
        reading.get("text_column") is not None
    ):
        errors.append("group.reading は loader、options、root、text_column、"
                      "columns の辞書にしてください (text_column は文だけ)。")

    return errors


def check_feature_bundle(bundle: Bundle) -> None:
    """
    中心, 特徴, 表のファイルを読み, group の欄と合うかを確かめる関数

    Parameters
    ----------
    bundle: Bundle
        読んだ推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        ファイルを読めない場合と, 大きさか定義が group の欄と違う場合
    """
    group, extract = bundle.info["group"], bundle.info["group"]["extract"]
    nodes = bundle.spec["nodes"]
    params = (nodes.get(FEATURE_NODE) or {}).get("params") or {}
    if set(nodes) != {FEATURE_NODE} or (
        nodes[FEATURE_NODE].get("unit") != FEATURE_UNITS[extract["kind"]]
    ) or (params.get("model_name"), params.get("layer")) != (
        extract["name"], extract["layer"]
    ):
        raise ValueError(
            "モデルの定義が、group.extract の特徴の取り出し方と違います。"
        )

    # 割り当てに使う中心と, 使い回す特徴
    clusters = read_points(inside(bundle.path, group["centers"]))
    items = read_features(inside(bundle.path, group["items"]))
    if clusters.centers.shape != (group["k"], group["width"]) or (
        items.values.shape != (group["rows"], group["width"])
    ) or {len(items.reasons), len(items.marks)} != {group["rows"]}:
        raise ValueError(
            "グループの中心か学習の件の特徴の大きさが、group の欄と違います。"
        )
    table = None
    if group["table"] is not None:
        table = read_table(inside(bundle.path, group["table"]))
        if len(table) != group["rows"] or (
            not {*group["shown"]} <= {*table.columns}
        ):
            raise ValueError(
                f"{group['table']} の行の数か列が、group の欄と違います。"
            )
    bundle.cache.update(group_points=clusters, group_items=items,
                        group_table=table)

    # 新しい件を, 学習のときと同じ読み込みで読むための設定
    reading = group["reading"]
    bundle.dataset.info.update(
        kind=extract["kind"], text_column=reading["text_column"],
        source={"loader": reading["loader"], "options": reading["options"]}
    )


def read_points(path: Path) -> Clusters:
    """
    グループの中心と, 特徴をそろえる値を読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    clusters: Clusters
        新しい件を割り当てられるグループ (学習の件の番号は持たない)

    Raises
    ----------
    ValueError
        ファイルが無い場合と, 形が違う場合
    """
    try:
        with np.load(path, allow_pickle=False) as found:
            centers, mean, scale = (
                found[key] for key in ("centers", "mean", "scale")
            )
    except Exception as error:
        raise ValueError(
            f"グループの中心のファイル {path.name} が無いか、読めません。"
        ) from error
    if centers.ndim != 2 or {mean.shape, scale.shape} != {
        centers.shape[1:]
    } or not all(np.isfinite(part).all() for part in (centers, mean, scale)):
        raise ValueError(f"{path.name} のグループの中心の形が正しくありません。")
    clusters = Clusters(centers, mean, scale, np.zeros(0), np.zeros(0), [])

    return clusters


def read_table(path: Path) -> pd.DataFrame:
    """
    件ごとの情報の表のファイルを読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    table: pd.DataFrame
        表

    Raises
    ----------
    ValueError
        ファイルが無い場合と, 形が違う場合
    """
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        table = pd.DataFrame(found["data"], columns=found["columns"],
                             dtype=object)
    except Exception as error:
        raise ValueError(
            f"件ごとの情報の表 {path.name} が無いか、読めません。"
        ) from error

    return table


def assign_items(
    bundle: Bundle, source: Any, options: Optional[dict], batch_size: int,
    device: str
) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
    """
    画像, 音声, 文を読み, 特徴の最も近いグループに割り当てる関数

    Parameters
    ----------
    bundle: Bundle
        公開のモデルの特徴のグループ分けの推論パッケージ
    source: Any
        ファイルかディレクトリ, 読んだ Data, 文の列を持つ表
    options: Optional[dict]
        読み込みの設定 (学習のときの設定に上書きする)
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    assigned: tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]
        読み込みの表に件ごとの情報を足した表, 割り当てない理由, グループの番号,
        距離

    Raises
    ----------
    ValueError
        読めない場合と, 種類が違う場合
    """
    data = read_contents(bundle, source, options)
    items = ItemSource(data, bundle.info["group"]["extract"]["seconds"])
    marks = [
        known_mark(items, index, bundle.info["group"]["reading"]["root"])
        for index in range(len(data.frame))
    ]
    values, reasons = gathered_values(bundle, items, marks, batch_size,
                                      device)
    labels, distance = bundle.cache["group_points"].assign(values)
    frame = with_table(bundle, named_frame(bundle, data), marks)
    assigned = (frame, reasons, labels, distance)

    return assigned


def read_contents(
    bundle: Bundle, source: Any, options: Optional[dict]
) -> Data:
    """
    推論するデータを, 学習のときと同じ読み込みで読む関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    source: Any
        ファイルかディレクトリ, 読んだ Data, 文の列を持つ表
    options: Optional[dict]
        読み込みの設定

    Returns
    ----------
    data: Data
        読んだデータ

    Raises
    ----------
    ValueError
        読めない場合と, 種類が違う場合
    """
    from ml_inference.predict import read_source

    # グループ分けでなく, データの種類の推論パッケージに見せた写し (読み方が bundle.kind
    # で分かれるため)
    reader = replace(
        bundle, info={**bundle.info, "group": None, "dataset": "."}, cache={}
    )
    data = read_source(reader, source, options)
    wanted = KIND_WORDS[bundle.info["group"]["extract"]["kind"]]
    if data.kind != reader.kind:
        raise ValueError(
            f"この推論パッケージが使うのは{wanted}です。{wanted}のファイルかフォルダを"
            "渡してください。"
        )
    if not len(data.frame):
        raise ValueError(f"渡したデータに{wanted}がありません。")

    return data


def named_frame(bundle: Bundle, data: Data) -> pd.DataFrame:
    """
    文の列の名前を学習のときにそろえた, 読み込みの表を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    frame: pd.DataFrame
        予測の列と同じ名前の列は「(入力)」付きの表
    """
    frame = data.frame.reset_index(drop=True)
    wanted = bundle.info["group"]["reading"]["text_column"]
    given = data.roles.get("text")
    if wanted is not None and given != wanted:
        # 文のフォルダで学習し, 列の名前の違う表を渡した場合など
        kept = [key for key in frame.columns if key != wanted]
        frame = frame[kept].rename(columns={given: wanted})
    frame = apart_names(frame)

    return frame


def known_mark(
    source: ItemSource, index: int, root: Optional[str]
) -> Optional[str]:
    """
    学習に使った件と同じかを見分ける印を返す関数

    ファイルの印は場所, 大きさ, 更新の時刻から作る. 別のフォルダには, 名前も大きさも
    時刻も同じ別のファイルがありうるので, 学習のフォルダの中だけで比べる

    Parameters
    ----------
    source: ItemSource
        読んだデータ
    index: int
        件の位置
    root: Optional[str]
        学習で読んだフォルダ

    Returns
    ----------
    mark: Optional[str]
        印 (学習のフォルダの外のファイルは None)
    """
    if source.data.kind == "text":
        mark = source.mark(index)
        return mark
    given = source.data.source
    place = given.get("root") or given.get("path")
    if root is None or place is None:
        return None
    folder = os.path.realpath(place)
    if folder == root:
        mark = source.mark(index)
        return mark
    full = Path(folder) / source.place(index)
    if not full.is_relative_to(root):
        return None
    mark = digest_of([str(full.relative_to(root)), *file_stamp(full)])

    return mark


def gathered_values(
    bundle: Bundle, source: ItemSource, marks: Sequence[Optional[str]],
    batch_size: int, device: str
) -> tuple[np.ndarray, list[str]]:
    """
    学習に使った件は保存した特徴を使い, 残りの件だけを計算する関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    source: ItemSource
        読んだデータ
    marks: Sequence[Optional[str]]
        件ごとの印
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    found: tuple[np.ndarray, list[str]]
        (件数, 特徴) の値 (読めない件は NaN) と, 件ごとの読めない理由
    """
    kept: ItemFeatures = bundle.cache["group_items"]
    rows = {mark: row for row, mark in enumerate(kept.marks)}
    values = np.full((len(marks), kept.values.shape[1]), np.nan, np.float32)
    reasons = [""] * len(marks)
    waiting: dict[Any, list[int]] = defaultdict(list)
    for index, mark in enumerate(marks):
        row = rows.get(mark)
        if row is not None and not kept.reasons[row]:
            values[index] = kept.values[row]
            continue

        # 学習で読めなかった件と文は, 読めるかを先に見る. 読めない件だけなら, 大きな
        # モデルを読まずに済むため
        if row is not None or source.data.kind == "text":
            try:
                source.load(index)
            except Exception as error:
                reasons[index] = unread_reason(error)
                continue
        waiting[index if mark is None else mark].append(index)
    if not waiting:
        return values, reasons

    # 同じ件は 1 度だけの計算
    public, model = public_of(bundle)
    fresh, told = passed_values(
        public, model, source, [spots[0] for spots in waiting.values()],
        bundle.info["group"]["extract"]["layer"], kept.values.shape[1],
        batch_size, device
    )
    for spots, value, reason in zip(waiting.values(), fresh, told):
        for index in spots:
            values[index], reasons[index] = value, reason

    return values, reasons


def public_of(bundle: Bundle) -> tuple[PublicModel, Any]:
    """
    推論パッケージの公開のモデルを, 中身の前処理と一緒に返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    found: tuple[PublicModel, Any]
        前処理をする公開のモデルと, 重みの hash を確かめたモデル
    """
    if "public_model" not in bundle.cache:
        extract = bundle.info["group"]["extract"]
        bundle.cache["public_model"] = PublicModel(
            extract["name"], extract["kind"],
            extract["commit"] or extract["revision"]
        )
    public, model = bundle.cache["public_model"], bundle.model()
    public.fit_length(model.nodes[FEATURE_NODE])
    found = (public, model)

    return found


def passed_values(
    public: PublicModel, model: Any, source: ItemSource,
    places: Sequence[int], layer: int, width: int, batch_size: int,
    device: str
) -> tuple[np.ndarray, list[str]]:
    """
    件をモデルに通し, 1 つの層の特徴を集める関数

    Parameters
    ----------
    public: PublicModel
        前処理をする公開のモデル
    model: Any
        組み立てたモデル
    source: ItemSource
        読んだデータ
    places: Sequence[int]
        通す件の位置
    layer: int
        層の番号
    width: int
        特徴の数
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    found: tuple[np.ndarray, list[str]]
        (件数, 特徴) の値 (読めない件は NaN) と, 件ごとの読めない理由
    """
    module = model.nodes[FEATURE_NODE]
    try:
        passed = passed_layers(
            public, [module.to(device)], source.load, places, layer,
            batch_size, device
        )
    finally:
        # 次の推論まで GPU のメモリを使い続けないため
        module.to("cpu")
    fine = [spot for spot, reason in enumerate(passed.reasons) if not reason]
    values = np.full((len(places), width), np.nan, np.float32)
    if fine:
        values[fine] = next(iter(passed.trained.values()))[fine]
    found = (values, passed.reasons)

    return found


def with_table(
    bundle: Bundle, frame: pd.DataFrame, marks: Sequence[Optional[str]]
) -> pd.DataFrame:
    """
    読み込みの表に, 学習に使った件の情報の列を足す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    frame: pd.DataFrame
        named_frame の表
    marks: Sequence[Optional[str]]
        件ごとの印

    Returns
    ----------
    result: pd.DataFrame
        列を足した表 (学習に無い件は欠け). 読み込みの表にある同じ名前の列は, 値も同じ
        なら読み込みの表から取り, 別の情報なら「(入力)」を付けて残す
    """
    table = bundle.cache["group_table"]
    if table is None:
        return frame

    # 印ごとの, 学習の件の位置 (読めない文の印は位置だけで決まり, 別の文と同じになる
    # ので除く)
    items: ItemFeatures = bundle.cache["group_items"]
    written = bundle.info["group"]["extract"]["kind"] == "text"
    places: dict[str, list[int]] = defaultdict(list)
    for row, (mark, reason) in enumerate(zip(items.marks, items.reasons)):
        if not (written and reason):
            places[mark].append(row)

    # 同じ中身の件が学習に 2 つ以上あれば, 並んだ順
    seen: Counter = Counter()
    rows = []
    for mark in marks:
        found = places.get(mark, [-1])
        rows.append(found[min(seen[mark], len(found) - 1)])
        seen[mark] += 1
    group = bundle.info["group"]
    read = {group["id"], *group["reading"]["columns"]}
    frame = frame.rename(columns={
        key: f"{key} (入力)" for key in table
        if key in frame.columns and key not in read
    })
    added = table[[key for key in table if key not in frame.columns]]
    result = pd.concat(
        [frame, added.reindex(rows).reset_index(drop=True)], axis=1
    )

    return result


def shown_columns(bundle: Bundle, prediction: pd.DataFrame) -> list[str]:
    """
    代表の件に付ける列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    prediction: pd.DataFrame
        予測の表

    Returns
    ----------
    names: list[str]
        ファイルの場所か文の列と, 件ごとの情報の列 (文のフォルダなら場所の列も)
    """
    group = bundle.info["group"]
    names = [group["id"]]
    if group["extract"]["kind"] == "text" and (
        FILE_COLUMN in prediction.columns
    ):
        names.append(FILE_COLUMN)
    names += [key for key in group["shown"] if key not in names]

    return names


def feature_summary(bundle: Bundle, done: pd.DataFrame) -> list[dict]:
    """
    割り当てた件の, グループごとの要約を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    done: pd.DataFrame
        予測の表の, 割り当てた件

    Returns
    ----------
    rows: list[dict]
        学習の要約と同じ列の行
    """
    group, added = bundle.info["group"], frame_columns(bundle)
    frame = pd.DataFrame({
        key: frame_column(done, key, added) for key in group["columns"]
    }, index=done.index).reset_index(drop=True)
    numeric = [
        key for key in group["columns"] if is_number(group["summary"][-1][key])
    ]
    labels = done["group"].astype(int).to_numpy()
    rows = summary_rows(frame, labels, group["k"], numeric)

    return rows


def feature_sentences(group: dict) -> list[str]:
    """
    分け直したときの一致と, 挙げた 2 組を比べた結果を述べる文を返す関数

    Parameters
    ----------
    group: dict
        group の欄

    Returns
    ----------
    sentences: list[str]
        文の並び
    """
    stability = group["stability"]
    sentences = [
        "学習のグループの安定性 "
        f"({STABILITY_NAMES[stability['method']]}、{stability['repeats']} 回): "
        f"調整ランド指数 (ARI) の平均 {stability['ari']:.3f}、シルエット係数 "
        f"{stability['silhouette']:.3f}。"
    ]
    if not stability["stable"]:
        sentences.append(
            "はっきりした境目は無く、分け直すと分かれ方が変わることがあります。"
        )
    if group["compared"] is not None:
        sentences.append(compared_sentence(group["compared"]))

    return sentences


def compared_sentence(compared: dict) -> str:
    """
    挙げた 2 組が離れているかを述べる文を返す関数

    Parameters
    ----------
    compared: dict
        group.compared

    Returns
    ----------
    sentence: str
        離れている, いるとは言えない, 決められないのどれかの文
    """
    column = compared.get("column")
    sides = f"「{compared['first']}」の件と「{compared['second']}」の件は"
    sides = f"{column} が{sides}" if column else sides
    same = f"近い件の {compared['same'] * 100:.0f} %"
    chance = f"組を混ぜたときは {compared['chance'] * 100:.0f} %"
    if compared["apart"] is None:
        counts, units = compared.get("counts"), compared.get("units")
        few = "件数が少なく" if units is None or units == counts else (
            "一緒に作られた物 (アルバムなど) が "
            f"{units[0]} 個と {units[1]} 個しかなく"
        )
        sentence = (f"{sides}、{same} が同じ組でしたが、{few}、離れているかは"
                    "決められません。")
        return sentence
    told = "離れています" if compared["apart"] else "離れているとは言えません"
    sentence = f"{sides}{told} ({same} が同じ組で、{chance})。"

    return sentence
