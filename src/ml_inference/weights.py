import copy
import hashlib
from typing import Any, Optional

import ml_modelcontrol
import torch
from ml_modelcontrol import LICENSE_STATUS_NAMES, get_unit

from ml_inference.sentences import inner
from ml_inference.units import SUBGRAPH_PREFIX, is_formula

# 学習済みの重みの置き方 (推論パッケージの重み, 出どころ)
PLACES = ("bundle", "source")

# 記録に写す pretrained_info の項目
INFO_KEYS = (
    "unit", "model", "hub_id", "revision", "pinned_revision", "license",
    "status", "unknown_reason", "basis", "redistributable", "source", "url",
    "attribution", "credit"
)

# 組み立てるときに計算で作る値の名前. 出どころの重みではなく, PyTorch などのバージョ
# ンで最後の桁が変わる値
MADE_VALUES = {"hf.ImageFeatures": ("color", "base", "pooled")}

# 記録の値と, 読む側で計算した値の差の上限. 最後の桁の違いは通し, 書き換えた値は断る
# ための境
MADE_MARGIN = 1e-4

# 分からない理由 (unknown_reason) の文を出せない場合の, 確認の手順
UNKNOWN_STEPS = "配布元のページでライセンスを確認する。"


def reason_texts() -> tuple[dict[str, str], dict[str, str]]:
    """
    入っている ML-ModelControl の, 分からない理由の文と確認の手順の表を返す
    関数

    表は使うときに読む (表を持たない古い ML-ModelControl でも読み込めるように)

    Parameters
    ----------
    None

    Returns
    ----------
    names: dict[str, str]
        unknown_reason ごとの理由の文 (UNKNOWN_REASON_NAMES. 無ければ空)
    steps: dict[str, str]
        unknown_reason ごとの確認の手順 (UNKNOWN_REASON_STEPS. 無ければ空)
    """
    # 2 つの表がそろっていなければ, どちらも使わない
    names = getattr(ml_modelcontrol, "UNKNOWN_REASON_NAMES", None)
    steps = getattr(ml_modelcontrol, "UNKNOWN_REASON_STEPS", None)
    if not isinstance(names, dict) or not isinstance(steps, dict):
        return {}, {}

    return names, steps


def node_keys(state: dict, node: str) -> list[str]:
    """
    重みのうち, 定義のノードのキーを返す関数

    Parameters
    ----------
    state: dict
        state_dict
    node: str
        ノードの名前 (部分モデルの中は <外のノード>.<中のノード>, 式は
        <モデル>.<ノード>)

    Returns
    ----------
    keys: list[str]
        ノードの重みのキー (並べた順)
    """
    prefix = node_prefix(state, node)
    keys = sorted(k for k in state if k.startswith(prefix))

    return keys


def node_prefix(state: dict, node: str) -> str:
    """
    ML-ModelControl でのノードの重みのキーの先頭を返す関数

    Parameters
    ----------
    state: dict
        state_dict
    node: str
        ノードの名前 (node_keys と同じ書き方)

    Returns
    ----------
    prefix: str
        キーの先頭
    """
    parts = node.split(".")
    head = f"models.{parts.pop(0)}." if any(
        key.startswith("models.") for key in state
    ) else ""
    prefix = f"{head}nodes." + ".nodes.".join(parts) + "."

    return prefix


def made_values(state: dict, node: str, unit: Any) -> dict[str, Any]:
    """
    出どころから読むノードの記録に残す, 計算で作った値を返す関数

    読む側の環境で計算し直すと最後の桁が変わり, 出どころの重みが同じでも hash が合わ
    なくなるので, 作ったときの値を記録に残す

    Parameters
    ----------
    state: dict
        state_dict
    node: str
        ノードの名前
    unit: Any
        ノードの部品の名前

    Returns
    ----------
    values: dict[str, Any]
        値の名前ごとの, 数の並び (計算で作る値の無い部品は空)
    """
    prefix = node_prefix(state, node)
    values = {name: state[f"{prefix}{name}"].tolist()
              for name in MADE_VALUES.get(str(unit), ())
              if f"{prefix}{name}" in state}

    return values


def restore_made(state: dict, record: dict) -> None:
    """
    記録に残した, 計算で作った値を, 組み立てたモデルに入れる関数

    Parameters
    ----------
    state: dict
        組み立てたモデルの state_dict (中身を書き換えるとモデルの値も変わる)
    record: dict
        ノードの記録 (made が無ければ何もしない)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        記録の値の名前か形が部品と合わない場合と, 計算し直した値から離れている場合
    """
    node, made = str(record["node"]), record.get("made") or {}
    prefix = node_prefix(state, node)
    for name, value in made.items():
        kept = state.get(f"{prefix}{name}")
        try:
            found = None if kept is None else torch.tensor(
                value, dtype=kept.dtype
            )
        except (TypeError, ValueError, RuntimeError):
            found = None
        if found is None or found.shape != kept.shape or (
            name not in MADE_VALUES.get(str(record.get("unit")), ())
        ) or not torch.allclose(
            found.double(), kept.double(), rtol=0, atol=MADE_MARGIN
        ):
            raise ValueError(
                f"推論パッケージの model.pretrained の {node} に書いた {name} の値が、"
                "部品と合いません。推論パッケージを作り直してください。"
            )
        kept.copy_(found)


def state_hash(state: dict, keys: list[str]) -> str:
    """
    重みの一部の hash を求める関数

    Parameters
    ----------
    state: dict
        state_dict
    keys: list[str]
        hash に含めるキー

    Returns
    ----------
    digest: str
        キーの名前, 型, 形, 中身からの sha256
    """
    # キーの順に, 名前, 型, 形, 中身のバイト
    hasher = hashlib.sha256()
    for key in sorted(keys):
        tensor = state[key].detach().cpu().contiguous()
        hasher.update(key.encode("utf-8"))
        hasher.update(str(tensor.dtype).encode("utf-8"))
        hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
        flat = tensor.reshape(-1)
        hasher.update(flat.view(torch.uint8).numpy().tobytes()
                      if flat.numel() else b"")
    digest = hasher.hexdigest()

    return digest


def node_items(spec: dict) -> dict[str, tuple[dict, bool]]:
    """
    定義の一番上と, 本体から辿れる部分モデルの中の全てのノードを返す関数

    Parameters
    ----------
    spec: dict
        モデルの定義

    Returns
    ----------
    items: dict[str, tuple[dict, bool]]
        ノードの名前ごとの, ノードの定義と外部の重み (weights) を重ねるか.
        名前は部分モデルの中が <外のノード>.<中のノード>, 式が
        <モデル>.<ノード>. 外のノードが weights を持つ場合も重ねるとする
    """
    if is_formula(spec):
        items = {
            f"{name}.{node}": found
            for name, model in (spec.get("models") or {}).items()
            for node, found in node_items(model["spec"]).items()
        }
        return items

    # 本体から sub.<名前> の参照を順に辿る (循環は辿らない)
    subgraphs = spec.get("subgraphs")
    subgraphs = subgraphs if isinstance(subgraphs, dict) else {}
    items = {}
    pending = [(spec, "", frozenset(), False)]
    while pending:
        graph, prefix, outer, layered = pending.pop(0)
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        for node, item in (nodes if isinstance(nodes, dict) else {}).items():
            if not isinstance(item, dict):
                continue
            path = f"{prefix}{node}"
            stacked = layered or bool(item.get("weights"))
            items[path] = (item, stacked)
            unit = item.get("unit")
            if not isinstance(unit, str) or not unit.startswith(
                SUBGRAPH_PREFIX
            ):
                continue
            name = unit[len(SUBGRAPH_PREFIX):]
            if name in subgraphs and name not in outer:
                pending.append(
                    (subgraphs[name], f"{path}.", outer | {name}, stacked)
                )

    return items


def layers_weights(spec: dict, node: str) -> bool:
    """
    定義のノードが外部の重み (weights) を重ねるかを返す関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    node: str
        ノードの名前

    Returns
    ----------
    layered: bool
        ノードか外のノードが weights を持つか (重ねると出どころから読み直した
        重みと違う)
    """
    # 外のノードも含めた weights の有無
    found = node_items(spec).get(node)
    layered = found is not None and found[1]

    return layered


def lookup_pretrained(
    spec: dict, given: Optional[dict]
) -> tuple[dict, list[str]]:
    """
    学習済みの重みのライセンスの情報を集める関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    given: Optional[dict]
        ノードの名前ごとの pretrained_info の形の情報 (None なら
        ML-ModelControl の pretrained_info で読む)

    Returns
    ----------
    infos: dict
        学習済みの重みを読むノードごとの情報
    notes: list[str]
        読めなかったことの注意

    Raises
    ----------
    ValueError
        渡した情報のノードが定義に無い場合と, 同じ部分モデルの同じノードに
        違う情報を渡した場合
    """
    # 渡した情報 (画面が読んだもの, テスト) はそのまま
    nodes = node_items(spec)
    if given is not None:
        unknown = [str(n) for n in given if n not in nodes]
        broken = [
            str(n) for n, info in given.items()
            if info is not None and not isinstance(info, dict)
        ]
        if broken:
            raise ValueError(
                f"pretrained の {'、'.join(broken)} の情報が辞書ではありません。"
            )
        if unknown:
            raise ValueError(
                f"pretrained の {'、'.join(unknown)} はモデルの定義のノードに"
                "ありません。"
            )
        check_shared(nodes, given)
        infos = {
            str(node): dict(given[node]) for node in nodes
            if given.get(node) is not None
        }
        notes: list[str] = []
        return infos, notes

    # 入っている ML-ModelControl での読み込み (古いものには関数が無い)
    try:
        from ml_modelcontrol import pretrained_info
    except ImportError:
        notes = [
            "入っている ML-ModelControl は学習済みの重みのライセンスを"
            "読めない (pretrained_info が無い) ので、重みは全て推論パッケージに"
            "コピーしました。"
        ]
        infos = {}
        return infos, notes
    infos = {}
    for node, (item, _) in nodes.items():
        unit = item.get("unit")
        if not unit or str(unit).startswith(SUBGRAPH_PREFIX):
            continue
        try:
            info = pretrained_info(unit, dict(item.get("params") or {}))
        except Exception as error:
            info = {
                "unit": unit, "status": "unknown", "redistributable": False,
                "source": f"読めなかった ({type(error).__name__}: {inner(error)})",
                "unknown_reason": "not_read",
            }
        if info is not None:
            infos[node] = info
    notes = []

    return infos, notes


def external_info(weights: dict, fetch: bool) -> Optional[dict]:
    """
    ノードの weights で重ねる外部の重みについて, ライセンスの情報を返す関数

    ML-ModelControl の weights_report の license を作る関数をそのまま呼ぶ
    (分類をこのライブラリで作り直さないため). 重みのファイルは読まない

    Parameters
    ----------
    weights: dict
        ノードの weights の定義
    fetch: bool
        キャッシュが無い場合にネットワークを使うか

    Returns
    ----------
    info: Optional[dict]
        pretrained_info の形の情報 (学習済みの重みを読まない部品なら None.
        読めなかったものは status が unknown, unknown_reason が not_read)
    """
    # path は使う人の書いたライセンス, hub は配布元, unit は pretrained_info.
    # 古い ML-ModelControl とエラーは読めなかったもの
    unit = weights.get("unit")
    try:
        if "path" in weights:
            from ml_modelcontrol import file_weights_info
            license_text = weights.get("license")
            info: Optional[dict] = file_weights_info(
                str(weights["path"]),
                None if license_text is None else str(license_text)
            )
        elif "hub" in weights:
            from ml_modelcontrol import hub_weights_info
            info = hub_weights_info(
                str(weights["hub"]), str(weights.get("revision") or "main"),
                fetch, str(weights.get("file"))
            )
        else:
            from ml_modelcontrol import pretrained_info
            info = pretrained_info(
                str(unit), dict(weights.get("params") or {}), fetch=fetch
            )
    except Exception as error:
        info = {
            "unit": unit, "model": weights.get("path") or weights.get("hub"),
            "hub_id": weights.get("hub"), "status": "unknown",
            "redistributable": False,
            "source": f"読めなかった ({type(error).__name__}: {inner(error)})",
            "unknown_reason": "not_read",
        }

    return info


def external_records(spec: dict, fetch: bool) -> list[dict]:
    """
    ノードの weights で重ねた外部の重みについて, ライセンスの記録を作る関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    fetch: bool
        キャッシュが無い場合にネットワークを使うか

    Returns
    ----------
    records: list[dict]
        weights を持つノードごとの記録. node, kind (path, hub, unit) と
        INFO_KEYS の項目
    """
    # weights を自分で持つノードだけが対象 (中のノードは外の記録に含まれる)
    records = []
    for node, (item, _) in node_items(spec).items():
        weights = item.get("weights")
        if not isinstance(weights, dict):
            continue
        kind = next(
            (key for key in ("path", "hub", "unit") if key in weights), None
        )
        if kind is None:
            continue
        info = external_info(weights, fetch)
        if info is None:
            continue
        record: dict[str, Any] = {"node": node, "kind": kind}
        record.update({key: info.get(key) for key in INFO_KEYS})
        record["redistributable"] = bool(info.get("redistributable"))
        records.append(record)

    return records


def check_shared(nodes: dict, given: dict) -> None:
    """
    同じ部分モデルの同じノードに渡した情報がそろうかを確かめる関数

    リビジョンの固定は部分モデルの定義を書き換え, その部分モデルを使う全ての
    ノードに当たるため

    Parameters
    ----------
    nodes: dict
        node_items の返すノードの名前ごとの定義と重ねるか
    given: dict
        ノードの名前ごとの渡した情報

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        同じ定義のノードに違う情報を渡した場合
    """
    # 同じ定義 (部分モデルの中の同じノード) ごとの渡した情報
    seen: dict[int, tuple[str, Any]] = {}
    for node, (item, _) in nodes.items():
        if node not in given:
            continue
        first = seen.setdefault(id(item), (node, given[node]))
        if first[1] != given[node]:
            raise ValueError(
                f"pretrained の {first[0]} と {node} は同じ部分モデルの同じ"
                "ノードですが、違う情報が渡されました。部分モデルの定義は"
                "使うノードで共有する (リビジョンの固定も全てに当たる) ので、同じ"
                "情報を渡してください。"
            )


def unchecked_notes(
    spec: dict, noted: set[str], looked: Optional[set[str]]
) -> list[str]:
    """
    ライセンスを確かめずに推論パッケージに写す学習済みの重みの注意を返す関数

    hub か unit から読んだ外部の重みと, 情報を渡さなかった部分モデルの中の
    学習済みの部品は, 置き方を決めずに推論パッケージへ写るため

    Parameters
    ----------
    spec: dict
        モデルの定義
    noted: set[str]
        置き方の注意で既に書いたノードの名前 (外部の重みの注意から除く)
    looked: Optional[set[str]]
        情報を渡したノードの名前 (None なら全て読んだ)

    Returns
    ----------
    notes: list[str]
        注意の文 (部分モデルの中と外部の重みで 1 文ずつ)
    """
    # 本体と, 本体から辿れる部分モデルのノード
    nested = []
    external = []
    for node, (item, _) in node_items(spec).items():
        weights = item.get("weights")
        if isinstance(weights, dict) and (
            "hub" in weights or "unit" in weights
        ) and node not in noted:
            external.append(node)
        if looked is not None and "." in node and node not in looked and (
            inner_pretrained(item)
        ):
            nested.append(node)

    # 確かめていない重みのノードを挙げた注意
    notes = []
    if nested:
        notes.append(
            f"部分モデルの中のノード {'、'.join(nested)} の学習済みの重みは"
            "情報を渡されなかったので、ライセンスを確認せずに推論パッケージの重みに"
            "含めました。元の重みのライセンスを確認してから推論パッケージを渡して"
            "ください。"
        )
    if external:
        notes.append(
            f"ノード {'、'.join(external)} が weights の hub か unit から"
            "読んだ外部の重みはライセンスを確認せずに推論パッケージの重みに含めました。"
            "元の重みのライセンスを確認してから推論パッケージを渡してください。"
        )

    return notes


def inner_pretrained(item: dict) -> bool:
    """
    部分モデルの中のノードが学習済みの重みを読む部品かを返す関数

    Parameters
    ----------
    item: dict
        ノードの定義

    Returns
    ----------
    loads: bool
        pretrained_info が None でない場合と, 読めなかった場合は True
        (pretrained_info の無い ML-ModelControl と, 部分モデルの部品は False)
    """
    # ネットワークを使わずに, 重みを読む部品かだけを見る
    unit = item.get("unit")
    if not unit or str(unit).startswith(SUBGRAPH_PREFIX):
        return False
    try:
        from ml_modelcontrol import pretrained_info
    except ImportError:
        return False
    try:
        info = pretrained_info(
            unit, dict(item.get("params") or {}), fetch=False
        )
    except Exception:
        return True
    loads = info is not None

    return loads


def pin_spec(spec: dict, infos: dict) -> dict:
    """
    写せない重みのリビジョンを固定した定義を返す関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    infos: dict
        ノードごとの重みのライセンスの情報

    Returns
    ----------
    pinned: dict
        写せない重みのリビジョンを pinned_revision に替えた定義 (元の定義は
        変えない)
    """
    # 写せない重みで, リビジョンが分かり, 部品が revision を受け取るものだけ
    pinned = copy.deepcopy(spec)
    items = node_items(pinned)
    for node, info in infos.items():
        revision = info.get("pinned_revision")
        item = items[node][0]
        if info.get("redistributable") or not revision:
            continue
        try:
            names = [param.name for param in get_unit(item["unit"]).params]
        except KeyError:
            continue
        if "revision" in names:
            item.setdefault("params", {})
            item["params"] = {**(item["params"] or {}),
                              "revision": str(revision)}

    return pinned


def placement_notes(
    node: str, info: dict, place: str, copy_weights: bool, unchanged: bool,
    readable: bool, layered: bool
) -> list[str]:
    """
    学習済みの重みの置き方の理由の注意を返す関数

    Parameters
    ----------
    node: str
        ノードの名前
    info: dict
        重みのライセンスの情報
    place: str
        置き方 (bundle か source)
    copy_weights: bool
        重みを推論パッケージに写すか
    unchanged: bool
        学習で変わっていないか
    readable: bool
        ライセンスとバージョンの識別子を読めたか
    layered: bool
        外部の重み (weights) を重ねるか

    Returns
    ----------
    notes: list[str]
        注意の文 (再配布できる重みは空)
    """
    # 除いたノードは出どころ, 残したノードは残した理由
    notes: list[str] = []
    if info.get("redistributable") or not copy_weights:
        return notes
    status = info.get("status")
    name = info.get("hub_id") or info.get("model") or info.get("unit")
    if place == "source":
        notes.append(
            f"ノード {node} の学習済みの重み ({status}、"
            f"{info.get('license')}) は再配布できないので推論パッケージにコピーせず、"
            f"出どころ {name} のリビジョン {info.get('pinned_revision')} から読み"
            "ます (読んだ重みは hash で確認します)。"
        )
    elif layered:
        notes.append(
            f"ノード {node} の学習済みの重み ({status}) は再配布できるか"
            "分からないか、できませんが、定義で外部の重み (weights) を"
            "重ねたので出どころの重みと違い、推論パッケージの重みに含めました。元の"
            "重みのライセンスを確認してから推論パッケージを渡してください。"
        )
    elif not readable:
        notes.append(
            f"ノード {node} の学習済みの重みはライセンスかリビジョンを読めなかった"
            f"ので ({info.get('source')}) 出どころから読み込み直せるか分からず、"
            "推論パッケージの重みに含めました。元の重みのライセンスを確認してから推論パッケージ"
            "を渡してください。"
        )
    elif not unchanged:
        notes.append(
            f"ノード {node} の学習済みの重み ({status}) は再配布できるか"
            "分からないか、できませんが、学習で変わったので推論パッケージの重みに"
            "含めました。元の重みのライセンスを確認してから推論パッケージを渡して"
            "ください。"
        )

    return notes


def place_weights(
    infos: dict, state: dict, fresh: dict, copy_weights: bool, spec: dict
) -> tuple[list[dict], dict, list[str]]:
    """
    学習済みの重みを写すか出どころから読むかを決める関数

    Parameters
    ----------
    infos: dict
        ノードごとの重みのライセンスの情報
    state: dict
        渡した重み (学習した state_dict)
    fresh: dict
        定義から組み立てた直後の state_dict (出どころの重み)
    copy_weights: bool
        重みを推論パッケージに写すか
    spec: dict
        モデルの定義 (外部の重みを重ねるノードは出どころから読まない)

    Returns
    ----------
    records: list[dict]
        ノードごとの記録 (inference.yaml の model.pretrained)
    kept: dict
        推論パッケージに写す重み
    notes: list[str]
        注意の文
    """
    # 写せないもので, 学習で変わっていないノードだけの除外
    records = []
    kept = dict(state)
    notes = []
    for node, info in infos.items():
        keys = node_keys(state, node)
        unchanged = bool(keys) and keys == node_keys(fresh, node) and all(
            state[k].shape == fresh[k].shape and torch.equal(
                state[k].detach().cpu(), fresh[k].detach().cpu()
            ) for k in keys
        )
        redistributable = bool(info.get("redistributable"))
        readable = info.get("license") is not None and bool(
            info.get("pinned_revision")
        )
        layered = layers_weights(spec, node)
        place = "source" if (
            copy_weights and not redistributable and unchanged and readable
            and not layered
        ) else "bundle"
        if place == "source":
            for key in keys:
                kept.pop(key)
        notes.extend(placement_notes(node, info, place, copy_weights,
                                     unchanged, readable, layered))
        record: dict[str, Any] = {"node": node}
        record.update({k: info.get(k) for k in INFO_KEYS})
        record["redistributable"] = redistributable
        record["place"] = place
        record["sha256"] = state_hash(state, keys)
        record["keys"] = len(keys)
        made = made_values(state, node, info.get("unit"))
        if place == "source" and made:
            record["made"] = made
        records.append(record)

    return records, kept, notes


def license_notes(info: dict) -> list[str]:
    """
    配布元から読む重みのライセンスについて, 使う前の注意を返す関数

    Parameters
    ----------
    info: dict
        pretrained_info の形の情報

    Returns
    ----------
    notes: list[str]
        注意の文 (商用で使えて申請の要らない重みは空)
    """
    notes = []
    if info.get("status") != "commercial":
        notes.append(
            f"重みのライセンスは {info.get('license') or '分からない'} "
            f"({info.get('status') or 'unknown'}) です。商用で使う前に配布"
            "元で確認してください。"
        )
    if info.get("gated"):
        notes.append("重みは申請制です。使う人ごとに配布元で申請してください。")

    return notes


def license_entry(
    record: dict, node: Optional[str], name: str, trained: bool
) -> dict:
    """
    重みのライセンスの記録 1 つを, 画面に出す形にする関数

    Parameters
    ----------
    record: dict
        pretrained_info の形の記録 (ready.license か model.pretrained の 1 つ)
    node: Optional[str]
        ノードの名前 (学習済みのモデルの推論パッケージは None)
    name: str
        重みの名前
    trained: bool
        この重みを元に学習したか

    Returns
    ----------
    entry: dict
        node, name, trained, license, status, unknown_reason, reason,
        steps, basis, url, source, attribution, credit
    """
    # 理由の文と手順は ML-ModelControl の表から読み, 表に無い unknown_reason
    # は配布元で確認する手順だけ
    names, texts = reason_texts()
    status = record.get("status")
    if status not in LICENSE_STATUS_NAMES:
        status = "unknown"
    reason = record.get("unknown_reason") if status == "unknown" else None
    if reason not in names or reason not in texts:
        reason = None
    if reason is not None:
        steps: Optional[str] = texts[reason]
    else:
        steps = UNKNOWN_STEPS if status == "unknown" else None
    entry = {
        "node": node, "name": name, "trained": trained,
        "license": record.get("license"), "status": status,
        "unknown_reason": reason,
        "reason": names[reason] if reason else None,
        "steps": steps, "basis": record.get("basis") or "source",
        "url": record.get("url"), "source": record.get("source"),
        "attribution": record.get("attribution"),
        "credit": record.get("credit")
    }

    return entry


def weight_licenses(info: dict) -> list[dict]:
    """
    推論パッケージが使う学習済みの重みのライセンスを, 重みごとにまとめる関数

    学習済みのモデルの推論パッケージは ready.license から, 学習した推論
    パッケージは model.pretrained と model.external の記録から作る. 元の重み
    にライセンスの条件があれば, 学習した重みにも及ぶ

    Parameters
    ----------
    info: dict
        inference.yaml の中身

    Returns
    ----------
    entries: list[dict]
        重みごとの license_entry の結果に external (weights で重ねた外部の
        重みか) を足したもの. 空でもライセンスを確認する重みが無いとは限らない
    """
    # 学習済みのモデルは出どころ, モデル, 重みの名前
    ready = info.get("ready")
    if isinstance(ready, dict):
        license = ready.get("license")
        name = (
            f"{ready.get('library')} の {ready.get('model')} "
            f"(重み {ready.get('weights')})"
        )
        entries = [{**license_entry(
            license if isinstance(license, dict) else {}, None, name, False
        ), "external": False}]
        return entries

    # 学習した推論パッケージはノードごと. 学習済みの部品の重みの後に, 重ねた
    # 外部の重み. 公開のモデルの特徴の群分けは, 重みを学習していない
    group = info.get("group")
    trained = not (isinstance(group, dict) and group.get("extract"))
    model = info.get("model")
    model = model if isinstance(model, dict) else {}
    entries = []
    for key, external in (("pretrained", False), ("external", True)):
        records = model.get(key)
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, dict):
                continue
            name = str(
                record.get("hub_id") or record.get("model")
                or record.get("unit") or record.get("node")
            )
            entries.append({
                **license_entry(record, str(record.get("node")), name,
                                trained),
                "external": external
            })

    return entries
