from importlib import import_module, metadata
from importlib.util import find_spec
import sys
import types
from typing import TYPE_CHECKING, Any

# 型の検査と IDE が定義に飛べるように, 公開の名前を読む (動かすときは読まない)
if TYPE_CHECKING:
    from ml_inference.actions import actions_of
    from ml_inference.add_items import add_evaluation_items
    from ml_inference.add_rules import ModelDataError
    from ml_inference.anomaly import make_anomaly_bundle
    from ml_inference.arrays import (
        ARRAY_METRICS, array_errors, error_means, relative_l2_note
    )
    from ml_inference.audio import si_sdr
    from ml_inference.baseline import (
        BASELINE_TYPES, check_baseline, current_from_baseline
    )
    from ml_inference.bundle import (
        BUNDLE_FORMAT_VERSION, FORMS, ROLES, Bundle, load_bundle, make_bundle,
        make_ready_bundle
    )
    from ml_inference.clusters import Clusters, compare_sets, split_clusters
    from ml_inference.conclude import (
        NO_PREDICTION, RULE_KEYS, UNDECIDED, check_rules, conclude,
        conclude_array, conclude_audio, conclude_outputs, conclude_segments,
        origin_sentence, summary_sentences
    )
    from ml_inference.decision import (
        GUARD_COUNTS, GUARD_PER_PERIOD, GUARD_UNCOUNTED, backtest,
        check_decision, decide
    )
    from ml_inference.demand import make_demand_bundle
    from ml_inference.explain import explain, explain_rows
    from ml_inference.feature_groups import (
        make_feature_group, summarize_clusters
    )
    from ml_inference.forecast import forecast
    from ml_inference.formula_bundles import (
        add_language_bundle, make_formula_bundles, read_formula_bundles
    )
    from ml_inference.future import (
        blank_future, future_rows, lag_columns, newest_lag, time_keys
    )
    from ml_inference.graph_pictures import read_graph_pictures
    from ml_inference.grouping import (
        group_far, group_representatives, group_summary, make_group_bundle
    )
    from ml_inference.item_features import (
        ItemFeatures, extract_features, read_features
    )
    from ml_inference.items import POINT_KINDS, backproject, describe_items
    from ml_inference.language import make_language_bundle
    from ml_inference.layer_measure import layer_items, measure_layers
    from ml_inference.measure import (
        measure_answers, measure_bundle, recent_period
    )
    from ml_inference.names import (
        BUNDLE_KIND_NAMES, CLUSTER_COLUMN_NAMES, CLUSTER_STATUS_NAMES,
        FALLBACK_NAMES, FORM_NAMES, SCORE_NAMES, SPLIT_NAMES
    )
    from ml_inference.period_answers import measure_period_answers
    from ml_inference.policy import (
        POLICY_FORMAT_VERSION, GuardedPolicy, apply_guards, load_policy,
        read_policy_spec
    )
    from ml_inference.predict import (
        OK, SKIPPED, describe_bundle, predict, read_source, target_of,
        unused_columns
    )
    from ml_inference.price import make_price_bundle
    from ml_inference.procedures import (
        PROCEDURES, fixed_start, get_procedure, make_generator,
        procedure_options, register_procedure, run_procedure, start_noise
    )
    from ml_inference.ranking import make_rank_bundle, rank_metrics
    from ml_inference.ready import READY_LIBRARIES
    from ml_inference.recent import NoRecentPeriod
    from ml_inference.remeasure import remeasure, restore_uncertainty
    from ml_inference.result import (
        RESULT_FORMAT_VERSION, artifact_path, infer, read_result, write_result
    )
    from ml_inference.reviews import read_reviews, record_review
    from ml_inference.run_files import write_run
    from ml_inference.samples import make_sample_bundle
    from ml_inference.scores import (
        CLASS_OUTPUT_KINDS, ITEM_SCORE_METRICS, class_rivals, item_scores,
        text_errors, text_rivals, value_rivals
    )
    from ml_inference.search import make_search_bundle
    from ml_inference.segments import (
        segment_error, segment_seconds, segments_from_logits
    )
    from ml_inference.set_aside import set_aside_rows
    from ml_inference.texts import ctc_collapse, pretrained_text
    from ml_inference.truth import truth_metric
    from ml_inference.units import UnregisteredUnitError, register_units
    from ml_inference.uplift import make_uplift_bundle
    from ml_inference.weights import weight_licenses
    from ml_inference.widen import widen_evaluation

# 公開の名前と, その名前を持つモジュール. 名前の表だけを使う画面のアプリが
# PyTorch を読まずに済むよう, 初めて使うときに読む
SOURCES = {
    "actions_of": "ml_inference.actions",
    "add_evaluation_items": "ml_inference.add_items",
    "ModelDataError": "ml_inference.add_rules",
    "make_anomaly_bundle": "ml_inference.anomaly",
    "ARRAY_METRICS": "ml_inference.arrays",
    "array_errors": "ml_inference.arrays",
    "error_means": "ml_inference.arrays",
    "relative_l2_note": "ml_inference.arrays",
    "si_sdr": "ml_inference.audio",
    "BASELINE_TYPES": "ml_inference.baseline",
    "check_baseline": "ml_inference.baseline",
    "current_from_baseline": "ml_inference.baseline",
    "BUNDLE_FORMAT_VERSION": "ml_inference.bundle",
    "FORMS": "ml_inference.bundle",
    "ROLES": "ml_inference.bundle",
    "Bundle": "ml_inference.bundle",
    "load_bundle": "ml_inference.bundle",
    "make_bundle": "ml_inference.bundle",
    "make_ready_bundle": "ml_inference.bundle",
    "Clusters": "ml_inference.clusters",
    "compare_sets": "ml_inference.clusters",
    "split_clusters": "ml_inference.clusters",
    "add_language_bundle": "ml_inference.formula_bundles",
    "make_formula_bundles": "ml_inference.formula_bundles",
    "read_formula_bundles": "ml_inference.formula_bundles",
    "NO_PREDICTION": "ml_inference.conclude",
    "RULE_KEYS": "ml_inference.conclude",
    "UNDECIDED": "ml_inference.conclude",
    "check_rules": "ml_inference.conclude",
    "conclude": "ml_inference.conclude",
    "conclude_array": "ml_inference.conclude",
    "conclude_audio": "ml_inference.conclude",
    "conclude_outputs": "ml_inference.conclude",
    "conclude_segments": "ml_inference.conclude",
    "origin_sentence": "ml_inference.conclude",
    "summary_sentences": "ml_inference.conclude",
    "GUARD_COUNTS": "ml_inference.decision",
    "GUARD_PER_PERIOD": "ml_inference.decision",
    "GUARD_UNCOUNTED": "ml_inference.decision",
    "backtest": "ml_inference.decision",
    "check_decision": "ml_inference.decision",
    "decide": "ml_inference.decision",
    "make_demand_bundle": "ml_inference.demand",
    "explain": "ml_inference.explain",
    "explain_rows": "ml_inference.explain",
    "make_feature_group": "ml_inference.feature_groups",
    "summarize_clusters": "ml_inference.feature_groups",
    "forecast": "ml_inference.forecast",
    "blank_future": "ml_inference.future",
    "future_rows": "ml_inference.future",
    "lag_columns": "ml_inference.future",
    "newest_lag": "ml_inference.future",
    "time_keys": "ml_inference.future",
    "read_graph_pictures": "ml_inference.graph_pictures",
    "group_far": "ml_inference.grouping",
    "group_representatives": "ml_inference.grouping",
    "group_summary": "ml_inference.grouping",
    "make_group_bundle": "ml_inference.grouping",
    "ItemFeatures": "ml_inference.item_features",
    "extract_features": "ml_inference.item_features",
    "read_features": "ml_inference.item_features",
    "POINT_KINDS": "ml_inference.items",
    "backproject": "ml_inference.items",
    "describe_items": "ml_inference.items",
    "make_language_bundle": "ml_inference.language",
    "layer_items": "ml_inference.layer_measure",
    "measure_layers": "ml_inference.layer_measure",
    "measure_answers": "ml_inference.measure",
    "measure_bundle": "ml_inference.measure",
    "recent_period": "ml_inference.measure",
    "BUNDLE_KIND_NAMES": "ml_inference.names",
    "CLUSTER_COLUMN_NAMES": "ml_inference.names",
    "CLUSTER_STATUS_NAMES": "ml_inference.names",
    "FALLBACK_NAMES": "ml_inference.names",
    "FORM_NAMES": "ml_inference.names",
    "SCORE_NAMES": "ml_inference.names",
    "SPLIT_NAMES": "ml_inference.names",
    "measure_period_answers": "ml_inference.period_answers",
    "POLICY_FORMAT_VERSION": "ml_inference.policy",
    "GuardedPolicy": "ml_inference.policy",
    "apply_guards": "ml_inference.policy",
    "load_policy": "ml_inference.policy",
    "read_policy_spec": "ml_inference.policy",
    "OK": "ml_inference.predict",
    "SKIPPED": "ml_inference.predict",
    "describe_bundle": "ml_inference.predict",
    "predict": "ml_inference.predict",
    "read_source": "ml_inference.predict",
    "target_of": "ml_inference.predict",
    "unused_columns": "ml_inference.predict",
    "make_price_bundle": "ml_inference.price",
    "PROCEDURES": "ml_inference.procedures",
    "fixed_start": "ml_inference.procedures",
    "get_procedure": "ml_inference.procedures",
    "make_generator": "ml_inference.procedures",
    "procedure_options": "ml_inference.procedures",
    "register_procedure": "ml_inference.procedures",
    "run_procedure": "ml_inference.procedures",
    "start_noise": "ml_inference.procedures",
    "make_rank_bundle": "ml_inference.ranking",
    "rank_metrics": "ml_inference.ranking",
    "READY_LIBRARIES": "ml_inference.ready",
    "NoRecentPeriod": "ml_inference.recent",
    "remeasure": "ml_inference.remeasure",
    "restore_uncertainty": "ml_inference.remeasure",
    "RESULT_FORMAT_VERSION": "ml_inference.result",
    "artifact_path": "ml_inference.result",
    "infer": "ml_inference.result",
    "read_result": "ml_inference.result",
    "write_result": "ml_inference.result",
    "read_reviews": "ml_inference.reviews",
    "record_review": "ml_inference.reviews",
    "write_run": "ml_inference.run_files",
    "make_sample_bundle": "ml_inference.samples",
    "CLASS_OUTPUT_KINDS": "ml_inference.scores",
    "ITEM_SCORE_METRICS": "ml_inference.scores",
    "class_rivals": "ml_inference.scores",
    "item_scores": "ml_inference.scores",
    "text_errors": "ml_inference.scores",
    "text_rivals": "ml_inference.scores",
    "value_rivals": "ml_inference.scores",
    "make_search_bundle": "ml_inference.search",
    "segment_error": "ml_inference.segments",
    "segment_seconds": "ml_inference.segments",
    "segments_from_logits": "ml_inference.segments",
    "set_aside_rows": "ml_inference.set_aside",
    "ctc_collapse": "ml_inference.texts",
    "pretrained_text": "ml_inference.texts",
    "truth_metric": "ml_inference.truth",
    "UnregisteredUnitError": "ml_inference.units",
    "register_units": "ml_inference.units",
    "make_uplift_bundle": "ml_inference.uplift",
    "weight_licenses": "ml_inference.weights",
    "widen_evaluation": "ml_inference.widen"
}

try:
    __version__ = metadata.version("ml-inference")
except metadata.PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "ARRAY_METRICS",
    "BASELINE_TYPES",
    "BUNDLE_FORMAT_VERSION",
    "BUNDLE_KIND_NAMES",
    "Bundle",
    "CLASS_OUTPUT_KINDS",
    "CLUSTER_COLUMN_NAMES",
    "CLUSTER_STATUS_NAMES",
    "FALLBACK_NAMES",
    "FORMS",
    "FORM_NAMES",
    "GUARD_COUNTS",
    "GUARD_PER_PERIOD",
    "GUARD_UNCOUNTED",
    "ModelDataError",
    "NO_PREDICTION",
    "NoRecentPeriod",
    "GuardedPolicy",
    "ITEM_SCORE_METRICS",
    "OK",
    "POINT_KINDS",
    "POLICY_FORMAT_VERSION",
    "PROCEDURES",
    "READY_LIBRARIES",
    "RESULT_FORMAT_VERSION",
    "RULE_KEYS",
    "ROLES",
    "SCORE_NAMES",
    "SKIPPED",
    "SPLIT_NAMES",
    "UNDECIDED",
    "UnregisteredUnitError",
    "actions_of",
    "add_evaluation_items",
    "add_language_bundle",
    "apply_guards",
    "array_errors",
    "artifact_path",
    "backproject",
    "backtest",
    "blank_future",
    "check_baseline",
    "check_decision",
    "check_rules",
    "class_rivals",
    "conclude",
    "conclude_array",
    "conclude_audio",
    "conclude_outputs",
    "conclude_segments",
    "ctc_collapse",
    "current_from_baseline",
    "decide",
    "describe_bundle",
    "describe_items",
    "error_means",
    "explain",
    "explain_rows",
    "fixed_start",
    "forecast",
    "future_rows",
    "lag_columns",
    "get_procedure",
    "group_far",
    "group_representatives",
    "group_summary",
    "infer",
    "item_scores",
    "layer_items",
    "load_bundle",
    "load_policy",
    "make_anomaly_bundle",
    "make_bundle",
    "make_demand_bundle",
    "make_feature_group",
    "make_formula_bundles",
    "make_generator",
    "make_group_bundle",
    "make_language_bundle",
    "make_price_bundle",
    "make_rank_bundle",
    "make_ready_bundle",
    "make_sample_bundle",
    "make_search_bundle",
    "make_uplift_bundle",
    "measure_answers",
    "measure_bundle",
    "measure_layers",
    "measure_period_answers",
    "newest_lag",
    "origin_sentence",
    "predict",
    "pretrained_text",
    "procedure_options",
    "rank_metrics",
    "read_formula_bundles",
    "read_graph_pictures",
    "read_policy_spec",
    "read_result",
    "read_reviews",
    "read_source",
    "recent_period",
    "record_review",
    "register_procedure",
    "register_units",
    "relative_l2_note",
    "remeasure",
    "restore_uncertainty",
    "run_procedure",
    "segment_error",
    "segment_seconds",
    "segments_from_logits",
    "set_aside_rows",
    "si_sdr",
    "start_noise",
    "summarize_clusters",
    "summary_sentences",
    "target_of",
    "text_errors",
    "text_rivals",
    "time_keys",
    "truth_metric",
    "unused_columns",
    "value_rivals",
    "weight_licenses",
    "widen_evaluation",
    "write_result",
    "write_run",
]


def __getattr__(name: str) -> Any:
    """
    公開の名前を, 初めて使うときにその名前を持つモジュールから読む関数

    Parameters
    ----------
    name: str
        名前

    Returns
    ----------
    value: Any
        名前の値
    """
    # 公開の名前でなければサブモジュール (属性で読む書き方も使えるように).
    # どちらでもなければ属性の無いエラー
    if name in SOURCES:
        value = getattr(import_module(SOURCES[name]), name)
    elif find_spec(f"{__name__}.{name}") is not None:
        value = import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(
            f"ml_inference に {name} という名前はありません。"
        )

    return value


def __dir__() -> list[str]:
    """
    パッケージの名前の一覧 (読み込み済みの名前と公開の名前) を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    names: list[str]
        名前の一覧
    """
    names = sorted(set(globals()) | set(SOURCES))

    return names


class Package(types.ModuleType):
    def __getattribute__(self, name: str) -> Any:
        """
        関数と同じ名前のサブモジュールを読んだ後も, その名前で関数を返す関数

        サブモジュールを読むと, import の仕組みが同じ名前にサブモジュールを
        置くため. 置いてある値がそのサブモジュールのときだけ関数に替え, 他の値
        (差し替えた関数など) はそのまま返す

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        value: Any
            名前の値
        """
        value = super(Package, self).__getattribute__(name)
        if name in SHADOWED and isinstance(value, types.ModuleType):
            value = getattr(value, name)

        return value


# 公開の名前のうち, それを持つサブモジュールと同じ名前のもの
SHADOWED = frozenset(
    name for name, module in SOURCES.items()
    if module == f"{__name__}.{name}"
)

sys.modules[__name__].__class__ = Package
