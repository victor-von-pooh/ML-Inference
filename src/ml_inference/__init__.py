from importlib import import_module, metadata
import sys
import types
from typing import Any

# 公開の名前と, その名前を持つモジュール. 読むのは初めて使うとき
# (名前の表 (ml_inference.names) だけを使う画面のアプリが, PyTorch を
# 読まずに使えるように)
SOURCES = {
    "make_anomaly_bundle": "ml_inference.anomaly",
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
    "NO_PREDICTION": "ml_inference.conclude",
    "RULE_KEYS": "ml_inference.conclude",
    "UNDECIDED": "ml_inference.conclude",
    "check_rules": "ml_inference.conclude",
    "conclude": "ml_inference.conclude",
    "conclude_outputs": "ml_inference.conclude",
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
    "forecast": "ml_inference.forecast",
    "blank_future": "ml_inference.future",
    "future_rows": "ml_inference.future",
    "lag_columns": "ml_inference.future",
    "newest_lag": "ml_inference.future",
    "time_keys": "ml_inference.future",
    "group_far": "ml_inference.grouping",
    "group_representatives": "ml_inference.grouping",
    "group_summary": "ml_inference.grouping",
    "make_group_bundle": "ml_inference.grouping",
    "POINT_KINDS": "ml_inference.items",
    "backproject": "ml_inference.items",
    "describe_items": "ml_inference.items",
    "FORM_NAMES": "ml_inference.names",
    "SPLIT_NAMES": "ml_inference.names",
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
    "get_procedure": "ml_inference.procedures",
    "make_generator": "ml_inference.procedures",
    "procedure_options": "ml_inference.procedures",
    "register_procedure": "ml_inference.procedures",
    "run_procedure": "ml_inference.procedures",
    "start_noise": "ml_inference.procedures",
    "make_rank_bundle": "ml_inference.ranking",
    "rank_metrics": "ml_inference.ranking",
    "READY_LIBRARIES": "ml_inference.ready",
    "remeasure": "ml_inference.remeasure",
    "restore_uncertainty": "ml_inference.remeasure",
    "RESULT_FORMAT_VERSION": "ml_inference.result",
    "artifact_path": "ml_inference.result",
    "infer": "ml_inference.result",
    "read_result": "ml_inference.result",
    "write_result": "ml_inference.result",
    "read_reviews": "ml_inference.reviews",
    "record_review": "ml_inference.reviews",
    "make_sample_bundle": "ml_inference.samples",
    "make_search_bundle": "ml_inference.search",
    "UnregisteredUnitError": "ml_inference.units",
    "register_units": "ml_inference.units",
    "make_uplift_bundle": "ml_inference.uplift",
    "SCORE_NAMES": "ml_inference.names"
}

try:
    __version__ = metadata.version("ml-inference")
except metadata.PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "BASELINE_TYPES",
    "BUNDLE_FORMAT_VERSION",
    "Bundle",
    "FORMS",
    "FORM_NAMES",
    "GUARD_COUNTS",
    "GUARD_PER_PERIOD",
    "GUARD_UNCOUNTED",
    "NO_PREDICTION",
    "GuardedPolicy",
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
    "apply_guards",
    "artifact_path",
    "backproject",
    "backtest",
    "blank_future",
    "check_baseline",
    "check_decision",
    "check_rules",
    "conclude",
    "conclude_outputs",
    "current_from_baseline",
    "decide",
    "describe_bundle",
    "describe_items",
    "explain",
    "explain_rows",
    "forecast",
    "future_rows",
    "lag_columns",
    "get_procedure",
    "group_far",
    "group_representatives",
    "group_summary",
    "infer",
    "load_bundle",
    "load_policy",
    "make_anomaly_bundle",
    "make_bundle",
    "make_demand_bundle",
    "make_generator",
    "make_group_bundle",
    "make_price_bundle",
    "make_rank_bundle",
    "make_ready_bundle",
    "make_sample_bundle",
    "make_search_bundle",
    "make_uplift_bundle",
    "newest_lag",
    "origin_sentence",
    "predict",
    "procedure_options",
    "rank_metrics",
    "read_policy_spec",
    "read_result",
    "read_reviews",
    "read_source",
    "record_review",
    "register_procedure",
    "register_units",
    "remeasure",
    "restore_uncertainty",
    "run_procedure",
    "start_noise",
    "summary_sentences",
    "target_of",
    "time_keys",
    "unused_columns",
    "write_result",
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
    # 知らない名前は属性の無いエラー (from で読むサブモジュールは, この
    # エラーの後に import の仕組みが読む)
    if name not in SOURCES:
        raise AttributeError(
            f"ml_inference に {name} という名前はありません。"
        )
    value = getattr(import_module(SOURCES[name]), name)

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
        関数と同じ名前のサブモジュール (predict など) を読んだ後も, その名前で
        関数を返す関数

        サブモジュールを読むと, import の仕組みがパッケージの同じ名前に
        サブモジュールを置くため. 他の名前は通常どおり読む

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        value: Any
            名前の値
        """
        if name in SHADOWED:
            return getattr(import_module(SOURCES[name]), name)
        value = super(Package, self).__getattribute__(name)

        return value


# 公開の名前のうち, それを持つサブモジュールと同じ名前のもの
SHADOWED = frozenset(
    name for name, module in SOURCES.items()
    if module == f"{__name__}.{name}"
)

sys.modules[__name__].__class__ = Package
