"""MLflow logging для baseline-метрик."""

from __future__ import annotations

import os
from typing import Any, Mapping

from loguru import logger
import pandas as pd

from res_sys.config import MLFLOW_EXPERIMENT_BASELINES, MLFLOW_TRACKING_URI

BASELINE_EVAL_PARAMS: dict[str, Any] = {
    "dataset": "t-ecd/marketplace-small",
    "target": "click",
    "split": "time_last_7_days",
    "drop_last_hours": 12,
    "k": 20,
    "seen_filter": False,
    "metrics": "Recall@K,Precision@K,HitRate@K,MAP@5,MAP@10",
}

BASELINE_MODEL_PARAMS: dict[str, dict[str, Any]] = {
    "1. глобальный топ по популярности": {
        "model": "top_pop_views",
        "personalized": False,
    },
    "2. топ по конверсии в кластере": {
        "model": "top_pop_cluster_ctr",
        "personalized": True,
        "alpha": 100,
        "cluster_feature": "socdem_cluster",
    },
    "3. ALS (взвеш. события + затухание, 20 итер.)": {
        "model": "als",
        "factors": 64,
        "iterations": 20,
        "regularization": 0.01,
        "random_state": 32,
        "event_weights": "view=0.1,click=1,like=3,clickout=5",
        "half_life_days": 30,
        "library": "implicit",
    },
}

_METRIC_KEYS = ("Recall@K", "Precision@K", "HitRate@K", "MAP@5", "MAP@10", "users")


def mlflow_enabled_from_env() -> bool:
    return os.getenv("MLFLOW_ENABLED", "0").strip().lower() in {"1", "true", "yes"}


def setup_tracking(tracking_uri: str | None = None) -> str:
    """Выставляет tracking URI. Не создаёт experiment/run."""
    import mlflow

    uri = tracking_uri or MLFLOW_TRACKING_URI
    mlflow.set_tracking_uri(uri)
    logger.info("MLflow tracking URI: {}", uri)
    return uri


def _sanitize_metric_key(key: str) -> str:
    return key.replace("@", "_at_").replace(" ", "_").replace("/", "_").replace(".", "_")


def _row_metrics(row: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in _METRIC_KEYS:
        if key not in row or pd.isna(row[key]):
            continue
        out[_sanitize_metric_key(key)] = float(row[key])
    return out


def build_baseline_payloads(
    results: pd.DataFrame | Mapping[str, Mapping[str, Any]],
    *,
    extra_params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Готовит список run-payloads (по одному на вариант baseline) без записи в MLflow."""
    if isinstance(results, pd.DataFrame):
        frame = results.copy()
    else:
        frame = pd.DataFrame(results).T

    shared_params = {**BASELINE_EVAL_PARAMS, **(extra_params or {})}
    shared_tags = {"stage": "baseline", "project": "rec_sys_hse", **(tags or {})}

    payloads: list[dict[str, Any]] = []
    for name, row in frame.iterrows():
        model_params = BASELINE_MODEL_PARAMS.get(str(name), {"model": str(name)})
        payloads.append(
            {
                "run_name": str(name),
                "params": {**shared_params, **model_params},
                "metrics": _row_metrics(row),
                "tags": shared_tags,
            }
        )
    return payloads


def log_baseline_results(
    results: pd.DataFrame | Mapping[str, Mapping[str, Any]],
    *,
    experiment: str | None = None,
    tracking_uri: str | None = None,
    extra_params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Логирует (или только превью) метрики baseline.

    Parameters
    ----------
    enabled:
        None → берётся `MLFLOW_ENABLED` (по умолчанию выкл.).
        False → без записи на сервер (dry-run).
        True → `mlflow.start_run` + log_param/log_metric.
    """
    if enabled is None:
        enabled = mlflow_enabled_from_env()

    payloads = build_baseline_payloads(results, extra_params=extra_params, tags=tags)
    exp_name = experiment or MLFLOW_EXPERIMENT_BASELINES

    if not enabled:
        logger.info(
            "MLflow dry-run (запись выключена): experiment={!r}, runs={}",
            exp_name,
            len(payloads),
        )
        for payload in payloads:
            logger.info(
                "  would log run={!r} params={} metrics={}",
                payload["run_name"],
                payload["params"],
                payload["metrics"],
            )
        return payloads

    import mlflow

    setup_tracking(tracking_uri)
    mlflow.set_experiment(exp_name)

    for payload in payloads:
        with mlflow.start_run(run_name=payload["run_name"]):
            mlflow.log_params({k: str(v) for k, v in payload["params"].items()})
            mlflow.log_metrics(payload["metrics"])
            for key, value in payload["tags"].items():
                mlflow.set_tag(key, value)
            logger.success("MLflow run logged: {}", payload["run_name"])

    return payloads
