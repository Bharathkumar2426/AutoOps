"""mlops_service.py - MLOps Monitoring, Quality Degradation Detection & Evaluation Tracking.

AutoOps AI - Phase 12: Product Integration & Hardening (Subphase 12.4)

Extends existing ModelRegistry, OperationalIntelligenceService, and EvaluationRunRepository
without duplicating infrastructure:
- Bounded, thread-safe in-process inference telemetry (never stores raw logs or secrets).
- Configurable quality & degradation checks distinguishing operational failures,
  prediction distribution changes, and confirmed evaluation degradation.
- Real model evaluation execution, reproducibility metadata, and SQLAlchemy persistence.
"""

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
import platform
import threading
import time
from typing import Any, Deque, Dict, List, Optional
import uuid

from sqlalchemy.orm import Session

from ..db.repositories import AuditRepository, EvaluationRunRepository


@dataclass
class MLOpsQualityThresholds:
    """Configurable thresholds for operational and quality degradation checks."""
    max_failure_rate: float = 0.10
    max_low_confidence_rate: float = 0.50
    max_p95_latency_ms: float = 500.0
    min_samples_for_distribution_check: int = 5
    max_evaluation_metric_drop: float = 0.05

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelInferenceMonitor:
    """
    Bounded, thread-safe runtime telemetry collector for registered ML/DL models.
    Stores only sanitized numeric/enum metrics (never raw log strings or secrets).
    """

    def __init__(self, max_samples_per_model: int = 200) -> None:
        self.max_samples_per_model = max(10, max_samples_per_model)
        self._lock = threading.Lock()
        self._counters: Dict[str, Dict[str, Any]] = {}
        self._samples: Dict[str, Deque[Dict[str, Any]]] = {}

    def record_load_time(self, model_id: str, model_version: str, load_time_ms: float) -> None:
        with self._lock:
            entry = self._ensure_model(model_id, model_version)
            entry["load_time_ms"] = round(float(load_time_ms), 4)

    def record_inference(
        self,
        model_id: str,
        model_version: str,
        success: bool,
        latency_ms: float,
        low_confidence: bool = False,
        is_unknown: bool = False,
        predicted_label: Optional[str] = None,
        is_anomaly: Optional[bool] = None,
        anomaly_score: Optional[float] = None,
    ) -> None:
        """Records bounded telemetry for a single model inference call."""
        with self._lock:
            entry = self._ensure_model(model_id, model_version)
            entry["inference_count"] += 1
            if success:
                entry["success_count"] += 1
            else:
                entry["failure_count"] += 1
            if low_confidence:
                entry["low_confidence_count"] += 1
            if is_unknown:
                entry["unknown_count"] += 1
            if predicted_label:
                dist = entry["prediction_distribution"]
                dist[predicted_label] = dist.get(predicted_label, 0) + 1
            if is_anomaly is not None:
                entry["anomaly_evaluated_count"] += 1
                if is_anomaly:
                    entry["anomaly_detected_count"] += 1

            self._samples[model_id].append({
                "timestamp": time.time(),
                "success": bool(success),
                "latency_ms": float(latency_ms),
                "low_confidence": bool(low_confidence),
                "is_unknown": bool(is_unknown),
                "anomaly_score": float(anomaly_score) if anomaly_score is not None else None,
            })

    def _ensure_model(self, model_id: str, model_version: str) -> Dict[str, Any]:
        if model_id not in self._counters:
            self._counters[model_id] = {
                "model_id": model_id,
                "model_version": model_version,
                "inference_count": 0,
                "success_count": 0,
                "failure_count": 0,
                "low_confidence_count": 0,
                "unknown_count": 0,
                "anomaly_evaluated_count": 0,
                "anomaly_detected_count": 0,
                "load_time_ms": None,
                "prediction_distribution": {},
            }
            self._samples[model_id] = deque(maxlen=self.max_samples_per_model)
        else:
            self._counters[model_id]["model_version"] = model_version
        return self._counters[model_id]

    def get_metrics(self, model_id: str, model_version: str = "unknown") -> Dict[str, Any]:
        """Returns bounded runtime inference statistics for a model."""
        with self._lock:
            if model_id not in self._counters:
                return {
                    "model_id": model_id,
                    "model_version": model_version,
                    "inference_count": 0,
                    "success_count": 0,
                    "failure_count": 0,
                    "failure_rate": 0.0,
                    "low_confidence_count": 0,
                    "low_confidence_rate": 0.0,
                    "unknown_count": 0,
                    "unknown_rate": 0.0,
                    "load_time_ms": None,
                    "mean_latency_ms": None,
                    "p95_latency_ms": None,
                    "prediction_distribution": {},
                    "anomaly_score_stats": None,
                    "window_sample_count": 0,
                    "max_window_samples": self.max_samples_per_model,
                }

            c = self._counters[model_id]
            samples = list(self._samples[model_id])
            total = c["inference_count"]
            latencies = sorted(s["latency_ms"] for s in samples)
            mean_lat = round(sum(latencies) / len(latencies), 4) if latencies else None
            p95_lat = None
            if latencies:
                idx = min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1))
                p95_lat = round(latencies[idx], 4)

            anom_scores = [s["anomaly_score"] for s in samples if s["anomaly_score"] is not None]
            anom_stats = None
            if c["anomaly_evaluated_count"] > 0 or anom_scores:
                anom_stats = {
                    "evaluated_count": c["anomaly_evaluated_count"],
                    "anomaly_count": c["anomaly_detected_count"],
                    "anomaly_rate": round(c["anomaly_detected_count"] / max(1, c["anomaly_evaluated_count"]), 4),
                    "mean_score": round(sum(anom_scores) / len(anom_scores), 6) if anom_scores else None,
                    "max_score": round(max(anom_scores), 6) if anom_scores else None,
                }

            return {
                "model_id": model_id,
                "model_version": c["model_version"],
                "inference_count": total,
                "success_count": c["success_count"],
                "failure_count": c["failure_count"],
                "failure_rate": round(c["failure_count"] / max(1, total), 4) if total else 0.0,
                "low_confidence_count": c["low_confidence_count"],
                "low_confidence_rate": round(c["low_confidence_count"] / max(1, total), 4) if total else 0.0,
                "unknown_count": c["unknown_count"],
                "unknown_rate": round(c["unknown_count"] / max(1, total), 4) if total else 0.0,
                "load_time_ms": c["load_time_ms"],
                "mean_latency_ms": mean_lat,
                "p95_latency_ms": p95_lat,
                "prediction_distribution": dict(c["prediction_distribution"]),
                "anomaly_score_stats": anom_stats,
                "window_sample_count": len(samples),
                "max_window_samples": self.max_samples_per_model,
            }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._samples.clear()


def assess_model_quality(
    lifecycle_record: Dict[str, Any],
    runtime_metrics: Dict[str, Any],
    evaluation_history: Optional[List[Dict[str, Any]]] = None,
    thresholds: Optional[MLOpsQualityThresholds] = None,
) -> Dict[str, Any]:
    """
    Evaluates model operational health and quality signals, strictly separating:
    1. Operational failures (unavailable model, high inference error rate, high latency)
    2. Prediction distribution / uncertainty changes (not confirmed model drift)
    3. Confirmed evaluation-quality degradation (from comparable persisted evaluation runs)
    """
    th = thresholds or MLOpsQualityThresholds()
    operational_issues: List[str] = []
    distribution_warnings: List[str] = []
    evaluation_degradation: List[str] = []

    if not lifecycle_record.get("artifacts_ready", False) or lifecycle_record.get("lifecycle_status") == "UNAVAILABLE":
        operational_issues.append("Model artifacts are unavailable or missing.")

    inf_count = int(runtime_metrics.get("inference_count") or 0)
    failure_rate = float(runtime_metrics.get("failure_rate") or 0.0)
    low_conf_rate = float(runtime_metrics.get("low_confidence_rate") or 0.0)
    p95_lat = runtime_metrics.get("p95_latency_ms")

    if inf_count > 0 and failure_rate > th.max_failure_rate:
        operational_issues.append(
            f"Inference failure rate {failure_rate:.4f} exceeds threshold {th.max_failure_rate:.4f}."
        )
    if p95_lat is not None and float(p95_lat) > th.max_p95_latency_ms:
        operational_issues.append(
            f"P95 inference latency {float(p95_lat):.2f}ms exceeds threshold {th.max_p95_latency_ms:.2f}ms."
        )

    if inf_count >= th.min_samples_for_distribution_check and low_conf_rate > th.max_low_confidence_rate:
        distribution_warnings.append(
            f"Elevated low-confidence/UNKNOWN rate ({low_conf_rate:.4f} > {th.max_low_confidence_rate:.4f}) "
            f"over {inf_count} inferences; indicates input shift or OOV tokens, not confirmed model drift."
        )

    # Check comparable persisted evaluation history (newest first)
    eval_status = "missing_evaluation_data"
    latest_eval: Optional[Dict[str, Any]] = None
    if evaluation_history:
        latest_eval = evaluation_history[0]
        eval_status = "evaluated"
        if len(evaluation_history) >= 2:
            newest_m = latest_eval.get("aggregate_metrics") or {}
            prev_m = evaluation_history[1].get("aggregate_metrics") or {}
            for key in ("accuracy", "macro_f1"):
                if key in newest_m and key in prev_m:
                    drop = float(prev_m[key]) - float(newest_m[key])
                    if drop > th.max_evaluation_metric_drop:
                        evaluation_degradation.append(
                            f"Confirmed evaluation {key} drop of {drop:.4f} "
                            f"({prev_m[key]} -> {newest_m[key]}) > {th.max_evaluation_metric_drop:.4f}."
                        )

    if operational_issues:
        overall_status = "operational_failure"
    elif evaluation_degradation:
        overall_status = "confirmed_evaluation_degradation"
    elif distribution_warnings:
        overall_status = "distribution_warning"
    else:
        overall_status = "healthy"

    return {
        "model_id": lifecycle_record.get("model_id"),
        "model_version": lifecycle_record.get("active_version"),
        "overall_status": overall_status,
        "evaluation_status": eval_status,
        "operational_issues": operational_issues,
        "prediction_distribution_warnings": distribution_warnings,
        "confirmed_evaluation_degradation": evaluation_degradation,
        "thresholds": th.to_dict(),
        "latest_evaluation_run_id": latest_eval.get("id") if latest_eval else None,
        "limitations": (
            ["No persisted ground-truth evaluation runs recorded for this model yet."]
            if eval_status == "missing_evaluation_data"
            else []
        ),
    }


def run_and_persist_model_evaluation(
    db: Session,
    intelligence_service: Any,
    project_id: str,
    user_id: str,
    model_id: str,
    cases: List[Dict[str, str]],
    dataset_ref: str = "custom-evaluation-set",
    confidence_threshold: float = 0.45,
) -> Dict[str, Any]:
    """
    Executes real model inference over labeled/target cases, computes deterministic
    classification or anomaly metrics, persists to EvaluationRunRepository, records an
    AuditEvent, and updates ModelRegistry evaluation metadata.
    """
    if not cases:
        raise ValueError("At least one evaluation case is required.")

    registry = intelligence_service._get_registry()
    norm_id = registry.normalize_model_id(model_id)
    rec = registry.get_lifecycle_record(norm_id)
    if not rec.artifacts_ready:
        raise RuntimeError(f"Model '{norm_id}' artifacts are unavailable; cannot run evaluation.")

    start_ts = time.perf_counter()
    dataset_id = f"model-eval:{norm_id}"

    if norm_id == "autoencoder":
        detector = registry.get_anomaly_detector()
        anomalies = 0
        mses: List[float] = []
        latencies: List[float] = []
        per_case: List[Dict[str, Any]] = []
        for idx, case in enumerate(cases):
            text = str(case.get("text", "")).strip()
            res = detector.detect(text)
            d = res.to_dict()
            is_anom = bool(d.get("is_anomaly"))
            if is_anom:
                anomalies += 1
            mse = float(d.get("reconstruction_mse") or 0.0)
            mses.append(mse)
            latencies.append(float(d.get("inference_latency_ms") or 0.0))
            per_case.append({
                "case_index": idx,
                "is_anomaly": is_anom,
                "reconstruction_mse": mse,
                "threshold": d.get("threshold"),
                "status": d.get("status"),
            })
        n = len(cases)
        aggregate_metrics: Dict[str, Any] = {
            "total_cases": n,
            "anomaly_count": anomalies,
            "anomaly_rate": round(anomalies / n, 4),
            "mean_reconstruction_mse": round(sum(mses) / n, 6),
            "max_reconstruction_mse": round(max(mses), 6),
            "mean_latency_ms": round(sum(latencies) / n, 4),
            "is_threshold_calibrated": False,
        }
        passed = all(c["status"] == "SUCCESS" for c in per_case)
        is_calibrated = False
    else:
        classifier = registry.get_classifier(norm_id)
        correct = 0
        labeled = 0
        low_conf_count = 0
        latencies = []
        per_case = []
        labels_seen = set()
        tp_by_label: Dict[str, int] = {}
        fp_by_label: Dict[str, int] = {}
        fn_by_label: Dict[str, int] = {}

        for idx, case in enumerate(cases):
            text = str(case.get("text", "")).strip()
            expected = case.get("expected_label")
            res = classifier.predict(text)
            d = res.to_dict()
            pred = d.get("predicted_label")
            conf = float(d.get("confidence_score") or 0.0)
            low_conf = d.get("status") != "SUCCESS" or conf < confidence_threshold
            if low_conf:
                low_conf_count += 1
            latencies.append(float(d.get("inference_latency_ms") or 0.0))
            if expected:
                exp_up = expected.strip().upper()
                pred_up = str(pred or "").strip().upper()
                labeled += 1
                labels_seen.update([exp_up, pred_up])
                if pred_up == exp_up:
                    correct += 1
                    tp_by_label[exp_up] = tp_by_label.get(exp_up, 0) + 1
                else:
                    fp_by_label[pred_up] = fp_by_label.get(pred_up, 0) + 1
                    fn_by_label[exp_up] = fn_by_label.get(exp_up, 0) + 1
            per_case.append({
                "case_index": idx,
                "expected_label": expected,
                "predicted_label": pred,
                "confidence_score": round(conf, 4),
                "low_confidence": low_conf,
                "status": d.get("status"),
            })

        f1s: List[float] = []
        for lbl in labels_seen:
            if not lbl:
                continue
            tp = tp_by_label.get(lbl, 0)
            fp = fp_by_label.get(lbl, 0)
            fn = fn_by_label.get(lbl, 0)
            denom = (2 * tp + fp + fn)
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)

        n = len(cases)
        accuracy = round(correct / labeled, 4) if labeled else None
        macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else None
        aggregate_metrics = {
            "total_cases": n,
            "labeled_cases": labeled,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "low_confidence_rate": round(low_conf_count / n, 4),
            "mean_latency_ms": round(sum(latencies) / n, 4),
        }
        passed = (accuracy is None or accuracy >= 0.50) and all(c["status"] == "SUCCESS" for c in per_case)
        is_calibrated = bool(rec.model_id == "naive_bayes")

    duration_sec = round(time.perf_counter() - start_ts, 4)
    reproducibility = {
        "model_id": rec.model_id,
        "model_name": rec.model_name,
        "model_version": rec.active_version,
        "framework": rec.framework,
        "dataset_ref": dataset_ref,
        "python_version": platform.python_version(),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": duration_sec,
        "original_training_data_available": False,
    }
    report_json = {
        "run_id": f"mlops-{uuid.uuid4().hex[:10]}",
        "reproducibility": reproducibility,
        "aggregate_metrics": aggregate_metrics,
        "cases": per_case,
        "limitations": [
            "Original training dataset split and full training hyperparameters may not be reproducible from inference artifacts alone."
        ],
    }

    repo = EvaluationRunRepository(db)
    audits = AuditRepository(db)
    saved = repo.create_run(
        project_id=project_id,
        created_by_user_id=user_id,
        dataset_id=dataset_id,
        dataset_version=rec.active_version,
        execution_mode="real_artifact",
        is_simulated=False,
        provider_name=rec.framework,
        model_name=f"{rec.model_id}:{rec.active_version}",
        status="completed",
        passed=passed,
        config_json={"dataset_ref": dataset_ref, "confidence_threshold": confidence_threshold},
        aggregate_metrics=aggregate_metrics,
        report_json=report_json,
    )
    audits.record_event(
        project_id=project_id,
        actor_reference=user_id,
        action="mlops.model_evaluated",
        resource_type="evaluation_run",
        resource_id=saved.id,
        event_details={
            "model_id": rec.model_id,
            "model_version": rec.active_version,
            "dataset_ref": dataset_ref,
            "passed": passed,
        },
    )
    db.commit()

    registry.record_evaluation_metadata(
        model_id=norm_id,
        evaluation_run_id=saved.id,
        dataset_ref=dataset_ref,
        metrics=aggregate_metrics,
        is_calibrated=is_calibrated,
        status="completed",
    )
    return {
        "id": saved.id,
        "project_id": saved.project_id,
        "model_id": rec.model_id,
        "model_version": rec.active_version,
        "dataset_id": saved.dataset_id,
        "passed": saved.passed,
        "aggregate_metrics": saved.aggregate_metrics,
        "reproducibility": reproducibility,
        "created_at": saved.created_at.isoformat(),
    }


def compare_model_evaluations(
    baseline_run: Dict[str, Any],
    candidate_run: Dict[str, Any],
) -> Dict[str, Any]:
    """Compares two persisted model evaluation runs for comparable metrics."""
    b_agg = baseline_run.get("aggregate_metrics") or {}
    c_agg = candidate_run.get("aggregate_metrics") or {}
    deltas: Dict[str, Dict[str, Any]] = {}
    improved: List[str] = []
    regressed: List[str] = []

    for key in ("accuracy", "macro_f1", "low_confidence_rate", "anomaly_rate", "mean_reconstruction_mse", "mean_latency_ms"):
        if key in b_agg and key in c_agg and b_agg[key] is not None and c_agg[key] is not None:
            b_val = float(b_agg[key])
            c_val = float(c_agg[key])
            delta = round(c_val - b_val, 6)
            higher_is_better = key in ("accuracy", "macro_f1")
            if abs(delta) <= 1e-6:
                st = "unchanged"
            elif (delta > 0 and higher_is_better) or (delta < 0 and not higher_is_better):
                st = "improved"
                improved.append(key)
            else:
                st = "regressed"
                regressed.append(key)
            deltas[key] = {"baseline": b_val, "candidate": c_val, "delta": delta, "status": st}

    return {
        "baseline_run_id": baseline_run.get("id"),
        "candidate_run_id": candidate_run.get("id"),
        "baseline_model": baseline_run.get("model_name"),
        "candidate_model": candidate_run.get("model_name"),
        "metric_deltas": deltas,
        "improved_metrics": improved,
        "regressed_metrics": regressed,
    }
