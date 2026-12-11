"""intelligence_service.py - Operational ML, DL, and NLP Intelligence Service.

AutoOps AI - Phase 12: Product Integration & Hardening (Subphase 12.2)

Connects existing Phase 1-5 intelligence components without duplicating models:
- Phase 1: log_analyzer.parse_log_line (regex log parsing)
- Phase 3/4/4.8: ModelRegistry (Naive Bayes, MLP, LSTM, Autoencoder)
- Phase 5: ErrorAnalyzer & ErrorPrioritizer (deterministic rule-based NLP triage)
"""

from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from log_analyzer import parse_log_line
from nlp.applications.error_analyzer import ErrorAnalyzer
from nlp.applications.error_prioritizer import ErrorPrioritizer
from .mlops_service import (
    MLOpsQualityThresholds,
    ModelInferenceMonitor,
    assess_model_quality,
)


_MODEL_INTEGRATION_DIR = str(Path(__file__).resolve().parents[2] / "model_integration")
_REGISTRY_LOCK = threading.Lock()


def _import_model_registry_module():
    if _MODEL_INTEGRATION_DIR not in sys.path:
        sys.path.insert(0, _MODEL_INTEGRATION_DIR)
    import model_registry  # type: ignore
    return model_registry


class OperationalIntelligenceService:
    """
    Operationalizes AutoOps ML, DL, and rule-based NLP components behind
    validated, safe service interfaces.
    """

    SUPPORTED_CLASSIFIERS = ("naive_bayes", "mlp", "lstm")

    def __init__(self, artifact_root: Optional[Path] = None, max_monitor_samples: int = 200) -> None:
        self._artifact_root = Path(artifact_root) if artifact_root else None
        self._registry = None
        self._error_analyzer = ErrorAnalyzer()
        self._error_prioritizer = ErrorPrioritizer()
        self._monitor = ModelInferenceMonitor(max_samples_per_model=max_monitor_samples)

    def _get_registry(self):
        with _REGISTRY_LOCK:
            if self._registry is None:
                mod = _import_model_registry_module()
                self._registry = mod.ModelRegistry(artifact_root=self._artifact_root)
            return self._registry

    def list_models(self) -> List[Dict[str, Any]]:
        """Lists all registered models with sanitized lifecycle metadata."""
        registry = self._get_registry()
        return [rec.to_dict(sanitize_paths=True) for rec in registry.list_lifecycle_records()]

    def get_model_detail(self, model_id: str) -> Dict[str, Any]:
        """Returns sanitized lifecycle detail for a single registered model."""
        registry = self._get_registry()
        return registry.get_lifecycle_record(model_id).to_dict(sanitize_paths=True)

    def get_model_versions(self, model_id: str) -> Dict[str, Any]:
        """Returns available versions and auditable version history for a model."""
        rec = self._get_registry().get_lifecycle_record(model_id)
        return {
            "model_id": rec.model_id,
            "model_name": rec.model_name,
            "active_version": rec.active_version,
            "available_versions": list(rec.available_versions),
            "version_history": list(rec.version_history),
        }

    def get_model_evaluation(self, model_id: str) -> Dict[str, Any]:
        """Returns recorded evaluation metadata for a model, or explicit not_evaluated."""
        rec = self._get_registry().get_lifecycle_record(model_id)
        if rec.evaluation_metadata is None:
            return {
                "model_id": rec.model_id,
                "model_version": rec.active_version,
                "status": "not_evaluated",
                "evaluation_metadata": None,
            }
        return {
            "model_id": rec.model_id,
            "model_version": rec.active_version,
            "status": rec.evaluation_metadata.status,
            "evaluation_metadata": rec.evaluation_metadata.to_dict(),
        }

    def get_model_metrics(self, model_id: str) -> Dict[str, Any]:
        """Returns bounded runtime inference telemetry for a registered model."""
        rec = self._get_registry().get_lifecycle_record(model_id)
        metrics = self._monitor.get_metrics(rec.model_id, rec.active_version)
        metrics["artifacts_ready"] = rec.artifacts_ready
        metrics["lifecycle_status"] = rec.lifecycle_status
        return metrics

    def get_model_quality(
        self,
        model_id: str,
        evaluation_history: Optional[List[Dict[str, Any]]] = None,
        thresholds: Optional[MLOpsQualityThresholds] = None,
    ) -> Dict[str, Any]:
        """Assesses operational health, distribution warnings, and evaluation degradation."""
        rec = self._get_registry().get_lifecycle_record(model_id)
        rec_dict = rec.to_dict(sanitize_paths=True)
        runtime_metrics = self.get_model_metrics(rec.model_id)
        return assess_model_quality(
            lifecycle_record=rec_dict,
            runtime_metrics=runtime_metrics,
            evaluation_history=evaluation_history,
            thresholds=thresholds,
        )

    def _safe_record_inference(self, **kwargs: Any) -> None:
        try:
            self._monitor.record_inference(**kwargs)
        except Exception:
            pass

    def _safe_record_load(self, model_id: str, model_version: str, load_ms: float) -> None:
        try:
            self._monitor.record_load_time(model_id, model_version, load_ms)
        except Exception:
            pass

    def reload_model(
        self,
        model_id: str,
        version: Optional[str] = None,
        actor: str = "system",
    ) -> Dict[str, Any]:
        """Safely reloads/activates a model, preserving active model on failure."""
        rec = self._get_registry().reload_model(model_id=model_id, version=version, actor=actor)
        return rec.to_dict(sanitize_paths=True)

    def unload_model(self, model_id: str, actor: str = "system") -> Dict[str, Any]:
        """Unloads a cached model from memory."""
        rec = self._get_registry().unload_model(model_id=model_id, actor=actor)
        return rec.to_dict(sanitize_paths=True)

    def get_models_health(self) -> Dict[str, Any]:
        """Returns sanitized model artifact readiness without exposing server paths."""
        registry = self._get_registry()
        report = registry.health_check()
        sanitized_models: Dict[str, Dict[str, Any]] = {}
        for name, info in report.models.items():
            sanitized_models[name] = {
                "model_name": info.model_name,
                "is_ready": info.is_ready,
                "status": info.status,
                "missing_artifact_count": len(info.missing_artifacts),
                "notes": info.notes,
            }
        return {
            "all_ready": report.all_ready,
            "timestamp": report.timestamp,
            "models": sanitized_models,
        }

    def analyze_logs(
        self,
        log_lines: List[str],
        classifier_model: str = "naive_bayes",
        include_anomaly_detection: bool = True,
        confidence_threshold: float = 0.45,
    ) -> Dict[str, Any]:
        """
        Runs regex log parsing, deterministic NLP triage, ML/DL classification,
        and optional Autoencoder anomaly detection across supplied log lines.
        """
        model_key = classifier_model.strip().lower()
        if model_key not in self.SUPPORTED_CLASSIFIERS:
            raise ValueError(
                f"Unsupported classifier_model '{classifier_model}'. "
                f"Supported: {list(self.SUPPORTED_CLASSIFIERS)}"
            )

        registry = self._get_registry()

        classifier = None
        classifier_error: Optional[str] = None
        cls_version = registry.get_lifecycle_record(model_key).active_version
        try:
            was_loaded = registry.get_lifecycle_record(model_key).loaded
            t0_load = time.perf_counter()
            classifier = registry.get_classifier(model_key)
            if not was_loaded:
                self._safe_record_load(model_key, cls_version, (time.perf_counter() - t0_load) * 1000.0)
        except Exception as exc:
            classifier_error = f"Classifier '{model_key}' unavailable: {type(exc).__name__}"

        detector = None
        detector_error: Optional[str] = None
        ae_version = registry.get_lifecycle_record("autoencoder").active_version if include_anomaly_detection else "unknown"
        if include_anomaly_detection:
            try:
                was_ae_loaded = registry.get_lifecycle_record("autoencoder").loaded
                t0_ae = time.perf_counter()
                detector = registry.get_anomaly_detector()
                if not was_ae_loaded:
                    self._safe_record_load("autoencoder", ae_version, (time.perf_counter() - t0_ae) * 1000.0)
            except Exception as exc:
                detector_error = f"Anomaly detector unavailable: {type(exc).__name__}"

        items: List[Dict[str, Any]] = []
        parsed_count = 0
        anomaly_count = 0
        low_confidence_count = 0

        for raw_line in log_lines:
            parsed = parse_log_line(raw_line)
            if parsed is not None:
                parsed_count += 1
                msg_for_analysis = parsed["message"]
                severity = parsed["level"]
            else:
                msg_for_analysis = raw_line.strip()
                severity = None

            # Deterministic rule-based NLP analysis & prioritization
            nlp_analysis = self._error_analyzer.analyze(raw_line)
            nlp_priority = self._error_prioritizer.prioritize(
                message=msg_for_analysis,
                severity=severity,
                category=nlp_analysis.category,
            )

            # ML/DL classification
            if classifier is not None:
                cls_res = classifier.predict(raw_line)
                cls_dict = cls_res.to_dict()
                conf = float(cls_dict.get("confidence_score") or 0.0)
                meta = cls_dict.get("metadata") or {}
                is_oov = bool(meta.get("out_of_vocabulary"))
                low_conf = cls_dict.get("status") != "SUCCESS" or conf < confidence_threshold or is_oov
                if low_conf:
                    low_confidence_count += 1
                effective_lbl = "UNKNOWN" if low_conf else cls_dict.get("predicted_label")
                lat_ms = round(float(cls_dict.get("inference_latency_ms") or 0.0), 4)
                self._safe_record_inference(
                    model_id=model_key,
                    model_version=cls_version,
                    success=(cls_dict.get("status") == "SUCCESS"),
                    latency_ms=lat_ms,
                    low_confidence=low_conf,
                    is_unknown=(effective_lbl == "UNKNOWN"),
                    predicted_label=str(effective_lbl or "UNKNOWN"),
                )
                classification_payload: Dict[str, Any] = {
                    "source": "ml_dl_model",
                    "model_name": cls_dict.get("model_name"),
                    "status": cls_dict.get("status"),
                    "predicted_label": cls_dict.get("predicted_label"),
                    "effective_label": effective_lbl,
                    "confidence_score": round(conf, 4),
                    "is_calibrated": bool(cls_dict.get("is_calibrated")),
                    "low_confidence": low_conf,
                    "class_probabilities": cls_dict.get("class_probabilities") or {},
                    "inference_latency_ms": lat_ms,
                    "error": cls_dict.get("error"),
                }
            else:
                low_confidence_count += 1
                self._safe_record_inference(
                    model_id=model_key,
                    model_version=cls_version,
                    success=False,
                    latency_ms=0.0,
                    low_confidence=True,
                    is_unknown=True,
                    predicted_label="UNAVAILABLE",
                )
                classification_payload = {
                    "source": "ml_dl_model",
                    "model_name": model_key,
                    "status": "UNAVAILABLE",
                    "predicted_label": None,
                    "effective_label": "UNAVAILABLE",
                    "confidence_score": 0.0,
                    "is_calibrated": False,
                    "low_confidence": True,
                    "class_probabilities": {},
                    "inference_latency_ms": 0.0,
                    "error": classifier_error,
                }

            # Optional Autoencoder anomaly detection
            anomaly_payload: Optional[Dict[str, Any]] = None
            if include_anomaly_detection:
                if detector is not None:
                    ae_res = detector.detect(raw_line)
                    ae_dict = ae_res.to_dict()
                    is_anom = bool(ae_dict.get("is_anomaly"))
                    if is_anom:
                        anomaly_count += 1
                    ae_lat = round(float(ae_dict.get("inference_latency_ms") or 0.0), 4)
                    self._safe_record_inference(
                        model_id="autoencoder",
                        model_version=ae_version,
                        success=(ae_dict.get("status") == "SUCCESS"),
                        latency_ms=ae_lat,
                        is_anomaly=is_anom,
                        anomaly_score=ae_dict.get("combined_score"),
                    )
                    anomaly_payload = {
                        "source": "ml_dl_model",
                        "model_name": ae_dict.get("model_name"),
                        "status": ae_dict.get("status"),
                        "is_anomaly": ae_dict.get("is_anomaly"),
                        "severity_status": ae_dict.get("severity_status"),
                        "reconstruction_mse": ae_dict.get("reconstruction_mse"),
                        "threshold": ae_dict.get("threshold"),
                        "threshold_delta": ae_dict.get("threshold_delta"),
                        "combined_score": ae_dict.get("combined_score"),
                        "latent_deviation": ae_dict.get("latent_deviation"),
                        "is_threshold_calibrated": bool(ae_dict.get("is_threshold_calibrated")),
                        "inference_latency_ms": round(float(ae_dict.get("inference_latency_ms") or 0.0), 4),
                        "error": ae_dict.get("error"),
                        "disclaimer": "Unsupervised anomaly score; does not confirm an incident or root cause.",
                    }
                else:
                    anomaly_payload = {
                        "source": "ml_dl_model",
                        "model_name": "autoencoder",
                        "status": "UNAVAILABLE",
                        "is_anomaly": None,
                        "severity_status": "UNAVAILABLE",
                        "error": detector_error,
                        "disclaimer": "Anomaly detector artifacts unavailable.",
                    }

            items.append({
                "raw_line": raw_line,
                "parsed": parsed,
                "rule_based_nlp": {
                    "source": "rule_based_nlp",
                    "category": nlp_analysis.category,
                    "observed_evidence": nlp_analysis.observed_evidence,
                    "possible_interpretation": nlp_analysis.possible_interpretation,
                    "suggested_investigation_steps": nlp_analysis.suggested_investigation_steps,
                    "triage_priority": nlp_priority.priority,
                    "priority_score": nlp_priority.priority_score,
                    "contributing_factors": nlp_priority.contributing_factors,
                    "disclaimer": nlp_analysis.disclaimer,
                },
                "classification": classification_payload,
                "anomaly_detection": anomaly_payload,
            })

        return {
            "total_lines": len(log_lines),
            "parsed_lines": parsed_count,
            "classifier_model": model_key,
            "classifier_available": classifier is not None,
            "anomaly_detector_available": (detector is not None) if include_anomaly_detection else None,
            "anomaly_count": anomaly_count,
            "low_confidence_count": low_confidence_count,
            "items": items,
        }

    def enrich_investigation_context(
        self,
        task_title: str,
        task_description: str,
        evidence_items: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Extracts candidate log/error lines from an engineering task and its RAG evidence
        to provide ML/DL/NLP triage signals for InvestigationOrchestrationService.
        """
        candidate_lines: List[str] = []
        for line in f"{task_title}\n{task_description}".splitlines():
            stripped = line.strip()
            if stripped:
                candidate_lines.append(stripped)
            if len(candidate_lines) >= 10:
                break

        for ev in evidence_items:
            if len(candidate_lines) >= 15:
                break
            excerpt = str(ev.get("excerpt") or "").strip()
            if excerpt:
                first_line = excerpt.splitlines()[0].strip()
                if first_line:
                    candidate_lines.append(first_line)

        if not candidate_lines:
            return {"status": "skipped", "reason": "No text lines available for ML/NLP analysis."}

        result = self.analyze_logs(
            log_lines=candidate_lines[:10],
            classifier_model="naive_bayes",
            include_anomaly_detection=True,
        )
        return {
            "status": "completed",
            "total_lines_analyzed": result["total_lines"],
            "parsed_lines": result["parsed_lines"],
            "classifier_available": result["classifier_available"],
            "anomaly_detector_available": result["anomaly_detector_available"],
            "anomaly_count": result["anomaly_count"],
            "low_confidence_count": result["low_confidence_count"],
            "sample_triage": [
                {
                    "triage_priority": item["rule_based_nlp"]["triage_priority"],
                    "nlp_category": item["rule_based_nlp"]["category"],
                    "ml_effective_label": item["classification"]["effective_label"],
                    "ml_confidence": item["classification"]["confidence_score"],
                    "is_anomaly": (item["anomaly_detection"] or {}).get("is_anomaly"),
                }
                for item in result["items"][:5]
            ],
        }


_SHARED_SERVICE: Optional[OperationalIntelligenceService] = None


def get_shared_intelligence_service() -> OperationalIntelligenceService:
    """Returns a process-wide OperationalIntelligenceService sharing loaded model state."""
    global _SHARED_SERVICE
    with _REGISTRY_LOCK:
        if _SHARED_SERVICE is None:
            _SHARED_SERVICE = OperationalIntelligenceService()
        return _SHARED_SERVICE
