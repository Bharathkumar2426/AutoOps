"""evaluation_repo.py - EvaluationRun Repository.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.1)
"""

from typing import Any, Dict, List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models.evaluation_run import EvaluationRun
from .base import BaseRepository


class EvaluationRunRepository(BaseRepository[EvaluationRun]):
    """Persistence operations for EvaluationRun records."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, EvaluationRun)

    def create_run(
        self,
        project_id: str,
        created_by_user_id: str,
        dataset_id: str,
        dataset_version: str,
        execution_mode: str,
        is_simulated: bool,
        provider_name: str,
        model_name: str,
        status: str,
        passed: bool,
        config_json: Dict[str, Any],
        aggregate_metrics: Dict[str, Any],
        report_json: Dict[str, Any],
        error_info: Optional[str] = None,
    ) -> EvaluationRun:
        run = EvaluationRun(
            project_id=project_id,
            created_by_user_id=created_by_user_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            execution_mode=execution_mode,
            is_simulated=is_simulated,
            provider_name=provider_name,
            model_name=model_name,
            status=status,
            passed=passed,
            config_json=config_json,
            aggregate_metrics=aggregate_metrics,
            report_json=report_json,
            error_info=error_info,
        )
        return self.add(run)

    def list_by_project(
        self,
        project_id: str,
        dataset_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[EvaluationRun]:
        stmt = select(EvaluationRun).where(EvaluationRun.project_id == project_id)
        if dataset_id is not None:
            stmt = stmt.where(EvaluationRun.dataset_id == dataset_id)
        stmt = stmt.order_by(EvaluationRun.created_at.desc()).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())
