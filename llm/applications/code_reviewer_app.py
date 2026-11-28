"""code_reviewer_app.py - AI Code-Review Assistant Application.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Provides:
- AICodeReviewApp: Performs automated code diff and snippet review, identifying logic bugs,
  reliability hazards, security vulnerabilities, and maintainability concerns.
  Never claims code is 100% secure merely because no defect was discovered.
"""

from typing import Dict, Any, Optional, List
import time

from .base_app import BaseAutoOpsApp, ApplicationResult, InsufficientEvidenceError
from ..structured.schemas import CodeReviewOutput
from ..prompting.autoops_prompts import CODE_REVIEW_TEMPLATE
from ..fundamentals.generation_config import GenerationConfig


class AICodeReviewApp(BaseAutoOpsApp):
    """
    AI Code-Review Assistant Application.
    Audits unified diffs and source code snippets, categorizing findings by severity.
    """

    @property
    def application_name(self) -> str:
        return "ai_code_reviewer"

    def review(
        self,
        code_snippet: Optional[str] = None,
        code_diff: Optional[str] = None,
        file_path: str = "services/module.py",
        language: str = "python",
        change_description: Optional[str] = None,
        review_context: Optional[str] = None,
        security_context: Optional[str] = None,
        provider_name: Optional[str] = None,
        generation_config: Optional[GenerationConfig] = None,
        fallback_providers: Optional[List[str]] = None
    ) -> ApplicationResult[CodeReviewOutput]:
        """
        Audits a code snippet or unified diff.

        Raises:
            InsufficientEvidenceError: If neither code_snippet nor code_diff is provided.
        """
        has_snippet = bool(code_snippet and code_snippet.strip())
        has_diff = bool(code_diff and code_diff.strip())

        if not has_snippet and not has_diff:
            raise InsufficientEvidenceError(
                "Cannot perform code review: Neither 'code_snippet' nor 'code_diff' was provided.",
                missing_inputs=["code_snippet", "code_diff"]
            )

        start_time = time.perf_counter()

        # Build diff / code representation
        effective_code = code_diff.strip() if has_diff else code_snippet.strip()
        desc = change_description.strip() if change_description and change_description.strip() else "Routine code change for inspection."
        if review_context and review_context.strip():
            desc = f"{desc}\n\nReview Focus Context:\n{review_context.strip()}"

        sec_ctx = security_context.strip() if security_context and security_context.strip() else "Standard security and transaction boundaries apply."

        prompt_str = CODE_REVIEW_TEMPLATE.render(
            file_path=file_path.strip(),
            language=language.strip(),
            change_description=desc,
            security_context=sec_ctx,
            code_diff=effective_code
        )

        structured_output, llm_resp = self._execute_prompt_with_schema(
            prompt_text=prompt_str,
            schema_class=CodeReviewOutput,
            provider_name=provider_name,
            generation_config=generation_config,
            fallback_providers=fallback_providers
        )

        latency = time.perf_counter() - start_time

        supplied_evidence = {
            "file_path": file_path.strip(),
            "language": language.strip(),
            "has_diff": has_diff,
            "has_snippet": has_snippet,
            "change_description": desc,
            "security_context": sec_ctx,
        }

        # Clear caveat that absence of findings is not proof of absolute security
        uncertainty = (
            "Automated heuristic review. The absence of reported vulnerabilities does NOT certify "
            "that the code is completely secure, bug-free, or compliant with all security standards."
        )

        severity_counts = {"CRITICAL": 0, "MAJOR": 0, "MINOR": 0, "INFO": 0}
        for finding in structured_output.findings:
            if finding.severity in severity_counts:
                severity_counts[finding.severity] += 1

        return ApplicationResult(
            application_name=self.application_name,
            structured_output=structured_output,
            raw_text=llm_resp.text,
            supplied_evidence=supplied_evidence,
            uncertainty_notes=uncertainty,
            provider_used=llm_resp.provider,
            model_used=llm_resp.model,
            latency_seconds=latency,
            usage=llm_resp.usage,
            metadata={
                "total_findings": len(structured_output.findings),
                "severity_counts": severity_counts,
                "automated_modification": False
            }
        )
