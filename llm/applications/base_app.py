"""base_app.py - Common Architecture for AutoOps LLM Applications.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Provides:
- BaseAutoOpsApp: Reusable base class uniting ProviderManager, prompt templates,
  structured output schemas, bounded retries, and evidence preservation.
- ApplicationResult: Standardized container encapsulating:
  * Raw and structured output
  * Preserved input evidence (facts vs hypotheses separation)
  * Confidence and uncertainty metrics
  * Telemetry (provider, model, latency, tokens)
- ApplicationError & InsufficientEvidenceError: Specific error handling hierarchy.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, TypeVar, Generic, Type
from dataclasses import dataclass, field
import time
from pydantic import BaseModel

from ..providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    UsageInfo,
)
from ..providers.manager import ProviderManager, create_default_provider_manager
from ..fundamentals.generation_config import GenerationConfig
from ..prompting.templates import PromptTemplate
from ..structured.output_parser import StructuredOutputParser
from ..structured.validators import JSONParseError, SchemaValidationError

T = TypeVar("T", bound=BaseModel)


class ApplicationError(ProviderError):
    """Base exception for AutoOps application errors."""
    pass


class InsufficientEvidenceError(ApplicationError):
    """Raised when an application is invoked with empty or inadequate evidence."""
    def __init__(self, message: str, missing_inputs: Optional[List[str]] = None):
        super().__init__(message)
        self.missing_inputs = missing_inputs or []


@dataclass
class ApplicationResult(Generic[T]):
    """
    Standardized, consumption-ready output from an AutoOps LLM application.
    Separates supplied evidence from AI interpretation.
    """
    application_name: str
    structured_output: Optional[T]
    raw_text: str
    supplied_evidence: Dict[str, Any]
    uncertainty_notes: Optional[str] = None
    provider_used: str = ""
    model_used: str = ""
    latency_seconds: float = 0.0
    usage: Optional[UsageInfo] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the result to a dictionary for API/CLI consumption."""
        structured_dict = None
        if self.structured_output is not None:
            if hasattr(self.structured_output, "model_dump"):
                structured_dict = self.structured_output.model_dump()
            elif hasattr(self.structured_output, "to_dict"):
                structured_dict = self.structured_output.to_dict()

        return {
            "application_name": self.application_name,
            "structured_output": structured_dict,
            "raw_text": self.raw_text,
            "supplied_evidence": self.supplied_evidence,
            "uncertainty_notes": self.uncertainty_notes,
            "provider_used": self.provider_used,
            "model_used": self.model_used,
            "latency_seconds": self.latency_seconds,
            "usage": self.usage.to_dict() if self.usage else None,
            "metadata": self.metadata,
        }


class BaseAutoOpsApp(ABC):
    """
    Abstract foundation for all AutoOps practical LLM applications.
    """

    def __init__(
        self,
        provider_manager: Optional[ProviderManager] = None,
        default_provider: Optional[str] = None,
        default_model: Optional[str] = None
    ):
        self.provider_manager = provider_manager or create_default_provider_manager()
        self.default_provider = default_provider
        self.default_model = default_model

    @property
    @abstractmethod
    def application_name(self) -> str:
        """Name of the application for telemetry and auditing."""
        pass

    def _execute_prompt_with_schema(
        self,
        prompt_text: str,
        schema_class: Type[T],
        provider_name: Optional[str] = None,
        generation_config: Optional[GenerationConfig] = None,
        fallback_providers: Optional[List[str]] = None,
        max_retries: int = 1
    ) -> tuple[T, LLMResponse]:
        """
        Executes a prompt requesting a structured output schema, utilizing bounded retries
        and the central ProviderManager.
        """
        parser = StructuredOutputParser(schema_class)
        full_prompt = f"{prompt_text.strip()}\n\n{parser.get_format_instructions()}"

        active_provider_name = provider_name or self.default_provider or self.provider_manager.default_provider
        provider = self.provider_manager.get_provider(active_provider_name)
        resolved_provider_name = provider.provider_name

        gen_cfg = generation_config or GenerationConfig.deterministic(max_output_tokens=1024)

        req = LLMRequest(
            prompt=full_prompt,
            model=self.default_model,
            config=gen_cfg,
            metadata={"application": self.application_name}
        )

        attempts = 0
        last_error: Optional[Exception] = None

        while attempts <= max_retries:
            attempts += 1
            response = self.provider_manager.generate(
                request=req,
                provider_name=active_provider_name,
                fallback_providers=fallback_providers
            )

            try:
                parsed_schema = parser.parse(response.text)
                return parsed_schema, response
            except (JSONParseError, SchemaValidationError) as exc:
                last_error = exc
                if attempts > max_retries:
                    break
                # Re-prompt with validation correction
                correction = (
                    f"Your output failed validation: {str(exc)}\n"
                    f"Please correct the JSON adhering strictly to the schema:\n"
                    f"{parser.get_format_instructions()}"
                )
                req = LLMRequest(
                    prompt=f"{full_prompt}\n\n[CORRECTION REQUIRED]: {correction}",
                    model=self.default_model,
                    config=gen_cfg,
                    metadata={"application": self.application_name, "attempt": attempts}
                )

        if last_error:
            raise ApplicationError(
                f"Application '{self.application_name}' failed schema validation after {max_retries + 1} attempts: {last_error}",
                provider=resolved_provider_name,
                original_error=last_error
            )
        raise ApplicationError(
            f"Application '{self.application_name}' failed to generate valid structured response.",
            provider=resolved_provider_name
        )
