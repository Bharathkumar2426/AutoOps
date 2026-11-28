"""output_parser.py - Reusable Output Parser with Schema Validation and Bounded Correction.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- StructuredOutputParser: Parses raw LLM text into validated Pydantic model instances.
- get_format_instructions: Generates schema guidance for model prompts.
- parse_with_retry: Bounded retry loop re-prompting with validation errors on schema failures.
"""

import json
from typing import Type, TypeVar, Optional, Any, Dict, List
from pydantic import BaseModel, ValidationError

from .validators import parse_json_markdown, JSONParseError, SchemaValidationError
from ..providers.base import BaseLLMProvider, LLMRequest, LLMResponse, ChatMessage

T = TypeVar("T", bound=BaseModel)


class StructuredOutputParser:
    """
    Parses LLM responses into strictly validated Pydantic schema instances.
    """

    def __init__(self, schema_class: Type[T]):
        self.schema_class = schema_class

    def get_format_instructions(self) -> str:
        """Generates standard JSON schema instructions for injection into system or user prompts."""
        schema_json = json.dumps(self.schema_class.model_json_schema(), indent=2)
        return (
            "You MUST respond with a valid JSON object adhering strictly to the schema below.\n"
            "Do NOT include conversational filler, preamble, or commentary outside the JSON.\n\n"
            f"JSON Schema:\n```json\n{schema_json}\n```\n"
        )

    def parse(self, text: str) -> T:
        """
        Parses raw text into the target schema instance.
        Raises:
            JSONParseError: If text does not contain extractable JSON.
            SchemaValidationError: If JSON violates the schema constraints or missing fields.
        """
        raw_json = parse_json_markdown(text)

        if not isinstance(raw_json, dict):
            raise SchemaValidationError(
                f"Expected top-level JSON object (dict), got {type(raw_json).__name__}.",
                data=raw_json
            )

        try:
            return self.schema_class.model_validate(raw_json)
        except ValidationError as val_err:
            error_details = []
            for err in val_err.errors():
                loc = ".".join(str(p) for p in err.get("loc", []))
                msg = err.get("msg", "Validation error")
                err_type = err.get("type", "value_error")
                error_details.append({"field": loc, "message": msg, "type": err_type})

            raise SchemaValidationError(
                f"Schema validation failed with {len(error_details)} errors: "
                + "; ".join(f"{e['field']}: {e['message']}" for e in error_details),
                errors=error_details,
                data=raw_json
            ) from val_err

    def parse_with_retry(
        self,
        provider: BaseLLMProvider,
        request: LLMRequest,
        max_retries: int = 2
    ) -> T:
        """
        Sends request to provider, validates the response, and performs bounded correction
        re-prompts if JSON parsing or schema validation fails.
        """
        attempts = 0
        current_request = request
        last_error: Optional[Exception] = None

        while attempts <= max_retries:
            attempts += 1
            response = provider.generate(current_request)

            try:
                return self.parse(response.text)
            except (JSONParseError, SchemaValidationError) as exc:
                last_error = exc
                if attempts > max_retries:
                    break

                # Build a corrective prompt explaining the exact error
                error_msg = str(exc)
                correction_prompt = (
                    f"Your previous response failed validation with the following error:\n{error_msg}\n\n"
                    f"Please correct the JSON and return only a valid JSON object matching the required schema:\n"
                    f"{self.get_format_instructions()}\n"
                )

                # Append corrective instruction to conversation
                existing_msgs = current_request.get_messages()
                updated_msgs = list(existing_msgs)
                updated_msgs.append(ChatMessage(role="assistant", content=response.text))
                updated_msgs.append(ChatMessage(role="user", content=correction_prompt))

                current_request = LLMRequest(
                    messages=updated_msgs,
                    model=current_request.model,
                    config=current_request.config,
                    timeout=current_request.timeout,
                    metadata=current_request.metadata
                )

        if last_error:
            raise last_error
        raise SchemaValidationError("Failed to parse structured output after retries.")
