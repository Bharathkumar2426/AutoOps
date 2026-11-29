"""model_registry.py - Extensible Model Metadata Registry for LLM Ecosystem.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides metadata registration, lookup, and inventory for major LLM providers:
1. ModelMetadata: Dataclass recording context windows, deployment types, and capabilities.
2. ModelRegistry: In-memory registry with duplicate validation, lookup, and listing.
3. Representative Configurable Models:
   - OpenAI (GPT-4o, GPT-4o-mini)
   - Anthropic (Claude 3.5 Sonnet, Claude 3.5 Haiku)
   - Google (Gemini 2.5 Flash, Gemini 1.5 Pro, Gemini 1.5 Flash)
   - Meta (Llama 3.1 8B Instruct, Llama 3.1 70B Instruct)
   - Qwen (Qwen 2.5 Coder 32B Instruct)

IMPORTANT DISCLAIMER:
Metadata reflects representative architecture profiles. It does NOT assert live API
status, verified pricing, or active cloud provider credentials.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict


@dataclass
class ModelMetadata:
    """Metadata describing an LLM model and its operational parameters."""
    model_id: str
    display_name: str
    provider: str
    model_family: str
    model_type: str  # "chat", "code", "multimodal", "reasoning"
    context_window: int
    max_output_tokens: int
    deployment_type: str  # "hosted_api", "open_weights", "local_edge"
    capabilities: List[str] = field(default_factory=list)
    description: str = ""
    status: str = "available"  # "available", "preview", "offline"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelRegistry:
    """
    Extensible registry for model metadata management.
    """

    def __init__(self, load_defaults: bool = True):
        self._models: Dict[str, ModelMetadata] = {}
        if load_defaults:
            self.load_default_models()

    def register_model(self, metadata: ModelMetadata, overwrite: bool = False) -> None:
        """
        Registers a new model in the registry.

        Parameters:
        -----------
        metadata: ModelMetadata
            The model specification.
        overwrite: bool
            Whether to overwrite an existing entry with the same model_id.
        """
        if not isinstance(metadata, ModelMetadata):
            raise TypeError(f"Expected ModelMetadata instance, got {type(metadata).__name__}")

        model_id = metadata.model_id.lower().strip()
        if not model_id:
            raise ValueError("model_id cannot be empty.")

        if model_id in self._models and not overwrite:
            raise ValueError(
                f"Model '{model_id}' is already registered. Set overwrite=True to replace it."
            )

        self._models[model_id] = metadata

    def get_model(self, model_id: str) -> ModelMetadata:
        """Retrieves model metadata by model_id (case-insensitive)."""
        key = (model_id or "").lower().strip()
        if key not in self._models:
            raise KeyError(
                f"Model '{model_id}' not found in registry. "
                f"Available models: {sorted(list(self._models.keys()))}"
            )
        return self._models[key]

    def has_model(self, model_id: str) -> bool:
        """Checks if a model is registered."""
        return (model_id or "").lower().strip() in self._models

    def unregister_model(self, model_id: str) -> bool:
        """Removes a model from the registry."""
        key = (model_id or "").lower().strip()
        if key in self._models:
            del self._models[key]
            return True
        return False

    def list_models(self) -> List[ModelMetadata]:
        """Returns all registered models sorted by model_id."""
        return [self._models[k] for k in sorted(self._models.keys())]

    def load_default_models(self) -> None:
        """Populates the registry with representative configurable industry models."""
        defaults = [
            # OpenAI
            ModelMetadata(
                model_id="openai/gpt-4o",
                display_name="GPT-4o",
                provider="OpenAI",
                model_family="GPT-4",
                model_type="multimodal",
                context_window=128000,
                max_output_tokens=4096,
                deployment_type="hosted_api",
                capabilities=["chat", "code", "json", "tools", "vision"],
                description="High-intelligence multimodal flagship model for complex coding and triage."
            ),
            ModelMetadata(
                model_id="openai/gpt-4o-mini",
                display_name="GPT-4o Mini",
                provider="OpenAI",
                model_family="GPT-4",
                model_type="multimodal",
                context_window=128000,
                max_output_tokens=4096,
                deployment_type="hosted_api",
                capabilities=["chat", "code", "json", "tools"],
                description="Fast, low-latency, cost-efficient model for high-volume log parsing."
            ),
            # Anthropic
            ModelMetadata(
                model_id="anthropic/claude-3-5-sonnet",
                display_name="Claude 3.5 Sonnet",
                provider="Anthropic",
                model_family="Claude-3.5",
                model_type="multimodal",
                context_window=200000,
                max_output_tokens=8192,
                deployment_type="hosted_api",
                capabilities=["chat", "code", "json", "tools", "vision"],
                description="State-of-the-art coding and architectural reasoning model."
            ),
            ModelMetadata(
                model_id="anthropic/claude-3-5-haiku",
                display_name="Claude 3.5 Haiku",
                provider="Anthropic",
                model_family="Claude-3.5",
                model_type="chat",
                context_window=200000,
                max_output_tokens=8192,
                deployment_type="hosted_api",
                capabilities=["chat", "code", "json", "tools"],
                description="Rapid response model for real-time alerting and incident tagging."
            ),
            # Google
            ModelMetadata(
                model_id="google/gemini-2-5-flash",
                display_name="Gemini 2.5 Flash",
                provider="Google",
                model_family="Gemini-2.5",
                model_type="multimodal",
                context_window=1000000,
                max_output_tokens=8192,
                deployment_type="hosted_api",
                capabilities=["chat", "code", "json", "tools", "long_context"],
                description="High-speed, cost-efficient model optimized for developer workflows and high-frequency operations."
            ),
            ModelMetadata(
                model_id="gemini-2.5-flash",
                display_name="Gemini 2.5 Flash",
                provider="Google",
                model_family="Gemini-2.5",
                model_type="multimodal",
                context_window=1000000,
                max_output_tokens=8192,
                deployment_type="hosted_api",
                capabilities=["chat", "code", "json", "tools", "long_context"],
                description="High-speed, cost-efficient model optimized for developer workflows and high-frequency operations."
            ),
            ModelMetadata(
                model_id="google/gemini-1-5-pro",
                display_name="Gemini 1.5 Pro",
                provider="Google",
                model_family="Gemini-1.5",
                model_type="multimodal",
                context_window=2000000,
                max_output_tokens=8192,
                deployment_type="hosted_api",
                capabilities=["chat", "code", "json", "tools", "audio", "video", "long_context"],
                description="Ultra-long context model capable of ingesting entire repositories and massive log dumps."
            ),
            ModelMetadata(
                model_id="google/gemini-1-5-flash",
                display_name="Gemini 1.5 Flash",
                provider="Google",
                model_family="Gemini-1.5",
                model_type="multimodal",
                context_window=1000000,
                max_output_tokens=8192,
                deployment_type="hosted_api",
                capabilities=["chat", "code", "json", "tools", "long_context"],
                description="Lightweight long-context model optimized for high-frequency operations."
            ),
            # Meta
            ModelMetadata(
                model_id="meta/llama-3-1-8b-instruct",
                display_name="Llama 3.1 8B Instruct",
                provider="Meta",
                model_family="Llama-3.1",
                model_type="chat",
                context_window=128000,
                max_output_tokens=4096,
                deployment_type="open_weights",
                capabilities=["chat", "code", "json", "tools"],
                description="Open-weight 8B parameter model suitable for local edge deployment and private VPCs."
            ),
            ModelMetadata(
                model_id="meta/llama-3-1-70b-instruct",
                display_name="Llama 3.1 70B Instruct",
                provider="Meta",
                model_family="Llama-3.1",
                model_type="chat",
                context_window=128000,
                max_output_tokens=4096,
                deployment_type="open_weights",
                capabilities=["chat", "code", "json", "tools"],
                description="High-capacity open-weight model rivaling proprietary hosted tiers."
            ),
            # Qwen
            ModelMetadata(
                model_id="qwen/qwen-2-5-coder-32b-instruct",
                display_name="Qwen 2.5 Coder 32B Instruct",
                provider="Qwen",
                model_family="Qwen-2.5",
                model_type="code",
                context_window=128000,
                max_output_tokens=8192,
                deployment_type="open_weights",
                capabilities=["chat", "code", "json", "tools"],
                description="Specialized code and test generation open-weight model."
            ),
        ]

        for m in defaults:
            self.register_model(m, overwrite=True)
