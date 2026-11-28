"""model_selection.py - Transparent Deterministic Model Selection and Filtering.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides deterministic filtering and capacity matching for registered LLM models:
1. Multi-criteria filtering by provider, deployment type, model type, and capabilities.
2. Minimum context-window filtering.
3. Best-fit selection finding the most resource-efficient model meeting capacity constraints.
4. Transparent, deterministic selection without speculative quality rankings.
"""

from typing import List, Optional, Dict, Any
from .model_registry import ModelMetadata, ModelRegistry


class ModelSelector:
    """
    Filters and selects models from a ModelRegistry based on operational constraints.
    """

    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def filter_models(
        self,
        provider: Optional[str] = None,
        deployment_type: Optional[str] = None,
        model_type: Optional[str] = None,
        required_capabilities: Optional[List[str]] = None,
        min_context_window: Optional[int] = None
    ) -> List[ModelMetadata]:
        """
        Filters registered models using explicit constraint matching.

        Parameters:
        -----------
        provider: Optional[str]
            e.g. "Meta", "Anthropic", "Google", "OpenAI"
        deployment_type: Optional[str]
            e.g. "open_weights", "hosted_api"
        model_type: Optional[str]
            e.g. "chat", "code", "multimodal"
        required_capabilities: Optional[List[str]]
            e.g. ["code", "tools"]
        min_context_window: Optional[int]
            Minimum required context window size.

        Returns:
        --------
        List[ModelMetadata]: Deterministically sorted matching models.
        """
        all_models = self.registry.list_models()
        matches: List[ModelMetadata] = []

        for m in all_models:
            # Provider filter
            if provider and m.provider.lower() != provider.lower().strip():
                continue

            # Deployment type filter
            if deployment_type and m.deployment_type.lower() != deployment_type.lower().strip():
                continue

            # Model type filter
            if model_type and m.model_type.lower() != model_type.lower().strip():
                continue

            # Minimum context window filter
            if min_context_window is not None and m.context_window < min_context_window:
                continue

            # Capabilities filter
            if required_capabilities:
                model_caps = {c.lower() for c in m.capabilities}
                missing_cap = False
                for req in required_capabilities:
                    if req.lower().strip() not in model_caps:
                        missing_cap = True
                        break
                if missing_cap:
                    continue

            matches.append(m)

        return matches

    def select_best_fit(
        self,
        prompt_tokens: int,
        expected_output_tokens: int = 1000,
        required_capabilities: Optional[List[str]] = None,
        preferred_deployment: Optional[str] = None
    ) -> Optional[ModelMetadata]:
        """
        Selects the smallest context-window model meeting capacity and capability constraints.
        Minimizes excessive resource reservation while ensuring sufficient headroom.

        Parameters:
        -----------
        prompt_tokens: int
            Estimated tokens in the prompt.
        expected_output_tokens: int
            Tokens needed for the generation.
        required_capabilities: Optional[List[str]]
            Required feature flags.
        preferred_deployment: Optional[str]
            Optional deployment preference ("open_weights" or "hosted_api").

        Returns:
        --------
        Optional[ModelMetadata]: Chosen best-fit model or None if no registered model fits.
        """
        total_tokens = prompt_tokens + expected_output_tokens

        candidates = self.filter_models(
            deployment_type=preferred_deployment,
            required_capabilities=required_capabilities,
            min_context_window=total_tokens
        )

        if not candidates and preferred_deployment is not None:
            # Fallback to any deployment type if preferred deployment has no match
            candidates = self.filter_models(
                deployment_type=None,
                required_capabilities=required_capabilities,
                min_context_window=total_tokens
            )

        if not candidates:
            return None

        # Sort by context window ascending (tightest fit first), then by model_id for determinism
        candidates.sort(key=lambda m: (m.context_window, m.model_id))
        return candidates[0]
