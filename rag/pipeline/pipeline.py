"""pipeline.py - Complete Retrieval-Augmented Generation Pipeline.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.4)

Provides:
- RAGPipeline: End-to-end orchestration coordinating:
  1. Query validation.
  2. Multi-strategy retrieval (semantic, keyword, hybrid) with metadata filtering.
  3. Bounded context assembly and untrusted data demarcation.
  4. Template-driven prompt generation.
  5. LLM provider integration with safe fallbacks and explicit simulation tracking.
  6. Structured fact/hypothesis extraction and evidence-aware RAGResponse generation.
- DeterministicMockLLMProvider: Offline mock provider for testing and offline demos.
"""

from typing import List, Dict, Any, Optional
import os
import time
import re
import logging

from rag.retrieval.service import RetrievalService
from rag.retrieval.models import RetrievalResult, RetrievalStrategy
from rag.retrieval.base import InvalidQueryError
from rag.pipeline.models import RAGResponse
from rag.pipeline.context_builder import ContextBuilder
from rag.pipeline.prompt_builder import RAGPromptBuilder

from llm.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    UsageInfo,
)
from llm.providers.manager import ProviderManager
from llm.providers.config import ProviderConfig
from llm.fundamentals.generation_config import GenerationConfig

logger = logging.getLogger(__name__)


class DeterministicMockLLMProvider(BaseLLMProvider):
    """
    Deterministic, offline mock LLM provider for safe test execution and local demonstrations.
    
    Explicitly marks all outputs as simulated.
    """

    def __init__(self, name: str = "mock-offline", model: str = "autoops-mock-rag-v1"):
        super().__init__(name=name, config=ProviderConfig(provider="mock", model=model))

    def check_availability(self) -> bool:
        return True

    def generate(self, request: LLMRequest) -> LLMResponse:
        prompt_text = request.get_prompt_text()
        
        # Check if the prompt contains instructions to investigate or explain
        is_log = "INVESTIGATE SYSTEM OR TEST LOG ERROR" in prompt_text
        is_code = "SOURCE CODE AND ARCHITECTURE EXPLANATION" in prompt_text
        is_test = "TEST FAILURE ROOT-CAUSE INVESTIGATION" in prompt_text

        # Extract evidence chunks from prompt text
        chunks = re.findall(r'<evidence_chunk id="([^"]+)" source="([^"]+)"[^>]*>(.*?)</evidence_chunk>', prompt_text, re.DOTALL)
        
        if not chunks:
            simulated_text = (
                "[SIMULATED MOCK RESPONSE]\n"
                "FINDINGS: The provided evidence is insufficient to answer the query conclusively. "
                "No matching repository chunks were found in the knowledge base.\n\n"
                "RECOMMENDED ACTIONS:\n"
                "1. Verify that the relevant project files or logs are ingested and indexed.\n"
                "2. Check query spelling or widen retrieval filters."
            )
        elif is_log:
            c_ids = [c[0] for c in chunks]
            sources = list(dict.fromkeys(c[1] for c in chunks))
            simulated_text = (
                "[SIMULATED MOCK RESPONSE]\n"
                f"FINDINGS: Observed error logs indicate an operational failure referenced in {', '.join(sources)} "
                f"(Chunks: {', '.join(c_ids)}).\n\n"
                "FACTS OBSERVED:\n"
                f"- Connection or execution failure recorded in log stream ({sources[0]}).\n"
                "- Retry policy was engaged before final test session abort.\n\n"
                "HYPOTHESES (POSSIBLE CAUSES):\n"
                "1. Dependency service (e.g., Redis or database) was not running or blocked on localhost port.\n"
                "2. Network socket timeout occurred during connection handshake.\n\n"
                "RECOMMENDED ACTIONS:\n"
                "1. Verify dependent service daemon status prior to test execution.\n"
                "2. Review connection string parameters in the environment configuration."
            )
        elif is_code:
            sources = list(dict.fromkeys(c[1] for c in chunks))
            simulated_text = (
                "[SIMULATED MOCK RESPONSE]\n"
                f"FINDINGS: The requested component is implemented in {', '.join(sources)}.\n\n"
                "FACTS OBSERVED:\n"
                f"- Component class and methods are defined in {sources[0]}.\n"
                "- Token signing and verification logic uses configured secret keys.\n\n"
                "HYPOTHESES (POSSIBLE CAUSES):\n"
                "1. Token expiration may occur if expiration_minutes is configured too short.\n\n"
                "RECOMMENDED ACTIONS:\n"
                "1. Inspect service initialization arguments in source code.\n"
                "2. Validate that environment secrets are properly loaded."
            )
        elif is_test:
            sources = list(dict.fromkeys(c[1] for c in chunks))
            simulated_text = (
                "[SIMULATED MOCK RESPONSE]\n"
                f"FINDINGS: Test failure correlates with dependency failure in {', '.join(sources)}.\n\n"
                "FACTS OBSERVED:\n"
                f"- Test session aborted due to unrecoverable dependency error.\n"
                "- Stack trace references connection runner module.\n\n"
                "HYPOTHESES (POSSIBLE CAUSES):\n"
                "1. Test harness expected live dependency that was offline in test environment.\n\n"
                "RECOMMENDED ACTIONS:\n"
                "1. Mock external network connection in test setup.\n"
                "2. Run local service before executing test runner."
            )
        else:
            sources = list(dict.fromkeys(c[1] for c in chunks))
            simulated_text = (
                "[SIMULATED MOCK RESPONSE]\n"
                f"FINDINGS: Answer derived from repository evidence in {', '.join(sources)}.\n\n"
                "FACTS OBSERVED:\n"
                f"- Found relevant documentation/code in {sources[0]}.\n\n"
                "HYPOTHESES (POSSIBLE CAUSES):\n"
                f"1. Behavior may stem from configuration mismatch or logic paths in {sources[0]}.\n\n"
                "RECOMMENDED ACTIONS:\n"
                "1. Review source documents for complete implementation details."
            )

        return LLMResponse(
            text=simulated_text,
            provider=self.name,
            model=self.config.model,
            usage=UsageInfo(input_tokens=len(prompt_text.split()), output_tokens=len(simulated_text.split())),
            finish_reason="stop",
            latency_seconds=0.01,
            metadata={"simulated": True},
        )


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation (RAG) Pipeline.
    
    Coordinates:
    1. Query validation.
    2. Knowledge retrieval via RetrievalService (semantic, keyword, hybrid).
    3. Metadata filtering and candidate ranking.
    4. Context assembly and untrusted data security demarcation via ContextBuilder.
    5. Prompt construction via RAGPromptBuilder.
    6. LLM generation through ProviderManager or fallback DeterministicMockLLMProvider.
    7. Evidence-aware RAGResponse packaging with source attribution.
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        provider_manager: Optional[ProviderManager] = None,
        default_provider: Optional[str] = None,
        context_builder: Optional[ContextBuilder] = None,
        prompt_builder: Optional[RAGPromptBuilder] = None,
        generation_config: Optional[GenerationConfig] = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.provider_manager = provider_manager
        self.default_provider = default_provider or os.environ.get("AUTOOPS_LLM_PROVIDER")
        self.context_builder = context_builder or ContextBuilder()
        self.prompt_builder = prompt_builder or RAGPromptBuilder()
        self.generation_config = generation_config or GenerationConfig(temperature=0.1, max_output_tokens=1024)

        # Fallback offline mock provider when no live provider is registered
        self._mock_provider = DeterministicMockLLMProvider()

    def query(
        self,
        query: str,
        task_type: str = "general",  # "general", "log_investigation", "code_understanding", "test_failure"
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> RAGResponse:
        """
        Executes end-to-end RAG workflow for a user engineering query.
        """
        start_time = time.time()

        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("Query must be a non-empty string.")
        clean_query = query.strip()

        # Step 1: Retrieval
        candidates: List[RetrievalResult] = []
        try:
            candidates = self.retrieval_service.search(
                query=clean_query,
                strategy=strategy,
                top_k=top_k,
                min_score=min_score,
                filters=filters,
                rerank=rerank,
            )
        except Exception as e:
            logger.error(f"Retrieval error during RAG query: {e}")
            raise

        # Step 2: Context Preparation
        context_str, used_sources, used_chunk_ids = self.context_builder.build_context(candidates)

        # Determine evidence sufficiency
        if not candidates or not used_sources:
            evidence_sufficiency = "insufficient"
            warnings = ["No relevant repository evidence was found in the knowledge base for this query."]
        else:
            top_score = max(c.score for c in candidates)
            is_low_score = False
            if strategy == RetrievalStrategy.SEMANTIC and top_score < 0.1:
                is_low_score = True
            elif strategy == RetrievalStrategy.KEYWORD and top_score < 1.0:
                is_low_score = True
            elif strategy == RetrievalStrategy.HYBRID and top_score < 0.005:
                is_low_score = True

            if is_low_score:
                evidence_sufficiency = "partial"
                warnings = ["Retrieved evidence has relatively low similarity scores; context may be incomplete."]
            else:
                evidence_sufficiency = "sufficient"
                warnings = []

        # Step 3: Prompt Construction
        if task_type == "log_investigation":
            prompt = self.prompt_builder.build_log_investigation_prompt(clean_query, context_str)
        elif task_type == "code_understanding":
            prompt = self.prompt_builder.build_code_understanding_prompt(clean_query, context_str)
        elif task_type == "test_failure":
            prompt = self.prompt_builder.build_test_failure_prompt(clean_query, context_str)
        else:
            prompt = self.prompt_builder.build_general_prompt(clean_query, context_str)

        # Step 4: LLM Generation
        target_provider = provider or self.default_provider or os.environ.get("AUTOOPS_LLM_PROVIDER")
        llm_response, is_simulated = self._generate_response(prompt, target_provider, model)

        if "fallback_from_error" in llm_response.metadata:
            prov_name = target_provider or "default"
            warnings.append(
                f"Provider '{prov_name}' execution failed ({llm_response.metadata['fallback_from_error']}); fell back to deterministic mock."
            )

        # Step 5: Extract structured sections (facts, hypotheses, actions)
        facts, hypotheses, actions = self._parse_structured_sections(llm_response.text, clean_query, candidates)

        latency = time.time() - start_time

        exec_metadata: Dict[str, Any] = {
            "task_type": task_type,
            "retrieved_chunk_count": len(candidates),
            "used_chunk_count": len(used_chunk_ids),
            "top_k": top_k,
            "reranked": rerank,
            "input_tokens": llm_response.usage.input_tokens if llm_response.usage else None,
            "output_tokens": llm_response.usage.output_tokens if llm_response.usage else None,
        }
        if "fallback_from_error" in llm_response.metadata:
            exec_metadata["provider_error"] = llm_response.metadata["fallback_from_error"]

        return RAGResponse(
            query=clean_query,
            answer=llm_response.text,
            evidence=candidates,
            sources=used_sources,
            chunk_ids=used_chunk_ids,
            retrieval_strategy=strategy,
            evidence_sufficiency=evidence_sufficiency,
            facts=facts,
            hypotheses=hypotheses,
            recommended_actions=actions,
            warnings=warnings,
            provider=llm_response.provider,
            model=llm_response.model,
            is_simulated=is_simulated,
            latency_seconds=round(latency, 4),
            execution_metadata=exec_metadata,
        )

    def _generate_response(
        self,
        prompt: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[LLMResponse, bool]:
        """
        Dispatches request to configured provider or fallback mock.
        Returns (LLMResponse, is_simulated_bool).
        """
        req = LLMRequest(
            prompt=prompt,
            model=model,
            config=self.generation_config,
        )

        # Check if ProviderManager is supplied and has available providers
        if self.provider_manager:
            target = provider or self.default_provider or os.environ.get("AUTOOPS_LLM_PROVIDER")
            try:
                # If specific or default provider exists in manager, use it
                if target:
                    resp = self.provider_manager.generate(req, provider_name=target)
                    is_sim = "mock" in resp.provider.lower() or "simulated" in str(resp.metadata)
                    return resp, is_sim
                elif self.provider_manager.list_providers():
                    resp = self.provider_manager.generate(req)
                    is_sim = "mock" in resp.provider.lower() or "simulated" in str(resp.metadata)
                    return resp, is_sim
            except ProviderError as pe:
                logger.warning(f"Live provider execution failed ({pe}); falling back to deterministic mock.")
                resp = self._mock_provider.generate(req)
                resp.metadata["fallback_from_error"] = str(pe)
                return resp, True

        # Fallback to deterministic mock provider
        resp = self._mock_provider.generate(req)
        return resp, True

    def _parse_structured_sections(
        self,
        text: str,
        query: str,
        evidence: List[RetrievalResult],
    ) -> tuple[List[str], List[str], List[str]]:
        """
        Extracts structured bullet points for facts, hypotheses, and actions from response text.
        """
        facts: List[str] = []
        hypotheses: List[str] = []
        actions: List[str] = []

        lines = text.splitlines()
        current_section = None

        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue

            upper_line = line_str.upper()
            if "FACT" in upper_line and ":" in upper_line:
                current_section = "facts"
                continue
            elif "HYPOTHES" in upper_line and ":" in upper_line:
                current_section = "hypotheses"
                continue
            elif ("ACTION" in upper_line or "RECOMMEND" in upper_line) and ":" in upper_line:
                current_section = "actions"
                continue

            # Check for bullet / numbered lines
            if line_str.startswith(("-", "*", "•")) or re.match(r"^\d+\.", line_str):
                item = re.sub(r"^[-*•\d.]+\s*", "", line_str).strip()
                if not item:
                    continue
                if current_section == "facts":
                    facts.append(item)
                elif current_section == "hypotheses":
                    hypotheses.append(item)
                elif current_section == "actions":
                    actions.append(item)

        # If sections weren't explicitly formatted by provider, generate baseline attributions
        if not facts and evidence:
            for ev in evidence[:2]:
                first_line = ev.text.splitlines()[0][:90] if ev.text else ""
                facts.append(f"Observed in {ev.source_path}: '{first_line}'")

        if not actions:
            actions.append("Inspect cited source files to verify runtime configuration and logic.")

        return facts, hypotheses, actions
