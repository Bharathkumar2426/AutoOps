# AutoOps AI – Phase 7: Retrieval-Augmented Generation (RAG)
## Subphase 7.1: Knowledge Ingestion & Document Representation
## Subphase 7.2: Text Chunking, Embeddings and Vector Storage
## Subphase 7.3: Information Retrieval and Search Strategies
## Subphase 7.4: RAG Pipeline and LLM Integration
## Subphase 7.5: Practical RAG Applications for AutoOps

---

### 1. Architectural Overview

The AutoOps RAG architecture transforms heterogeneous engineering knowledge sources (code, test logs, architecture documentation, configuration files) into searchable, vector-indexed records to ground LLM reasoning in verifiable repository facts.

```
+--------------------------------------------------------------------------------------------------------+
|                                  PHASE 7.1: KNOWLEDGE INGESTION                                        |
|                                                                                                        |
| Engineering Knowledge Source -> SecurityValidator -> LoaderFactory -> TextPreprocessor -> Document    |
| (Code, Docs, Logs, Config)   (Path/Secret Checks) (Text/Code/MD/PDF) (Clean & Indent) (Normalized Doc) |
+---------------------------------------------------+----------------------------------------------------+
                                                    |
                                                    v
+--------------------------------------------------------------------------------------------------------+
|                                  PHASE 7.2: CHUNKING & INDEXING                                        |
|                                                                                                        |
|  [Document] -> BaseChunker (Recursive/Fixed) -> BaseEmbeddingModel -> BaseVectorStore (InMemoryStore)  |
+---------------------------------------------------+----------------------------------------------------+
                                                    |
                                                    v
+--------------------------------------------------------------------------------------------------------+
|                             PHASE 7.3: INFORMATION RETRIEVAL & SEARCH                                  |
|                                                                                                        |
|  Query -> Semantic / Keyword / Hybrid (RRF) -> MetadataFilter -> Reranking -> Top-K RetrievalResult   |
+---------------------------------------------------+----------------------------------------------------+
                                                    |
                                                    v
+--------------------------------------------------------------------------------------------------------+
|                            PHASE 7.4: RAG PIPELINE & LLM INTEGRATION                                   |
|                                                                                                        |
|  Top-K RetrievalResult -> ContextBuilder -> RAGPromptBuilder -> ProviderManager/Mock -> RAGResponse   |
+---------------------------------------------------+----------------------------------------------------+
                                                    |
                                                    v
+--------------------------------------------------------------------------------------------------------+
|                            PHASE 7.5: PRACTICAL ENGINEERING APPLICATIONS                               |
|                                                                                                        |
|  [RepositoryIndexer]                                                                                   |
|  - Safe project directory ingestion & indexing                                                         |
|  - Excludes .env, credentials, secrets, .git, .venv, node_modules, build caches                        |
|                                                                                                        |
|  [Engineering Workflows]                                                                               |
|  - LogInvestigationWorkflow: Parses error logs, aggregates counts, retrieves runbooks                  |
|  - TestFailureInvestigationWorkflow: Correlates pytest assertion breaks with source code               |
|  - CodeUnderstandingWorkflow: Explains architecture, classes, and workflows with file citations        |
|  - DebuggingAssistantWorkflow: Cross-correlates problem descriptions, logs, code, and test results    |
|                                                                                                        |
|  [Audit-Ready Output]                                                                                  |
|  - EngineeringInvestigationReport: Facts vs. Hypotheses separation, source chunks, verification plan   |
|  - Suggested Fix Disclaimer: Clear notice that proposed fixes are recommendations, NOT applied changes |
|  - Command-Line Interface: python -m rag.cli (index, ask, log, test-failure, code, debug, diagnostics) |
+--------------------------------------------------------------------------------------------------------+
```

---

### 2. Practical Engineering Workflows (`rag.workflows`)

AutoOps provides four cohesive, evidence-grounded engineering investigation workflows:

#### A. Intelligent Log Investigation (`LogInvestigationWorkflow`)
- **Input**: Log file path or raw log text; optional specific question.
- **Capabilities**:
  - Automatically identifies error levels, warnings, and repeated patterns using structured log line analysis.
  - Formulates targeted queries to retrieve relevant troubleshooting runbooks and source files.
  - Separates observed facts (e.g. `ConnectionRefusedError on port 6379`) from root-cause hypotheses.
  - References exact supporting files, chunk IDs, and score metrics.

#### B. Intelligent Test-Failure Investigation (`TestFailureInvestigationWorkflow`)
- **Input**: Test failure output, pytest log, or failure details string.
- **Capabilities**:
  - Automatically parses failing test names and exception details.
  - Retrieves related test cases, source code implementation, and relevant runbooks.
  - Correlates test assertions with code paths to propose candidate causes.
  - Formulates reproduction steps and test verification plans.

#### C. Source-Code Understanding (`CodeUnderstandingWorkflow`)
- **Input**: Architectural or code-related question; optional file type filter.
- **Capabilities**:
  - Retrieves relevant classes, methods, functions, and documentation.
  - Explains components and architectural relationships grounded in retrieved context.
  - Explicitly states when available context is insufficient rather than fabricating implementation details.

#### D. Knowledge-Grounded Debugging Assistant (`DebuggingAssistantWorkflow`)
- **Input**: Developer's problem description; optional code, log, or test context hints.
- **Capabilities**:
  - Cross-correlates developer observations against project documentation and source code.
  - Formulates plausible root causes and specific code locations to inspect.
  - Recommends test suites to run and safe verification steps.
  - **Fix Disclaimer**: Explicitly tags all suggested fixes with a safety notice that fixes are proposals and have not been applied.

---

### 3. Real Repository Ingestion (`RepositoryIndexer`)

Provides safe, controlled indexing of local project codebases:
- **Root Protection**: Refuses to index filesystem roots (e.g. `C:\`, `/`) to prevent full-disk scanning or privacy leaks.
- **Strict Exclusions**: Automatically excludes `.env`, secrets, private keys, `.git`, `node_modules`, `.venv`, and build caches.
- **File Size Bounds**: Files exceeding 10MB are rejected to prevent memory exhaustion.
- **Index Persistence**: Saves the vector store index to atomic JSON on disk (e.g. `.autoops/rag_index.json`).

---

### 4. Embedding Architecture, Genuine Semantic Providers & Diagnostics

AutoOps provides modular, transparent embedding resolution distinguishing between genuine semantic vector models and lexical/mock fallbacks:

- **Genuine Semantic Neural Embeddings (`sentence-transformers`)**:
  - Uses `SentenceTransformerEmbeddingModel` powered by Hugging Face `sentence-transformers`.
  - Default model: `all-MiniLM-L6-v2` generating 384-dimensional normalized dense vectors.
  - Generates semantic query and chunk representations where conceptual similarity (e.g. "authentication" and "token refresh") yields high cosine similarity.
  - Requires `sentence-transformers` package: `py -3.12 -m pip install sentence-transformers`.
  - Dependency-injected offline testing supported via mock backends with zero download requirements.

- **Deterministic Lexical/Mock Embeddings (`mock`)**:
  - Uses `MockEmbeddingModel` generating 64-dimensional hash/frequency-based normalized vectors.
  - Provides completely offline, zero-dependency testing and rapid CI test suite execution.

- **Strict Vector Store Dimension Compatibility**:
  - If a user attempts to load an existing 64-dimensional mock index using a 384-dimensional semantic model (or vice versa), `InMemoryVectorStore` and `rag.cli` raise `VectorDimensionMismatchError`.
  - Incompatible indexes are never silently reused, wiped, or corrupted. Clear rebuild instructions are displayed.

- **Embedding Model Factory (`resolve_embedding_model`)**:
  - Resolution priority:
    1. Explicit CLI arguments (`--embedding-provider`, `--embedding-model`, `--embedding-device`).
    2. Environment variables (`AUTOOPS_EMBEDDING_PROVIDER`, `AUTOOPS_EMBEDDING_MODEL`).
    3. Persisted index header inspection (aligns with `dimension`, `embedding_model`, and `is_semantic` in index file).
    4. Safe default fallback: `MockEmbeddingModel`.

- **Transparent Diagnostics (`get_embedding_diagnostics`)**:
  - Fully reports provider (`sentence-transformers` vs. `mock`), model name, vector dimension, device, and `is_semantic` flag (`genuine_semantic` vs. `lexical_mock_fallback`).
  - Reports state explicitly whether retrieved context was produced via genuine semantic embeddings.


---

### 5. Engineering Investigation Report (`EngineeringInvestigationReport`)

Every workflow produces an audit-ready `EngineeringInvestigationReport` containing:
- `title`: Investigation subject.
- `question`: Original problem description or error query.
- `summary`: High-level findings.
- `observed_facts`: Direct facts verified in logs or code.
- `possible_root_causes`: Hypotheses clearly distinguished from facts.
- `supporting_evidence`: Chunks with IDs, source file paths, scores, and excerpts.
- `relevant_files`: Deduplicated file citations.
- `evidence_sufficiency`: `SUFFICIENT`, `PARTIAL`, or `INSUFFICIENT` with explanation.
- `recommended_diagnostic_steps`: Actionable next steps.
- `suggested_fixes`: Conceptual recommendations carrying the safety disclaimer.
- `verification_plan`: Ordered steps to verify hypotheses.
- `provider` / `model` / `is_simulated`: Execution attribution.
- `embedding_diagnostics`: Active embedding nature and limitations.

---

### 6. Command-Line Interface (`rag.cli`)

AutoOps provides a practical CLI entry point supporting both genuine semantic and lexical/mock embeddings:

```bash
# 1. View all available commands
py -3.12 -m rag.cli --help

# 2. Index a local project directory using genuine semantic embeddings (sentence-transformers)
py -3.12 -m rag.cli index --path . --db-path ../AutoOps_rag_index.json --embedding-provider sentence-transformers

# 3. Index a local project directory using offline mock embeddings (default fallback)
py -3.12 -m rag.cli index --path ./my_project --db-path ./my_project/.autoops/rag_index.json --embedding-provider mock

# 4. Ask an engineering question using Gemini and genuine semantic embeddings
py -3.12 -m rag.cli ask --query "How does the RAG architecture work?" --db-path ../AutoOps_rag_index.json --provider gemini

# 5. Investigate a log file or error trace
py -3.12 -m rag.cli log --file logs/app.log --db-path ../AutoOps_rag_index.json
py -3.12 -m rag.cli log --error "ConnectionRefusedError: redis://127.0.0.1:6379"

# 6. Investigate a test failure
py -3.12 -m rag.cli test-failure --error "AssertionError: expected 200, got 500" --test-name test_login

# 7. Understand a code component with file type filtering
py -3.12 -m rag.cli code --query "Explain DatabasePool acquire timeout" --file-type python

# 8. Run the knowledge-grounded debugging assistant
py -3.12 -m rag.cli debug --problem "Intermittent 401 Session expired under load" --context "expiration_minutes = 60"

# 9. Check RAG system and embedding diagnostics (auto-detects index header)
py -3.12 -m rag.cli diagnostics --db-path ../AutoOps_rag_index.json
```

*(Add `--json` to any command for JSON report output).*

---

### 7. Verification & Practical Demonstrations

#### Run Dedicated Phase 7.5 Tests (11 tests):
```bash
py -3.12 -m pytest tests/test_rag_applications.py -v
```

#### Run All RAG Subsystem Tests (94 tests across 7.1, 7.2, 7.3, 7.4, 7.5):
```bash
py -3.12 -m pytest tests/test_rag_ingestion.py tests/test_rag_chunking_embeddings_storage.py tests/test_rag_retrieval.py tests/test_rag_pipeline.py tests/test_rag_applications.py -v
```

#### Run Complete Repository Regression Suite (437 tests):
```bash
py -3.12 -m pytest tests/
```
*Baseline: 437 passed in 8.5s (431 previous tests + 6 new semantic embedding & dimension safety tests).*


#### Run Practical RAG Engineering Demonstrations:
```bash
# Offline execution with deterministic mock provider (default)
py -3.12 rag/examples/practical_rag_demo.py

# Live provider execution (reads OPENAI_API_KEY from environment)
py -3.12 rag/examples/practical_rag_demo.py --provider openai
```

---

### 8. Scope Boundaries & Deferred Capabilities

Phase 7.5 strictly implements **practical engineering investigation workflows, repository indexing, embedding diagnostics, standardized investigation reports, and the CLI interface**.
The following capabilities are intentionally deferred to subsequent roadmap phases:
- Autonomous multi-agent orchestration.
- Automatic source code modification and repair.
- Background monitoring daemons and web dashboards.
