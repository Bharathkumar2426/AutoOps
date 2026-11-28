# AutoOps AI – Phase 5: NLP & Transformers
## Subphase 5.1: NLP Fundamentals & Text Preprocessing

This module provides the foundational natural language processing (NLP) and preprocessing pipeline for software logs in the AutoOps AI platform.

---

### 1. Components Overview

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **`TextCleaner`** | `nlp.preprocessing.text_cleaner` | Unicode NFKD normalization, whitespace cleanup, casing normalization, and domain entity masking (`<IP>`, `<HEX>`, `<PATH>`, `<DURATION>`, `<NUM>`). |
| **`filter_stop_words`** | `nlp.preprocessing.stop_words` | Stop-word filtering with operational token preservation. |
| **`CRITICAL_OPERATIONAL_TOKENS`** | `nlp.preprocessing.stop_words` | Set of 25+ essential tokens (`not`, `failed`, `down`, `error`, etc.) protected against removal. |
| **`PorterStemmer`** | `nlp.preprocessing.stem_lemmatize` | Pure-Python, deterministic implementation of the 1980 Porter Stemming algorithm. Operates 100% offline with zero external dependencies. |
| **`StemLemmatizeProcessor`** | `nlp.preprocessing.stem_lemmatize` | Unified manager for stemming and WordNet lemmatization. Safely handles missing local WordNet corpora without unverified claims. |
| **`LogPreprocessor`** | `nlp.preprocessing.log_preprocessor` | End-to-end pipeline returning structured `ProcessedLog` dataclass instances. |

---

### 2. How to Use the Integrated Pipeline

```python
from nlp.preprocessing import LogPreprocessor

# Initialize pipeline
pipeline = LogPreprocessor(
    lowercase=True,
    mask_entities=True,
    remove_stop_words=True,
    preserve_operational_tokens=True,
    stem=False
)

# Preprocess a single log message
raw_log = "Database connection pool exhausted: 18 of 20 connections in use at 10.0.1.25:5432 after 4120ms"
processed = pipeline.preprocess(raw_log)

print("Masked Message:", processed.masked_message)
# -> "database connection pool exhausted: <NUM> of <NUM> connections in use at <IP>:<NUM> after <DURATION>"

print("Tokens:", processed.tokens)
# -> ['database', 'connection', 'pool', 'exhausted', '<NUM>', '<NUM>', 'connections', 'use', '<IP>', '<NUM>', '<DURATION>']

print("Extracted Entities:", processed.entities_found)
# -> {'duration': ['4120ms'], 'path': [], 'ip': ['10.0.1.25'], 'hex': [], 'num': ['18', '20', '5432']}
```

---

### 3. Examples of Raw Logs and Processed Outputs

| Raw Input Log | Masked & Normalized Representation | Filtered & Protected Tokens |
| :--- | :--- | :--- |
| `HTTP 502 Bad Gateway: upstream server 10.0.3.15:8080 failed to respond within 10000ms` | `http <NUM> bad gateway: upstream server <IP>:<NUM> failed to respond within <DURATION>` | `['http', '<NUM>', 'bad', 'gateway', 'upstream', 'server', '<IP>', '<NUM>', 'failed', 'respond', '<DURATION>']` |
| `Authentication failed: invalid token signature for user_id=402 from IP 192.168.1.10` | `authentication failed: invalid token signature for user_id=<NUM> from ip <IP>` | `['authentication', 'failed', 'invalid', 'token', 'signature', 'user_id=<NUM>', '<IP>']` |
| `Health check did not fail for auth-service` | `health check did not fail for auth-service` | `['health', 'check', 'not', 'fail', 'auth-service']` *(Note: "not" and "fail" preserved)* |
| `Shared memory attached: size 64MB at address 0x7fff0010` | `shared memory attached: size <NUM>mb at address <HEX>` | `['shared', 'memory', 'attached', 'size', '<NUM>mb', 'address', '<HEX>']` |

---

### 4. Stemming vs. Lemmatization in Software Engineering

- **Stemming (Porter)**:
  - Heuristic suffix stripping based on algorithmic letter rules.
  - *Example*: `connecting` $\rightarrow$ `connect`, `exhausted` $\rightarrow$ `exhaust`, `retrying` $\rightarrow$ `retri`.
  - Fast, completely self-contained, and requires no external dictionary, but can generate non-dictionary roots (`retri`).
- **Lemmatization (WordNet)**:
  - Morphological reduction that references a lexical database (WordNet) with part-of-speech context.
  - *Example*: `retrying` $\rightarrow$ `retry`, `connections` $\rightarrow$ `connection`.
  - Generates valid vocabulary words, but requires a local lexical database.

---

### 5. Why Operational Negations Must Be Preserved

Standard NLP pipelines designed for general literature remove words like *"not"*, *"no"*, and *"down"* as stop words. In system logs, stripping these words causes catastrophic semantic inversion:
- **Raw**: `"Health check did not fail"`
- **Naive English Stop-Word Removal**: `["health", "check", "fail"]` $\rightarrow$ *Indicates failure when the service passed!*
- **AutoOps Operational Filtering**: `["health", "check", "not", "fail"]` $\rightarrow$ *Preserves the exact operational polarity.*

---

### 6. Handling the WordNet Lexical Corpus

In adherence to project principles, the codebase **never automatically downloads external data or models from the internet during runtime or test execution**.

- **Default Behavior**: If WordNet is uninstalled, `StemLemmatizeProcessor(fallback_to_stemmer=False)` explicitly raises `WordNetCorpusUnavailableError`. It **never silently claims** that true lemmatization occurred.
- **Safe Fallback**: If initialized with `fallback_to_stemmer=True`, it falls back to deterministic Porter stemming, emits a visible `UserWarning`, and sets `is_fallback=True` in output metadata.
- **Manual Installation** (optional):
  ```bash
  python -m nltk.downloader wordnet
  ```

---

### 7. Synthetic Dataset Details & Limitations

- **Path**: `nlp/datasets/log_nlp_dataset.csv`
- **Volume**: 250 log entries (exactly 50 entries in each of: `Database`, `Network`, `Security`, `Resource`, `Application`).
- **Fields**: `log_id`, `raw_message`, `category`, `severity`, `masked_message`.
- **Limitation Notice**:
  > *This dataset is synthetic and designed strictly for educational experimentation, pipeline testing, and algorithmic verification. It does not reflect production-scale vocabulary diversity or real-world class distributions.*

---

### 8. Verification

Run the Subphase 5.1 test suite:
```bash
py -3.12 -m pytest tests/test_nlp_preprocessing.py -v
```

---

## Subphase 5.2: Tokenization, Vocabulary and Text Representation

Subphase 5.2 provides tokenization algorithms, vocabulary management with stable special-token index assignments, sequence padding/masking utilities, and classical numerical vectorization (BoW, N-grams, TF-IDF).

---

### 1. Tokenization Granularities

| Tokenizer | Module | Characteristics | Use Case in AutoOps |
| :--- | :--- | :--- | :--- |
| **`WordTokenizer`** | `nlp.tokenization.tokenizers` | Whitespace and punctuation splitting; preserves entity tags (`<IP>`, `<NUM>`, `<PATH>`, etc.) in canonical format. | High-level log categorization and Bag-of-Words representations. |
| **`CharTokenizer`** | `nlp.tokenization.tokenizers` | Character-level sequence decomposition with Unicode NFKC normalization; optional tag preservation. | Character-level anomaly detection, typo-tolerant parsing. |
| **`BPETokenizer`** | `nlp.tokenization.tokenizers` | Byte-Pair Encoding subword segmentation built from scratch without external dependencies. | Subword sequence modeling, mitigating out-of-vocabulary terms in deep models. |

---

### 2. How BPE Learns Merge Rules (Worked Example)

Byte-Pair Encoding (BPE) iteratively merges the most frequent adjacent symbol pair in a vocabulary weighted by word frequency.

#### Worked Example:
Suppose a training corpus contains the words with frequencies:
- `low`: 5 occurrences $\rightarrow$ `('l', 'o', 'w', '</w>'): 5`
- `lowest`: 2 occurrences $\rightarrow$ `('l', 'o', 'w', 'e', 's', 't', '</w>'): 2`
- `newer`: 6 occurrences $\rightarrow$ `('n', 'e', 'w', 'e', 'r', '</w>'): 6`
- `wider`: 3 occurrences $\rightarrow$ `('w', 'i', 'd', 'e', 'r', '</w>'): 3`

1. **Step 1 - Count Adjacent Pairs**:
   - `('e', 'r')`: occurs in `newer` (6) + `wider` (3) = **9 times** (highest frequency).
   - Merge `('e', 'r')` $\rightarrow$ `'er'`.
   - Rule 1 recorded: `('e', 'r') -> 'er'`.
2. **Step 2 - Recount Pairs with Merged Symbol**:
   - `('er', '</w>')`: occurs in `newer` (6) + `wider` (3) = **9 times**.
   - Merge `('er', '</w>')` $\rightarrow$ `'er</w>'`.
   - Rule 2 recorded: `('er', '</w>') -> 'er</w>'`.
3. **Step 3 - Next Most Frequent Pair**:
   - `('n', 'e')`: occurs in `newer` (6) = **6 times**.
   - Merge `('n', 'e')` $\rightarrow$ `'ne'`.
4. **Encoding Unseen Words**:
   - When encountering a new word like `"lowest"`, it decomposes to `['l', 'o', 'w', 'e', 's', 't', '</w>']`.
   - The learned merge rules are applied in priority order, resulting in subwords `['low', 'est</w>']`.

---

### 3. Vocabulary Engineering & Stable Special Tokens

The `Vocabulary` class enforces strict, immutable index assignments for core special tokens:

| Token | Index | Purpose |
| :---: | :---: | :--- |
| `<pad>` | **0** | Padding placeholder for batch length alignment. |
| `<unk>` | **1** | Out-of-vocabulary (OOV) fallback for unseen tokens. |
| `<bos>` | **2** | Beginning-of-sequence delimiter. |
| `<eos>` | **3** | End-of-sequence delimiter. |
| `<mask>` | **4** | Masked token for Cloze-style / MLM tasks. |
| *regular* | **5+** | Domain vocabulary sorted by frequency, then alphabetically. |

```python
from nlp.tokenization import Vocabulary

vocab = Vocabulary(min_freq=2, max_size=500)
vocab.build_vocab([["database", "connection", "failed"], ["database", "timeout"]])

print(vocab["<pad>"])       # -> 0
print(vocab["<unk>"])       # -> 1
print(vocab["database"])    # -> 5 (regular tokens start at 5)
print(vocab["unseen_word"]) # -> 1 (<unk> fallback)
```

---

### 4. Sequence Padding, Truncation & Attention Masks

Deep learning sequence models require rectangular 2D tensor inputs. The `padding` module provides:
- **`pad_sequence()`**: Supports pre-padding and post-padding, generating matching binary attention masks (1 = real token, 0 = padding).
- **`truncate_sequence()`**: Truncates sequences exceeding `max_length` (pre-truncation or post-truncation).
- **`pad_batch()`**: Dynamically pads a batch of variable-length sequences to the length of the longest item in the batch.

```python
from nlp.tokenization import pad_batch

batch = [
    [5, 12, 18],        # Length 3
    [8, 22, 14, 19, 7], # Length 5
    [31]                # Length 1
]

batch_result = pad_batch(batch, pad_idx=0, padding_side="post")
print("Padded Tokens:\n", batch_result.padded_tokens)
# [[5, 12, 18, 0, 0], [8, 22, 14, 19, 7], [31, 0, 0, 0, 0]]

print("Attention Mask:\n", batch_result.attention_mask)
# [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]]
```

---

### 5. Classical Text Representations (BoW, N-grams, TF-IDF)

#### A. Bag of Words (BoW)
Generates count vectors representing term frequency within documents.

#### B. N-gram Vectorization
Extracts contiguous sequences of tokens (e.g. unigram + bigram features) preserving local word ordering (e.g. `"connection pool"`, `"failed to"`).

#### C. TF-IDF from Scratch
Custom mathematical implementation matching the Scikit-learn formulation:
- **Term Frequency**: $\text{tf}(t, d) = f_{t,d}$ (raw term occurrences in document $d$).
- **Smooth Inverse Document Frequency**:
  $$\text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$
  where $N$ is total training documents and $\text{df}(t)$ is document frequency.
- **TF-IDF Weight**: $\text{tf-idf}(t, d) = \text{tf}(t, d) \times \text{idf}(t)$.
- **L2 Normalization**:
  $$\mathbf{v}_{\text{norm}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2} = \frac{\mathbf{v}}{\sqrt{\sum_i v_i^2}}$$

```python
from nlp.tokenization import TfidfVectorizerScratch

corpus = [
    ["database", "connection", "pool", "exhausted"],
    ["slow", "query", "detected", "database"],
    ["network", "latency", "spike"]
]

tfidf = TfidfVectorizerScratch(smooth_idf=True, norm="l2")
matrix = tfidf.fit_transform(corpus)
print("Vocabulary:", tfidf.get_feature_names())
print("TF-IDF Matrix Shape:", matrix.shape)
```

---

### 6. Pipeline Integration Example (Phase 5.1 Preprocessor + Phase 5.2 Tokenization)

```python
from nlp.preprocessing import LogPreprocessor
from nlp.tokenization import WordTokenizer, Vocabulary, pad_batch

# 1. Preprocess log
preprocessor = LogPreprocessor(mask_entities=True, remove_stop_words=True)
processed = preprocessor.preprocess("Connection refused by host 10.0.1.25 on port 5432 after 3000ms")

# 2. Build and encode via Vocabulary
vocab = Vocabulary()
vocab.build_vocab([processed.tokens])
encoded_ids = vocab.encode(processed.tokens, add_bos=True, add_eos=True)

# 3. Batch and pad
batch = pad_batch([encoded_ids, [vocab["<bos>"], vocab["<eos>"]]])
print("Input IDs:", batch.padded_tokens)
print("Attention Mask:", batch.attention_mask)
```

---

### 7. Verification

Run Subphase 5.2 dedicated test suite:
```bash
py -3.12 -m pytest tests/test_nlp_tokenization.py -v
```

---

## Subphase 5.3: Word Embeddings (Educational Foundations)

Subphase 5.3 implements dense continuous vector representations for operational vocabulary, moving beyond high-dimensional orthogonal one-hot representations.

---

### 1. One-Hot Representation & Geometric Limitations

In one-hot encoding, each vocabulary word $w \in \{1, \dots, V\}$ is assigned a standard basis vector $\mathbf{e}_w \in \mathbb{R}^V$ where only index $w$ is 1 and all other positions are 0.

#### Geometric Limitations:
1. **Orthogonality**: For any two distinct words $u \neq v$:
   $$\mathbf{e}_u \cdot \mathbf{e}_v = 0.0 \quad (\text{angle } \theta = 90^\circ)$$
2. **Equidistance**: The Euclidean distance between any two distinct terms is constant:
   $$\|\mathbf{e}_u - \mathbf{e}_v\|_2 = \sqrt{1^2 + (-1)^2} = \sqrt{2} \approx 1.4142$$
3. **Absence of Semantic Proximity**: Because all words are equidistant and mutually orthogonal, one-hot vectors cannot reflect that `"timeout"` and `"latency"` share operational context while `"nginx"` and `"deadlock"` belong to different subsystems.
4. **Sparsity & Memory Inefficiency**: A vocabulary of size $V$ requires $V \times V$ matrices where $(V - 1) / V$ (over 99.9%) of all elements are empty zeros.

---

### 2. Word2Vec: Continuous Bag-of-Words (CBOW)

The CBOW model predicts a center target token $w_t$ from surrounding context tokens within a window of radius $C$: $\{w_{t-C}, \dots, w_{t-1}, w_{t+1}, \dots, w_{t+C}\}$.

#### Architecture:
1. **Input**: Context token indices $[c_1, c_2, \dots, c_{2C}]$.
2. **Lookup & Average**: Embeddings are retrieved via weight matrix $\mathbf{W} \in \mathbb{R}^{V \times D}$ and averaged:
   $$\mathbf{h} = \frac{1}{2C} \sum_{i=1}^{2C} \mathbf{v}_{c_i} \in \mathbb{R}^D$$
3. **Projection**: Averaged hidden vector $\mathbf{h}$ is mapped back to vocabulary logits via $\mathbf{W}' \in \mathbb{R}^{D \times V}$:
   $$\mathbf{z} = \mathbf{h} \mathbf{W}' \in \mathbb{R}^V$$
4. **Loss**: Multiclass cross-entropy with the true center word index $w_t$:
   $$\mathcal{L}_{\text{CBOW}} = -\log \frac{\exp(\mathbf{z}_{w_t})}{\sum_{j=1}^V \exp(\mathbf{z}_j)}$$

---

### 3. Word2Vec: Skip-Gram with Negative Sampling (SGNS)

Instead of predicting the center token from context, Skip-Gram predicts the context words given the center word $w_t$. Computing the full softmax denominator over vocabulary size $V$ is computationally prohibitive; SGNS replaces it with noise-contrastive binary classification.

#### Objective:
For each positive center-context pair $(w_t, w_c)$ and $K$ negative samples $\{w_{n_1}, \dots, w_{n_K}\}$ drawn from noise distribution $P_n(w)$:
$$\mathcal{L}_{\text{SGNS}} = -\log \sigma(\mathbf{v}'_{w_c} \cdot \mathbf{v}_{w_t}) - \sum_{k=1}^K \log \sigma(-\mathbf{v}'_{w_{n_k}} \cdot \mathbf{v}_{w_t})$$
where $\sigma(z) = \frac{1}{1 + e^{-z}}$ is the sigmoid function, implemented via PyTorch `F.logsigmoid` for numerical stability.

---

### 4. GloVe (Global Vectors for Word Representation)

While Word2Vec scans local sliding windows using stochastic gradient descent, GloVe leverages global corpus statistics by directly fitting a log-bilinear model to the global co-occurrence matrix $X$.

#### Co-occurrence Matrix $X_{ij}$:
Counts the number of times word $j$ appears in the context window of word $i$. By default, symmetric counting with harmonic decay ($1/d$ where $d$ is token distance) is applied.

#### Weighting Function:
Extremely frequent words (e.g. stop words) would dominate the objective without dampening:
$$f(X_{ij}) = \begin{cases} \left(\frac{X_{ij}}{x_{\max}}\right)^\alpha & \text{if } X_{ij} < x_{\max} \\ 1.0 & \text{otherwise} \end{cases}$$
where standard hyperparameters are $x_{\max} = 100.0$ and $\alpha = 0.75$.

#### GloVe Objective:
$$J = \sum_{i=1}^V \sum_{j=1}^V f(X_{ij}) \left( \mathbf{w}_i^T \mathbf{\tilde{w}}_j + b_i + \tilde{b}_j - \log X_{ij} \right)^2$$
The final word vector representation is the sum of target and context vectors: $\mathbf{e}_i = \mathbf{w}_i + \mathbf{\tilde{w}}_i$.

---

### 5. Architectural Comparison

| Dimension | One-Hot Encoding | Word2Vec (CBOW) | Word2Vec (Skip-Gram) | GloVe |
| :--- | :--- | :--- | :--- | :--- |
| **Representation** | Sparse binary basis | Dense continuous ($D \ll V$) | Dense continuous ($D \ll V$) | Dense continuous ($D \ll V$) |
| **Objective** | Deterministic index assignment | Predict center from context | Predict context from center (SGNS) | Reconstruct global log co-occurrences |
| **Learning Signal** | None | Local window gradient updates | Local window noise contrastive | Global matrix factorization |
| **Computational Cost** | $O(1)$ lookup, $O(V)$ memory | $O(C \cdot D + D \cdot V)$ | $O(K \cdot D)$ per pair | $O(|X_{\text{nonzero}}| \cdot D)$ |
| **Handling of Rare Words** | Equal weight to all | Emphasizes frequent words | Better representation for rare terms | Weighting function $f(X)$ balances scale |

---

### 6. Cosine Similarity & Nearest-Neighbor Evaluation

Given dense vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^D$:
$$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$
- $\cos = 1.0$: Collinear / identical direction.
- $\cos = 0.0$: Orthogonal.
- $\cos = -1.0$: Directly opposite direction.
- Zero-vector safeguarding: Returns $0.0$ if $\|\mathbf{u}\| == 0$ or $\|\mathbf{v}\| == 0$, preventing `ZeroDivisionError`.

```python
from nlp.embeddings import EmbeddingEvaluator

evaluator = EmbeddingEvaluator(embeddings=model.get_embeddings(), token_to_idx=vocab.token_to_idx)
similarity = evaluator.similarity("database", "query")
neighbors = evaluator.find_nearest_neighbors("database", top_k=3)
```

---

### 7. 2D PCA Visualization

High-dimensional embeddings ($D \ge 16$) are projected to 2D for exploratory analysis using Principal Component Analysis (via SVD):
1. Mean-center vectors: $\mathbf{X}_c = \mathbf{X} - \bar{\mathbf{X}}$.
2. SVD decomposition: $\mathbf{X}_c = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T$.
3. 2D projection: $\mathbf{X}_{2D} = \mathbf{X}_c \mathbf{V}_{[:, :2]}$.

The utility `plot_embedding_space()` validates that at least 2 samples and 2 dimensions exist before plotting to prevent degenerate visualizations, saving the rendered scatter plot to `nlp/outputs/embedding_space.png`.

---

### 8. Synthetic Corpus Limitations

> [!WARNING]
> The current synthetic dataset (`nlp/datasets/log_nlp_dataset.csv`) contains **250 log entries**.
> - **Educational Objective**: The models implemented here demonstrate algorithms, matrix formulations, loss calculations, and backpropagation mechanics.
> - **Limitations**: Learning rich distributional semantics requires millions of tokens. Embeddings trained on small corpora illustrate geometric vector mechanics, but will not demonstrate production-grade semantic analogies or generalized synonyms.

---

### 9. Verification

Run Subphase 5.3 dedicated test suite:
```bash
py -3.12 -m pytest tests/test_nlp_embeddings.py -v
```

---

## Subphase 5.4: RNN, LSTM and GRU for NLP

Subphase 5.4 implements recurrent neural network architectures for sequential log modeling and multi-class failure categorization, evaluating Vanilla RNN, LSTM, and GRU under controlled experimental conditions.

---

### 1. Recurrent Processing & Vanishing Gradients

A Recurrent Neural Network processes input tokens sequentially, carrying an internal hidden state $\mathbf{h}_t \in \mathbb{R}^H$ across time steps $t = 1, \dots, T$:

$$\mathbf{h}_t = \tanh(\mathbf{x}_t \mathbf{W}_x + \mathbf{h}_{t-1} \mathbf{W}_h + \mathbf{b})$$

#### The Vanishing Gradient Problem:
During Backpropagation Through Time (BPTT), the gradient of loss $\mathcal{L}$ with respect to state $\mathbf{h}_k$ ($k \ll T$) involves chaining Jacobian matrices:
$$\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_k} = \prod_{j=k+1}^T \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}} = \prod_{j=k+1}^T \text{diag}(1 - \mathbf{h}_j^2) \mathbf{W}_h^T$$
- If the eigenvalues of $\mathbf{W}_h$ are $< 1$ or if $\tanh$ saturates ($\approx 0$), the gradients vanish exponentially ($0.9^{30} \approx 0.042$).
- As a result, early contextual tokens in a long log message (e.g. `"Authentication failed:"` in a 30-token stacktrace) cannot influence weight updates at the end of the sequence.

---

### 2. Gating Solutions: LSTM vs. GRU

```
+---------------------------------------------------------------------------------+
| LSTM: Dedicated linear cell state (c_t) + 3 Gates (Forget, Input, Output)       |
| f_t = sigma(W_f x_t + U_f h_(t-1) + b_f)  --> Forget gate                      |
| i_t = sigma(W_i x_t + U_i h_(t-1) + b_i)  --> Input gate                       |
| c~_t = tanh(W_c x_t + U_c h_(t-1) + b_c)  --> Candidate memory                 |
| c_t = f_t * c_(t-1) + i_t * c~_t          --> Additive constant error carousel  |
| o_t = sigma(W_o x_t + U_o h_(t-1) + b_o)  --> Output gate                      |
| h_t = o_t * tanh(c_t)                     --> Emitted hidden state              |
+---------------------------------------------------------------------------------+
| GRU: Merged state + 2 Gates (Reset, Update)                                     |
| r_t = sigma(W_r x_t + U_r h_(t-1) + b_r)  --> Reset gate (controls past influence)
| z_t = sigma(W_z x_t + U_z h_(t-1) + b_z)  --> Update gate (interpolates past/new)
| h~_t = tanh(W_h x_t + U_h (r_t * h_(t-1)) + b_h) --> Candidate state           |
| h_t = (1 - z_t) * h_(t-1) + z_t * h~_t    --> Updated hidden state              |
+---------------------------------------------------------------------------------+
```

#### Architectural Differences:
| Property | Vanilla RNN | LSTM | GRU |
| :--- | :--- | :--- | :--- |
| **Number of Gates** | 0 | 3 (Forget, Input, Output) | 2 (Reset, Update) |
| **Memory Highway** | None (multiplicative decay) | Additive cell state $\mathbf{c}_t$ | Convex combination of $\mathbf{h}_{t-1}$ and $\mathbf{\tilde{h}}_t$ |
| **Parameter Footprint** | $1 \times (D \cdot H + H^2 + H)$ | $4 \times (D \cdot H + H^2 + H)$ | $3 \times (D \cdot H + H^2 + H)$ |
| **Relative Parameters** | Smallest (Baseline) | Largest (~33% more than GRU) | Intermediate (~25% fewer than LSTM) |
| **Execution Latency** | Fastest per step | Slower | Faster than LSTM |

---

### 3. Variable-Length Sequences & PyTorch Packed Sequences

Log messages vary significantly in token length (e.g., from 4 tokens for `"Cache cleared successfully"` to 30+ tokens for database deadlock traces).
- Simply padding sequences with zeros to a uniform width causes standard recurrent networks to compute meaningless transitions over trailing `<pad>` tokens, distorting the final hidden state.
- **PyTorch Packed Sequences (`pack_padded_sequence`)**:
  - Dynamically packages sequences into contiguous memory chunks grouped by time step.
  - Recurrent layers bypass pad tokens entirely.
  - The extracted hidden state $\mathbf{h}_n[-1]$ corresponds to the true terminal token $L_i$ of each sequence.
  - Enforced via `enforce_sorted=False` to handle unsorted batches.

```python
from torch.nn.utils.rnn import pack_padded_sequence
from nlp.sequence_models import RecurrentLogClassifier

model = RecurrentLogClassifier(
    cell_type="gru",
    vocab_size=200,
    embedding_dim=32,
    hidden_dim=32,
    num_classes=5
)

# input_ids: (batch_size, max_seq_len), lengths: list of valid token lengths
logits = model(input_ids, lengths=[12, 5, 8])
```

---

### 4. Controlled 3-Way Comparative Benchmark

The script `nlp/sequence_models/compare_recurrent_models.py` trains all three models under identical experimental conditions on the 250-row synthetic dataset:
- **Split**: 70% Train (175 logs), 15% Val (38 logs), 15% Held-Out Test (37 logs).
- **Hyperparameters**: `embedding_dim=32`, `hidden_dim=32`, `num_layers=1`, `dropout=0.1`, `lr=0.01`, `epochs=5`, `seed=42`.

#### Measured Benchmark Results (`nlp/outputs/recurrent_comparison.json`):
| Architecture | Trainable Parameters | Train Loss (Final) | Val Loss (Final) | Test Accuracy | Test Macro-F1 | Training Duration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla RNN** | 23,621 | 1.5794 | 1.5830 | 0.2500 | 0.2139 | ~0.21s |
| **GRU** | 27,845 | 1.3411 | 1.4022 | **0.5000** | **0.4895** | ~0.22s |
| **LSTM** | 29,957 | 1.3780 | 1.4589 | 0.4250 | 0.3878 | ~0.20s |

#### Observations:
- **Parameter Economy**: Vanilla RNN has the lowest parameter count (23,621), followed by GRU (27,845) and LSTM (29,957).
- **Gradient & Learning Dynamics**: Vanilla RNN struggled to optimize cross-entropy loss within 5 epochs due to weak gradient retention, while GRU and LSTM achieved rapid loss reduction and superior classification separation on the held-out test split.

---

### 5. Verification

Run Subphase 5.4 dedicated test suite:
```bash
py -3.12 -m pytest tests/test_nlp_sequence_models.py -v
```

Run full project regression testing:
```bash
py -3.12 -m pytest
```
*(All 128 tests pass: 54 Phase 1–4 tests + 20 Phase 5.1 tests + 18 Phase 5.2 tests + 20 Phase 5.3 tests + 16 Phase 5.4 tests).*

---

## Subphase 5.5: Attention Mechanisms

This module implements first-principles attention mechanisms in PyTorch for log sequence modeling and interpretability in the AutoOps AI platform.

---

### 1. Components Overview

| Component | Module | Mathematical Formulation / Responsibility |
| :--- | :--- | :--- |
| **`scaled_dot_product_attention`** | `nlp.attention.scaled_dot_product` | $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V$ with scaling factor $\frac{1}{\sqrt{d_k}}$, additive masking ($-10^9$), and NaN numerical stabilization. |
| **`ScaledDotProductAttention`** | `nlp.attention.scaled_dot_product` | PyTorch `nn.Module` wrapper with optional attention probability dropout. |
| **`AdditiveAttention`** | `nlp.attention.additive_attention` | Bahdanau attention: $\text{score}(\mathbf{s}_i, \mathbf{h}_j) = \mathbf{v}_a^T \tanh(\mathbf{W}_q \mathbf{s}_i + \mathbf{W}_k \mathbf{h}_j + \mathbf{b}_a)$. Projects differing query and key dimensions into a shared alignment dimension. |
| **`MultiplicativeAttention`** | `nlp.attention.multiplicative_attention` | Luong attention supporting `"dot"` ($\mathbf{s}^T \mathbf{h}$), `"general"` ($\mathbf{s}^T \mathbf{W}_a \mathbf{h}$), and `"concat"` ($\mathbf{v}_a^T \tanh(\mathbf{W}_a [\mathbf{s}; \mathbf{h}])$). |
| **`SelfAttention`** | `nlp.attention.self_attention` | Single-head self-attention projecting input $X \to Q, K, V$, computing token-to-token contextual dependencies across the sequence. |
| **`MultiHeadAttention`** | `nlp.attention.multi_head_attention` | Multi-Head Attention (MHA) splitting $d_{\text{model}}$ into $h$ parallel attention heads ($d_k = d_{\text{model}} / h$), enabling simultaneous representation from multiple contextual subspaces. |
| **`plot_attention_heatmap`** | `nlp.attention.attention_visualization` | Headless Matplotlib visualizer rendering 2D attention probability heatmaps saved to disk. |
| **`AttentionLogClassifier`** | `nlp.attention.attention_classifier` | Log classifier integrating token embeddings, Multi-Head Self-Attention, and learned Attention-Pooling for interpretable classification. |
| **`run_attention_experiment`** | `nlp.attention.attention_classifier` | End-to-end experiment runner evaluating classification performance and outputting attention weight distributions to `nlp/outputs/`. |

---

### 2. Theoretical Foundations & Mathematical Formulations

#### A. The Information Bottleneck Problem
In traditional recurrent architectures (RNN, LSTM, GRU), a sequence of arbitrary length $T$ is compressed step-by-step into a single fixed-dimensional terminal hidden vector $\mathbf{h}_T$. For long or complex error traces, this causes an information bottleneck where early diagnostic details (such as initial warning triggers or service names) degrade. Attention mechanisms eliminate this bottleneck by allowing queries to dynamically retrieve and weigh information across all token hidden states $\mathbf{h}_1, \dots, \mathbf{h}_T$.

#### B. Scaled Dot-Product Attention
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
- **Scaling Factor ($\frac{1}{\sqrt{d_k}}$)**: When $d_k$ is large, the dot products grow large in magnitude, pushing softmax inputs into saturated regions where gradients approach zero (vanishing gradients). Dividing by $\sqrt{d_k}$ normalizes the variance to $1.0$ under standard normal distribution assumptions.
- **Additive Masking ($M$)**: Padded positions receive a mask value of $-10^9$. Because $\exp(-10^9) \approx 0$, their softmax probability evaluates strictly to $0.0$, preventing non-informative padding tokens from distorting attended representations.
- **Numerical Stability**: When an entire row is masked, standard softmax produces NaNs ($0 / 0$). The implementation safely guards against this with `torch.nan_to_num(weights, nan=0.0)`.

#### C. Additive vs. Multiplicative Scoring
- **Additive (Bahdanau)**:
  $$\text{score}(\mathbf{q}, \mathbf{k}) = \mathbf{v}_a^T \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k} + \mathbf{b}_a)$$
  Flexible alignment that allows query dimensionality ($D_q$) and key dimensionality ($D_k$) to differ. Both are linearly mapped to an intermediate dimension $d_a$.
- **Multiplicative (Luong)**:
  - *Dot*: $\mathbf{q}^T \mathbf{k}$ (Requires $D_q = D_k$, fast matrix multiply).
  - *General*: $\mathbf{q}^T \mathbf{W}_a \mathbf{k}$ (Bilinear transformation parameterizing cross-feature correlations).
  - *Concat*: $\mathbf{v}_a^T \tanh(\mathbf{W}_a [\mathbf{q}; \mathbf{k}])$.

#### D. Multi-Head Attention (MHA)
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) \mathbf{W}^O$$
$$\text{head}_i = \text{Attention}(Q \mathbf{W}_i^Q, K \mathbf{W}_i^K, V \mathbf{W}_i^V)$$
- Enforces strict divisibility: $d_{\text{model}} \pmod h = 0$, where each head projects into $d_k = d_{\text{model}} / h$.
- Enables the model to simultaneously attend to information from different representation subspaces (e.g., Head 1 focuses on operational action verbs like *failed*, Head 2 focuses on IP/port entities, Head 3 focuses on error codes).

---

### 3. Interpretable Attention-Pooled Log Classifier

The `AttentionLogClassifier` combines:
1. **Embedding Layer**: Lookups for vocabulary indices.
2. **Multi-Head Self-Attention**: Token-to-token contextual updates across sequence length.
3. **Attention Pooling**: A learned global query vector $\mathbf{q}_{\text{pool}} \in \mathbb{R}^{d_{\text{model}}}$ attends over all contextual token vectors via Additive Attention. This replaces naive mean pooling with an interpretable, weighted distribution indicating which words drove the classification decision.
4. **Classification Head**: Projects pooled context to logits for the 5 log categories.

---

### 4. Attention Visualization & Artifacts

Running the experiment produces:
- **`nlp/outputs/attention_experiment.json`**: Training history, validation loss, test accuracy, and sample attention weights.
- **`nlp/outputs/attention_weights.png`**: High-resolution heatmap rendering token-level attention distribution for incident diagnostics:

```python
from nlp.attention import run_attention_experiment

# Train model and generate visualization artifacts
results = run_attention_experiment(epochs=5)
print(f"Test Accuracy: {results['test_accuracy']}")
print(f"Sample Tokens: {results['sample_tokens']}")
print(f"Attention Weights: {results['sample_attention_weights']}")
```

---

### 5. Educational Synthetic Dataset Limitations

- **Dataset**: `nlp/datasets/log_nlp_dataset.csv` (250 domain-specific synthetic logs, 50 per class).
- **Purpose**: Strictly for educational experimentation and verifying architectural mechanics (tensors, gradients, masking, head reshaping, backpropagation).
- **Generalization Notice**: Do not claim production-level generalization or production-grade NLP accuracy from 250 synthetic training rows. True production deployments require large-scale real-world log corpora.

---

### 6. Verification

Run Subphase 5.5 dedicated test suite:
```bash
py -3.12 -m pytest tests/test_nlp_attention.py -v
```

Run full project regression testing:
```bash
py -3.12 -m pytest
```
*(All 158 tests pass: 54 Phase 1–4 tests + 20 Phase 5.1 tests + 18 Phase 5.2 tests + 20 Phase 5.3 tests + 16 Phase 5.4 tests + 30 Phase 5.5 tests).*

---

## Subphase 5.6: Transformer Architecture

This module implements a complete, first-principles Sequence-to-Sequence Transformer architecture in PyTorch for software engineering log processing and normalization.

---

### 1. Components Overview

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **`PositionalEncoding`** | `nlp.transformers.positional_encoding` | Sinusoidal positional encoding ($PE$) adding deterministic position embeddings to token vectors without learned parameters. Supports even and odd dimensions with precomputed buffers. |
| **`sinusoidal_positional_encoding`** | `nlp.transformers.positional_encoding` | Functional generator producing exact $(max\_len, d_{\text{model}})$ sinusoidal matrices. |
| **`PositionwiseFeedForward`** | `nlp.transformers.feed_forward` | Two-layer feed-forward network with configurable inner dimension ($d_{ff}$) and activation (`relu` or `gelu`). |
| **`TransformerEncoderLayer`** | `nlp.transformers.encoder` | Single encoder block combining Multi-Head Self-Attention, Residual Connections, Layer Normalization, and Position-wise Feed-Forward. |
| **`TransformerEncoder`** | `nlp.transformers.encoder` | Stack of $N$ encoder layers processing source sequences in parallel. |
| **`TransformerDecoderLayer`** | `nlp.transformers.decoder` | Single decoder block combining Masked Multi-Head Self-Attention, Multi-Head Cross-Attention, Residual Connections, LayerNorm, and FFN. |
| **`TransformerDecoder`** | `nlp.transformers.decoder` | Stack of $N$ decoder layers generating target sequence representations. |
| **`generate_causal_mask`** | `nlp.transformers.decoder` | Generates lower-triangular boolean mask preventing future token visibility. |
| **`TransformerModel`** | `nlp.transformers.transformer_model` | Complete Sequence-to-Sequence Transformer integrating source/target embeddings, positional encodings, encoder stack, decoder stack, and output linear projection. |
| **`run_transformer_experiment`** | `nlp.transformers.transformer_experiment` | Educational seq2seq training and evaluation pipeline saving metrics and predictions to `nlp/outputs/transformer_experiment.json`. |

---

### 2. Theoretical Foundations

#### A. Why Transformers Were Introduced
Traditional sequence models (RNN, LSTM, GRU) process tokens sequentially step-by-step ($t = 1, \dots, T$). This imposes fundamental architectural bottlenecks:
1. **$O(T)$ Sequential Dependency**: Hidden state $\mathbf{h}_t$ strictly depends on $\mathbf{h}_{t-1}$, preventing GPU/CPU parallelization during training.
2. **Vanishing/Exploding Gradients**: Backpropagating through dozens of recurrent steps attenuates or destabilizes gradients over long operational log messages.
3. **Information Bottleneck**: Compressing entire sequences into a single terminal vector causes loss of earlier context.

The Transformer architecture (*Vaswani et al., 2017*) eliminates recurrence completely, relying entirely on self-attention mechanisms to compute token interactions simultaneously across the entire sequence length in $O(1)$ sequential operations.

#### B. Sinusoidal Positional Encoding
Because self-attention contains no inherent recurrence or convolutions, the model is permutation-invariant. Positional encodings are added directly to token embeddings:

$$PE(pos, 2i) = \sin\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$
$$PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

- **Geometric Progression of Wavelengths**: Wavelengths form a geometric progression from $2\pi$ to $10000 \cdot 2\pi$, providing unique positional signatures across sequence length.
- **Relative Position Generalization**: For any fixed offset $k$, $PE(pos+k)$ can be expressed as a linear function of $PE(pos)$ via trigonometric angle-addition formulas:
  $$\cos(\alpha + \beta) = \cos\alpha \cos\beta - \sin\alpha \sin\beta$$
  $$\sin(\alpha + \beta) = \sin\alpha \cos\beta + \cos\alpha \sin\beta$$
- **Odd/Even Dimension Support**: AutoOps implements adaptive channel mapping allowing odd dimensions (e.g., $d_{\text{model}} = 17$) to execute safely without indexing errors.

#### C. Position-wise Feed-Forward Networks
$$\text{FFN}(\mathbf{x}) = \text{activation}(\mathbf{x} \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2$$
Applied identically and independently to each token position. The inner dimension $d_{ff}$ is typically configured to $4 \times d_{\text{model}}$ (or $2 \times d_{\text{model}}$ in educational configurations).

#### D. Residual Connections and Layer Normalization
Each sub-layer (attention and feed-forward) utilizes a residual connection followed by Layer Normalization:
$$\text{Output} = \text{LayerNorm}(\mathbf{x} + \text{Dropout}(\text{SubLayer}(\mathbf{x})))$$
- **Residual Connections**: Act as gradient highways, allowing loss gradients to flow directly back through the network without vanishing.
- **Layer Normalization**: Normalizes inputs across the feature dimension independently per token, stabilizing internal covariate shift.

---

### 3. Masking in the Transformer

The AutoOps Transformer enforces three complementary masks:

```
Source Sequence: [Database, connection, pool, <pad>, <pad>]
Target Sequence: [<bos>, database, connection, pool, <pad>]

1. Source Padding Mask (Encoder):
   [1, 1, 1, 0, 0] -> Zeros attention weights to <pad> tokens.

2. Causal Mask (Decoder Self-Attention):
   [1, 0, 0, 0, 0]  (token 0 can only attend to token 0)
   [1, 1, 0, 0, 0]  (token 1 can attend to tokens 0, 1)
   [1, 1, 1, 0, 0]  (token 2 can attend to tokens 0, 1, 2)
   [1, 1, 1, 1, 0]  (token 3 can attend to tokens 0, 1, 2, 3)
   [1, 1, 1, 1, 1]  (token 4 can attend to tokens 0..4)

3. Target Padding Mask (Decoder):
   Combines with causal mask to ensure padded target tokens are never attended to.

4. Memory Mask (Decoder Cross-Attention):
   Decoder queries attend to encoder memory, ignoring source <pad> tokens.
```

---

### 4. Architectural Paradigms: Encoder-only vs. Decoder-only vs. Encoder-Decoder

| Architecture | Attention Direction | Key Examples | Primary Use Cases |
| :--- | :--- | :--- | :--- |
| **Encoder-Only** | Full bidirectional self-attention across all tokens. | BERT, RoBERTa | Text classification, named entity recognition, sentiment analysis, extractive QA. |
| **Decoder-Only** | Causal autoregressive masking (attend only to left context). | GPT-2/3/4, LLaMA | Autoregressive text generation, conversational AI, code generation. |
| **Encoder-Decoder** | Bidirectional encoder + Causal decoder with Cross-Attention. | Vaswani Transformer, T5, BART | Sequence-to-sequence translation, summarization, structured log normalization. |

---

### 5. Educational Seq2Seq Log Normalization Experiment

The script `nlp/transformers/transformer_experiment.py` trains an Encoder-Decoder Transformer on log normalization:
- **Task**: Maps raw incident logs containing raw numeric IDs, timestamps, and IP addresses to canonical masked representations (`<IP>`, `<NUM>`, `<DURATION>`).
- **Data Splits**: 70% Train (175 logs), 15% Validation (38 logs), 15% Test (37 logs).
- **Teacher Forcing**: Inputs shifted right by one position with `<bos>` prepended; targets end with `<eos>`.
- **Loss Function**: `nn.CrossEntropyLoss(ignore_index=pad_idx)`.

#### Experiment Results (`nlp/outputs/transformer_experiment.json`):
- **Model Parameters**: 117,001
- **Embedding / Hidden Dimension ($d_{\text{model}}$)**: 32
- **Attention Heads**: 2
- **Encoder Layers / Decoder Layers**: 2 / 2
- **Feed-Forward Dimension ($d_{ff}$)**: 64
- **Training Time**: ~0.58s (5 epochs on CPU)
- **Final Train Loss**: 4.8545
- **Final Validation Loss**: 5.6057
- **Test Loss**: 5.5090

---

### 6. Educational Synthetic Dataset Limitations

- **Dataset**: `nlp/datasets/log_nlp_dataset.csv` (250 domain-specific synthetic logs).
- **Scope**: Serves to verify structural mechanics—sinusoidal positioning, cross-attention alignment, causal target masking, teacher forcing, and backpropagation.
- **Disclaimer**: 250 rows are strictly for pedagogical exploration. Production sequence-to-sequence log translation requires hundreds of thousands of diverse operational log traces.

---

### 7. Verification

Run Subphase 5.6 dedicated test suite:
```bash
py -3.12 -m pytest tests/test_nlp_transformers.py -v
```

Run full project regression testing:
```bash
py -3.12 -m pytest
```
*(All 182 tests pass: 54 Phase 1–4 tests + 20 Phase 5.1 tests + 18 Phase 5.2 tests + 20 Phase 5.3 tests + 16 Phase 5.4 tests + 30 Phase 5.5 tests + 24 Phase 5.6 tests).*

---

## Subphase 5.7: BERT and Pretrained Language Models

This module implements the foundational components of BERT (Bidirectional Encoder Representations from Transformers), tokenizer adapters, model wrappers, and fine-tuning workflows for software log classification in the AutoOps AI platform.

---

### 1. Components Overview

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **`BERTEmbeddings`** | `nlp.pretrained.bert_fundamentals` | Computes the additive embedding $E = E_{\text{token}} + E_{\text{position}} + E_{\text{segment}}$ with learned positional embeddings and segment (token-type) embeddings. |
| **`simulate_mlm_masking`** | `nlp.pretrained.bert_fundamentals` | Simulates BERT's pretraining corruption (15% candidate tokens, 80% `[MASK]`, 10% random word, 10% unchanged). |
| **`format_sentence_pair_for_nsp`** | `nlp.pretrained.bert_fundamentals` | Formats sentence pairs for Next Sentence Prediction: `[CLS] A [SEP] B [SEP]` with corresponding `0` and `1` token-type IDs. |
| **`PolysemyContextualDemo`** | `nlp.pretrained.bert_fundamentals` | Demonstrates how bidirectional self-attention contextually separates polysemous words (e.g. operational `"pool"` vs `"swimming pool"`). |
| **`OfflineBERTTokenizer`** | `nlp.pretrained.tokenizer` | Pure-Python, deterministic WordPiece-style tokenizer and batch encoder operating 100% offline with zero external package dependencies. |
| **`PretrainedTokenizerWrapper`** | `nlp.pretrained.tokenizer` | Manages tokenizer access; delegates to Hugging Face `AutoTokenizer` when installed and configured with `local_files_only=True`, or falls back safely to `OfflineBERTTokenizer`. |
| **`EducationalBERTClassifier`** | `nlp.pretrained.model_wrapper` | Pure PyTorch bidirectional Transformer classifier with `[CLS]` pooling and classification head. Explicitly flagged as un-pretrained (`is_pretrained=False`). |
| **`BERTModelWrapper`** | `nlp.pretrained.model_wrapper` | Wrapper for loading pretrained Hugging Face BERT/DistilBERT models with strictly enforced local path checking. |
| **`LogClassifier`** | `nlp.pretrained.log_classifier` | High-level inference engine providing single-message and batch classification with category labels and confidence probabilities. |
| **`run_finetuning_experiment`** | `nlp.pretrained.fine_tuning` | Fine-tuning and evaluation workflow calculating Accuracy, Precision, Recall, and Macro-F1 across stratified splits. |
| **`generate_cross_model_comparison`** | `nlp.pretrained.model_comparison` | Compiles an aggregated comparison table across all AutoOps AI NLP phases. |

---

### 2. Theoretical Foundations

#### A. BERT Architecture & Bidirectional Context
Unlike autoregressive models (GPT) which attend only to leftward context, or recurrent networks (RNN/LSTM) which process tokens sequentially, BERT uses bidirectional self-attention across all positions simultaneously:
- Every token representation in layer $l$ is a contextual combination of all tokens in layer $l-1$.
- This is critical for system logs, where the cause of an error may appear after the incident symptom (e.g., `"Connection failed because worker pool exhausted"` vs. `"Worker pool exhausted: connection failed"`).

#### B. The Three-Way Additive Embedding
$$\mathbf{E} = \mathbf{E}_{\text{token}} + \mathbf{E}_{\text{position}} + \mathbf{E}_{\text{segment}}$$
1. **Token Embeddings**: Maps WordPiece subword tokens from vocabulary into $d_{\text{model}}$ space.
2. **Position Embeddings**: Learned positional lookup table up to $max\_position\_embeddings$ (unlike Vaswani sinusoidal functions).
3. **Segment (Token-Type) Embeddings**: Distinguishes Sentence A (`0`) from Sentence B (`1`) in pair-classification and NSP tasks.

#### C. Pretraining Objectives
1. **Masked Language Modeling (MLM)**:
   - 15% of tokens are chosen at random.
   - Of those chosen: 80% are replaced with `[MASK]`, 10% with a random word, and 10% kept unchanged.
   - The model learns bidirectional contextual dependencies by predicting the masked words.
2. **Next Sentence Prediction (NSP)**:
   - Evaluates whether Sentence B immediately follows Sentence A in the original corpus (`IsNext` vs. `NotNext`).
   - Modern variants (e.g., RoBERTa) demonstrated that removing the NSP task improves downstream performance on many tasks.

#### D. BERT vs. DistilBERT
| Attribute | BERT (base) | DistilBERT | AutoOps Educational Classifier |
| :--- | :--- | :--- | :--- |
| **Layers** | 12 | 6 (40% fewer) | Configurable (Default 2) |
| **Parameters** | ~110M | ~66M (~40% smaller) | ~30K (Lightweight CPU) |
| **Segment Embeddings** | Yes (Type 0 and 1) | No (Removed) | Yes (Type 0 and 1) |
| **Pretraining Objective** | MLM + NSP | Knowledge Distillation + Cosine | Educational supervised classification |
| **Offline Operation** | Requires local weights | Requires local weights | 100% self-contained |

---

### 3. Model Management & Offline Safety Policies

In strict compliance with AutoOps AI architectural safeguards:
1. **Zero Silent Downloads**: `local_files_only=True` is enforced across all tokenizer and model loaders. If weights are not found on the local filesystem, `PretrainedModelNotFoundError` is explicitly raised.
2. **Optional Dependency Isolation**: If the `transformers` library is not installed, the codebase raises `TransformersNotAvailableError` rather than crashing during module import.
3. **No False Equivalence**: The `EducationalBERTClassifier` initializes with random weights and carries an explicit flag `self.is_pretrained = False`. It is never represented as equivalent to pretrained BERT.

---

### 4. Cross-Architecture Model Comparison

The aggregated comparison report (`nlp/outputs/nlp_models_comparison.json`) captures measured performance across all implemented AutoOps NLP subphases on the synthetic log dataset:

| Subphase / Model | Architecture | Parameters | Test Metric | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Phase 5.4 RNN** | Vanilla Recurrent Network | 23,621 | Accuracy: 25.00% / F1: 0.2139 | EVALUATED |
| **Phase 5.4 GRU** | Gated Recurrent Unit | 27,845 | Accuracy: 50.00% / F1: 0.4895 | EVALUATED |
| **Phase 5.4 LSTM** | Long Short-Term Memory | 29,957 | Accuracy: 42.50% / F1: 0.3878 | EVALUATED |
| **Phase 5.5 Attention** | MHA + Attention Pooling | ~28,500 | Accuracy: 32.43% | EVALUATED |
| **Phase 5.6 Transformer** | Seq2Seq Encoder-Decoder | 117,001 | Loss: 5.5090 / Token Acc: 18.05% | EVALUATED |
| **Phase 5.7 Educational BERT** | Bidirectional Transformer + [CLS] Pooler | ~30,000 | Accuracy: 27.03% / F1: 0.2039 | EVALUATED |
| **Pretrained BERT / DistilBERT** | Pretrained Hugging Face Weights | 66M - 110M | N/A | **NOT_EVALUATED** (Local weights absent) |

---

### 5. Educational Synthetic Dataset Limitations

- **Dataset**: `nlp/datasets/log_nlp_dataset.csv` (250 domain-specific synthetic logs, 50 per class).
- **Purpose**: Strictly for educational experimentation and verifying architectural mechanics (tokenization, segment encoding, [CLS] pooling, backpropagation).
- **Generalization Notice**: Do not claim production-level generalization or production-grade NLP accuracy from 250 synthetic training rows. True production deployments require large-scale real-world log corpora.

---

### 6. Verification

Run Subphase 5.7 dedicated test suite:
```bash
py -3.12 -m pytest tests/test_nlp_pretrained.py -v
```

Run full project regression testing:
```bash
py -3.12 -m pytest
```
*(All 201 tests pass: 54 Phase 1–4 tests + 20 Phase 5.1 tests + 18 Phase 5.2 tests + 20 Phase 5.3 tests + 16 Phase 5.4 tests + 30 Phase 5.5 tests + 24 Phase 5.6 tests + 19 Phase 5.7 tests).*

---

## Subphase 5.8: Practical NLP Applications for AutoOps

This module completes Phase 5 by assembling the underlying preprocessing, tokenization, sequence modeling, attention mechanisms, and Transformer components into a unified, practical operational intelligence layer for software engineering logs and incident diagnostics.

---

### 1. Overall Phase 5 NLP Architecture

```
[Raw Operational Logs & Exceptions]
                 │
                 ▼
     [Subphase 5.1: Preprocessing & Cleaning]
     - Entity Masking (<IP>, <NUM>, <HEX>, <DURATION>, <PATH>)
     - NFKD Normalization & Operational Stop-Word Protection
                 │
                 ▼
     [Subphase 5.2: Tokenization & Representation]
     - WordPiece / Subwords, Deterministic Vocabulary
     - Mathematical TF-IDF Vectorizer from Scratch
                 │
                 ▼
     ┌──────────────────────────────────────────────────────────┐
     │           Underlying Modeling & Representations          │
     │  - Subphase 5.3: Word2Vec & GloVe Foundations            │
     │  - Subphase 5.4: RNN, LSTM, GRU Recurrent Models         │
     │  - Subphase 5.5: Multi-Head Self-Attention & Heatmaps    │
     │  - Subphase 5.6: Encoder-Decoder Transformer Seq2Seq     │
     │  - Subphase 5.7: Bidirectional BERT & Pooler Adapters    │
     └──────────────────────────────────────────────────────────┘
                 │
                 ▼
     [Subphase 5.8: Practical Applications Layer]
     ├─ Adaptive Log Classification (Heuristic, Attention, BERT)
     ├─ Diagnostic Error & Evidence Analysis (Observed vs. Interpreted)
     ├─ Historical Error Similarity Search (TF-IDF Cosine Retrieval)
     ├─ NLP-Powered Relevance-Ranked Log Search Engine
     ├─ Evidence-Based Operational Prioritization (P1_CRITICAL -> P4_LOW)
     └─ Structured JSON Incident Report Generation
```

---

### 2. Components Overview

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **`AdaptiveLogClassifier`** | `nlp.applications.log_classifier` | Multi-model classification adapter providing consistent prediction across heuristic, attention-pooled, educational Transformer, and local BERT architectures. |
| **`ErrorAnalyzer`** | `nlp.applications.error_analyzer` | Deterministic evidence extraction identifying exceptions, file paths, line references, IP endpoints, latencies, and operational failure domains. |
| **`ErrorSimilaritySearch`** | `nlp.applications.similarity_search` | TF-IDF cosine similarity engine retrieving top-k matching historical error records from indexed knowledge bases. |
| **`NLPLogSearchEngine`** | `nlp.applications.nlp_log_search` | In-memory searchable log collection supporting keyword matching, token overlap, TF-IDF ranking, and metadata filtering. |
| **`ErrorPrioritizer`** | `nlp.applications.error_prioritizer` | Evidence-based triage prioritizer mapping log severity, domain patterns, and recurrence to explainable P1-P4 priority levels. |
| **`AutoOpsNLPPipeline`** | `nlp.applications.nlp_pipeline` | Unified orchestration pipeline executing the complete end-to-end analysis workflow on single logs or batches. |
| **`NLPReportGenerator`** | `nlp.applications.report_generator` | Aggregates pipeline findings into structured, validated JSON incident reports saved safely to disk. |
| **`run_autoops_nlp_demonstration`** | `nlp.applications.demo_applications` | End-to-end demonstration processing 6 representative incident scenarios across all AutoOps application layers. |

---

### 3. Error Analysis: Evidence vs. Interpretation vs. Root Cause

A core architectural principle of AutoOps AI is preventing hallucinated diagnoses by maintaining a strict separation of concerns:

1. **Observed Evidence**: Concrete, verifiable tokens and patterns directly extracted from the log string:
   - Exception class names: `NullPointerException`, `TimeoutException`, `SQLException`
   - Source code locations: `PaymentProcessor.java:142`
   - Endpoints & Ports: `10.0.1.25:5432`
   - Latencies: `4120ms`
   - HTTP codes: `504`
2. **Possible Interpretation**: Contextual explanation derived strictly from the conjunction of observed facts (e.g. `is_database` + `pool exhausted` $\rightarrow$ connection pool saturation).
3. **Suggested Investigation Steps**: Concrete, actionable engineering triage tasks (e.g. check `max_connections`, inspect uncommitted transactions).
4. **Distinction from Root Cause**: High textual similarity or keyword match does **NOT** prove an identical root cause; external metrics, traces, and application state must always be verified independently.

---

### 4. Evidence-Based Prioritization Rules

Operational triage assigns incidents to one of four explainable priority tiers:

| Priority Level | Score Range | Key Trigger Conditions | Triage Expectation |
| :--- | :---: | :--- | :--- |
| **P1_CRITICAL** | $\ge 5.0$ | Severity `CRITICAL`, Database deadlock, Out of Memory (OOM), Kernel panic, High recurrence ($>10$) | Immediate on-call escalation; active outage threat. |
| **P2_HIGH** | $3.5 - 4.9$ | Severity `ERROR`, Connection pool exhaustion, Security sandbox violation, Gateway timeouts | Urgent investigation during business hours; service degradation. |
| **P3_MEDIUM** | $2.0 - 3.4$ | Severity `WARNING`, Transient request latency, moderate retry attempts | Standard triage; non-blocking warning. |
| **P4_LOW** | $< 2.0$ | Severity `INFO`, Routine health checks passed, normal service startup | Informational logging; no immediate action needed. |

Every prioritization decision returns an explicit audit trail of `contributing_factors` and `decision_rules` explaining exactly why the score was computed.

---

### 5. Unified Pipeline Usage

```python
from nlp.applications import AutoOpsNLPPipeline

# 1. Initialize pipeline with historical incident dataset
pipeline = AutoOpsNLPPipeline(
    historical_dataset_path="nlp/datasets/log_nlp_dataset.csv",
    classifier_type="heuristic"
)

# 2. Analyze a single critical operational incident
result = pipeline.process_log(
    message="Database connection pool exhausted: 20 of 20 connections in use at 10.0.1.25:5432 after 4120ms",
    severity="CRITICAL",
    occurrences=12,
    find_similar=True
)

print("Classification:", result["classification"]["category"])
# -> "Database"
print("Priority:", result["prioritization"]["priority"])
# -> "P1_CRITICAL"
print("Observed Endpoints:", result["error_analysis"]["observed_evidence"]["ip_endpoints"])
# -> ["10.0.1.25:5432"]
print("Investigation Steps:", result["error_analysis"]["suggested_investigation_steps"])
# -> ["Check active client connections against max_connections pool setting.", ...]
```

---

### 6. End-to-End Demonstration Results

Executing the demonstration script:
```bash
py -3.12 nlp/applications/demo_applications.py
```
Outputs the complete structured incident report to `nlp/outputs/autoops_nlp_analysis_report.json`:
- **Incidents Analyzed**: 6 representative operational logs (Database, Security, Network, Resource, Application, Informational).
- **Executive Summary**:
  - `P1_CRITICAL`: 3 incidents (Database pool exhaustion, Security sandbox violation, Out of memory).
  - `P2_HIGH`: 2 incidents (Gateway timeout 504, Unhandled NullPointerException).
  - `P4_LOW`: 1 incident (Routine health check passed).
- **Search Demonstrations**: Successful relevance ranking across queries like `"database pool exhausted"` and `"gateway timeout 504"`.

---

### 7. Educational Synthetic Dataset Limitations

- **Dataset**: `nlp/datasets/log_nlp_dataset.csv` (250 domain-specific synthetic logs, 50 per class).
- **Purpose**: Strictly for pedagogical exploration, architectural verification, and integration testing.
- **Production Notice**: Production software engineering deployments require real-world telemetry corpora comprising hundreds of thousands of distinct system traces across varied microservice environments.

---

### 8. Verification

Run Subphase 5.8 dedicated test suite:
```bash
py -3.12 -m pytest tests/test_nlp_applications.py -v
```

Run full project regression testing:
```bash
py -3.12 -m pytest
```
*(All 221 tests pass: 54 Phase 1–4 tests + 20 Phase 5.1 tests + 18 Phase 5.2 tests + 20 Phase 5.3 tests + 16 Phase 5.4 tests + 30 Phase 5.5 tests + 24 Phase 5.6 tests + 19 Phase 5.7 tests + 20 Phase 5.8 tests).*




