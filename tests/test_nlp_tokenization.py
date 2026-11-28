"""test_nlp_tokenization.py - Unit & Integration Tests for Subphase 5.2.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.2)

Verifies:
1. WordTokenizer splitting, punctuation handling, and special tag preservation (<IP>, <NUM>, etc.).
2. CharTokenizer character decomposition and Unicode handling.
3. BPETokenizer from-scratch merge-rule learning, priority ranking, and unseen word segmentation.
4. Vocabulary special-token stability (<pad>=0, <unk>=1, <bos>=2, <eos>=3, <mask>=4).
5. Vocabulary frequency filtering (min_freq, max_size) and OOV fallback.
6. Sequence pre-padding, post-padding, pre-truncation, post-truncation.
7. Attention-mask correctness and dynamic batch padding.
8. Bag of Words (BoW) count vectors and N-gram extraction.
9. TF-IDF from scratch exact mathematical verification and comparison against Scikit-learn.
10. Robustness on empty, None, and invalid inputs.
"""

import math
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from nlp.tokenization.tokenizers import WordTokenizer, CharTokenizer, BPETokenizer
from nlp.tokenization.vocabulary import Vocabulary
from nlp.tokenization.padding import (
    pad_sequence,
    truncate_sequence,
    pad_batch,
    SequenceBatch
)
from nlp.tokenization.text_representations import (
    BagOfWords,
    NGramVectorizer,
    TfidfVectorizerScratch,
    extract_ngrams
)


class TestTokenizers:
    """Tests Word, Character, and BPE tokenization."""

    def test_word_tokenizer_basic_and_special_tags(self):
        tokenizer = WordTokenizer(lowercase=True)
        text = "HTTP 502 Bad Gateway to <IP>:<NUM> after 4120ms!"
        tokens = tokenizer.tokenize(text)

        assert "<IP>" in tokens
        assert "<NUM>" in tokens
        assert "http" in tokens
        assert "502" in tokens
        assert "!" in tokens

    def test_word_tokenizer_edge_cases(self):
        tokenizer = WordTokenizer()
        assert tokenizer.tokenize(None) == []
        assert tokenizer.tokenize("") == []
        assert tokenizer.tokenize("   ") == []
        assert tokenizer.tokenize(12345) == ["12345"]

    def test_char_tokenizer_and_unicode(self):
        tokenizer = CharTokenizer(preserve_special_tokens=True)
        text = "Host: <IP> \u2714"
        tokens = tokenizer.tokenize(text)

        assert "<IP>" in tokens
        assert "\u2714" in tokens
        assert "H" in tokens
        assert ":" in tokens

        tokenizer_raw = CharTokenizer(preserve_special_tokens=False)
        tokens_raw = tokenizer_raw.tokenize("<IP>")
        assert tokens_raw == ["<", "I", "P", ">"]

    def test_bpe_training_and_merge_rules(self):
        # Educational corpus with repeated subwords
        corpus = [
            "low low low low low",
            "lowest lowest",
            "newer newer newer newer newer newer",
            "wider wider wider"
        ]
        bpe = BPETokenizer(lowercase=True)
        bpe.train(corpus, max_vocab_size=60, num_merges=10)

        # Merge rules must have been learned
        assert len(bpe.merges) > 0
        assert len(bpe.merges) <= 10
        assert len(bpe.vocab) > 0

        # Most frequent symbol pair (e.g. 'e', 'r') should be merged
        er_merged = any(pair == ("e", "r") for pair in bpe.merges)
        assert er_merged is True

    def test_bpe_encoding_known_and_unseen_words(self):
        corpus = ["error error error connection connection"]
        bpe = BPETokenizer(lowercase=True)
        bpe.train(corpus, max_vocab_size=50, num_merges=6)

        # Known word
        tokens_known = bpe.tokenize("error")
        assert len(tokens_known) > 0

        # Unseen word (should gracefully break into characters or partial subwords)
        tokens_unseen = bpe.tokenize("unknown_incident")
        assert len(tokens_unseen) > 0

        # Decoding test
        decoded = bpe.decode(bpe.tokenize("connection error"))
        assert "connection" in decoded
        assert "error" in decoded


class TestVocabulary:
    """Tests Vocabulary index stability, frequency filtering, and encoding/decoding."""

    def test_fixed_special_token_indices(self):
        vocab = Vocabulary()
        assert vocab.token_to_idx["<pad>"] == 0
        assert vocab.token_to_idx["<unk>"] == 1
        assert vocab.token_to_idx["<bos>"] == 2
        assert vocab.token_to_idx["<eos>"] == 3
        assert vocab.token_to_idx["<mask>"] == 4

        assert vocab.idx_to_token[0] == "<pad>"
        assert vocab.idx_to_token[1] == "<unk>"
        assert vocab.idx_to_token[2] == "<bos>"
        assert vocab.idx_to_token[3] == "<eos>"
        assert vocab.idx_to_token[4] == "<mask>"

    def test_vocabulary_building_and_min_freq(self):
        docs = [
            ["database", "error", "connection"],
            ["database", "connection", "pool"],
            ["database", "timeout", "rare_token"]
        ]
        vocab = Vocabulary(min_freq=2)
        vocab.build_vocab(docs)

        # "database" (freq 3), "connection" (freq 2) must be present
        assert "database" in vocab
        assert "connection" in vocab
        # "rare_token" (freq 1) must be excluded
        assert "rare_token" not in vocab

        # Special token indices must remain unchanged at 0-4
        assert vocab["<pad>"] == 0
        assert vocab["<unk>"] == 1

        # Regular tokens start at index 5
        assert vocab["database"] >= 5

    def test_encode_and_decode_with_oov(self):
        docs = [["database", "connection", "failed"]]
        vocab = Vocabulary()
        vocab.build_vocab(docs)

        # Known tokens
        encoded = vocab.encode(["database", "connection"], add_bos=True, add_eos=True)
        assert encoded[0] == Vocabulary.BOS_IDX
        assert encoded[-1] == Vocabulary.EOS_IDX

        # OOV token maps to UNK_IDX (1)
        encoded_oov = vocab.encode(["database", "unseen_token"])
        assert encoded_oov[1] == Vocabulary.UNK_IDX

        # Decode
        decoded = vocab.decode(encoded_oov, skip_special_tokens=False)
        assert decoded == ["database", "<unk>"]

        decoded_clean = vocab.decode([Vocabulary.BOS_IDX, vocab["database"], Vocabulary.EOS_IDX], skip_special_tokens=True)
        assert decoded_clean == ["database"]


class TestPaddingAndBatching:
    """Tests truncation, padding, attention masks, and dynamic batching."""

    def test_pre_and_post_padding(self):
        seq = [10, 11, 12]
        padded_post, mask_post = pad_sequence(seq, target_length=5, pad_idx=0, padding_side="post")
        assert padded_post == [10, 11, 12, 0, 0]
        assert mask_post == [1, 1, 1, 0, 0]

        padded_pre, mask_pre = pad_sequence(seq, target_length=5, pad_idx=0, padding_side="pre")
        assert padded_pre == [0, 0, 10, 11, 12]
        assert mask_pre == [0, 0, 1, 1, 1]

    def test_pre_and_post_truncation(self):
        seq = [1, 2, 3, 4, 5]
        assert truncate_sequence(seq, max_length=3, truncation_side="post") == [1, 2, 3]
        assert truncate_sequence(seq, max_length=3, truncation_side="pre") == [3, 4, 5]

    def test_dynamic_pad_batch(self):
        batch = [
            [10, 11],
            [20, 21, 22, 23],
            [30]
        ]
        result = pad_batch(batch, pad_idx=0, padding_side="post")
        assert isinstance(result, SequenceBatch)
        assert result.batch_size == 3
        assert result.max_len == 4

        assert result.padded_tokens[0] == [10, 11, 0, 0]
        assert result.attention_mask[0] == [1, 1, 0, 0]
        assert result.lengths == [2, 4, 1]

    def test_empty_batch_handling(self):
        empty_batch = pad_batch([])
        assert empty_batch.batch_size == 0
        assert empty_batch.padded_tokens == []
        assert empty_batch.attention_mask == []

    def test_optional_torch_conversion(self):
        batch = pad_batch([[1, 2], [3, 4, 5]])
        tensors = batch.to_torch()
        assert tensors["input_ids"].shape == (2, 3)
        assert tensors["attention_mask"].shape == (2, 3)
        assert tensors["lengths"].tolist() == [2, 3]


class TestClassicalRepresentations:
    """Tests Bag of Words, N-grams, and from-scratch TF-IDF."""

    def test_bag_of_words_counts(self):
        docs = [
            ["connection", "error", "connection"],
            ["timeout", "error"]
        ]
        bow = BagOfWords()
        matrix = bow.fit_transform(docs)

        # Features sorted: ['connection', 'error', 'timeout']
        assert bow.get_feature_names() == ["connection", "error", "timeout"]
        # Doc 0: 2 connections, 1 error, 0 timeouts
        assert matrix[0].tolist() == [2, 1, 0]
        # Doc 1: 0 connections, 1 error, 1 timeout
        assert matrix[1].tolist() == [0, 1, 1]

    def test_ngram_extraction_and_vectorizer(self):
        tokens = ["database", "connection", "pool", "exhausted"]
        bigrams = extract_ngrams(tokens, n=2)
        assert bigrams == ["database connection", "connection pool", "pool exhausted"]

        ngram_vec = NGramVectorizer(ngram_range=(1, 2))
        matrix = ngram_vec.fit_transform([tokens])
        feature_names = ngram_vec.get_feature_names()

        assert "database" in feature_names
        assert "database connection" in feature_names
        assert len(feature_names) == 4 + 3  # 4 unigrams + 3 bigrams

    def test_tfidf_scratch_math_formula(self):
        docs = [
            ["database", "error"],
            ["database", "timeout"],
            ["network", "timeout"]
        ]
        tfidf = TfidfVectorizerScratch(smooth_idf=True, norm="l2")
        matrix = tfidf.fit_transform(docs)

        # Total docs N = 3
        # df("database") = 2 -> idf = ln((1 + 3) / (1 + 2)) + 1 = ln(4/3) + 1 = 1.287682...
        # df("error") = 1 -> idf = ln((1 + 3) / (1 + 1)) + 1 = ln(4/2) + 1 = ln(2) + 1 = 1.693147...
        vocab = tfidf.vocabulary
        expected_idf_db = math.log(4.0 / 3.0) + 1.0
        expected_idf_err = math.log(4.0 / 2.0) + 1.0

        assert abs(tfidf.idf_[vocab["database"]] - expected_idf_db) < 1e-6
        assert abs(tfidf.idf_[vocab["error"]] - expected_idf_err) < 1e-6

        # Row 0 L2 norm should be 1.0
        row0_norm = np.linalg.norm(matrix[0])
        assert abs(row0_norm - 1.0) < 1e-6

    def test_tfidf_scratch_matches_sklearn(self):
        corpus_texts = [
            "database connection pool exhausted",
            "slow query detected on database orders",
            "network latency spike to database cluster",
            "authentication failed for user on network"
        ]
        tokenized_corpus = [doc.split() for doc in corpus_texts]

        # 1. Custom scratch implementation
        scratch = TfidfVectorizerScratch(smooth_idf=True, norm="l2")
        scratch_matrix = scratch.fit_transform(tokenized_corpus)

        # 2. Scikit-learn baseline with identical settings
        sklearn_vec = TfidfVectorizer(
            tokenizer=lambda text: text.split(),
            token_pattern=None,
            smooth_idf=True,
            norm="l2",
            lowercase=False
        )
        sklearn_matrix = sklearn_vec.fit_transform(corpus_texts).toarray()

        # Both feature names should match
        assert scratch.get_feature_names() == sklearn_vec.get_feature_names_out().tolist()

        # Check IDF vectors match within numerical tolerance
        np.testing.assert_allclose(scratch.idf_, sklearn_vec.idf_, rtol=1e-5, atol=1e-5)

        # Check transformed TF-IDF matrices match within numerical tolerance
        np.testing.assert_allclose(scratch_matrix, sklearn_matrix, rtol=1e-5, atol=1e-5)

    def test_tfidf_empty_and_unseen_terms(self):
        docs = [["database", "error"]]
        tfidf = TfidfVectorizerScratch()
        tfidf.fit(docs)

        # Empty document transform
        empty_res = tfidf.transform([[]])
        assert empty_res.shape == (1, 2)
        assert np.all(empty_res == 0.0)

        # Document with only unseen terms
        unseen_res = tfidf.transform([["completely", "unknown", "tokens"]])
        assert unseen_res.shape == (1, 2)
        assert np.all(unseen_res == 0.0)
