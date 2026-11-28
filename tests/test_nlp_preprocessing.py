"""test_nlp_preprocessing.py - Unit & Integration Tests for Subphase 5.1.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.1)

Verifies:
1. Text normalization, Unicode NFKD handling, whitespace collapse.
2. Domain entity masking: IPv4, IPv6, Hex memory addresses, Unix/Windows paths, URLs, Durations, IDs, Ports.
3. Operational stop-word filtering and negation preservation ("not", "failed", "down").
4. Porter stemming and WordNet lemmatization error/fallback behaviors.
5. Handling of empty, None, malformed, and non-string inputs.
6. Integrated LogPreprocessor pipeline and ProcessedLog container.
7. Synthetic dataset schema, row count (250), balanced categories (50 each), and null check.
"""

from pathlib import Path
import csv
import pytest
import warnings

from nlp.preprocessing.text_cleaner import TextCleaner
from nlp.preprocessing.stop_words import (
    GENERAL_ENGLISH_STOP_WORDS,
    CRITICAL_OPERATIONAL_TOKENS,
    OPERATIONAL_STOP_WORDS,
    filter_stop_words,
    analyze_stop_word_impact
)
from nlp.preprocessing.stem_lemmatize import (
    PorterStemmer,
    StemLemmatizeProcessor,
    WordNetCorpusUnavailableError
)
from nlp.preprocessing.log_preprocessor import LogPreprocessor, ProcessedLog


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "nlp" / "datasets" / "log_nlp_dataset.csv"


class TestTextCleaner:
    """Tests normalization and pattern-based entity masking."""

    def test_unicode_and_whitespace_normalization(self):
        cleaner = TextCleaner(lowercase=True, normalize_unicode=True)
        raw = "  Database   Connection\t\tLatency:\r\n  42ms  \u00A0  "
        normalized = cleaner.normalize(raw)
        assert normalized == "database connection latency: 42ms"

    def test_safe_handling_of_edge_inputs(self):
        cleaner = TextCleaner()
        assert cleaner.normalize(None) == ""
        assert cleaner.normalize("") == ""
        assert cleaner.normalize("   ") == ""
        assert cleaner.normalize(12345) == "12345"

        masked_none, entities_none = cleaner.mask_entities(cleaner.normalize(None))
        assert masked_none == ""
        assert entities_none["ip"] == []

    def test_ip_address_masking(self):
        cleaner = TextCleaner()
        # IPv4
        v4_text = "Connection refused by host 192.168.1.50 on port 5432"
        masked_v4, ent_v4 = cleaner.clean_and_mask(v4_text)
        assert "<IP>" in masked_v4
        assert "192.168.1.50" in ent_v4["ip"]

        # IPv6
        v6_text = "Neighbor discovery failed for fe80::1ff:fe00:3a60 on eth0"
        masked_v6, ent_v6 = cleaner.clean_and_mask(v6_text)
        assert "<IP>" in masked_v6
        assert any("fe80" in ip for ip in ent_v6["ip"])

    def test_hexadecimal_address_masking(self):
        cleaner = TextCleaner()
        raw = "Segmentation fault at memory address 0x7fff5fbff8a0 in worker process"
        masked, entities = cleaner.clean_and_mask(raw)
        assert "<HEX>" in masked
        assert "0x7fff5fbff8a0" in entities["hex"]
        assert "0x7fff5fbff8a0" not in masked

    def test_path_and_url_masking(self):
        cleaner = TextCleaner()
        # Unix path
        unix_text = "Configuration loaded from /etc/nginx/nginx.conf in 15ms"
        masked_unix, ent_unix = cleaner.clean_and_mask(unix_text)
        assert "<PATH>" in masked_unix
        assert any("/etc/nginx/nginx.conf" in p for p in ent_unix["path"])

        # Windows path
        win_text = r"Disk defragmentation completed on volume D:\data\log.txt in 12s"
        masked_win, ent_win = cleaner.clean_and_mask(win_text)
        assert "<PATH>" in masked_win

        # URL
        url_text = "Outgoing webhook to https://webhook.site/api/v1/notify returned 200"
        masked_url, ent_url = cleaner.clean_and_mask(url_text)
        assert "<PATH>" in masked_url

    def test_duration_and_number_masking(self):
        cleaner = TextCleaner()
        raw = "Slow query took 4120ms with 450 records and user_id=1042 on port 8080"
        masked, entities = cleaner.clean_and_mask(raw)

        # Durations masked before standalone numbers
        assert "<DURATION>" in masked
        assert any("4120ms" in d for d in entities["duration"])

        # Numbers masked
        assert "<NUM>" in masked
        assert "user_id=<NUM>" in masked
        assert "port <NUM>" in masked


class TestStopWords:
    """Tests operational stop-word handling and negation protection."""

    def test_operational_tokens_are_protected(self):
        assert "not" in CRITICAL_OPERATIONAL_TOKENS
        assert "failed" in CRITICAL_OPERATIONAL_TOKENS
        assert "down" in CRITICAL_OPERATIONAL_TOKENS
        assert "error" in CRITICAL_OPERATIONAL_TOKENS

        # Must NOT be in operational stop words
        assert "not" not in OPERATIONAL_STOP_WORDS
        assert "failed" not in OPERATIONAL_STOP_WORDS
        assert "down" not in OPERATIONAL_STOP_WORDS

    def test_filter_stop_words_preserves_operational_negations(self):
        tokens = ["database", "connection", "did", "not", "fail", "under", "load"]

        # Standard filtering strips "did", "not", "under"
        standard = filter_stop_words(tokens, preserve_operational=False)
        assert "not" not in standard
        assert "did" not in standard
        assert "under" not in standard

        # Operational filtering strips "did", "under", but PRESERVES "not" and "fail"
        operational = filter_stop_words(tokens, preserve_operational=True)
        assert "not" in operational
        assert "fail" in operational
        assert "did" not in operational
        assert "under" not in operational

    def test_analyze_stop_word_impact(self):
        tokens = ["the", "service", "is", "down", "and", "did", "not", "respond"]
        report = analyze_stop_word_impact(tokens)

        assert report["total_tokens"] == len(tokens)
        assert "down" in report["critical_tokens_saved"]
        assert "not" in report["critical_tokens_saved"]
        assert len(report["operational_filtered"]) > len(report["standard_filtered"])


class TestStemLemmatize:
    """Tests Porter stemming and WordNet lemmatization behaviors."""

    def test_porter_stemmer_determinism(self):
        stemmer = PorterStemmer()
        assert stemmer.stem("connecting") == "connect"
        assert stemmer.stem("connected") == "connect"
        assert stemmer.stem("connections") == "connect"
        assert stemmer.stem("exhausted") == "exhaust"
        assert stemmer.stem("retrying") == "retri"
        assert stemmer.stem("warnings") == "warn"

        # Entity placeholders should not be mutilated
        assert stemmer.stem("<IP>") == "<IP>"
        assert stemmer.stem("<PATH>") == "<PATH>"
        assert stemmer.stem("<DURATION>") == "<DURATION>"

    def test_wordnet_missing_corpus_behavior(self):
        processor = StemLemmatizeProcessor(fallback_to_stemmer=False)

        # In offline environment where WordNet corpus is not downloaded,
        # it must raise WordNetCorpusUnavailableError rather than silently claiming lemmatization
        if not processor.is_wordnet_available():
            with pytest.raises(WordNetCorpusUnavailableError):
                processor.lemmatize("connections")

    def test_wordnet_safe_fallback_to_stemmer(self):
        processor = StemLemmatizeProcessor(fallback_to_stemmer=True)

        if not processor.is_wordnet_available():
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                result, is_fallback = processor.lemmatize("connections")
                assert is_fallback is True
                assert result == "connect"  # Porter stem
                assert len(w) >= 1
                assert "WordNet corpus is not available" in str(w[-1].message)


class TestLogPreprocessorPipeline:
    """Tests integrated LogPreprocessor pipeline."""

    def test_full_pipeline_execution(self):
        pipeline = LogPreprocessor(
            lowercase=True,
            mask_entities=True,
            remove_stop_words=True,
            preserve_operational_tokens=True,
            stem=False
        )

        log = "Database connection pool exhausted: 20 of 20 connections in use at 10.0.1.25:5432"
        result = pipeline.preprocess(log)

        assert isinstance(result, ProcessedLog)
        assert result.raw_message == log
        assert "<IP>" in result.masked_message
        assert "<NUM>" in result.masked_message
        assert "exhausted" in result.tokens
        assert "database" in result.tokens
        assert result.token_count > 0

    def test_pipeline_preserves_critical_negation(self):
        pipeline = LogPreprocessor(
            remove_stop_words=True,
            preserve_operational_tokens=True
        )
        result = pipeline.preprocess("Health check did not fail for auth-service")
        assert "not" in result.tokens
        assert "fail" in result.tokens
        assert "did" not in result.tokens  # Non-operational stop word removed

    def test_pipeline_batch_processing(self):
        pipeline = LogPreprocessor()
        batch = [
            "Out of memory error in analytics-service",
            "HTTP 502 Bad Gateway to upstream 10.0.3.15:8080",
            ""
        ]
        results = pipeline.preprocess_batch(batch)
        assert len(results) == 3
        assert results[0].raw_message == batch[0]
        assert "<IP>" in results[1].masked_message
        assert results[2].token_count == 0

    def test_pipeline_stemming_option(self):
        pipeline = LogPreprocessor(stem=True, remove_stop_words=False)
        result = pipeline.preprocess("Retrying failed database connections")
        assert "retri" in result.tokens
        assert "fail" in result.tokens
        assert "connect" in result.tokens


class TestSyntheticDatasetIntegrity:
    """Tests that nlp/datasets/log_nlp_dataset.csv conforms to all requirements."""

    def test_dataset_exists_and_row_count(self):
        assert DATASET_PATH.exists(), f"Dataset file missing at {DATASET_PATH}"

        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))

        assert len(reader) == 250, f"Expected exactly 250 rows, got {len(reader)}"

    def test_dataset_schema(self):
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])

        expected_fields = {"log_id", "raw_message", "category", "severity", "masked_message"}
        assert expected_fields.issubset(fields), f"Missing fields: {expected_fields - fields}"

    def test_balanced_categories(self):
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))

        categories = {}
        for row in reader:
            cat = row["category"]
            categories[cat] = categories.get(cat, 0) + 1

        expected_categories = {"Database", "Network", "Security", "Resource", "Application"}
        assert set(categories.keys()) == expected_categories
        for cat in expected_categories:
            assert categories[cat] == 50, f"Category '{cat}' has {categories[cat]} rows (expected 50)"

    def test_no_null_or_empty_values(self):
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))

        for idx, row in enumerate(reader):
            for field in ["log_id", "raw_message", "category", "severity", "masked_message"]:
                assert row[field] and row[field].strip(), (
                    f"Row {idx} has empty or missing value in field '{field}'"
                )
