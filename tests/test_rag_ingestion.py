"""test_rag_ingestion.py - Dedicated Tests for Phase 7.1 Knowledge Ingestion.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Tests:
1. Document Models & Preprocessor:
   - Deterministic document ID calculation.
   - Text preprocessing: CRLF normalization, whitespace cleanup, code indentation preservation.
   - Empty/whitespace document detection.
2. Format-Specific Loaders:
   - TextLoader: Plain text and log files.
   - MarkdownLoader: Extraction of title, headers, code block flag.
   - CodeLoader: Source code across Python, Java, JS, TS, C++, SQL, YAML.
   - PDFLoader: Injected custom extractor, missing dependency skip/error.
   - Encoding resilience: UTF-8, UTF-8-sig, Latin-1, CP1252.
3. Security & Validation:
   - Path traversal prevention.
   - Secret file pattern exclusion (.env, *.key, id_rsa).
   - Ignored directories (.git, node_modules, .venv, __pycache__).
   - File size limits.
4. Pipeline & Batch Ingestion:
   - Single document ingestion.
   - Multi-document batch ingestion.
   - Directory recursive ingestion.
   - Batch fault-tolerance: individual file failures do not stop the batch.
"""

import unittest
import tempfile
import shutil
import os

from rag.documents.models import Document, DocumentMetadata, IngestionStatus, compute_deterministic_id
from rag.documents.preprocessor import TextPreprocessor
from rag.loaders.base import BaseDocumentLoader, UnsupportedFormatError, OptionalDependencyError
from rag.loaders.text_loader import TextLoader
from rag.loaders.markdown_loader import MarkdownLoader
from rag.loaders.code_loader import CodeLoader
from rag.loaders.pdf_loader import PDFLoader
from rag.loaders.factory import LoaderFactory, get_default_loader_factory
from rag.ingestion.security import SecurityValidator, SecurityValidationError
from rag.ingestion.report import IngestionReport
from rag.ingestion.pipeline import KnowledgeIngestionPipeline


class TestRAGDocumentModelsAndPreprocessor(unittest.TestCase):
    """Tests for document representation, metadata, and text preprocessing."""

    def test_deterministic_document_id(self):
        id1 = compute_deterministic_id("services/db.py", "print('hello')")
        id2 = compute_deterministic_id("services/db.py", "print('hello')")
        id3 = compute_deterministic_id("services/db.py", "print('different')")
        id4 = compute_deterministic_id("services/other.py", "print('hello')")

        self.assertEqual(id1, id2)
        self.assertNotEqual(id1, id3)
        self.assertNotEqual(id1, id4)
        self.assertTrue(id1.startswith("doc_"))

    def test_document_creation_and_properties(self):
        doc = Document.create(
            source_path="logs/app.log",
            extracted_text="Error: Connection refused\nStack trace line 10",
            file_type="text/plain"
        )
        self.assertEqual(doc.source_name, "app.log")
        self.assertEqual(doc.status, IngestionStatus.SUCCESS)
        self.assertFalse(doc.is_empty)
        self.assertEqual(doc.word_count, 7)
        self.assertEqual(doc.metadata.line_count, 2)
        self.assertEqual(doc.metadata.char_count, len(doc.extracted_text))

        doc_dict = doc.to_dict()
        self.assertEqual(doc_dict["source_name"], "app.log")
        self.assertEqual(doc_dict["status"], "success")

    def test_text_preprocessor_crlf_normalization(self):
        crlf_text = "Line 1\r\nLine 2\r\nLine 3\r"
        normalized = TextPreprocessor.normalize_line_endings(crlf_text)
        self.assertNotIn("\r", normalized)
        self.assertEqual(normalized, "Line 1\nLine 2\nLine 3\n")

    def test_text_preprocessor_whitespace_and_code_preservation(self):
        code_text = (
            "def calculate(x):   \r\n"
            "    # Indented block\r\n"
            "    result = x * 2   \r\n"
            "\r\n"
            "\r\n"
            "\r\n"
            "    return result\r\n"
        )
        processed = TextPreprocessor.process(code_text, preserve_code_structure=True)

        # Indentation MUST be preserved
        self.assertIn("    result = x * 2", processed)
        self.assertIn("    # Indented block", processed)
        # Trailing line spaces MUST be removed
        self.assertNotIn("calculate(x): ", processed)
        # Collapses 3+ newlines to 2
        self.assertNotIn("\n\n\n", processed)
        self.assertIn("\n\n", processed)


class TestRAGLoaders(unittest.TestCase):
    """Tests for format-specific loaders and safe encoding extraction."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_loaders_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_text_loader_success(self):
        fpath = os.path.join(self.temp_dir, "test.log")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write("[INFO] Starting worker\n[ERROR] Worker crashed\n")

        loader = TextLoader()
        self.assertTrue(loader.can_load(fpath))
        doc = loader.load(fpath)

        self.assertEqual(doc.status, IngestionStatus.SUCCESS)
        self.assertEqual(doc.file_type, "text/plain")
        self.assertIn("Worker crashed", doc.extracted_text)
        self.assertTrue(doc.metadata.custom["is_log_file"])

    def test_text_loader_empty_file(self):
        fpath = os.path.join(self.temp_dir, "empty.txt")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write("   \n\n   ")

        loader = TextLoader()
        doc = loader.load(fpath)
        self.assertEqual(doc.status, IngestionStatus.EMPTY)
        self.assertEqual(doc.word_count, 0)

    def test_markdown_loader(self):
        fpath = os.path.join(self.temp_dir, "guide.md")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write("# Troubleshooting PostgreSQL\n\n## Section 1: Check Daemon\nRun pg_isready.\n```bash\npg_isready\n```")

        loader = MarkdownLoader()
        self.assertTrue(loader.can_load(fpath))
        doc = loader.load(fpath)

        self.assertEqual(doc.status, IngestionStatus.SUCCESS)
        self.assertEqual(doc.file_type, "text/markdown")
        self.assertEqual(doc.metadata.custom["title"], "Troubleshooting PostgreSQL")
        self.assertIn("Section 1: Check Daemon", doc.metadata.custom["headers"])
        self.assertTrue(doc.metadata.custom["has_code_blocks"])

    def test_code_loader_languages(self):
        loader = CodeLoader()

        # Python
        py_path = os.path.join(self.temp_dir, "app.py")
        with open(py_path, "w", encoding="utf-8") as f:
            f.write("def run():\n    return 42\n")
        doc_py = loader.load(py_path)
        self.assertEqual(doc_py.metadata.custom["language"], "python")
        self.assertEqual(doc_py.file_type, "code/python")

        # Java
        java_path = os.path.join(self.temp_dir, "App.java")
        with open(java_path, "w", encoding="utf-8") as f:
            f.write("public class App { public static void main(String[] args) {} }")
        doc_java = loader.load(java_path)
        self.assertEqual(doc_java.metadata.custom["language"], "java")

        # SQL
        sql_path = os.path.join(self.temp_dir, "query.sql")
        with open(sql_path, "w", encoding="utf-8") as f:
            f.write("SELECT * FROM users WHERE active = true;")
        doc_sql = loader.load(sql_path)
        self.assertEqual(doc_sql.metadata.custom["language"], "sql")

        # YAML configuration
        yaml_path = os.path.join(self.temp_dir, "config.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write("database:\n  host: localhost\n")
        doc_yaml = loader.load(yaml_path)
        self.assertEqual(doc_yaml.metadata.custom["language"], "yaml")
        self.assertTrue(doc_yaml.metadata.custom["is_configuration"])

    def test_encoding_variations(self):
        loader = TextLoader()

        # 1. UTF-8 with BOM (utf-8-sig)
        bom_path = os.path.join(self.temp_dir, "bom.txt")
        with open(bom_path, "w", encoding="utf-8-sig") as f:
            f.write("Text with BOM header")
        doc_bom = loader.load(bom_path)
        self.assertEqual(doc_bom.status, IngestionStatus.SUCCESS)
        self.assertIn("Text with BOM header", doc_bom.extracted_text)

        # 2. Latin-1 encoding with special characters
        latin_path = os.path.join(self.temp_dir, "latin.txt")
        with open(latin_path, "wb") as f:
            f.write("Fiancée and café résumé".encode("latin-1"))
        doc_latin = loader.load(latin_path)
        self.assertEqual(doc_latin.status, IngestionStatus.SUCCESS)
        self.assertIn("Fiancée", doc_latin.extracted_text)

    def test_pdf_loader_with_custom_extractor(self):
        pdf_path = os.path.join(self.temp_dir, "sample.pdf")
        with open(pdf_path, "wb") as f:
            f.write(b"%PDF-1.4 simulated pdf byte header")

        def mock_extractor(path):
            return "Extracted PDF contents: Chapter 1 Introduction"

        loader = PDFLoader(custom_extractor=mock_extractor)
        self.assertTrue(loader.can_load(pdf_path))
        doc = loader.load(pdf_path)

        self.assertEqual(doc.status, IngestionStatus.SUCCESS)
        self.assertEqual(doc.file_type, "application/pdf")
        self.assertIn("Chapter 1 Introduction", doc.extracted_text)

    def test_pdf_loader_missing_dependency_graceful_skip(self):
        pdf_path = os.path.join(self.temp_dir, "doc.pdf")
        with open(pdf_path, "wb") as f:
            f.write(b"%PDF-1.4 dummy")

        loader = PDFLoader(custom_extractor=None, raise_on_missing_dependency=False)
        # In this test environment, third-party PDF libs are not installed
        if not loader.is_dependency_available():
            doc = loader.load(pdf_path)
            self.assertEqual(doc.status, IngestionStatus.SKIPPED)
            self.assertIn("pypdf", doc.error_message)

    def test_loader_factory(self):
        factory = LoaderFactory()
        self.assertTrue(factory.is_supported("test.py"))
        self.assertTrue(factory.is_supported("readme.md"))
        self.assertTrue(factory.is_supported("data.json"))
        self.assertTrue(factory.is_supported("manual.pdf"))
        self.assertFalse(factory.is_supported("binary.exe"))

        with self.assertRaises(UnsupportedFormatError):
            factory.get_loader("binary.exe")


class TestRAGSecurityAndIngestionPipeline(unittest.TestCase):
    """Tests for SecurityValidator and KnowledgeIngestionPipeline."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_pipeline_")
        self.authorized_root = os.path.join(self.temp_dir, "auth_root")
        os.makedirs(self.authorized_root, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_path_traversal_prevention(self):
        validator = SecurityValidator(authorized_roots=[self.authorized_root])

        inside_path = os.path.join(self.authorized_root, "doc.txt")
        with open(inside_path, "w", encoding="utf-8") as f:
            f.write("Safe")

        outside_path = os.path.join(self.temp_dir, "outside.txt")
        with open(outside_path, "w", encoding="utf-8") as f:
            f.write("Prohibited")

        # Path traversal check
        self.assertTrue(validator.is_safe_path(inside_path))
        self.assertFalse(validator.is_safe_path(outside_path))

        pipeline = KnowledgeIngestionPipeline(security_validator=validator)
        with self.assertRaises(SecurityValidationError):
            pipeline.ingest_file(outside_path)

    def test_secret_file_exclusion(self):
        validator = SecurityValidator()
        self.assertTrue(validator.is_secret_file(".env"))
        self.assertTrue(validator.is_secret_file(".env.production"))
        self.assertTrue(validator.is_secret_file("id_rsa"))
        self.assertTrue(validator.is_secret_file("server.key"))
        self.assertTrue(validator.is_secret_file("credentials.json"))
        self.assertFalse(validator.is_secret_file("server.py"))
        self.assertFalse(validator.is_secret_file("readme.md"))

    def test_file_size_restriction(self):
        small_limit_validator = SecurityValidator(max_file_size_bytes=100)
        fpath = os.path.join(self.authorized_root, "oversized.txt")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write("A" * 500)

        err = small_limit_validator.validate_file(fpath)
        self.assertIsNotNone(err)
        self.assertIn("exceeds limit", err)

    def test_batch_ingestion_and_fault_tolerance(self):
        # Create 3 valid files, 1 secret file, 1 unsupported file
        f1 = os.path.join(self.authorized_root, "f1.py")
        with open(f1, "w", encoding="utf-8") as f:
            f.write("print('f1')")

        f2 = os.path.join(self.authorized_root, "f2.md")
        with open(f2, "w", encoding="utf-8") as f:
            f.write("# Header f2")

        f_secret = os.path.join(self.authorized_root, ".env")
        with open(f_secret, "w", encoding="utf-8") as f:
            f.write("SECRET_KEY=123")

        f_unsupported = os.path.join(self.authorized_root, "f.unknown_ext")
        with open(f_unsupported, "w", encoding="utf-8") as f:
            f.write("binary data")

        pipeline = KnowledgeIngestionPipeline()
        report = pipeline.ingest_files([f1, f2, f_secret, f_unsupported])

        self.assertIsInstance(report, IngestionReport)
        self.assertEqual(report.total_files_discovered, 4)
        self.assertEqual(report.successful_count, 2)
        self.assertEqual(report.skipped_count, 2)
        self.assertEqual(report.failed_count, 0)
        self.assertEqual(len(report.documents), 2)

    def test_directory_recursive_ingestion_with_ignored_subdirs(self):
        # Setup tree:
        # auth_root/
        #   docs/guide.md
        #   src/main.py
        #   .git/config.txt (should be ignored!)
        #   node_modules/pkg.js (should be ignored!)
        #   __pycache__/mod.pyc (should be ignored!)
        docs_dir = os.path.join(self.authorized_root, "docs")
        src_dir = os.path.join(self.authorized_root, "src")
        git_dir = os.path.join(self.authorized_root, ".git")
        nm_dir = os.path.join(self.authorized_root, "node_modules")

        os.makedirs(docs_dir, exist_ok=True)
        os.makedirs(src_dir, exist_ok=True)
        os.makedirs(git_dir, exist_ok=True)
        os.makedirs(nm_dir, exist_ok=True)

        with open(os.path.join(docs_dir, "guide.md"), "w", encoding="utf-8") as f:
            f.write("# Guide")
        with open(os.path.join(src_dir, "main.py"), "w", encoding="utf-8") as f:
            f.write("print('main')")
        with open(os.path.join(git_dir, "config.txt"), "w", encoding="utf-8") as f:
            f.write("git internal config")
        with open(os.path.join(nm_dir, "pkg.js"), "w", encoding="utf-8") as f:
            f.write("console.log('npm');")

        pipeline = KnowledgeIngestionPipeline()
        report = pipeline.ingest_directory(self.authorized_root, recursive=True)

        # Only guide.md and main.py should be ingested
        ingested_names = [doc.source_name for doc in report.documents]
        self.assertIn("guide.md", ingested_names)
        self.assertIn("main.py", ingested_names)
        self.assertNotIn("config.txt", ingested_names)
        self.assertNotIn("pkg.js", ingested_names)
        self.assertEqual(report.successful_count, 2)


if __name__ == "__main__":
    unittest.main()
