"""
AutoOps AI - Phase 2: Software Testing Fundamentals
Unit tests for log_analyzer.py using pytest.
"""

import sys
from pathlib import Path

# Ensure project root is available in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from collections import Counter
from log_analyzer import parse_log_line, analyze_logs, generate_report


def test_parse_log_line_valid_info():
    """
    Test parse_log_line() extracts timestamp, level, and message correctly
    from a valid INFO log line.
    """
    line = "2026-10-16 08:00:01 [INFO] AutoOps service initialized. Version: 1.0.0\n"
    parsed = parse_log_line(line)

    assert parsed is not None
    assert parsed["timestamp"] == "2026-10-16 08:00:01"
    assert parsed["level"] == "INFO"
    assert parsed["message"] == "AutoOps service initialized. Version: 1.0.0"


def test_parse_log_line_valid_error():
    """
    Test parse_log_line() extracts timestamp, level, and message correctly
    from a valid ERROR log line.
    """
    line = "2026-10-16 08:07:22 [ERROR] Database connection failed: connection pool exhausted"
    parsed = parse_log_line(line)

    assert parsed is not None
    assert parsed["timestamp"] == "2026-10-16 08:07:22"
    assert parsed["level"] == "ERROR"
    assert parsed["message"] == "Database connection failed: connection pool exhausted"


def test_parse_log_line_malformed():
    """
    Test parse_log_line() returns None for malformed log entries that do not match the expected pattern.
    """
    malformed_line = "THIS IS A MALFORMED LOG LINE WITHOUT TIMESTAMP OR LOG LEVEL"
    assert parse_log_line(malformed_line) is None

    invalid_date = "2026/10/16 08:00:01 [INFO] Invalid date separator"
    assert parse_log_line(invalid_date) is None


def test_parse_log_line_blank():
    """
    Test parse_log_line() returns None for empty and whitespace-only lines.
    """
    assert parse_log_line("") is None
    assert parse_log_line("   \n\t  ") is None


def test_analyze_logs_repeated_errors(tmp_path):
    """
    Test analyze_logs() processes a log file and correctly groups and counts repeated ERROR messages.
    Uses pytest's tmp_path fixture for an isolated temporary test file.
    """
    test_log_file = tmp_path / "test_sample.log"
    log_content = (
        "2026-10-16 08:00:01 [INFO] Service initialized.\n"
        "2026-10-16 08:07:22 [ERROR] Database connection failed: connection pool exhausted\n"
        "2026-10-16 08:07:25 [ERROR] Database connection failed: connection pool exhausted\n"
        "2026-10-16 08:10:45 [ERROR] Request timed out after 30000ms: gateway timeout from auth-service\n"
        "2026-10-16 08:13:18 [ERROR] Database connection failed: connection pool exhausted\n"
        "2026-10-16 08:20:00 [INFO] Routine sync completed: 450 records updated\n"
    )
    test_log_file.write_text(log_content, encoding="utf-8")

    results = analyze_logs(test_log_file)

    # Validate overall parsing stats
    assert results["file_exists"] is True
    assert results["total_lines"] == 6
    assert results["parsed_entries"] == 6
    assert results["malformed_lines"] == 0
    assert results["level_counts"]["INFO"] == 2
    assert results["level_counts"]["ERROR"] == 4

    # Validate error grouping counts
    repeated_error = "Database connection failed: connection pool exhausted"
    single_error = "Request timed out after 30000ms: gateway timeout from auth-service"

    assert results["error_groups"][repeated_error] == 3
    assert results["error_groups"][single_error] == 1
    assert len(results["error_groups"]) == 2


def test_analyze_logs_missing_file(tmp_path):
    """
    Test analyze_logs() handles non-existent log file paths gracefully.
    """
    missing_path = tmp_path / "non_existent.log"
    results = analyze_logs(missing_path)

    assert results["file_exists"] is False
    assert results["error_message"] == f"Log file not found at: {missing_path}"
    assert results["total_lines"] == 0
    assert results["parsed_entries"] == 0
    assert results["is_empty"] is False


def test_analyze_logs_empty_file(tmp_path):
    """
    Test analyze_logs() handles an existing but empty log file gracefully.
    """
    empty_path = tmp_path / "empty.log"
    empty_path.write_text("", encoding="utf-8")

    results = analyze_logs(empty_path)

    assert results["file_exists"] is True
    assert results["is_empty"] is True
    assert results["total_lines"] == 0
    assert results["parsed_entries"] == 0
    assert results["malformed_lines"] == 0
    assert results["error_message"] is None


def test_analyze_logs_mixed_entries_and_blank_lines(tmp_path):
    """
    Test analyze_logs() with valid entries of different levels, a malformed line,
    and a blank line to verify total_lines, parsed_entries, malformed_lines, and level_counts.
    """
    test_log_file = tmp_path / "mixed_sample.log"
    log_content = (
        "2026-10-16 08:00:01 [INFO] Service initialized.\n"
        "2026-10-16 08:02:30 [WARNING] High memory usage detected: 78% of allocated RAM in use\n"
        "THIS IS A MALFORMED LOG LINE WITHOUT TIMESTAMP OR LOG LEVEL\n"
        "\n"
    )
    test_log_file.write_text(log_content, encoding="utf-8")

    results = analyze_logs(test_log_file)

    # Total lines: len(lines) reads 4 physical lines from file (including blank line)
    assert results["total_lines"] == 4

    # Successfully parsed entries: exactly 2 valid lines (INFO and WARNING)
    assert results["parsed_entries"] == 2

    # Malformed lines: only non-empty non-matching lines are counted as malformed (1 line)
    # Blank lines are skipped (line 111-113 of log_analyzer.py) and not counted as malformed
    assert results["malformed_lines"] == 1

    # Log-level counts: 1 INFO and 1 WARNING recorded
    assert results["level_counts"]["INFO"] == 1
    assert results["level_counts"]["WARNING"] == 1
    assert results["level_counts"]["ERROR"] == 0
    assert len(results["level_counts"]) == 2


def test_generate_report(tmp_path):
    """
    Test generate_report() writes a formatted summary report file to disk
    and ensures the content accurately reflects the provided analysis results.
    """
    analysis_data = {
        "file_path": "/var/log/mock_app.log",
        "file_exists": True,
        "total_lines": 5,
        "parsed_entries": 4,
        "malformed_lines": 1,
        "level_counts": Counter({"INFO": 2, "ERROR": 2}),
        "error_groups": Counter({"Database connection pool exhausted": 2}),
        "timeout_errors": [("2026-10-16 08:10:45", "Database connection pool exhausted")],
        "sample_malformed": [(3, "INVALID LOG ENTRY")],
        "is_empty": False,
        "error_message": None,
    }

    report_path = tmp_path / "reports" / "test_report.txt"
    returned_path = generate_report(analysis_data, report_path)

    # Verify the return value and file creation
    assert returned_path == report_path
    assert report_path.exists()
    assert report_path.is_file()

    # Read the generated report content
    content = report_path.read_text(encoding="utf-8")

    # Verify key sections and metrics from the analysis data
    assert "AUTOOPS AI - LOG ANALYSIS SUMMARY REPORT" in content
    assert "Source Log File   : /var/log/mock_app.log" in content
    assert "Total Lines Read        : 5" in content
    assert "Successfully Parsed     : 4" in content
    assert "Malformed / Skipped     : 1" in content
    assert "[INFO    ] :    2 occurrences ( 50.0%)" in content
    assert "[ERROR   ] :    2 occurrences ( 50.0%)" in content
    assert "Total Unique Error Messages: 1" in content
    assert "(1) Repeated 2x: Database connection pool exhausted" in content
    assert "Detected 1 timeout related event(s):" in content
    assert 'Line 3: "INVALID LOG ENTRY"' in content
    assert "END OF AUTOOPS ANALYSIS REPORT" in content



