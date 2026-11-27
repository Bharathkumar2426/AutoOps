"""
AutoOps AI - Phase 1: Python Log Analyzer
=========================================
A beginner-friendly, modular log analyzer built using Python's standard library.

Capabilities:
1. Reads application log files.
2. Extracts timestamp, log level (INFO, WARNING, ERROR, etc.), and message.
3. Aggregates metrics by log level and groups repeated errors.
4. Generates a clear, human-readable summary report in the reports directory.
5. Robust error handling for missing files, malformed log lines, and empty files.
"""

import os
import sys
import re
import argparse
from datetime import datetime
from collections import Counter
from pathlib import Path


# Regular expression to parse standardized log entries:
# Example: 2026-10-16 08:00:01 [INFO] Service initialized.
# Group 1: Timestamp (YYYY-MM-DD HH:MM:SS)
# Group 2: Log Level (INFO, WARNING, ERROR, etc.)
# Group 3: Message
LOG_PATTERN = re.compile(
    r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+\[([A-Z]+)\]\s+(.*)$"
)


def parse_log_line(line: str) -> dict | None:
    """
    Parses a single line of text from a log file.

    Args:
        line: Raw log line string.

    Returns:
        A dictionary with keys 'timestamp', 'level', 'message' if line matches
        the expected format; None if the line is malformed or blank.
    """
    cleaned_line = line.strip()
    if not cleaned_line:
        return None

    match = LOG_PATTERN.match(cleaned_line)
    if not match:
        return None

    timestamp, level, message = match.groups()
    return {
        "timestamp": timestamp,
        "level": level.upper(),
        "message": message.strip(),
    }


DEFAULT_MODELS_DIR = Path("ml/models")


def load_ml_classifier(models_dir: Path | None = None) -> tuple | None:
    """
    Safely loads the trained ML classifier and TF-IDF vectorizer if available.

    Args:
        models_dir: Optional custom path to model directory. Defaults to ml/models.

    Returns:
        A tuple of (vectorizer, classifier) if artifacts are loaded; None otherwise.
    """
    try:
        import joblib
    except ImportError:
        return None

    target_dir = models_dir if models_dir is not None else DEFAULT_MODELS_DIR
    vec_path = target_dir / "tfidf_vectorizer.joblib"
    mod_path = target_dir / "log_classifier.joblib"

    if not vec_path.exists() or not mod_path.exists():
        return None

    try:
        vectorizer = joblib.load(vec_path)
        classifier = joblib.load(mod_path)
        return vectorizer, classifier
    except Exception:
        return None


def analyze_logs(
    file_path: Path,
    enable_ml: bool = False,
    models_dir: Path | None = None
) -> dict:
    """
    Reads and analyzes a log file, counting log levels and grouping errors.
    Optionally applies ML-based log classification if enabled.

    Args:
        file_path: Path object pointing to the log file.
        enable_ml: Boolean indicating whether to run ML prediction on messages.
        models_dir: Optional path to directory storing ML model artifacts.

    Returns:
        A dictionary containing analysis metrics and parsed details.
    """
    # Initialize container for analysis statistics
    results = {
        "file_path": str(file_path),
        "file_exists": True,
        "total_lines": 0,
        "parsed_entries": 0,
        "malformed_lines": 0,
        "level_counts": Counter(),
        "error_groups": Counter(),
        "timeout_errors": [],
        "sample_malformed": [],
        "is_empty": False,
        "error_message": None,
        "ml_enabled": False,
        "ml_status": None,
        "ml_predicted_counts": Counter(),
        "ml_predictions": [],
        "ml_discrepancies": [],
    }

    # Requirement 5: Handle missing files gracefully
    if not file_path.exists():
        results["file_exists"] = False
        results["error_message"] = f"Log file not found at: {file_path}"
        return results

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as exc:
        results["file_exists"] = False
        results["error_message"] = f"Unable to read log file ({exc})"
        return results

    results["total_lines"] = len(lines)

    # Requirement 5: Handle empty log files gracefully
    if results["total_lines"] == 0:
        results["is_empty"] = True
        return results

    # Initialize ML components if requested
    ml_tools = None
    if enable_ml:
        ml_tools = load_ml_classifier(models_dir)
        if ml_tools is not None:
            results["ml_enabled"] = True
            results["ml_status"] = "Active"
        else:
            results["ml_enabled"] = False
            results["ml_status"] = "Model artifacts not found; skipping ML classification."

    # Process each line sequentially
    for line_number, raw_line in enumerate(lines, start=1):
        parsed = parse_log_line(raw_line)

        if parsed is None:
            # Skip empty lines without treating them as malformed
            if raw_line.strip() == "":
                continue
            # Requirement 5: Track malformed lines without crashing
            results["malformed_lines"] += 1
            if len(results["sample_malformed"]) < 3:
                results["sample_malformed"].append((line_number, raw_line.strip()))
            continue

        results["parsed_entries"] += 1
        level = parsed["level"]
        message = parsed["message"]

        # Requirement 3: Count messages by original log level (never overridden)
        results["level_counts"][level] += 1

        # Requirement 3: Group repeated error messages
        if level == "ERROR":
            results["error_groups"][message] += 1
            # Special tracking for timeout issues
            if "timeout" in message.lower() or "timed out" in message.lower():
                results["timeout_errors"].append((parsed["timestamp"], message))

        # Optional ML Classification (AutoOps AI Phase 3)
        if results["ml_enabled"] and ml_tools is not None:
            vec, clf = ml_tools
            try:
                msg_vec = vec.transform([message])
                predicted_label = clf.predict(msg_vec)[0]
                results["ml_predicted_counts"][predicted_label] += 1

                pred_entry = {
                    "timestamp": parsed["timestamp"],
                    "original_level": level,
                    "predicted_level": predicted_label,
                    "message": message,
                    "match": (level == predicted_label),
                }
                results["ml_predictions"].append(pred_entry)

                # Identify discrepancies between original and predicted levels
                if level != predicted_label:
                    results["ml_discrepancies"].append(pred_entry)
            except Exception:
                pass

    return results


def format_summary_report(analysis: dict) -> str:
    """
    Formats the analysis results into a clean, human-readable text report.

    Args:
        analysis: Dictionary returned by analyze_logs().

    Returns:
        Formatted multi-line report string.
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    divider = "=" * 65
    sub_divider = "-" * 65

    report_lines = [
        divider,
        "          AUTOOPS AI - LOG ANALYSIS SUMMARY REPORT",
        divider,
        f"Generated At      : {now_str}",
        f"Source Log File   : {analysis.get('file_path')}",
        divider,
    ]

    # Handle missing file scenario
    if not analysis.get("file_exists"):
        report_lines.extend([
            "STATUS: FAILED TO PROCESS FILE",
            f"Reason: {analysis.get('error_message')}",
            divider,
        ])
        return "\n".join(report_lines)

    # Handle empty log scenario
    if analysis.get("is_empty"):
        report_lines.extend([
            "STATUS: LOG FILE IS EMPTY",
            "No log records were found to analyze.",
            divider,
        ])
        return "\n".join(report_lines)

    # General Statistics
    total_lines = analysis["total_lines"]
    parsed_entries = analysis["parsed_entries"]
    malformed_lines = analysis["malformed_lines"]

    report_lines.extend([
        "1. FILE METRICS",
        sub_divider,
        f"  Total Lines Read        : {total_lines}",
        f"  Successfully Parsed     : {parsed_entries}",
        f"  Malformed / Skipped     : {malformed_lines}",
        "",
        "2. LOG LEVEL DISTRIBUTION",
        sub_divider,
    ])

    if analysis["level_counts"]:
        for level, count in sorted(analysis["level_counts"].items()):
            pct = (count / parsed_entries * 100) if parsed_entries > 0 else 0
            report_lines.append(f"  [{level:<8}] : {count:>4} occurrences ({pct:>5.1f}%)")
    else:
        report_lines.append("  No valid log level entries recorded.")

    # Grouped Error Analysis
    report_lines.extend([
        "",
        "3. ERROR ANALYSIS & REPEATED PATTERNS",
        sub_divider,
    ])

    error_groups = analysis["error_groups"]
    if error_groups:
        report_lines.append(f"  Total Unique Error Messages: {len(error_groups)}")
        report_lines.append("")
        for rank, (msg, count) in enumerate(error_groups.most_common(), start=1):
            report_lines.append(f"  ({rank}) Repeated {count}x: {msg}")
    else:
        report_lines.append("  No ERROR level events found. System appears healthy.")

    # Timeout Specific Findings
    report_lines.extend([
        "",
        "4. TIMEOUT EVENTS HIGHLIGHT",
        sub_divider,
    ])

    timeouts = analysis["timeout_errors"]
    if timeouts:
        report_lines.append(f"  Detected {len(timeouts)} timeout related event(s):")
        for ts, msg in timeouts:
            report_lines.append(f"    - [{ts}] {msg}")
    else:
        report_lines.append("  No timeout events detected.")

    # Malformed Lines Breakdown
    if malformed_lines > 0:
        report_lines.extend([
            "",
            "5. MALFORMED LINES INSPECTION",
            sub_divider,
            f"  {malformed_lines} lines did not match the expected '[LEVEL]' format.",
            "  Sample non-conforming lines:",
        ])
        for line_num, sample in analysis["sample_malformed"]:
            report_lines.append(f"    Line {line_num}: \"{sample}\"")

    # 6. Optional Machine Learning Classification (Phase 3)
    if analysis.get("ml_enabled"):
        report_lines.extend([
            "",
            "6. MACHINE LEARNING LOG CLASSIFICATION (AUTOOPS AI)",
            sub_divider,
            "  Status                  : ML Classification Active",
            f"  Total Messages Scored   : {len(analysis['ml_predictions'])}",
            f"  Discrepancies Detected  : {len(analysis['ml_discrepancies'])}",
            "",
            "  ML Predicted Distribution:",
        ])
        for pred_level, count in sorted(analysis["ml_predicted_counts"].items()):
            pct = (count / parsed_entries * 100) if parsed_entries > 0 else 0
            report_lines.append(f"    [{pred_level:<8}] : {count:>4} occurrences ({pct:>5.1f}%)")

        if analysis["ml_discrepancies"]:
            report_lines.extend([
                "",
                "  Highlighted Discrepancies (Original vs. ML Prediction):",
            ])
            for disc in analysis["ml_discrepancies"][:5]:
                report_lines.append(
                    f"    - [{disc['timestamp']}] Original: [{disc['original_level']}] | ML Predicted: [{disc['predicted_level']}]"
                )
                report_lines.append(f"      Message: \"{disc['message']}\"")
        else:
            report_lines.append("\n  No discrepancies: ML predictions aligned 100% with original levels.")
    elif analysis.get("ml_status") and "not found" in analysis.get("ml_status", ""):
        report_lines.extend([
            "",
            "6. MACHINE LEARNING LOG CLASSIFICATION",
            sub_divider,
            f"  Status: {analysis.get('ml_status')}",
        ])

    report_lines.extend([
        "",
        divider,
        "              END OF AUTOOPS ANALYSIS REPORT",
        divider,
    ])

    return "\n".join(report_lines)


def generate_report(analysis: dict, output_path: Path) -> Path:
    """
    Writes the formatted analysis report to the target output file.
    Creates parent directories automatically if they do not exist.

    Args:
        analysis: Analysis results dictionary.
        output_path: File path where report should be saved.

    Returns:
        The resolved Path of the written report.
    """
    # Ensure reports directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report_content = format_summary_report(analysis)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    return output_path


def resolve_path(given_path: str, base_dir: Path) -> Path:
    """
    Resolves a file path relative to current working directory or base_dir.
    """
    path_obj = Path(given_path)
    if path_obj.is_absolute():
        return path_obj
    if path_obj.exists():
        return path_obj.resolve()
    # Check relative to base directory (script directory)
    candidate = (base_dir / path_obj).resolve()
    return candidate


def main():
    """
    CLI Entrypoint for the AutoOps Log Analyzer.
    """
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="AutoOps AI Phase 1: Python Log Analyzer"
    )
    parser.add_argument(
        "--log-file",
        "-l",
        default="logs/app.log",
        help="Path to the log file to analyze (default: logs/app.log)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="reports/log_summary_report.txt",
        help="Path where the report will be saved (default: reports/log_summary_report.txt)",
    )
    parser.add_argument(
        "--enable-ml",
        action="store_true",
        help="Enable ML-based log classification alongside standard rule-based parsing.",
    )

    args = parser.parse_args()

    # Resolve paths reliably
    log_file_path = resolve_path(args.log_file, script_dir)
    output_report_path = (
        Path(args.output)
        if Path(args.output).is_absolute()
        else (script_dir / args.output).resolve()
    )

    print(f"\n[AutoOps AI] Analyzing log file: {log_file_path}")
    analysis_results = analyze_logs(log_file_path, enable_ml=args.enable_ml)

    # Generate and save report
    saved_path = generate_report(analysis_results, output_report_path)
    print(f"[AutoOps AI] Summary report successfully saved to: {saved_path}\n")

    # Also display the report directly in terminal for quick review
    print(format_summary_report(analysis_results))


if __name__ == "__main__":
    main()
