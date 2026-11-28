"""stop_words.py - Stop-Word Analysis and Operational Negation Preservation.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.1)

In natural language processing for software logs, standard English stop-word lists
(such as NLTK's English stop words) inadvertently strip words that carry pivotal
operational meaning, such as:
- Negations: "not", "no", "never", "neither", "nor"
- Failure descriptors: "failed", "failure", "fails", "down", "error", "errors"
- State indicators: "timeout", "timed", "exhausted", "denied", "refused", "lost"

Removing these words causes critical semantic inversion (e.g., "service did not fail"
becomes "service fail").

This module implements:
1. GENERAL_ENGLISH_STOP_WORDS: Complete baseline English stop-word set.
2. CRITICAL_OPERATIONAL_TOKENS: Whitelisted operational tokens preserved at all costs.
3. OPERATIONAL_STOP_WORDS: Domain-aware stop-word set that safely removes non-informative
   structural words while preserving operational state and polarity.
4. filter_stop_words: Configurable token filtering.
5. analyze_stop_word_impact: Educational comparative diagnostic showing tokens stripped
   versus preserved.
"""

from typing import List, Set, Dict, Optional, Any

# Standard General English Stop Words (comprehensive standard set)
GENERAL_ENGLISH_STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}

# Critical Operational Tokens that MUST NOT be removed in software log engineering
CRITICAL_OPERATIONAL_TOKENS: Set[str] = {
    # Polarity & Negation
    "not", "no", "never", "none", "neither", "nor",
    # Failure & Error states
    "fail", "failed", "failure", "failing", "fails", "down", "error", "errors",
    # Operational Status
    "timeout", "timed", "exhausted", "denied", "refused", "lost", "broken",
    "deadlock", "kill", "killed", "critical", "severe", "fatal", "unreachable",
    "exception", "crashed", "abort", "aborted", "corrupt", "corrupted", "dropped",
    "panic", "oom", "warning"
}

# Operational Stop Words = General English Stop Words MINUS Critical Operational Tokens
OPERATIONAL_STOP_WORDS: Set[str] = GENERAL_ENGLISH_STOP_WORDS - CRITICAL_OPERATIONAL_TOKENS


def filter_stop_words(
    tokens: List[str],
    preserve_operational: bool = True,
    custom_stop_words: Optional[Set[str]] = None
) -> List[str]:
    """
    Filters stop words from a list of tokens.

    Parameters:
    -----------
    tokens: List[str]
        Input list of word tokens.
    preserve_operational: bool
        If True (default), uses OPERATIONAL_STOP_WORDS which protects critical
        words like "not", "failed", "down".
        If False, uses general English stop words (for educational comparison).
    custom_stop_words: Optional[Set[str]]
        Additional stop words to incorporate into the filter.

    Returns:
    --------
    List[str]: Filtered token list.
    """
    if not tokens:
        return []

    if preserve_operational:
        stop_set = set(OPERATIONAL_STOP_WORDS)
    else:
        stop_set = set(GENERAL_ENGLISH_STOP_WORDS)

    if custom_stop_words:
        if preserve_operational:
            # Even with custom stop words, never remove critical operational tokens
            stop_set.update(custom_stop_words - CRITICAL_OPERATIONAL_TOKENS)
        else:
            stop_set.update(custom_stop_words)

    return [t for t in tokens if t.lower() not in stop_set]


def analyze_stop_word_impact(tokens: List[str]) -> Dict[str, Any]:
    """
    Educational diagnostic function comparing standard vs operational stop-word filtering.
    Identifies which critical tokens would have been lost under standard NLP filtering.
    """
    if not tokens:
        return {
            "total_tokens": 0,
            "standard_filtered": [],
            "operational_filtered": [],
            "critical_tokens_saved": []
        }

    standard_filtered = filter_stop_words(tokens, preserve_operational=False)
    operational_filtered = filter_stop_words(tokens, preserve_operational=True)

    # Tokens present in operational filtered but removed by standard filtering
    saved_tokens = [
        t for t in tokens
        if t.lower() in CRITICAL_OPERATIONAL_TOKENS and t.lower() in GENERAL_ENGLISH_STOP_WORDS
    ]

    return {
        "total_tokens": len(tokens),
        "standard_filtered_count": len(standard_filtered),
        "operational_filtered_count": len(operational_filtered),
        "standard_filtered": standard_filtered,
        "operational_filtered": operational_filtered,
        "critical_tokens_saved": saved_tokens
    }
