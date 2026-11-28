"""text_cleaner.py - Text Normalization and Domain-Specific Entity Masking.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.1)

Provides robust text normalization and pattern-based masking for software logs:
1. Normalization: Unicode canonicalization, whitespace collapsing, casing normalization,
   and safe handling of empty, None, and non-string inputs.
2. Entity Masking: Replaces dynamic operational noise with semantic placeholder tokens:
   - IPv4 and IPv6 addresses -> <IP>
   - Hexadecimal / memory addresses -> <HEX>
   - Filesystem paths and URLs -> <PATH>
   - Time durations with units -> <DURATION>
   - Numeric IDs, ports, and quantities -> <NUM>

Order of Pattern Application:
Masking is applied in strict sequence to avoid pattern corruption (e.g. paths
and URLs before hex or numbers; durations before standalone numbers; IP addresses
before standalone numbers).

Limitations:
Pattern-based regex masking cannot resolve ambiguous semantic contexts (such as
version strings like 1.0.0 or alphanumeric hash fragments). It is designed as an
educational and practical preprocessing filter for software log tokenization.
"""

from typing import Dict, List, Tuple, Optional, Any
import re
import unicodedata


class TextCleaner:
    """
    Cleans and normalizes raw text and masks domain-specific entities in software logs.
    """

    # 1. URLs and File/Directory Paths (Windows + Unix)
    # Applied first to prevent path separators and slashes from splitting numbers or IDs.
    URL_PATTERN = re.compile(
        r'https?://[^\s<>"]+|ftp://[^\s<>"]+|redis://[^\s<>"]+|grpc://[^\s<>"]+',
        re.IGNORECASE
    )
    WINDOWS_PATH_PATTERN = re.compile(
        r'\b[A-Za-z]:\\(?:[\w.-]+\\)*[\w.-]+\b|\b[A-Za-z]:/(?:[\w.-]+/)*[\w.-]+\b'
    )
    UNIX_PATH_PATTERN = re.compile(
        r'(?:\/(?:[\w.-]+)+)+(?:\.[\w]+)?|\b(?:etc|var|usr|app|config|templates|home|dev|tmp|mnt|opt)/[\w.-]+(?:/[\w.-]+)*\b'
    )

    # 2. Durations with units (must precede standalone numbers)
    DURATION_PATTERN = re.compile(
        r'\b\d+(?:\.\d+)?\s*(?:milliseconds?|seconds?|minutes?|hours?|ms|sec|min|hrs?|us|µs|ns|s)\b',
        re.IGNORECASE
    )

    # 3. IP Addresses (IPv6 then IPv4)
    IPV6_PATTERN = re.compile(
        r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b|'
        r'\bfe80(?::[0-9a-fA-F]{0,4}){1,7}\b|'
        r'\b(?:[0-9a-fA-F]{1,4}:){1,6}:[0-9a-fA-F]{1,4}\b|'
        r'\b::(?:ffff(?::0{1,4}){0,1}:){0,1}(?:(?:25[0-5]|(?:2[0-4]|1{0,1}[0-9]){0,1}[0-9])\.){3,3}(?:25[0-5]|(?:2[0-4]|1{0,1}[0-9]){0,1}[0-9])\b'
    )
    IPV4_PATTERN = re.compile(
        r'\b(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.'
        r'(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.'
        r'(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.'
        r'(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\b'
    )

    # 4. Hexadecimal and memory addresses (must precede standalone numbers)
    HEX_ADDRESS_PATTERN = re.compile(
        r'\b0x[0-9a-fA-F]+\b',
        re.IGNORECASE
    )

    # 5. Named IDs, ports, and error codes
    NAMED_ID_PATTERN = re.compile(
        r'\b(port|user_id|order_id|tx_id|thread_id|key_id|client_id|account_id|'
        r'session_id|pid|status|fd|attempt|code|line|exit\s*code|task_id|node_id)\s*[:=]\s*\d+\b',
        re.IGNORECASE
    )

    # 6. Standalone numbers (integers and floats)
    STANDALONE_NUM_PATTERN = re.compile(
        r'\b\d+(?:\.\d+)?\b'
    )

    def __init__(self, lowercase: bool = True, normalize_unicode: bool = True):
        self.lowercase = lowercase
        self.normalize_unicode = normalize_unicode

    def normalize(self, text: Any) -> str:
        """
        Normalizes raw input text into a clean string.
        Safe against None, non-string, and malformed inputs.
        """
        if text is None:
            return ""
        if not isinstance(text, str):
            try:
                text = str(text)
            except Exception:
                return ""

        # Unicode normalization (NFKD decomposes combined characters)
        if self.normalize_unicode:
            text = unicodedata.normalize("NFKD", text)

        # Whitespace collapsing: replace multiple spaces/tabs/newlines with a single space
        text = re.sub(r'[\r\n\t]+', ' ', text)
        text = re.sub(r'\s{2,}', ' ', text).strip()

        if self.lowercase:
            text = text.lower()

        return text

    def mask_entities(self, text: str) -> Tuple[str, Dict[str, List[str]]]:
        """
        Applies domain-specific entity masking to the input string in controlled sequence.
        Returns the masked string and a dictionary of extracted raw entities.
        """
        if not text:
            return "", {"ip": [], "hex": [], "path": [], "duration": [], "num": []}

        entities: Dict[str, List[str]] = {
            "ip": [],
            "hex": [],
            "path": [],
            "duration": [],
            "num": []
        }

        masked = text

        # Step 1: Durations (e.g. '120ms', '4120ms', '30s')
        def _duration_sub(m: re.Match) -> str:
            entities["duration"].append(m.group(0))
            return "<DURATION>"
        masked = self.DURATION_PATTERN.sub(_duration_sub, masked)

        # Step 2: URLs and Paths (both Windows and Unix)
        def _path_sub(m: re.Match) -> str:
            val = m.group(0)
            # Avoid masking standalone root "/" or single punctuation
            if val in ["/", "\\"]:
                return val
            entities["path"].append(val)
            return "<PATH>"
        masked = self.URL_PATTERN.sub(_path_sub, masked)
        masked = self.WINDOWS_PATH_PATTERN.sub(_path_sub, masked)
        masked = self.UNIX_PATH_PATTERN.sub(_path_sub, masked)

        # Step 3: IP Addresses (IPv6 then IPv4)
        def _ip_sub(m: re.Match) -> str:
            entities["ip"].append(m.group(0))
            return "<IP>"
        masked = self.IPV6_PATTERN.sub(_ip_sub, masked)
        masked = self.IPV4_PATTERN.sub(_ip_sub, masked)

        # Step 4: Hexadecimal & memory addresses (e.g. 0x7fff...)
        def _hex_sub(m: re.Match) -> str:
            entities["hex"].append(m.group(0))
            return "<HEX>"
        masked = self.HEX_ADDRESS_PATTERN.sub(_hex_sub, masked)

        # Step 5: Named IDs & Ports (e.g. user_id=1042 -> user_id=<NUM>, port 8080 -> port <NUM>)
        def _named_id_sub(m: re.Match) -> str:
            raw = m.group(0)
            entities["num"].append(raw)
            # Preserve the key label, mask the numeric suffix
            key_match = re.match(r'^(.*?)\s*[:=]\s*\d+$', raw)
            if key_match:
                return f"{key_match.group(1)}=<NUM>"
            return f"{m.group(1)} <NUM>"
        masked = self.NAMED_ID_PATTERN.sub(_named_id_sub, masked)

        # Step 6: Remaining standalone numbers
        def _num_sub(m: re.Match) -> str:
            entities["num"].append(m.group(0))
            return "<NUM>"
        masked = self.STANDALONE_NUM_PATTERN.sub(_num_sub, masked)

        # Final whitespace tidy
        masked = re.sub(r'\s{2,}', ' ', masked).strip()

        return masked, entities

    def clean_and_mask(self, text: Any) -> Tuple[str, Dict[str, List[str]]]:
        """
        Convenience method: runs normalization followed by entity masking.
        """
        normalized = self.normalize(text)
        return self.mask_entities(normalized)
