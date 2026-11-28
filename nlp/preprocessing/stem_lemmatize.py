"""stem_lemmatize.py - Stemming and Lemmatization for Software Logs.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.1)

This module implements morphological reduction techniques:
1. Porter Stemmer: Algorithmic rule-based suffix stripping (e.g., "connecting" -> "connect",
   "exhausted" -> "exhaust"). Pure Python standard library implementation ensuring
   deterministic, offline, CPU-friendly execution without requiring external downloads.
2. WordNet Lemmatization: Dictionary-based morphological lemmatization.
   - Requires NLTK and the WordNet lexical corpus.
   - In accordance with project instructions, this module NEVER automatically downloads
     external corpus files from the internet.
   - If WordNet is unavailable or its corpus is uninstalled, it raises
     WordNetCorpusUnavailableError (or safely falls back to Porter stemming if
     explicitly requested via fallback_to_stemmer=True, setting is_fallback=True).
   - It NEVER silently claims true WordNet lemmatization occurred when it did not.
3. StemLemmatizeProcessor: Unified interface combining both approaches for log preprocessing.
"""

from typing import List, Optional, Tuple, Any, Dict
import warnings


class WordNetCorpusUnavailableError(RuntimeError):
    """
    Raised when WordNet lemmatization is requested but NLTK or the WordNet corpus
    has not been locally installed.
    """
    pass


class PorterStemmer:
    """
    Pure-Python, self-contained implementation of the Porter Stemming Algorithm (1980).
    Guarantees deterministic, offline morphological reduction without external downloads.
    """

    def __init__(self):
        self.b = ""  # buffer for word being stemmed
        self.k = 0
        self.k0 = 0
        self.j = 0   # a general offset into the string

    def _cons(self, i: int) -> bool:
        """Returns True if self.b[i] is a consonant."""
        ch = self.b[i]
        if ch in "aeiou":
            return False
        if ch == 'y':
            if i == self.k0:
                return True
            else:
                return not self._cons(i - 1)
        return True

    def _m(self) -> int:
        """Measures the number of consonant sequences between k0 and j."""
        n = 0
        i = self.k0
        while True:
            if i > self.j:
                return n
            if not self._cons(i):
                break
            i += 1
        i += 1
        while True:
            while True:
                if i > self.j:
                    return n
                if self._cons(i):
                    break
                i += 1
            i += 1
            n += 1
            while True:
                if i > self.j:
                    return n
                if not self._cons(i):
                    break
                i += 1
            i += 1

    def _vowelinstem(self) -> bool:
        """Returns True if k0,...j contains a vowel."""
        for i in range(self.k0, self.j + 1):
            if not self._cons(i):
                return True
        return False

    def _doublec(self, i: int) -> bool:
        """Returns True if i, i-1 contain a double consonant."""
        if i < self.k0 + 1:
            return False
        if self.b[i] != self.b[i - 1]:
            return False
        return self._cons(i)

    def _cvc(self, i: int) -> bool:
        """Returns True if i-2, i-1, i has the form consonant - vowel - consonant
        and also if the second c is not w, x or y."""
        if i < self.k0 + 2 or not self._cons(i) or self._cons(i - 1) or not self._cons(i - 2):
            return False
        ch = self.b[i]
        if ch in "wxy":
            return False
        return True

    def _ends(self, s: str) -> bool:
        """Returns True if k0,...k ends with string s."""
        length = len(s)
        o = self.k - length + 1
        if o < self.k0:
            return False
        if self.b[o:self.k + 1] != s:
            return False
        self.j = self.k - length
        return True

    def _setto(self, s: str) -> None:
        """Sets (j+1),...k to the characters in s, readjusting k."""
        length = len(s)
        o = self.j + 1
        self.b = self.b[:o] + s + self.b[o + length:]
        self.k = self.j + length

    def _r(self, s: str) -> None:
        if self._m() > 0:
            self._setto(s)

    def _step1ab(self) -> None:
        """Step 1a and 1b: plurals and past participles."""
        if self.b[self.k] == 's':
            if self._ends("sses"):
                self.k -= 2
            elif self._ends("ies"):
                self._setto("i")
            elif self.b[self.k - 1] != 's':
                self.k -= 1

        if self._ends("eed"):
            if self._m() > 0:
                self.k -= 1
        elif (self._ends("ed") or self._ends("ing")) and self._vowelinstem():
            self.k = self.j
            if self._ends("at"):
                self._setto("ate")
            elif self._ends("bl"):
                self._setto("ble")
            elif self._ends("iz"):
                self._setto("ize")
            elif self._doublec(self.k):
                self.k -= 1
                ch = self.b[self.k]
                if ch in "lsz":
                    self.k += 1
            elif self._m() == 1 and self._cvc(self.k):
                self._setto("e")

    def _step1c(self) -> None:
        """Step 1c: y -> i if preceded by another vowel."""
        if self._ends("y") and self._vowelinstem():
            self.b = self.b[:self.k] + 'i' + self.b[self.k + 1:]

    def _step2(self) -> None:
        """Step 2: maps double suffices to single ones."""
        if self.k <= self.k0 + 1:
            return
        ch = self.b[self.k - 1]
        if ch == 'a':
            if self._ends("ational"): self._r("ate")
            elif self._ends("tional"): self._r("tion")
        elif ch == 'c':
            if self._ends("enci"): self._r("ence")
            elif self._ends("anci"): self._r("ance")
        elif ch == 'e':
            if self._ends("izer"): self._r("ize")
        elif ch == 'l':
            if self._ends("bli"): self._r("ble")
            elif self._ends("alli"): self._r("al")
            elif self._ends("entli"): self._r("ent")
            elif self._ends("eli"): self._r("e")
            elif self._ends("ousli"): self._r("ous")
        elif ch == 'o':
            if self._ends("ization"): self._r("ize")
            elif self._ends("ation"): self._r("ate")
            elif self._ends("ator"): self._r("ate")
        elif ch == 's':
            if self._ends("alism"): self._r("al")
            elif self._ends("iveness"): self._r("ive")
            elif self._ends("fulness"): self._r("ful")
            elif self._ends("ousness"): self._r("ous")
        elif ch == 't':
            if self._ends("aliti"): self._r("al")
            elif self._ends("iviti"): self._r("ive")
            elif self._ends("biliti"): self._r("ble")
        elif ch == 'g':
            if self._ends("logi"): self._r("log")

    def _step3(self) -> None:
        """Step 3: replaces -ic-, -full, -ness etc."""
        if self.k <= self.k0:
            return
        ch = self.b[self.k]
        if ch == 'e':
            if self._ends("icate"): self._r("ic")
            elif self._ends("ative"): self._r("")
            elif self._ends("alize"): self._r("al")
        elif ch == 'i':
            if self._ends("iciti"): self._r("ic")
        elif ch == 'l':
            if self._ends("ical"): self._r("ic")
            elif self._ends("ful"): self._r("")
        elif ch == 's':
            if self._ends("ness"): self._r("")

    def _step4(self) -> None:
        """Step 4: takes off -ant, -ence etc., in context <c>vcvc<v>."""
        if self.k <= self.k0 + 1:
            return
        ch = self.b[self.k - 1]
        if ch == 'a':
            if not self._ends("al"): return
        elif ch == 'c':
            if not (self._ends("ance") or self._ends("ence")): return
        elif ch == 'e':
            if not self._ends("er"): return
        elif ch == 'i':
            if not self._ends("ic"): return
        elif ch == 'l':
            if not (self._ends("able") or self._ends("ible")): return
        elif ch == 'n':
            if not (self._ends("ant") or self._ends("ement") or self._ends("ment") or self._ends("ent")): return
        elif ch == 'o':
            if self._ends("ion"):
                if self.j >= 0 and self.b[self.j] in "st":
                    pass
                else:
                    return
            elif self._ends("ou"):
                pass
            else:
                return
        elif ch == 's':
            if not self._ends("ism"): return
        elif ch == 't':
            if not (self._ends("ate") or self._ends("iti")): return
        elif ch == 'u':
            if not self._ends("ous"): return
        elif ch == 'v':
            if not self._ends("ive"): return
        elif ch == 'z':
            if not self._ends("ize"): return
        else:
            return
        if self._m() > 1:
            self.k = self.j

    def _step5(self) -> None:
        """Step 5: tidy up a final -e and --l."""
        self.j = self.k
        if self.b[self.k] == 'e':
            a = self._m()
            if a > 1 or (a == 1 and not self._cvc(self.k - 1)):
                self.k -= 1
        if self.b[self.k] == 'l' and self._doublec(self.k) and self._m() > 1:
            self.k -= 1

    def stem(self, word: str) -> str:
        """
        Stems a single word using the Porter Stemming algorithm.
        Safe on empty, short, or special-token words (e.g. <IP>, <PATH>).
        """
        if not word:
            return ""
        # Preserve entity tokens untouched
        if word.startswith("<") and word.endswith(">"):
            return word
        word = word.lower()
        if len(word) <= 2:
            return word

        self.b = word
        self.k = len(word) - 1
        self.k0 = 0
        self._step1ab()
        self._step1c()
        self._step2()
        self._step3()
        self._step4()
        self._step5()
        return self.b[:self.k + 1]


class StemLemmatizeProcessor:
    """
    Unified manager for stemming (Porter) and lemmatization (WordNet).
    Handles offline availability, corpus verification, and explicit fallbacks.
    """

    def __init__(self, fallback_to_stemmer: bool = False):
        self.porter = PorterStemmer()
        self.fallback_to_stemmer = fallback_to_stemmer
        self._wordnet_lemmatizer: Optional[Any] = None
        self._wordnet_available: Optional[bool] = None

    def is_wordnet_available(self) -> bool:
        """Checks if WordNet lemmatizer and corpus are available without downloading."""
        if self._wordnet_available is not None:
            return self._wordnet_available

        try:
            import nltk
            from nltk.stem import WordNetLemmatizer
            from nltk.corpus import wordnet

            # Test actual corpus presence by probing synsets
            _ = wordnet.synsets('test')
            self._wordnet_lemmatizer = WordNetLemmatizer()
            self._wordnet_available = True
        except Exception:
            self._wordnet_available = False
            self._wordnet_lemmatizer = None

        return self._wordnet_available

    def stem(self, word: str) -> str:
        """Applies deterministic Porter stemming to a single token."""
        return self.porter.stem(word)

    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """Applies deterministic Porter stemming to a list of tokens."""
        return [self.porter.stem(t) for t in tokens]

    def lemmatize(self, word: str, pos: str = "n") -> Tuple[str, bool]:
        """
        Lemmatizes a single word using WordNet if available.

        Returns:
        --------
        Tuple[str, bool]:
            - First element: The resulting lemma (or stem if fallback occurred).
            - Second element (is_fallback): True if WordNet was unavailable and
              the processor fell back to Porter stemming; False if true WordNet
              lemmatization occurred.

        Raises:
        -------
        WordNetCorpusUnavailableError:
            If WordNet is unavailable and fallback_to_stemmer is False.
        """
        if not word:
            return "", False

        if word.startswith("<") and word.endswith(">"):
            return word, False

        if self.is_wordnet_available() and self._wordnet_lemmatizer is not None:
            lemma = self._wordnet_lemmatizer.lemmatize(word.lower(), pos=pos)
            return lemma, False

        if self.fallback_to_stemmer:
            warnings.warn(
                "WordNet corpus is not available. Falling back to Porter stemming. "
                "Do not claim WordNet lemmatization occurred.",
                UserWarning,
                stacklevel=2
            )
            return self.porter.stem(word), True

        raise WordNetCorpusUnavailableError(
            "WordNet lemmatization is requested, but the WordNet corpus is not available. "
            "To use lemmatization, install NLTK and download the 'wordnet' corpus manually: "
            "python -m nltk.downloader wordnet. Alternatively, set fallback_to_stemmer=True "
            "to safely use Porter stemming."
        )

    def lemmatize_tokens(self, tokens: List[str], pos: str = "n") -> Tuple[List[str], bool]:
        """Lemmatizes a list of tokens."""
        results = []
        any_fallback = False
        for t in tokens:
            lemma, is_fallback = self.lemmatize(t, pos=pos)
            results.append(lemma)
            if is_fallback:
                any_fallback = True
        return results, any_fallback

    def compare_stem_and_lemma(self, tokens: List[str]) -> Dict[str, Any]:
        """
        Educational comparison function displaying raw tokens alongside their
        stemmed and lemmatized forms (or documenting WordNet absence).
        """
        stemmed = self.stem_tokens(tokens)
        wordnet_ready = self.is_wordnet_available()

        lemmatized: Optional[List[str]] = None
        if wordnet_ready and self._wordnet_lemmatizer is not None:
            lemmatized = [self._wordnet_lemmatizer.lemmatize(t.lower()) for t in tokens]

        comparisons = []
        for i, token in enumerate(tokens):
            item = {
                "token": token,
                "porter_stem": stemmed[i],
                "wordnet_lemma": lemmatized[i] if lemmatized else "UNAVAILABLE (Corpus missing)"
            }
            comparisons.append(item)

        return {
            "tokens": tokens,
            "wordnet_available": wordnet_ready,
            "comparisons": comparisons
        }
