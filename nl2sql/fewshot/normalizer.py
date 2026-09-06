"""
normalizer.py
=============
Replaces user-supplied literals with placeholders so example retrieval
matches on STRUCTURE rather than values.

Without it,

    "candidates from Bengaluru with 5+ years of python"

and the seed

    "candidates from New York with 3+ years of java"

compete on their literals. With it both become

    "candidates from {city} with {n}+ years of {skill}"

and embed identically.

What is masked, and what is deliberately kept
---------------------------------------------
MASKED - things the user supplies and that vary between askings: years and
thresholds, limits, dates, opaque ids, quoted strings, technology names,
and Title-Cased proper nouns.

KEPT - two categories, for the same reason: they tell retrieval WHICH TABLE
is in play.

  schema-anchored literals   'hired', 'final interview', 'bulk import' -
                             actual values of closed enumerable columns,
                             sourced from the Level C value documents rather
                             than hard-coded here, so this stays in sync as
                             the dictionary evolves.
  business vocabulary        'search', 'posting', 'pipeline', 'contact' -
                             pulled from entity and table synonyms.

Masking 'hired' would throw away the signal that routes the question to
candidate_statuses.

Symmetry is the property that matters
-------------------------------------
The example store embeds the COMPUTED normalisation of each seed question,
not the authored `normalized:` field. Both sides must run through this same
function or they speak different vocabularies - an author writing
`{skill_a} and {skill_b}` while this produces `{skill} and {skill}` means
the example that should match exactly matches only approximately. That was
a real bug; the fix is structural, in the store, not a rule to remember.

Deliberately a lexical pass, not a parser
-----------------------------------------
Conservative regex plus a curated vocabulary. When a question is unusual
enough that this leaves too much or too little intact, the similarity
threshold catches it: poor matches score low, and low scores fall back to
baseline examples.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable, Optional, Sequence

from ..models import DocKind, NormalizedQuery, SchemaDoc
from ..schema.dictionary import DataDictionary

logger = logging.getLogger(__name__)

# --- patterns, ordered by specificity --------------------------------------

#: "5+ years", "5 years", "5-7 years", "5 to 7 yrs"
_YEARS = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:\+|to|-)?\s*(?:\d+(?:\.\d+)?)?\s*"
    r"(?:years?|yrs?)\b", re.I)

#: "top 10", "first 5", "latest 20"
_LIMIT = re.compile(r"\b(?:top|first|last|latest)\s+(\d+)\b", re.I)

#: A bare "5+" still reads as a threshold; "10 candidates" does not.
_THRESHOLD = re.compile(r"\b(\d+(?:\.\d+)?)\+")

_RELATIVE_DATE = re.compile(
    r"\b(?:last|past|previous|next)\s+\d+\s+"
    r"(?:day|days|week|weeks|month|months|year|years)\b"
    r"|\b(?:today|yesterday|tomorrow|this\s+week|last\s+week|"
    r"this\s+month|last\s+month|this\s+year|last\s+year)\b"
    r"|\bsince\s+\w+\b", re.I)

_ABSOLUTE_DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
    r"|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?"
    r"|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?"
    r"|dec(?:ember)?)\b\s*\d{0,4}", re.I)

_ID = re.compile(r"\b[A-Z]{2,}[-_]?\d+\b|\b[a-f0-9]{16,}\b|\b\d{6,}\b")
_QUOTED = re.compile(r'"([^"]+)"|\'([^\']+)\'')

#: Title-Cased runs of up to three words.
_PROPER_NOUN = re.compile(
    r"\b([A-Z][A-Za-z.+#-]{1,}(?:\s+[A-Z][A-Za-z.+#-]{1,}){0,2})\b")

_STOPWORDS = frozenset("""
    a an the this that these those and or but if then else of in on at by for
    to from with without is are was were be been being do does did have has
    had can could should would may might will all any some no not none only
    both each every few more most other same such than too very i we they he
    she it me us them my our their his her its who whom whose which what show
    list find get give tell display fetch return provide want need know top
    many much how count number total average avg sum max min best first last
    recent latest candidate candidates person people contact contacts
    recruiter recruiters user users job jobs role roles position positions
    posting postings search searches client clients customer customers
    company companies project projects pipeline pipelines stage status
    statuses state states year years experience skill skills day days week
    weeks month months
""".split())

#: Technology vocabulary, matched case-insensitively because users type
#: "java" far more often than "Java". Short by design: the tag only guides
#: substitution later, and retrieval works on placeholder SHAPE.
_TECH = frozenset({
    "java", "python", "javascript", "typescript", "kotlin", "scala", "rust",
    "golang", "go", "ruby", "php", "swift", "objective-c", "dart", "flutter",
    "react", "vue", "angular", "django", "flask", "spring", "rails",
    "node.js", "nodejs", "aws", "azure", "gcp", "kubernetes", "docker",
    "terraform", "sql", "mysql", "postgresql", "mongodb", "redis", "kafka",
    "c++", "c#", ".net", "cobol", "fortran", "pandas", "pytorch",
    "tensorflow",
})

_WELL_KNOWN_COMPANIES = frozenset({
    "google", "amazon", "microsoft", "meta", "facebook", "apple", "netflix",
    "uber", "airbnb", "oracle", "ibm", "cisco", "salesforce", "adobe",
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "deloitte", "kpmg", "pwc", "mckinsey", "goldman",
})

_CITY_FRAGMENTS = frozenset({
    "york", "delhi", "mumbai", "bengaluru", "bangalore", "london", "tokyo",
    "francisco", "seattle", "hyderabad", "pune", "chennai", "singapore",
    "kolkata", "ahmedabad", "noida", "gurgaon", "berlin", "paris", "dubai",
})


class Normalizer:
    """Value masking grounded in the dictionary and the value documents."""

    def __init__(self, dictionary: DataDictionary,
                 value_docs: Sequence[SchemaDoc] = (),
                 never_mask: Optional[Iterable[str]] = None):
        self.dictionary = dictionary
        self.never_mask = {t.lower() for t in (never_mask or [])}

        #: Exact literals of closed enumerable columns. Sourced from the
        #: value documents rather than hard-coded, so this tracks the
        #: dictionary automatically.
        self.schema_literals: set[str] = {
            doc.value.lower().strip()
            for doc in value_docs
            if doc.kind is DocKind.VALUE and doc.value
        }

        self.business_terms: set[str] = {
            "search", "searches", "posting", "postings", "pipeline",
            "hired", "contact", "contacts",
        }
        for entity in dictionary.entities.values():
            self.business_terms.update(s.lower() for s in entity.synonyms)
        for table in dictionary.tables.values():
            self.business_terms.update(s.lower() for s in table.synonyms)

    # ------------------------------------------------------------------

    def normalize(self, query: str) -> NormalizedQuery:
        if not query or not query.strip():
            return NormalizedQuery(original=query or "", text="")

        literals: dict[str, list[str]] = {}
        text = query.strip()

        text = self._mask(text, _QUOTED, "{value}", literals, "value",
                          lambda m: m.group(1) or m.group(2))
        text = self._mask(text, _RELATIVE_DATE, "{date_range}", literals,
                          "date_range")
        text = self._mask(text, _ABSOLUTE_DATE, "{date}", literals, "date")
        text = self._mask(text, _YEARS, "{n}+ years", literals, "n",
                          lambda m: m.group(1))
        text = self._mask(text, _LIMIT, "top {n}", literals, "n",
                          lambda m: m.group(1))
        text = self._mask(text, _THRESHOLD, "{n}", literals, "n",
                          lambda m: m.group(1))
        text = self._mask(text, _ID, "{id}", literals, "id")

        # Technology names before proper nouns, and case-insensitively -
        # users type "java" more often than "Java", and the Title-Case pass
        # would miss the lowercase form entirely.
        text = self._mask_tech(text, literals)
        text = self._mask_proper_nouns(text, literals)

        return NormalizedQuery(original=query,
                               text=re.sub(r"\s+", " ", text).strip(),
                               literals=literals)

    # ------------------------------------------------------------------

    @staticmethod
    def _mask(text: str, pattern: re.Pattern, placeholder: str,
              literals: dict[str, list[str]], tag: str,
              extract=None) -> str:
        def replace(match: re.Match) -> str:
            value = extract(match) if extract else match.group(0)
            literals.setdefault(tag, []).append(value)
            return placeholder
        return pattern.sub(replace, text)

    def _mask_tech(self, text: str, literals: dict[str, list[str]]) -> str:
        # Longest first so `node.js` matches before `go`, and boundaries
        # that preserve + # . - so C++ and C# survive as whole tokens.
        tokens = sorted(_TECH, key=len, reverse=True)
        pattern = re.compile(
            r"(?<![A-Za-z0-9+#.\-])("
            + "|".join(re.escape(t) for t in tokens)
            + r")(?![A-Za-z0-9+#.\-])", re.I)

        def replace(match: re.Match) -> str:
            value = match.group(1)
            if value.lower() in self.never_mask:
                return value
            literals.setdefault("skill", []).append(value)
            return "{skill}"
        return pattern.sub(replace, text)

    def _mask_proper_nouns(self, text: str,
                           literals: dict[str, list[str]]) -> str:
        def replace(match: re.Match) -> str:
            phrase = match.group(1)
            lower = phrase.lower()
            if (lower in self.never_mask
                    or lower in self.schema_literals
                    or lower in self.business_terms):
                return phrase
            words = [w for w in lower.split() if w]
            if all(word in _STOPWORDS for word in words):
                return phrase
            tag = self._classify(lower)
            literals.setdefault(tag, []).append(phrase)
            return "{" + tag + "}"
        return _PROPER_NOUN.sub(replace, text)

    @staticmethod
    def _classify(lower: str) -> str:
        """Cheap tag assignment.

        Getting this wrong is not fatal: the embedded text uses the tag as
        an opaque token, so `{city}` versus `{name}` changes which seeds
        match slightly but does not break anything. It matters for the
        substitution step, where the caller maps literals back into SQL.
        """
        if any(marker in lower for marker in
               (" inc", " llc", " corp", " ltd", ".com", " co ", " co.", " &")):
            return "company"
        if lower in _WELL_KNOWN_COMPANIES:
            return "company"
        if lower in _TECH:
            return "skill"
        if any(fragment in lower for fragment in _CITY_FRAGMENTS):
            return "city"
        return "name"