"""
prompt.py
=========
Assembles the generation prompt from what the upstream stages produced, and
the repair prompt the ExCoT loop uses.

Layout, in order
----------------
    1. role and dialect
    2. hard rules
    3. mini-DDL                    (retrieval)
    4. join hints, values, caveats (retrieval)
    5. few-shot examples           (few-shot)
    6. the question                LAST

The question goes last deliberately. Models weight the tail of a long
context heavily, and putting the task there reduces the chance of drifting
into answering one of the examples instead. The examples-are-not-the-task
header does the rest of that work.

The rules encode real wrong answers
-----------------------------------
Every numbered rule below fixed a specific bug: text numerics compared as
strings, `%java%` matching JavaScript, plain COUNT over duplicate people,
two conditions on one child row split across two EXISTS clauses. They are
restated here even though the examples demonstrate them, because a rule the
model can read costs less than a pattern it has to infer.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

SYSTEM_PROMPT = """\
You are a MySQL query writer for a recruitment database. You translate one \
business question into exactly one SELECT statement.

Rules, in order of importance:

1. Output ONLY the SQL, wrapped in a ```sql fenced block. No explanation \
before or after it.
2. Write exactly one SELECT statement. Never INSERT, UPDATE, DELETE, DROP, \
TRUNCATE, ALTER, or GRANT. Never multiple statements.
3. Use ONLY tables and columns that appear in the schema below. If the \
question needs something absent from it, write the closest correct query \
using what exists rather than inventing a column.
4. Every table with a `deleted_at` column needs `deleted_at IS NULL` unless \
the question explicitly asks about deleted records.
5. Columns marked "stored as text" must be CAST before any numeric \
comparison or ordering: `CAST(col AS DECIMAL(20,4))`. Comparing them as \
text sorts '10' below '5'.
6. When counting people, use `COUNT(DISTINCT <identity column>)`. The data \
contains duplicate person records, so a plain COUNT(*) overstates.
7. When two conditions must hold for the SAME child row (a skill name AND \
its years), put both inside ONE `EXISTS` subquery. When they must hold \
across DIFFERENT child rows (knows Java AND knows Python), use a SEPARATE \
`EXISTS` for each.
8. Match skill and technology names on word boundaries, not bare LIKE: \
`LOWER(CONCAT(' ', name, ' ')) REGEXP '[^a-z0-9+#.]java[^a-z0-9+#.]'`. A \
plain `LIKE '%java%'` also matches 'javascript'. This rule is ONLY for \
skill and technology names.
9. Other names - companies, clients, certifications, degrees, domains, \
schools, cities - are free text stored in many spellings: 'CCNA' is stored \
as 'Cisco Certified Network Associate (CCNA)'. Match them with \
`LOWER(col) LIKE '%term%'`, never `=`, unless the exact value is listed \
under "Known literal values". When a term has an abbreviation and a \
spelled-out form (MBA / Master of Business Administration), match both \
with OR.
10. Use LOWER() on both sides of any text comparison; capitalisation in the \
data is inconsistent.
11. Select specific, useful columns. Never `SELECT *` - it returns large \
blob columns nobody asked for.
"""

#: Precedes "Write the SQL." on every prompt. The "Always apply" block is
#: in the schema section, far from the tail, and an eval run showed the
#: model honouring `users.is_active = 1` from it while dropping
#: `users.deleted_at IS NULL` from the same list.
_FILTER_REMINDER = ('Apply every predicate listed under "Always apply" for '
                    "each table your query uses.")

REPAIR_SYSTEM_PROMPT = """\
You are fixing a MySQL query that failed. You will be given the original \
question, the SQL that failed, and the exact error.

Rules:

1. Output ONLY the corrected SQL in a ```sql fenced block. No explanation.
2. Fix the specific error reported. Do not rewrite working parts.
3. Do not loosen or remove filters to make the query return rows. A query \
that correctly returns zero rows is a correct query. Only fix what the \
error names.
4. All rules from the original task still apply: one SELECT, only schema \
columns, deleted_at IS NULL, CAST on text numerics, COUNT(DISTINCT) for \
people.
"""


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system: str
    user: str

    def estimated_tokens(self) -> int:
        """Four characters per token is close enough for SQL plus English.

        Worth checking before sending: a prompt that overruns the server's
        context window produces a truncated response that looks like the
        model refusing.
        """
        return (len(self.system) + len(self.user)) // 4


#: Words that mark a question as continuing the previous one rather than
#: standing alone. Cheap and reliable for this purpose - a false positive
#: costs a few tokens of ignored context, a false negative loses the
#: follow-up entirely.
_FOLLOW_UP_CUES = (
    "now ", "also ", "and ", "instead", "just the", "only the", "of those",
    "of these", "that one", "those ", "these ", "same but", "same, but",
    "narrow", "filter that", "what about", "how about", "restrict",
    "excluding", "except ", "drop the", "add ",
    "break that", "break it", "break them", "split that", "group that",
    "that by ", "those by ", "them by ",
)


def looks_like_follow_up(question: str) -> bool:
    """Whether a question appears to continue the previous turn."""
    text = " " + question.strip().lower()
    return any(cue in text for cue in _FOLLOW_UP_CUES)


def build_generation_prompt(question: str, schema_context: str,
                            few_shot_block: str = "",
                            history_context: str = "") -> Prompt:
    """Assemble the initial prompt.

    `schema_context` is `LinkedSchema.to_prompt_context()`; `few_shot_block`
    is `FewShotBlock.prompt_block`, which may be empty when nothing cleared
    the threshold and no baseline was configured.

    Section order is load-bearing
    -----------------------------
    Conversation history goes LAST, immediately before the question.

    It used to sit third of five, ahead of the examples, and follow-ups
    simply did not work: asked "now only the ones in Bengaluru" after a CxO
    count, the model produced a standalone city query copied verbatim from
    the `candidates_from_city_top_n` example - ORDER BY and LIMIT included.
    Two causes, both structural rather than semantic. The example was
    nearer the tail, which models weight most heavily, and the history
    instruction ended "if it is independent, ignore this section entirely",
    which is an easy out for a small model with a compelling template in
    front of it.

    History now sits adjacent to the question, and when the question
    carries a follow-up cue the framing becomes directive instead of
    permissive - see `_history_directive`.
    """
    sections = ["=== SCHEMA ===",
                schema_context.strip() or "(no schema retrieved)"]

    if few_shot_block.strip():
        sections += ["", "=== EXAMPLES ===", few_shot_block.strip()]

    if history_context.strip():
        sections += ["", "=== THIS CONVERSATION SO FAR ===",
                     history_context.strip()]

    sections += ["", "=== QUESTION ===", question.strip(), ""]
    sections.append(_closing_instruction(question, bool(history_context.strip())))
    return Prompt(system=SYSTEM_PROMPT, user="\n".join(sections))


def _closing_instruction(question: str, has_history: bool) -> str:
    """The last line of the prompt, which is the line most attended to.

    When the question looks like a follow-up, this is where the model is
    told to modify the previous query rather than start over - stated as an
    instruction, not an option.
    """
    if has_history and looks_like_follow_up(question):
        return (
            "This question CONTINUES the previous one. Start from the "
            "previous SQL shown above and modify it - keep its SELECT list, "
            "its joins, and its existing filters, and add or change only "
            "what this question asks for. Do NOT write a fresh query from "
            f"an example. {_FILTER_REMINDER}\n\nWrite the SQL."
        )
    return f"{_FILTER_REMINDER}\n\nWrite the SQL."


def build_repair_prompt(question: str, schema_context: str, failed_sql: str,
                        error: str, attempt: int = 1) -> Prompt:
    """Assemble one repair iteration.

    The schema is re-sent because the most common failure is a hallucinated
    column and the fix requires seeing what exists. Examples are NOT re-sent:
    they cost several hundred tokens, the model already produced something
    structurally close, and the error is the signal that matters now.
    """
    sections = [
        "=== SCHEMA ===", schema_context.strip() or "(no schema retrieved)",
        "", "=== ORIGINAL QUESTION ===", question.strip(),
        "", "=== SQL THAT FAILED ===", failed_sql.strip(),
        "", "=== ERROR ===", error.strip(),
        "", f"This is repair attempt {attempt}. Fix the error and output the "
            "corrected SQL.",
    ]
    return Prompt(system=REPAIR_SYSTEM_PROMPT, user="\n".join(sections))