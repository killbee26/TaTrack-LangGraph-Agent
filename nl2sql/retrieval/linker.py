"""
linker.py
=========
Turns a question into a pruned mini-DDL.

    retrieve  table / column / value documents
    score     aggregate hits into a per-table score
    connect   drop tables with no join path to the rest
    traverse  add junctions, associative endpoints, and lookups
    prune     cap tables and columns
    render    emit CREATE TABLE blocks plus join hints and caveats

Everything here was tuned against `eval/linking_cases.yaml`, and the
constants live in `RetrievalSettings`. They are MEASUREMENTS, not
principles, and they will not transfer to a different embedder. Re-run
`scripts/eval_linking.py --grid` after changing the embedding model.

Four things in here exist because a specific failure taught them
---------------------------------------------------------------

DECAY ON REPEAT HITS. Scoring summed every column hit, so a table's width
decided its rank. `candidates` has thirty documented columns and collected
ten hits summing to 0.29; `skill_wise_experience` has three columns, could
collect at most three, reached 0.07, and was pruned - despite its table
document ranking FIRST. Decay means the fourth and later hits add almost
nothing.

RANGE BAND, NOT RATIO OF TOP. RRF scores are structurally confined to about
0.012-0.033, so "keep anything above 25% of the top" either admits
everything or, once one table's score is inflated, admits only that one.
Measuring against the observed spread adapts to whatever range the embedder
produces. Normalising the range instead was tried and measured WORSE - it
amplifies noise, because those 6% differences between table hits are mostly
noise.

CONNECTED COMPONENTS, NOT AN ANCHOR. The mini-DDL must let the model write
ONE query, so tables with no join path between them are not jointly usable.
An earlier version anchored on the top-scoring table and dropped everything
unreachable from it, which deleted the correct answer whenever the anchor
was wrong: on "what searches have I saved", `candidates` outscored `tracks`,
became the anchor, and `tracks` was pruned as unreachable.

ASSOCIATIVE ENDPOINT CLOSURE, GATED. Four eval cases failed with the same
symptom - `projects` missing - and none were scoring problems.
`candidate_project` was retrieved but `projects` was not, because the
question needs projects to complete a JOIN rather than describing it. A
dangling associative table is worse than useless: the model sees
`candidate_project.project_id`, has nothing to join it to, and either drops
the filter or invents a table. But unconditional closure pushed the average
DDL to 7.5 tables, and a 4B model then failed to emit any SQL at all on a
one-table question - so closure only fires for associative tables scoring
near the top.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional, Sequence

from ..config import RetrievalSettings
from ..models import (
    ColumnRole,
    ColumnSpec,
    DocKind,
    Hit,
    LinkedSchema,
    TableSpec,
    ValueHint,
)
from ..schema.dictionary import DataDictionary
from ..vectorstore.base import VectorStore

logger = logging.getLogger(__name__)

# Hit weights now live in `RetrievalSettings` so the eval grid can search
# them; see config.py for why they are not constants.

#: Best-effort MySQL types for the DDL. Never used for execution - only so
#: the model sees something type-shaped next to each column.
_SQL_TYPES = {
    "text": "VARCHAR", "long_text": "TEXT", "email": "VARCHAR",
    "phone": "VARCHAR", "url": "VARCHAR", "integer": "INT",
    "number": "DECIMAL", "numeric_text": "VARCHAR", "date": "DATE",
    "datetime": "DATETIME", "boolean": "BOOLEAN", "enum": "VARCHAR",
    "reference": "INT",
}


class SchemaLinker:
    """Assembles a mini-DDL from retrieval hits and the join graph."""

    def __init__(self, dictionary: DataDictionary, store: VectorStore,
                 settings: Optional[RetrievalSettings] = None):
        self.dictionary = dictionary
        self.store = store
        self.settings = settings or RetrievalSettings()
        self.graph = dictionary.join_graph()
        #: lookup -> the tables whose FKs point at it
        self._referrers: dict[str, list[str]] = defaultdict(list)
        for name in dictionary.tables:
            for target in dictionary.referenced_tables(name):
                if dictionary.is_lookup(target):
                    self._referrers[target].append(name)

    # ------------------------------------------------------------------

    def link(self, question: str,
             entities: Optional[Sequence[str]] = None,
             instruction: Optional[str] = None,
             pinned: Sequence[str] = ()) -> LinkedSchema:
        """Build the mini-DDL for one question.

        `pinned` tables are always included and take their slots first. A
        follow-up passes the previous turn's tables here, because "break
        that down by client" names the new dimension but not the subject
        it refers to.
        """
        cfg = self.settings
        pinned = [t for t in pinned if t in self.dictionary.tables]

        table_hits = self._search(question, DocKind.TABLE, cfg.table_top_k,
                                  entities, instruction)
        column_hits = self._search(question, DocKind.COLUMN, cfg.column_top_k,
                                   entities, instruction)
        value_hits = self._search(question, DocKind.VALUE, cfg.value_top_k,
                                  entities, instruction)

        scores = self._score_tables(table_hits, column_hits, value_hits)
        if pinned:
            # At the top score, so the component and band steps keep them.
            top = max(scores.values(), default=1.0)
            for name in pinned:
                scores[name] = max(scores.get(name, 0.0), top)
        scores = self._keep_best_component(scores)

        # Prune the retrieved long tail BEFORE traversal, not after.
        #
        # Order used to be the reverse, and it quietly defeated the whole
        # traversal layer. Traversal deliberately scores what it adds BELOW
        # the retrieved tables so it never displaces anything earned - a
        # junction gets min(a, b) * 0.9, an endpoint parent * 0.95. The
        # range band then prunes from the bottom, and the algebra is
        # unforgiving: a table survives only if
        #
        #     score >= top - band * (top - bottom)
        #
        # which for the BOTTOM table requires band >= 1. So with any band
        # below 1.0 the lowest-scoring table is always dropped, and
        # traversal guarantees its own additions are the lowest.
        #
        # It showed up as `candidate_project` missing from three eval cases
        # while `candidates` and `projects` were both present - the
        # junction was found, added, and deleted in consecutive steps.
        #
        # Pruning first means the band only ever removes tables retrieval
        # produced, and anything traversal adds afterwards is structurally
        # required rather than merely low-scoring.
        scores = self._apply_range_band(scores)
        scores = self._credit_lookup_referrers(scores)
        #: traversal-added table -> the tables it serves
        added: dict[str, tuple[str, ...]] = {}
        scores = self._add_junctions(scores, added)
        scores = self._add_associative_endpoints(scores, added)
        scores = self._add_lookups(scores)
        tables = self._top_tables(scores, pinned, added)
        columns = self._prune_columns(column_hits, tables)

        return LinkedSchema(
            question=question,
            tables=tables,
            columns=columns,
            values=self._collect_values(value_hits, tables),
            ddl=self._render_ddl(tables, columns),
            join_hints=self._collect_join_hints(tables),
            caveats=self._collect_caveats(tables, columns),
            default_filters=self._collect_default_filters(tables),
            table_scores={k: round(v, 5) for k, v in
                          sorted(scores.items(), key=lambda i: -i[1])},
            debug={
                "table_hits": [_summarise(h) for h in table_hits],
                "column_hits": [_summarise(h) for h in column_hits[:10]],
                "value_hits": [_summarise(h) for h in value_hits],
            },
        )

    def _search(self, question: str, kind: DocKind, top_k: int,
                entities: Optional[Sequence[str]],
                instruction: Optional[str]) -> list[Hit]:
        if top_k <= 0:
            return []
        return self.store.search(
            question, top_k=top_k, kinds=[kind.value], entities=entities,
            instruction=instruction, rrf_k=self.settings.rrf_k,
            bm25_weight=self.settings.bm25_weight,
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score_tables(self, table_hits: list[Hit], column_hits: list[Hit],
                      value_hits: list[Hit]) -> dict[str, float]:
        """Additive, with geometric decay on repeat hits per table.

        A per-modality min-max normalised variant was tried and measured
        worse on the eval set - 5/15 perfect against 10/15, recall 0.57
        against 0.92. RRF table-hit scores span only a few percent, so those
        differences are largely noise; normalising stretches the noise
        across the full range and weights it heavily. Raw additive scores
        keep small signals small, which is the correct treatment.
        """
        scores: dict[str, float] = defaultdict(float)

        for hit in table_hits:
            if hit.doc:
                scores[hit.doc.table] += hit.score

        for weight, hits in ((self.settings.column_hit_weight, column_hits),
                             (self.settings.value_hit_weight, value_hits)):
            seen: dict[str, int] = defaultdict(int)
            for hit in hits:
                if not hit.doc:
                    continue
                table = hit.doc.table
                decay = self.settings.column_hit_decay ** seen[table]
                scores[table] += hit.score * weight * decay
                seen[table] += 1

        return {k: v for k, v in scores.items() if k in self.dictionary.tables}

    def _apply_range_band(self, scores: dict[str, float]) -> dict[str, float]:
        """Keep tables within a band of the top, measured against the spread."""
        if len(scores) <= 1:
            return scores
        top, bottom = max(scores.values()), min(scores.values())
        spread = top - bottom
        if spread <= 0:
            return scores
        threshold = top - self.settings.score_range_band * spread
        kept = {k: v for k, v in scores.items() if v >= threshold}
        dropped = set(scores) - set(kept)
        if dropped:
            logger.debug("Range band dropped: %s", sorted(dropped))
        return kept or scores

    def _credit_lookup_referrers(self,
                                 scores: dict[str, float]) -> dict[str, float]:
        """Pass part of each lookup's score to the tables referencing it.

        A lookup's hits are evidence for the table that uses the code:
        "stage" matches `candidate_statuses`, but the stage lives on
        `candidate_project`.

        Runs AFTER the range band, so only referrers that earned a place on
        their own are re-ranked. Before the band it rescued weak tables
        instead: on "for each client, how many internal searches", the word
        "client" matched `client_statuses`, the credit lifted
        `pipeline_client` from 0.028 to 0.070, and its associative
        endpoints then pushed `clients` out of the DDL.

        Only a lookup scoring above its referrer passes credit on. A weaker
        lookup is incidental: on "how many candidates know python" a stray
        `candidate_statuses` hit lifted `candidate_project` over both skill
        tables.
        """
        weight = self.settings.lookup_credit_weight
        if weight <= 0:
            return scores
        credited = dict(scores)
        for lookup, score in scores.items():
            for referrer in self._referrers.get(lookup, []):
                if referrer in scores and score > scores[referrer]:
                    credited[referrer] += score * weight
        return credited

    def _top_tables(self, scores: dict[str, float],
                    pinned: Sequence[str] = (),
                    added: Optional[dict[str, tuple[str, ...]]] = None,
                    ) -> list[str]:
        """Business tables up to `max_tables`, then the lookups they use.

        One shared budget let a lookup outscore the business table it
        decodes and take its slot - the DDL then had `client_statuses` and
        no `clients`. Lookups now ride along with a chosen table that
        references them, under their own small budget. A lookup scoring
        above every business table is the subject of the question ("list
        the candidate statuses") and is kept on its own merit.

        Tables in `added` came from traversal, not retrieval, and do not
        compete on score: they enter in a bundle with the table that needs
        them, and only if the whole bundle fits. Ranked on their inherited
        scores they took the budget from tables retrieval found - on "how
        many candidates know python", a weak `candidate_project` hit pulled
        in `projects` at 0.95x its score, and the junction to `languages`
        followed, leaving no slot for `skill_wise_experience`.
        """
        cfg = self.settings
        added = added or {}
        ranked = sorted(scores.items(), key=lambda i: -i[1])
        business = [n for n, _ in ranked if not self.dictionary.is_lookup(n)]
        lookups = [n for n, _ in ranked if self.dictionary.is_lookup(n)]

        # Lookups walk the same ranking, without costing a slot, so a
        # junction to one (`candidate_language` for `languages`) is bundled
        # only once that lookup has ranked within the cut.
        chosen: list[str] = []
        reached: set[str] = set()
        order = list(pinned)
        order += [n for n, _ in ranked if n not in added and n not in order]
        for name in order:
            if name in chosen or name in reached:
                continue
            if name in lookups:
                reached.add(name)
                bundle = self._bundle(name, chosen, added, set(business),
                                      reached)[1:]
            else:
                bundle = self._bundle(name, chosen, added, set(business),
                                      reached)
            if name in pinned or len(chosen) + len(bundle) <= cfg.max_tables:
                chosen += bundle

        top_business = max((scores[n] for n in chosen), default=0.0)
        referenced = {t for name in chosen
                      for t in self.dictionary.referenced_tables(name)}
        extra = [n for n in pinned if n in lookups]
        for name in lookups:
            if len(extra) >= cfg.max_lookup_tables:
                break
            if name not in extra and (name in referenced
                                      or scores[name] > top_business):
                extra.append(name)
        return chosen + extra

    @staticmethod
    def _bundle(name: str, chosen: Sequence[str],
                added: dict[str, tuple[str, ...]],
                available: set[str], lookups: set[str]) -> list[str]:
        """`name` plus the traversal tables it makes necessary.

        An associative endpoint is needed by the table that pulled it in; a
        junction is needed once both tables it bridges are chosen. A lookup
        in `lookups` counts as chosen - `languages` is a lookup, selected
        after this through the junction that references it.
        """
        bundle = [name]
        grew = True
        while grew:
            grew = False
            have = set(chosen) | set(bundle)
            reachable = have | lookups
            for table, serves in added.items():
                if table in have or table not in available:
                    continue
                endpoint_of = len(serves) == 1 and serves[0] in bundle
                bridges = (len(serves) == 2 and set(serves) <= reachable
                           and bool(set(serves) & set(bundle)))
                if endpoint_of or bridges:
                    bundle.append(table)
                    grew = True
        return bundle

    # ------------------------------------------------------------------
    # Graph traversal
    # ------------------------------------------------------------------

    def _keep_best_component(self, scores: dict[str, float]) -> dict[str, float]:
        """Keep the highest-scoring CONNECTED GROUP.

        Union-find over the join graph. Using total component score rather
        than a single anchor is what lets a question about saved searches
        keep `tracks` even though `candidates` scores higher overall.
        """
        if len(scores) <= 1:
            return scores

        parent = {name: name for name in scores}

        def find(name: str) -> str:
            while parent[name] != name:
                parent[name] = parent[parent[name]]
                name = parent[name]
            return name

        for name in list(scores):
            for edge in self.graph.get(name, []):
                for neighbour in (edge.to, edge.through):
                    if neighbour and neighbour in parent:
                        a, b = find(name), find(neighbour)
                        if a != b:
                            parent[a] = b

        components: dict[str, list[str]] = defaultdict(list)
        for name in scores:
            components[find(name)].append(name)
        if len(components) <= 1:
            return scores

        best = max(components.values(),
                   key=lambda members: sum(scores[m] for m in members))
        dropped = set(scores) - set(best)
        if dropped:
            logger.debug("Disconnected, dropped: %s", sorted(dropped))
        return {name: scores[name] for name in best}

    def _add_junctions(self, scores: dict[str, float],
                       added: Optional[dict[str, tuple[str, ...]]] = None,
                       ) -> dict[str, float]:
        """Insert bridge tables so two endpoints can actually be joined.

        Junction documents are never built - there is nothing about
        `candidate_language` a recruiter would search for - so retrieval can
        never surface them. This is the deterministic step that supplies
        what semantics cannot.
        """
        names = list(scores)
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                junction = self.dictionary.junction_between(left, right)
                if junction and junction not in scores:
                    scores[junction] = min(scores[left], scores[right]) * 0.9
                    if added is not None:
                        added[junction] = (left, right)
                    logger.debug("Junction %s bridges %s <-> %s",
                                 junction, left, right)
        return scores

    def _associative_endpoints(self, table_name: str) -> list[str]:
        """Business tables an associative table links, via its FKs.

        Lookup targets are excluded so a status FK does not count as an
        endpoint; two or more remaining targets makes it associative.
        """
        table = self.dictionary.tables.get(table_name)
        if table is None:
            return []
        endpoints: list[str] = []
        for column in table.columns.values():
            if not column.references:
                continue
            target = column.references.split(".")[0].strip("`")
            if (target == table_name or target in endpoints
                    or target not in self.dictionary.tables
                    or self._is_lookup(target)):
                continue
            endpoints.append(target)
        return endpoints if len(endpoints) >= 2 else []

    def _add_associative_endpoints(
            self, scores: dict[str, float],
            added: Optional[dict[str, tuple[str, ...]]] = None,
    ) -> dict[str, float]:
        if not scores:
            return scores
        for _ in range(2):  # two passes so A -> B -> C closes
            grew = False
            threshold = (max(scores.values())
                         * self.settings.associative_closure_min_ratio)
            for table_name in list(scores):
                if scores[table_name] < threshold:
                    continue
                for endpoint in self._associative_endpoints(table_name):
                    if endpoint in scores:
                        continue
                    scores[endpoint] = scores[table_name] * 0.95
                    if added is not None:
                        added[endpoint] = (table_name,)
                    grew = True
                    logger.debug("Endpoint %s pulled in by %s",
                                 endpoint, table_name)
            if not grew:
                break
        return scores

    def _is_lookup(self, table_name: str) -> bool:
        return self.dictionary.is_lookup(table_name)

    def _add_lookups(self, scores: dict[str, float]) -> dict[str, float]:
        """Follow FKs into code tables.

        `candidate_project.candidate_status_id` references
        `candidate_statuses`, and without that table the word "hired" cannot
        resolve to a literal. Junction traversal does not cover this: a
        junction bridges two business entities, this follows a plain FK to a
        code table. One hop only, and lookups only - following every FK
        would drag clients, users, and industries into every query touching
        projects.

        These are candidates only: `_top_tables` keeps a lookup when a
        CHOSEN table references it, which is not known until the cut.
        """
        if not scores:
            return scores
        floor = min(scores.values()) * 0.9
        for table_name in list(scores):
            table = self.dictionary.tables.get(table_name)
            if table is None:
                continue
            for column in table.columns.values():
                if not column.references:
                    continue
                target = column.references.split(".")[0].strip("`")
                if target in scores or not self._is_lookup(target):
                    continue
                scores[target] = floor
                logger.debug("Lookup %s via %s.%s", target,
                             table_name, column.name)
        return scores

    # ------------------------------------------------------------------
    # Column pruning
    # ------------------------------------------------------------------

    def _prune_columns(self, column_hits: list[Hit],
                       tables: Sequence[str]) -> dict[str, list[str]]:
        """Keys first, then retrieved, then primary, then support.

        Deterministic rather than learned: predictable, easy to debug, and
        it does not reward retriever noise. Keys are non-negotiable - a
        table in the DDL without its join key cannot be joined.
        """
        chosen: dict[str, list[str]] = {}
        table_set = set(tables)

        retrieved: dict[str, list[str]] = defaultdict(list)
        for hit in column_hits:
            if hit.doc and hit.doc.table in table_set and hit.doc.column:
                if hit.doc.column not in retrieved[hit.doc.table]:
                    retrieved[hit.doc.table].append(hit.doc.column)

        for table_name in tables:
            table = self.dictionary.tables.get(table_name)
            if table is None:
                continue
            picks: list[str] = []
            seen: set[str] = set()

            def add(column_name: str) -> None:
                if (column_name in seen or column_name not in table.columns
                        or len(picks) >= self.settings.max_columns_per_table):
                    return
                picks.append(column_name)
                seen.add(column_name)

            for column in table.columns_by_role(ColumnRole.KEY):
                add(column.name)
            for column_name in retrieved.get(table_name, []):
                add(column_name)
            for column in table.columns_by_role(ColumnRole.PRIMARY):
                add(column.name)
            for column in table.columns_by_role(ColumnRole.SUPPORT):
                add(column.name)
            chosen[table_name] = picks
        return chosen

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_ddl(self, tables: Sequence[str],
                    columns: dict[str, list[str]]) -> str:
        blocks: list[str] = []
        for table_name in tables:
            table = self.dictionary.tables.get(table_name)
            if table is None:
                continue
            picks = columns.get(table_name) or [
                c.name for c in table.columns_by_role(ColumnRole.KEY)]
            lines = [f"-- {_flow(table.description) or table_name}"]
            if table.grain:
                lines.append(f"-- Grain: {table.grain}")
            lines.append(f"CREATE TABLE `{table_name}` (")
            lines.append(",\n".join(self._render_column(table, name)
                                    for name in picks))
            lines.append(");")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def _render_column(self, table: TableSpec, column_name: str) -> str:
        column = table.columns.get(column_name)
        if column is None:
            return f"  `{column_name}`  -- unknown"

        head = f"  `{column.name}` {_SQL_TYPES.get(column.type, 'VARCHAR')}"
        notes: list[str] = []
        if column.role is ColumnRole.KEY and column.name == "id":
            notes.append("PRIMARY KEY")
        if column.references:
            notes.append(f"REFERENCES {column.references}")
        if column.role is not ColumnRole.KEY and column.description:
            notes.append(f"-- {_flow(column.description)}")
        if column.value_map:
            notes.append("-- Encoded as: " + ", ".join(
                f"{k}={v}" for k, v in column.value_map.items()))
        if column.cast_to:
            # The single highest-value hint in the whole DDL. Without it the
            # model compares '10' < '5' as text and the filter silently
            # returns the wrong rows.
            notes.append(f"-- CAST({column.name} AS {column.cast_to}) "
                         "before comparing")
        return head + ("  " + "  ".join(notes) if notes else "")

    # ------------------------------------------------------------------

    def _collect_join_hints(self, tables: Sequence[str]) -> list[str]:
        """Explicit predicates from the graph.

        Direction matters and is why these are emitted rather than left to
        the model: the FK for clients lives on projects, and a model told
        only "join clients and projects" produced `clients.id = projects.id`
        - a join that runs, returns rows, and is wrong.
        """
        table_set = set(tables)
        hints: list[str] = []
        seen: set[tuple[str, str]] = set()
        for source in tables:
            for edge in self.graph.get(source, []):
                if edge.to not in table_set or not edge.via:
                    continue
                pair = tuple(sorted((source, edge.to)))
                if pair in seen:
                    continue
                seen.add(pair)
                hints.append(edge.via)
        return hints

    def _collect_caveats(self, tables: Sequence[str],
                         columns: dict[str, list[str]]) -> list[str]:
        caveats: list[str] = []
        for table_name in tables:
            table = self.dictionary.tables.get(table_name)
            if table is None:
                continue
            caveats += [f"{table_name}: {_flow(c)}" for c in table.caveats]
            for column_name in columns.get(table_name, []):
                column = table.columns.get(column_name)
                if column:
                    caveats += [f"{table_name}.{column_name}: {_flow(c)}"
                                for c in column.caveats]
        return caveats

    def _collect_default_filters(self, tables: Sequence[str]) -> list[str]:
        filters: list[str] = []
        for table_name in tables:
            table = self.dictionary.tables.get(table_name)
            if table:
                filters.extend(table.default_filters)
        return filters

    def _collect_values(self, value_hits: list[Hit],
                        tables: Sequence[str]) -> list[ValueHint]:
        table_set = set(tables)
        hints: list[ValueHint] = []
        for hit in value_hits:
            doc = hit.doc
            if not doc or doc.table not in table_set or not doc.value:
                continue
            spec = self.dictionary.column(f"{doc.table}.{doc.column}")
            hints.append(ValueHint(
                table=doc.table, column=doc.column or "", value=doc.value,
                label=spec.label if spec else "", score=round(hit.score, 5),
            ))
        return hints


# ---------------------------------------------------------------------------

def _summarise(hit: Hit) -> dict:
    return {"id": hit.doc_id, "score": round(hit.score, 5),
            "dense_rank": hit.dense_rank, "lexical_rank": hit.lexical_rank}


def _flow(text: str) -> str:
    return " ".join((text or "").split())