# Artifacts

What lands in `artifacts/`, whether it is needed, and what regenerates it.

| File | Needed | Written by | Read by |
|---|---|---|---|
| `schema_profile.json` | **Yes** | `profile_db.py` | `build_index.py` |
| `schema_documents.jsonl` | Optional | `build_index.py` | scripts using `--backend memory` |
| `calibration.json` | No | `calibrate.py` | nobody — a report for you |
| `schema_index.pkl` | **Gone** | — | — |

Also outside `artifacts/`:

| File | Needed | Written by | Read by |
|---|---|---|---|
| `reference/physical_schema.json` | **Yes** | `dump_schema.py` | `build_index.py`, `build_deps()` |

None of these should be committed except `physical_schema.json`. Add to
`.gitignore`:

```
artifacts/
```

`physical_schema.json` is the exception on purpose — committing it means a
migration shows up as a reviewable diff naming exactly which columns moved,
rather than as a query that quietly returns nothing three weeks later.

---

## `schema_profile.json` — required

The only source of sampled values and detected types. Without it:

- no Level C value documents, so `candidate_statuses.name = 'Hired'` never
  becomes a retrievable literal
- the normaliser has no schema-anchored vocabulary, so it masks `Hired` as
  if the user had invented it
- `cast_to` cannot be discovered, so text columns holding numbers go
  unflagged and comparisons silently sort `'10'` below `'5'`

Regenerate after data changes materially — new pipeline stages, a new
`creation_type`, a bulk import:

```bash
python scripts/profile_db.py
python scripts/build_index.py      # value docs come from the profile
```

It contains sampled VALUES from your database, so it is not something to
commit. Credential columns are skipped before any query is built, so no
password or token can appear in it, but ordinary business data can.

## `schema_documents.jsonl` — optional now

In v1 this was the corpus. In v2 pgvector holds the corpus and this is a
convenience copy, useful for three things:

- `--backend memory` in `ask.py`, `eval_linking.py`, and `calibrate.py`,
  which lets them run with no Postgres
- inspecting or diffing the corpus without a database
- CI, where standing up Postgres is not worth it

It is deliberately NOT read at runtime any more. It used to be: `build_deps`
loaded it to give the normaliser its value literals, which meant the same
corpus lived in two places with nothing keeping them in sync. Rebuild the
index without rewriting the file and the normaliser would start masking
literals retrieval still treated as schema-anchored — no error, just
quietly worse matching. The normaliser now calls
`store.documents_of_kind("value")`, so there is one source of truth.

Safe to delete. It regenerates on the next `build_index.py`.

## `calibration.json` — a report

Nothing reads it. `calibrate.py` writes it so you can look at the score
distribution and pick `NL2SQL_FEWSHOT_THRESHOLD` from data rather than from
a number authored for a different embedder.

Re-run after changing the embedding model. The default threshold of `0.35`
came from BGE-m3 and will not transfer to Qwen3.

## `schema_index.pkl` — removed

v1 pickled the whole in-memory index: documents, vectors, and BM25 state.
pgvector replaced it, which removed two problems along with the file.

The pickle stored its embedder name and refused to load under a different
one — a good check that produced a confusing failure in practice, because
`build_index.py` defaulted to one embedder and `link.py` to another, so
building and querying disagreed by default. Postgres has no such coupling:
the dimension is in the column type and a mismatch fails at insert with a
clear message.

It was also a pickle, which meant loading it executed whatever was in it.
Fine for a locally-built file, not something to keep once there was an
alternative.

---

## Full rebuild

```bash
python scripts/dump_schema.py      # reference/physical_schema.json
python scripts/profile_db.py       # artifacts/schema_profile.json
python scripts/build_index.py      # pgvector + schema_documents.jsonl
python scripts/calibrate.py        # artifacts/calibration.json (read it)
```

Order matters: documents need the profile, and validation needs the
reference. `build_index.py` refuses to proceed if the dictionary and the
reference disagree, and `build_deps()` checks again at service startup —
because the index is built once while the service starts many times, and
the dictionary can change in between.

## After a migration

```bash
python scripts/dump_schema.py --check
```

Exits non-zero on drift and prints what moved, with removed columns in caps
because those are the dangerous ones: the dictionary may still describe
them. Worth running in CI.