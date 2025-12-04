# Iterative-Learning Query Generator (Groq)

This experiment extends the base query/transcript generator with an **Iterative Learning (IL) loop** that critiques and rewrites queries until they meet a quality bar. It supports direct query generation on your own transcripts, persona rewriting, needle-style synthetic datasets, and optional follow-up questions.

---

## What’s included
- **Advanced validator** (`AdvancedQueryValidator`): scores queries on fidelity (LLM check), complexity (logic/math markers), verifiability (hard vs. soft evidence), and uniqueness (recent history). Weighted score targets `>= 0.75`.
- **IL optimizer** (`ILOptimizer`): if a query scores low, it rewrites with the model and re-scores (up to 2 retries) to improve quality before returning.
- **Direct query generation** (`Direct`): generates queries for typed categories (evidence, ambiguous, borderline, multi-span aggregation, numerical, contradiction), then optionally rewrites into a persona voice (none, manager, simple).
- **Needle injection** (`Needle`): generates synthetic transcripts for a chosen domain, plus grounded queries and QA pairs.
- **Follow-ups** (`Follow_up`): one follow-up question per generated query, written out separately.

## Requirements
- Python 3.10+
- Packages: `groq`, `pandas`, `json_repair` (plus stdlib: `json`, `io`, `random`, `typing`, `os`)

Install the basics:
```bash
pip install groq pandas json_repair
```

## Configuration
- **Groq API key**: update the `key` variable near the top of `IL_QueryG.py`. Recommended: export your key and read from env:
  ```python
  key = os.getenv("GROQ_API_KEY")
  ```
  then set `export GROQ_API_KEY="your_key"`.
- **Models**: defaults use `llama-3.3-70b-versatile` for generation/rewrite and `llama-3.1-8b-instant` for validation. Adjust per your Groq access.

## How the IL scoring works
- **Fidelity (40%)**: LLM judge rates intent/domain fit; low scores add critique text.
- **Verifiability (30%)**: hard-fact vs. subjective checks based on query type.
- **Complexity (20%)**: looks for logic/aggregation markers unless the type is deliberately ambiguous.
- **Uniqueness (10%)**: recent-query similarity guard to avoid near-duplicates.
- Queries below 0.75 trigger a rewrite with the critique as guidance; best-effort after two retries.

## Running it (CLI)
From the repo root:
```bash
python Experiments/IL_query_gen/IL_QueryG.py
```
You’ll be prompted to choose:
- **Direct (1)**: generates queries over your transcripts (interactive). Default transcript path in the script is `./content/Transcripts.json`; adjust as needed.
- **Injection (2)**: runs the needle pipeline to create synthetic transcripts for a custom domain, then queries + QA pairs.
- For direct flow: pick query type (A–F), quantity (up to 10), and persona (1–3). Outputs `queries.json`; optional follow-ups go to `Follow_ups.json`.
- For injection: pick type (A–C), quantity (0–5), and domain description. Outputs `synthetic_transcripts.json`, `synthetic_output.json`, and optional `follow_ups.json`.

## Programmatic usage
```python
from Experiments.IL_query_gen.IL_QueryG import Direct

transcripts = [...]  # list[dict] with keys like domain/intent
direct = Direct()
metadata = direct.sample_intents_and_domain(direct.extract_intents_and_domain(transcripts))
queries = direct.generate_synthetic_queries("A", num_queries=10, transcript_metadata=metadata)
# persona rewrite (optional)
persona_pairs = direct.rewrite_queries_with_persona("2", queries)
```

## Output files
- `queries.json` — optimized queries (persona-applied if chosen).
- `synthetic_transcripts.json` — needle-generated transcripts.
- `synthetic_output.json` — transcripts + queries + QA pairs from the needle flow.
- `Follow_ups.json` / `follow_ups.json` — follow-up questions when requested.

## Tips and caveats
- IL validation/rewrite calls the API multiple times; expect extra latency/cost per query.
- If JSON parsing fails, lower `temperature` or simplify prompts.
- Add more examples in `QUERY_TYPES` and `PERSONALITIES` if you see misclassification or weak persona styling.
