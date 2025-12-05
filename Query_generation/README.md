# Synthetic Query & Transcript Generator (Groq)

This script builds synthetic **analytics-style queries**, **support transcripts**, and **QA pairs** on top of your own dataset using Groq LLMs.

It supports two main workflows:

1. **Direct query generation** over an existing transcript dataset (`Transcripts.json`). You can choose any Transcript to generate test queries on them.
2. **Needle injection**: generates synthetic transcripts tailored to specific “needle” query types, then generate queries and answers over them.

---

## Features

- **Typed query generation** (`Direct`):
  - Evidence-style queries (causal / “why does X happen?”).
  - Ambiguous / unanswerable queries.
  - Borderline / router-confusing queries.
  - Multi-span aggregation queries.
  - Numerical aggregation queries.
  - Contradiction / pattern-violation queries.
- **Persona-based rewriting**:
  - Neutral (no persona).
  - Frustrated manager (impatient, terse).
  - Simple, vague user.
- **Needle injection pipeline** (`Needle`):
  - Generate synthetic transcripts for a custom domain.
  - Generate queries that are guaranteed to be answerable from those transcripts.
  - Generate detailed QA pairs grounded strictly in those transcripts.
- **Optional follow-up queries**:
  - One follow-up question per base query, to deepen analysis.

---

## Requirements

- Python 3.10+ (recommended)
- Packages:
  - `groq`
  - `pandas`
  - `json_repair`
  - Standard library modules: `json`, `io`, `random`, `typing`, `os`

Install with:

```bash
pip install groq pandas json_repair
```

## Configuration

### 1. Groq API Key

The script uses a variable `key` for authentication:
```python
key = os.getenv("GROQ_API_KEY")
```

## Quick start

This document expands on the examples above and shows how to get the most out of the query/transcript generator in this repository.

Prerequisites:
- Python 3.10+
- The packages listed in the Requirements section (install via `pip install -r ../requirements.txt` or the package list below).

1. Set your Groq API key in your environment:

```bash
export GROQ_API_KEY="your_api_key_here"
```
 
2. Direct query generation requires an input json file, if you want to use it please store your input json in `.\content\Transcripts.json` in your working directory (same directory as Query_gen.py)


3. Run the script/entrypoint you need:
- For direct query generation over an existing transcripts file, use the `Direct`-based flow in `Query_gen.py` (it expects a `Transcripts.json` file by default).
- For needle injection (generate synthetic transcripts + queries + answers), use the `Needle`-based flow and the `needle_main` helper in `Query_gen.py`.

Note: `Query_gen.py` includes interactive helpers (`impliment_direct`, `impliment_needle`, and `main`) that walk you through options. You can also import the classes and call them programmatically from your own code.

## Usage examples

- Programmatic (Python):

```python
from Query_generation.Query_gen import Direct

# load transcripts from your code or file
transcripts = [...]  # list[dict]
direct = Direct()
metadata = direct.extract_intents_and_domain(transcripts)
sampled = direct.sample_intents_and_domain(metadata)
queries = direct.generate_synthetic_queries('A', num_queries=10, transcript_metadata=sampled)
```

- CLI / interactive:

Run the `Query_gen.py` script (the `main()` function is interactive):

```bash
python Query_generation/Query_gen.py
```
example output:
~~~
Choose between Direct Query generation (1) And Injection Type (2)
Direct:1
Injection:2 
1
Choose from the following which query type you wish to generate
  A:Evidence
  B:Ambigous
  C:Borderline
  D:Multi-Aggregation
  E:Numerical
  F:Contridiction
  F
Enter number of queries you want (max 10): 10
Choose from the following which persona you wish to use to rewrite the
  1
  type: NO PERSONALITY
  Personality: direct generated queries
  2
  type: Manager
  Personality: Frustrated,impatient, terse
  3
  type: Simple man
  Personality": vague and general and simple
  3
Generated 10 base queries for type F:
01. Why do some customers report being charged for insurance policies they never purchased, despite the company's automatic enrollment safeguards?
02. In the telecom domain, how can a customer's data usage exceed their plan limits when they claim to have used their phone only for texting and minimal browsing?
03. What factors contribute to the disparity between the estimated and actual wait times for hotel check-in, leading to customer complaints?
04. Why do some bank customers receive overdraft fees despite having opted into overdraft protection, and what are the underlying causes of these errors?
05. In the retail sector, what are the primary reasons for product returns, and how can companies reduce the return rate through better product descriptions or sizing charts?
06. How can flight prices fluctuate so significantly over a short period, resulting in customers paying vastly different prices for the same route and travel dates?
07. What causes the discrepancy between the advertised and actual broadband speeds provided by telecom companies, and how can this issue be addressed?
08. Why do some insurance policyholders experience delays in receiving their claims payouts, and what steps can be taken to streamline the claims processing system?
09. In the hotel industry, what are the main factors contributing to guest complaints about cleanliness, and how can hotels improve their housekeeping services to mitigate these issues?
10. What are the underlying reasons for the disparity between the expected and actual delivery times for online retail orders, and how can companies better manage customer expectations regarding shipping?

~~~

You will be prompted to choose Direct vs Injection and other parameters.

## Output files and formats

- `queries.json` — produced by the Direct flow. Contains generated queries (neutral or persona-rewritten).
- `synthetic_transcripts.json` — produced by Needle when generating synthetic transcripts.
- `synthetic_output.json` — combined transcripts + queries + QA pairs for the Needle flow.
- `follow_ups.json` - follow up queries when we choose to generate them in either case.

Each generated query is a string. QA pairs are emitted as a list of objects with at least the following keys: `query`, `answer`, and a grounding reference linking to the generated transcripts (see the Needle output format in `Query_gen.py`).

## Configuration notes

- Adjust models, temperature, and other LLM parameters in `Query_gen.py` when calling `generate_*` functions. Default model names in the script are illustrative and may need to be changed to match your Groq account capabilities.
- The `key` variable reads `GROQ_API_KEY` from the environment. For CI or ephemeral runs, prefer injecting the key via environment variables rather than hard-coding.

## Troubleshooting

- If you see authentication errors, verify `GROQ_API_KEY` is exported in your shell and that the key is valid.
- If generation returns malformed JSON, check the model/temperature settings and try lowering `temperature` to reduce creative output.
- If the router or tools misclassify a query type, try adding more examples in the `QUERY_TYPES` mapping in `Query_gen.py` to make the prompt clearer.


## Contributing

- If you improve prompts, add more example queries, or expand the dataset templates, please open a PR describing the change and include small, focused tests where appropriate.

## Security & privacy

- Do not upload real customer transcripts or PII to public model endpoints by mistake. When experimenting, prefer synthetic or redacted transcripts.

## License

This project inherits the repository license (see `LICENSE` in the repo root). When in doubt, keep prompts and generated outputs internal.

