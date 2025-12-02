# Interactive Session Mode

## Quick Start

Run the interactive session:
```bash
python interactive_session.py
```

## How It Works

1. **Continuous Querying**: Ask questions one after another
2. **Persistent Caches**: Fast fact store and question cache persist across queries in the same session
3. **Type 'stop', 'exit', or 'quit' to end the session**

## Testing Fast Fact Retrieval

The Fast Fact cache works by matching tokens between queries. Here's how to test it:

### Example Session:

```
Query #1: "Why did customers cancel?"
→ Full pipeline runs (Evidence tool + consolidation)
→ Answer stored in fast fact cache

Query #2: "Why did customers cancel their subscriptions?"
→ Fast Fact cache HIT! (tokens: "why", "customers", "cancel" match)
→ Reuses previous answer (much faster!)

Query #3: "What percentage of calls had negative sentiment?"
→ Different query, no cache hit
→ Full pipeline runs (Numerical tool)
```

### How Fast Fact Matching Works:

From `fast_fact.py`:
- **Tokenizes** query and stored answers
- **Minimum overlap**: 2 tokens required for a match
- **Ranking**: Higher token overlap = better match

**Example matches:**
- ✅ "Why cancel?" → "Why did customers cancel?" (2+ tokens match)
- ✅ "customer cancellation reasons" → "Why did customers cancel?" (2+ tokens match)
- ❌ "What is sentiment?" → "Why did customers cancel?" (< 2 tokens match)

## What You'll See

For each query, the session displays:

1. **Answer** - The generated response
2. **Evidence** - Supporting quotes (if available)
3. **Telemetry**:
   - Tools used (Evidence, Numerical, Fact, Cache, Fast Fact)
   - Number of consolidation rounds
   - Cache hit indicator (green checkmark if Fast Fact was used)
4. **Session Stats**:
   - Total fast facts cached
   - Questions in cache

## Tips for Testing

1. **Ask similar questions** to trigger fast fact cache
2. **Vary wording slightly** to see token matching in action
3. **Watch the "Tools Used" section** - if you see `fast_fact`, the cache was hit!
4. **Check session stats** to see cache growing over time

## Example Test Queries

Try these in sequence to see caching:

```
1. "Why did customers cancel?"
2. "Why did customers cancel their accounts?"  ← Should hit fast fact cache
3. "What percentage of customers cancelled?"   ← Different, no cache hit
4. "What percent of cancellations?"            ← Might hit cache from #3
```
