# Dataset Cleaning Pipeline

Multi-stage fact database cleaning and deduplication pipeline for the customer service conversation dataset.

## Overview

This notebook implements a cleaning pipeline that reduces the fact database from 56,789 facts to ~40,000 high-quality facts while preserving query effectiveness. The cleaning process removes duplicates, low-quality facts, and redundant entries.

## Contents

```
DatasetCleaning/
├── README.md
├── dataset_cleaning.ipynb    # Main cleaning notebook
└── data/
    ├── fact_db_original.csv      # Input: Original fact database
    └── fact_db_cleaned.csv       # Output: Cleaned fact database
```

## Cleaning Pipeline

```
Original Facts (56,789)
    ↓
Stage 1: Duplicate Removal (→ 54,237)
    ↓
Stage 2: Low-Variance Fact Removal (→ ~40,000)
    ↓
Cleaned Facts (~30% reduction)
```

## Stage 1: Duplicate Removal

### Initial Approach (Too Aggressive)
- Duplicate key: `(transcript_id, outcome_categories, avg_customer_sentiment)`
- Removed 23,197 facts (41% reduction)
- **Problem**: Incorrectly marked similar metadata as duplicates

### Fixed Approach
- Stricter duplicate key including context hash
- Preserved 20,645 additional facts
- Result: 54,237 facts (4.5% reduction)

## Stage 2: Low-Variance Fact Removal

For transcripts with multiple facts having similar sentiment (σ < 0.1):
- Keep only the highest-quality fact
- Quality score based on: sentiment extremity, context completeness, outcome presence

### Priority Scoring

```python
priority_score = (
    confidence * 2.0 +
    has_sentiment * 1.0 +
    sentiment_extremity * 0.5 +
    has_location * 0.5 +
    has_value_payload * 0.5 +
    has_outcome * 0.5 +
    completeness_score
)
```

## Results

| Stage | Facts | Reduction |
|-------|-------|-----------|
| Original | 56,789 | - |
| After Stage 1 | 54,237 | 4.5% |
| After Stage 2 | ~40,000 | 26% |
| **Total** | **~40,000** | **~30%** |

## Key Findings

### Confidence Score Issue
- Original confidence scores had only two values: 0.85 and 0.90
- Useless for filtering or prioritization
- **Solution**: Replaced with multi-factor quality scores

### Low-Variance Transcripts
- 7,413 transcripts (51% of multi-fact transcripts) had sentiment σ < 0.1
- Enabled removal of ~14,000 redundant facts
- Query quality preserved despite reduction

## Usage

```python
# Load original fact database
fact_db = pd.read_csv('fact_db_original.csv')

# Run Stage 1: Duplicate removal
fact_db_stage1 = remove_duplicates(fact_db)

# Run Stage 2: Low-variance removal
fact_db_cleaned = remove_low_variance(fact_db_stage1)

# Save cleaned database
fact_db_cleaned.to_csv('fact_db_cleaned.csv', index=False)
```

## Dependencies

```
pandas
numpy
hashlib
```

## Output Schema

The cleaned fact database maintains the same schema as the original:

| Column | Type | Description |
|--------|------|-------------|
| transcript_id | str | Unique transcript identifier |
| fact_id | str | Unique fact identifier |
| intent | str | Conversation intent |
| outcome_categories | str | Outcome classification |
| outcome_summary | str | Summary of outcome |
| avg_customer_sentiment | float | Customer sentiment score |
| avg_agent_sentiment | float | Agent sentiment score |
| context | str | Conversation context |
| confidence | float | Extraction confidence |
| quality_score | float | Computed quality score (new) |

## Notes

- Always validate cleaning impact on downstream tasks
- Monitor query performance before and after cleaning
- Keep original database for reference
