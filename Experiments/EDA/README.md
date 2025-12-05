# Exploratory Data Analysis

Comprehensive exploratory data analysis of the customer service conversation dataset with visualizations and actionable insights.

## Overview

This notebook performs EDA on **19,621 customer service transcripts** across 6 domains to uncover patterns in customer sentiment, agent performance, resolution effectiveness, and communication dynamics.

## Contents

```
EDA/
├── README.md
├── eda-total-ds.ipynb           # Main EDA notebook
└── data/
    └── final_god.csv            # Dataset (19,621 transcripts)
```

## Dataset Description

### Shape
- **19,621 rows** (transcripts)
- **21 columns** (features)

### Columns

| Column | Type | Description |
|--------|------|-------------|
| `transcript_id` | str | Unique identifier for each conversation |
| `domain` | str | Industry domain (6 categories) |
| `intent` | str | Customer intent classification (35 types) |
| `outcome_categories` | str | Outcome tags (multi-label) |
| `primary_outcome` | str | Main outcome of the conversation |
| `outcome_summary` | str | Text summary of resolution |
| `resolution_status` | str | Resolution state (6 main categories) |
| `next_steps` | str | Follow-up actions required |
| `upsell_attempted` | bool | Whether upsell was attempted |
| `upsell_success` | bool | Whether upsell succeeded |
| `competitors_mentioned` | str | Competitor names mentioned |
| `total_turns` | int | Number of conversation turns |
| `customer_name` | str | Customer identifier |
| `agent_name` | str | Agent identifier |
| `reason_for_call` | str | Call reason description |
| `last_customer_sentiment_direction` | int | Final sentiment (-1, 0, +1) |
| `customer_agent_talk_ratio` | float | Ratio of customer to agent words |
| `avg_agent_talk_length` | float | Average agent utterance length |
| `avg_customer_talk_length` | float | Average customer utterance length |
| `avg_customer_sentiment` | float | Mean customer sentiment (-1 to +1) |
| `avg_agent_sentiment` | float | Agent performance score (-1 to +1) |

### Domain Distribution

| Domain | Count | Percentage |
|--------|-------|------------|
| Flight | 3,428 | 17.5% |
| Insurance | 3,359 | 17.1% |
| Hotel | 3,341 | 17.0% |
| Telecom | 3,332 | 17.0% |
| Retail | 3,118 | 15.9% |
| Banking | 3,043 | 15.5% |

### Resolution Status Distribution

| Status | Count |
|--------|-------|
| Fully Resolved | 11,998 |
| Partially Resolved | 4,792 |
| Pending Customer Action | 1,454 |
| Pending Internal Action | 926 |
| Unresolved | 341 |
| Other | 110 |

## Analyses Performed

### 1. Continuous Sentiment Analysis
Distribution plots for continuous sentiment variables to understand the trimodal pattern in sentiment direction.

### 2. Key Metrics Analysis
Comprehensive visualizations for 5 critical customer service metrics:
- Sentiment journey success rate
- Agent performance consistency
- Resolution effectiveness
- Communication balance
- Conversation dynamics

### 3. Advanced EDA Techniques
- Statistical distribution analysis
- Correlation matrices
- Outlier detection

### 4. Clustering Analysis
Business-meaningful customer segmentation using:
- K-Means clustering on metadata features
- PCA for dimensionality reduction and visualization

## Key Visualizations

| Graph | Description |
|-------|-------------|
| Customer Sentiment Distribution | Histogram with business-critical thresholds |
| Sentiment Percentile Plot | Percentile analysis with escalation threshold |
| Violin Plot | Final sentiment direction distribution |
| Sentiment by Interaction Type | Grouped bar chart comparing interaction categories |
| Optimal Balance | Talk ratio vs positive sentiment rate |
| Cluster Visualization | PCA scatter plot of customer segments |

## Key Findings

1. **Service Recovery Capability**: Majority of customers start with negative sentiment but end positive, demonstrating effective service recovery.

2. **Data-Driven Thresholds**: The escalation threshold cleanly separates the critical customer segment at a natural distribution break point.

3. **Interaction Type Performance**: Service Recovery interactions underperform compared to Retention and Informational types.

4. **Communication Balance**: An optimal talk ratio range exists where balanced dialogue correlates with higher satisfaction.

5. **Distinct Customer Segments**: Multiple genuinely distinct conversation types identified through clustering, enabling targeted interventions.

## Usage

```python
# 1. Ensure data file is in the correct location
# 2. Open notebook in Jupyter/Kaggle
# 3. Run cells sequentially

import pandas as pd
df = pd.read_csv('data/final_god.csv')
```

## Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
```

## Output

The notebook generates:
- Distribution plots (histograms, KDE)
- Comparison charts (bar charts, violin plots)
- Relationship plots (scatter, line)
- Cluster visualizations (PCA projections)

All visualizations are displayed inline and can be saved to files.

## Notes

- All visualizations use consistent color schemes for clarity
- Thresholds are data-driven, not arbitrary cutoffs
- Analysis is designed to be generic and reproducible across similar datasets
