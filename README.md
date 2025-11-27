# Agentic Call-Centre Pipeline

This project scaffolds an agentic retrieval pipeline tuned for call-centre transcripts. It uses Gemini Pro 2.5 as the primary reasoning model, employs placeholder tools for evidence, fact, and numerical lookups, and maintains a memory of retrieved chunks for follow-up queries.

## Getting started
1. Create and activate a Python 3.11 virtual environment.
2. Install requirements: pip install -r requirements.txt.
3. Populate data/transcripts with your call-centre dataset (see data/transcripts/README.md).
4. Run the sample CLI: python main.py --query "Why did customer churn increase in Q3?".

See docs/pipeline.md for the detailed architecture and flow.
