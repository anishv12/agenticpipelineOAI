# Outcome Summarizer

A Jupyter notebook for extracting and summarizing outcomes from call transcripts using VLLM.

## Requirements

- Kaggle environment with T4 GPU
- VLLM library
- QWEN 2.5 14B AWQ model

## Performance

- **Model**: QWEN 2.5 14B AWQ
- **Speed**: ~1.7 seconds per inference (T4X2 GPU)

## Input Format

Transcripts must follow this JSON structure:

```json
{
  "transcript_id": "<unique-transcript-id>",
  "time_of_interaction": "<YYYY-MM-DD HH:MM:SS>",
  "domain": "<domain-category>",
  "intent": "<identified-intent>",
  "reason_for_call": "<summary-of-reason>",
  "conversation": [
    {
      "speaker": "<Agent|Customer|System>",
      "text": "<verbatim-dialogue-line>"
    }
  ]
}
```

## Output Columns

| Column                  | Description                |
| ----------------------- | -------------------------- |
| `transcript_id`         | Unique identifier          |
| `domain`                | Domain category            |
| `intent`                | Identified intent          |
| `outcome_categories`    | Classification of outcome  |
| `primary_outcome`       | Main result of the call    |
| `outcome_summary`       | Summary text               |
| `resolution_status`     | Whether issue was resolved |
| `next_steps`            | Follow-up actions          |
| `upsell_attempted`      | Upsell attempt flag        |
| `upsell_success`        | Upsell result flag         |
| `competitors_mentioned` | Competitor references      |
| `total_turns`           | Conversation turn count    |
| `extracted_at`          | Extraction timestamp       |

## Configuration

| Variable              | Description                                                 |
| --------------------- | ----------------------------------------------------------- |
| `MODEL_ID`            | Model identifier for VLLM                                   |
| `MASTER_JSON_PATH`    | Path to the master JSON file with all transcripts           |
| `CHECKPOINT_PATH`     | Path for saving progress checkpoints                        |
| `TEST_NUMBER_PROMPTS` | Number of prompts for testing (set to `None` for full runs) |

## Usage

1. Install dependencies (especially VLLM)
2. Configure the variables listed above in the notebook
3. Run the notebook cells to process transcripts
4. Results are saved to a CSV file with the output columns specified above

**Note**: For test runs, set `TEST_NUMBER_PROMPTS` to a small number. For full runs, set it to `None`.
