"""
Main orchestrator for the evaluation pipeline.

This module coordinates the entire evaluation workflow:
1. Load configuration and input data
2. Parse model outputs
3. Call external evaluation systems (RAGAS+Lettuce, LLM Judge)
4. Aggregate metrics
5. Generate final report
"""

import logging
import sys
import json
from typing import Dict, Any, List
from collections import defaultdict
from pathlib import Path
from typing import Any

from src import io_utils, parse_contexts, ragas_client, llm_judge_client, report

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO") -> None:
    """Configure logging for the pipeline."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )


def detect_query_columns(columns: list[str]) -> dict[str, str]:
    """
    Detect query-related columns from CSV headers.
    
    Args:
        columns: List of column names
        
    Returns:
        Dictionary with keys 'query1', 'query' containing matched column names or None
    """
    query_cols = {"query1": None, "query": None}
    
    for col in columns:
        col_lower = col.lower()
        if "query" in col_lower:
            # Check if it's Query 1, Query1, or similar
            if "1" in col:
                query_cols["query1"] = col
            elif query_cols["query"] is None:  # First generic query column
                query_cols["query"] = col
    
    logger.info(f"Detected query columns: {query_cols}")
    return query_cols


def build_master_query(row: dict[str, Any], query_cols: dict[str, str]) -> str:
    """
    Build master query by combining Query1 and Query fields.
    
    Args:
        row: CSV row dictionary
        query_cols: Dictionary with 'query1' and 'query' column names
        
    Returns:
        Combined query string (Query1 + Query)
    """
    parts = []
    
    # Add Query1 first if it exists and is non-empty
    if query_cols["query1"]:
        q1 = row.get(query_cols["query1"], "")
        if q1 and str(q1).strip():
            parts.append(str(q1).strip())
    
    # Add Query
    if query_cols["query"]:
        q = row.get(query_cols["query"], "")
        if q and str(q).strip():
            parts.append(str(q).strip())
    
    return " ".join(parts)

def write_ragas_result_to_txt(
    output_path: str,
    row_id: str,
    model_name: str,
    master_query: str,
    answer_text: str,
    context_list: List[str],
    ground_truth: str,
    ragas_result: Dict[str, Any],
) -> None:
    """
    Append a single RAGAS + Lettuce evaluation record to a text file.

    Args:
        output_path: Path to output .txt file
        row_id: Unique ID for the row/sample
        model_name: Name of the model being evaluated
        master_query: The combined/master query
        answer_text: Model's final answer
        context_list: List of retrieved contexts
        ground_truth: Ground truth answer
        ragas_result: Dictionary of RAGAS/Lettuce scores
    """
    with open(output_path, "a", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(f"Row ID      : {row_id}\n")
        f.write(f"Model Name  : {model_name}\n")
        f.write(f"Query       : {master_query}\n")
        f.write(f"Answer      : {answer_text}\n")
        f.write(f"Ground Truth: {ground_truth}\n")
        f.write("Contexts:\n")

        for i, ctx in enumerate(context_list, 1):
            f.write(f"  [{i}] {ctx}\n")

        f.write("\nRAGAS / LETTUCE RESULT:\n")
        f.write(json.dumps(ragas_result, indent=2))
        f.write("\n\n")

def write_llm_judge_result_to_txt(
    output_path: str,
    row_id: str,
    master_query: str,
    model_answers: Dict[str, str],
    judge_result: Dict[str, Any],
) -> None:
    """
    Append a single LLM-as-a-Judge evaluation record to a text file.

    Args:
        output_path: Path to output .txt file
        row_id: Unique ID for the row/sample
        master_query: The query being judged
        model_answers: Dict of {model_name: answer_text}
        judge_result: Raw output from llm_judge_client.run_llm_judge_client
    """
    with open(output_path, "a", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(f"Row ID : {row_id}\n")
        f.write(f"Query  : {master_query}\n\n")

        f.write("MODEL ANSWERS:\n")
        for model_name, answer in model_answers.items():
            f.write(f"- {model_name}:\n  {answer}\n")

        f.write("\nLLM JUDGE RESULT:\n")
        f.write(json.dumps(judge_result, indent=2))

        best_model = judge_result.get("Best_Model")
        if best_model:
            f.write(f"\n\nBEST MODEL: {best_model}\n")

        f.write("\n\n")

def process_row(
    row: dict[str, Any],
    config: dict[str, Any],
    query_cols: dict[str, str],
    aggregates: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    """
    Process a single CSV row through the evaluation pipeline.
    
    Args:
        row: CSV row dictionary
        config: Pipeline configuration
        query_cols: Detected query column names
        aggregates: Dictionary to accumulate metrics (modified in place)
        
    Returns:
        Debug record dictionary if debug enabled for this row, else None
    """
    row_id = str(row.get("id", "unknown"))
    
    # Build master query
    master_query = build_master_query(row, query_cols)
    if not master_query:
        logger.warning(f"Row {row_id}: No valid query found")
        return None
    
    # Parse all model outputs
    model_prefix = config.get("model_prefix", "Model")
    models_data = parse_contexts.split_all_models(row, model_prefix)
    
    if not models_data:
        logger.warning(f"Row {row_id}: No model columns found")
        return None
    
    # Initialize aggregates for new models
    for model_name in models_data.keys():
        if model_name not in aggregates:
            aggregates[model_name] = {
                "n_samples": 0,
                "win_count": 0,
                "Faithfulness": [],
                "answer_relevancy": [],
                "answer_correctness": [],
                "context_recall": [],
                "context_precision": [],
                "hallucination_rate": [],
                "context_alignment": [],
                "judge_Accuracy": [],
                "judge_Completeness": [],
                "judge_Clarity": [],
                "judge_Relevance": [],
                "judge_Total": []
            }
    
    # Call RAGAS+Lettuce for each model (if enabled)
    ragas_results = {}
    enable_ragas = config.get("enable_ragas", False)
    enable_lettuce = config.get("enable_lettuce", False)
    enable_ragas_lettuce = enable_ragas or enable_lettuce
    
    if enable_ragas_lettuce:
        # Get ground truth if available
        ground_truth = row.get("Ground truth") or row.get("ground_truth")
        
        for model_name, parsed in models_data.items():
            try:
                ragas_result = ragas_client.call_ragas_lettuce(
                    id=row_id,
                    model_name=model_name,
                    master_query=master_query,
                    answer_text=parsed["answer_text"],
                    context_list=parsed["context_list"],
                    ground_truth=ground_truth,
                    enable_ragas=enable_ragas,
                    enable_lettuce=enable_lettuce
                )
                ragas_results[model_name] = ragas_result

                answer_text = parsed["answer_text"]

                is_valid_answer = (
                    answer_text is not None and
                    isinstance(answer_text, str) and
                    answer_text.strip() != "" and
                    answer_text.strip().lower() != "null" and
                    not (isinstance(answer_text, float) and math.isnan(answer_text))
                )

                if is_valid_answer:
                    write_ragas_result_to_txt(
                        output_path="results/ragas_results.txt",
                        row_id=row_id,
                        model_name=model_name,
                        master_query=master_query,
                        answer_text=answer_text,
                        context_list=parsed["context_list"],
                        ground_truth=ground_truth,
                        ragas_result=ragas_result,
                    )
                
                
                # Accumulate RAGAS metrics
                agg = aggregates[model_name]
                agg["n_samples"] += 1
                agg["Faithfulness"].append(ragas_result.get("Faithfulness"))
                agg["answer_relevancy"].append(ragas_result.get("answer_relevancy"))
                agg["answer_correctness"].append(ragas_result.get("answer_correctness"))
                agg["context_recall"].append(ragas_result.get("context_recall"))
                agg["context_precision"].append(ragas_result.get("context_precision"))
                agg["hallucination_rate"].append(ragas_result.get("hallucination_rate"))
                agg["context_alignment"].append(ragas_result.get("context_alignment"))
                
            except Exception as e:
                logger.error(f"Row {row_id}, Model {model_name}: RAGAS call failed: {e}")
                ragas_results[model_name] = {}
    else:
        # Still increment sample count even if RAGAS disabled
        for model_name in models_data.keys():
            aggregates[model_name]["n_samples"] += 1
    
    # Call LLM Judge (if enabled)
    judge_result = {}
    if config.get("enable_llm_judge", False):
        try:
            judge_result = llm_judge_client.run_llm_judge_client(row)
            
            # Update win count for best model
            best_model = judge_result.get("Best_Model")
            if best_model and best_model in aggregates:
                aggregates[best_model]["win_count"] += 1
            
            # Accumulate per-model judge metrics
            per_model = judge_result.get("per_model", {})

            write_llm_judge_result_to_txt(
                output_path="results/llm_judge_results.txt",
                row_id=row_id,
                master_query=master_query,
                model_answers=row,   # assuming `row` is dict: {model_name: answer_text}
                judge_result=judge_result,
            )

            for model_name, scores in per_model.items():
                if model_name in aggregates:
                    agg = aggregates[model_name]
                    agg["judge_Accuracy"].append(scores.get("Accuracy"))
                    agg["judge_Completeness"].append(scores.get("Completeness"))
                    agg["judge_Clarity"].append(scores.get("Clarity"))
                    agg["judge_Relevance"].append(scores.get("Relevance"))
                    agg["judge_Total"].append(scores.get("Total"))
                    
        except Exception as e:
            logger.error(f"Row {row_id}: LLM Judge call failed: {e}")
    
    # Create debug record if enabled for this ID
    debug_record = None
    if config.get("enable_debug_samples", False):
        debug_ids = config.get("debug_ids", [])
        if row_id in debug_ids or not debug_ids:  # Empty list = debug all
            debug_record = report.create_debug_record(
                row_id=row_id,
                master_query=master_query,
                models_data=models_data,
                ragas_results=ragas_results,
                judge_result=judge_result
            )
    
    return debug_record


def main(config_path: str = "configs/pipeline.yaml") -> None:
    """
    Main entry point for the evaluation pipeline.
    
    Args:
        config_path: Path to YAML configuration file
    """
    # Load configuration
    try:
        config = io_utils.load_config(config_path)
    except Exception as e:
        print(f"ERROR: Failed to load config: {e}")
        sys.exit(1)
    
    # Setup logging
    setup_logging(config.get("log_level", "INFO"))
    logger.info("=" * 60)
    logger.info("Starting Evaluation Pipeline")
    logger.info("=" * 60)
    
    # Load input CSV
    input_path = config.get("input_path", "data/input.csv")
    try:
        rows = io_utils.load_rows(input_path)
    except Exception as e:
        logger.error(f"Failed to load input CSV: {e}")
        sys.exit(1)
    
    if not rows:
        logger.error("No rows found in input CSV")
        sys.exit(1)
    
    # Detect query columns
    columns = list(rows[0].keys())
    query_cols = detect_query_columns(columns)
    
    if not query_cols["query"]:
        logger.warning("No 'Query' column detected - results may be incomplete")
    
    # Initialize aggregates
    aggregates = defaultdict(lambda: {
        "n_samples": 0,
        "win_count": 0,
        "Faithfulness": [],
        "answer_relevancy": [],
        "answer_correctness": [],
        "context_recall": [],
        "context_precision": [],
        "hallucination_rate": [],
        "context_alignment": [],
        "judge_Accuracy": [],
        "judge_Completeness": [],
        "judge_Clarity": [],
        "judge_Relevance": [],
        "judge_Total": []
    })
    
    # Prepare output directory
    output_dir = Path(config.get("output_dir", "results/"))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    debug_output_path = output_dir / "debug_samples.jsonl"
    if config.get("enable_debug_samples", False) and debug_output_path.exists():
        # Clear existing debug file
        debug_output_path.unlink()
    
    # Process each row
    logger.info(f"Processing {len(rows)} rows...")
    for i, row in enumerate(rows, 1):
        if i % 10 == 0:
            logger.info(f"Processed {i}/{len(rows)} rows")
        
        try:
            debug_record = process_row(row, config, query_cols, aggregates)
            
            # Write debug record if generated
            if debug_record:
                io_utils.write_debug_sample(debug_record, str(debug_output_path))
                
        except Exception as e:
            logger.error(f"Failed to process row {i}: {e}", exc_info=True)
    
    logger.info(f"Completed processing {len(rows)} rows")
    
    # Compute model statistics
    model_names = list(aggregates.keys())
    logger.info(f"Computing statistics for {len(model_names)} models: {model_names}")
    
    model_stats = report.compute_model_stats(aggregates, model_names)
    
    # Write final report
    report_path = output_dir / "model_report.csv"
    io_utils.write_model_report(model_stats, str(report_path))
    
    logger.info("=" * 60)
    logger.info(f"Pipeline completed successfully!")
    logger.info(f"Model report written to: {report_path}")
    if config.get("enable_debug_samples", False):
        logger.info(f"Debug samples written to: {debug_output_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run evaluation pipeline")
    parser.add_argument(
        "--config",
        default="configs/pipeline.yaml",
        help="Path to pipeline configuration YAML"
    )
    
    args = parser.parse_args()
    main(args.config)