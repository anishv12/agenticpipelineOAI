"""
Aggregate per-sample metrics and compute model-level statistics.
"""

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def compute_model_stats(
    aggregates: dict[str, dict[str, Any]],
    model_names: list[str]
) -> list[dict[str, Any]]:
    """
    Compute aggregated statistics for each model from accumulated metrics.
    
    Args:
        aggregates: Dictionary keyed by model name, each containing:
            - n_samples: int
            - win_count: int
            - <metric_name>: list[float] for each metric
        model_names: List of model names to process
        
    Returns:
        List of dictionaries ready for CSV writing, one per model.
        Each dict contains:
            - model_name: str
            - n_samples: int
            - win_rate: float
            - <metric>_mean: float or None (for each metric)
            - <metric>_std: float or None (optional)
            - composite_score: float or None
    """
    results = []
    
    for model_name in model_names:
        if model_name not in aggregates:
            logger.warning(f"Model '{model_name}' not found in aggregates")
            continue
        
        agg = aggregates[model_name]
        n_samples = agg.get("n_samples", 0)
        win_count = agg.get("win_count", 0)
        
        # Compute win rate
        win_rate = win_count / n_samples if n_samples > 0 else 0.0
        
        # Initialize result dict
        result = {
            "model_name": model_name,
            "n_samples": n_samples,
            "win_rate": round(win_rate, 4)
        }
        
        # List of metric names to compute stats for
        ragas_metrics = [
            "Faithfulness",
            "answer_relevancy",
            "answer_correctness",
            "context_recall",
            "context_precision",
            "hallucination_rate",
            "context_alignment"
        ]
        
        judge_metrics = [
            "judge_Accuracy",
            "judge_Completeness",
            "judge_Clarity",
            "judge_Relevance",
            "judge_Total"
        ]
        
        all_metrics = ragas_metrics + judge_metrics
        
        # Compute mean and std for each metric
        composite_components = []
        
        for metric in all_metrics:
            values = agg.get(metric, [])
            
            # Filter out None values
            valid_values = [v for v in values if v is not None]
            
            if valid_values:
                mean_val = float(np.mean(valid_values))
                std_val = float(np.std(valid_values))
                
                result[f"{metric}_mean"] = round(mean_val, 4)
                result[f"{metric}_std"] = round(std_val, 4)
                
                # Add to composite score calculation (selected metrics only)
                if metric in ["Faithfulness", "answer_relevancy", "context_alignment", "judge_Total"]:
                    composite_components.append(mean_val)
            else:
                result[f"{metric}_mean"] = None
                result[f"{metric}_std"] = None
        
        # Compute composite score as average of key metrics
        if composite_components:
            composite_score = float(np.mean(composite_components))
            result["composite_score"] = round(composite_score, 4)
        else:
            result["composite_score"] = None
        
        results.append(result)
    
    logger.info(f"Computed stats for {len(results)} models")
    
    # Sort by composite_score descending (None values last)
    results.sort(
        key=lambda x: (x["composite_score"] is None, -(x["composite_score"] or 0))
    )
    
    return results


def create_debug_record(
    row_id: str,
    master_query: str,
    models_data: dict[str, dict[str, Any]],
    ragas_results: dict[str, dict[str, Any]],
    judge_result: dict[str, Any]
) -> dict[str, Any]:
    """
    Create a detailed debug record for a single test case.
    
    Args:
        row_id: Test case identifier
        master_query: Combined query string
        models_data: Dict mapping model names to parsed outputs
        ragas_results: Dict mapping model names to RAGAS/Lettuce metrics
        judge_result: LLM judge output dictionary
        
    Returns:
        Comprehensive debug dictionary ready for JSON serialization
    """
    return {
        "id": row_id,
        "master_query": master_query,
        "models": models_data,
        "ragas_metrics": ragas_results,
        "judge_output": {
            "best_model": judge_result.get("Best_Model"),
            "ranking": judge_result.get("Ranking"),
            "reasoning": judge_result.get("Reasoning"),
            "agreement_level": judge_result.get("Agreement_Level"),
            "per_model_scores": judge_result.get("per_model", {})
        }
    }
