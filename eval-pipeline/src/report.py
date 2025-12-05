"""
Aggregate per-sample metrics and compute model-level statistics.
"""

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def compute_model_stats(
    aggregates: dict[str, dict[str, Any]],
    model_names: list[str],
    weights: dict[str, float] = None
) -> list[dict[str, Any]]:
    """
    Compute aggregated statistics for each model from accumulated metrics.
    
    Args:
        aggregates: Dictionary keyed by model name, each containing:
            - n_samples: int
            - win_count: int
            - <metric_name>: list[float] for each metric
        model_names: List of model names to process
        weights: Optional dict of metric weights for composite score.
                 Keys: 'faith', 'ansrel', 'nonhall', 'ctxalign', 'judtot', 'win'
                 If None, uses default weights with win_rate emphasized.
    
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
    
    # First pass: compute basic stats for all models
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
        for metric in all_metrics:
            values = agg.get(metric, [])
            # Filter out None values
            valid_values = [v for v in values if v is not None]
            
            if valid_values:
                mean_val = float(np.mean(valid_values))
                std_val = float(np.std(valid_values))
                result[f"{metric}_mean"] = round(mean_val, 4)
                result[f"{metric}_std"] = round(std_val, 4)
            else:
                result[f"{metric}_mean"] = None
                result[f"{metric}_std"] = None
        
        results.append(result)
    
    if not results:
        logger.warning("No valid results computed")
        return results
    
    # Second pass: compute composite scores with min-max normalization
    # Extract raw metrics for normalization
    metrics_raw = {
        'faith': [],
        'ansrel': [],
        'nonhall': [],  # will be 1 - hallucination_rate
        'ctxalign': [],
        'judtot': [],
        'win': []
    }
    
    for result in results:
        metrics_raw['faith'].append(result.get('Faithfulness_mean'))
        metrics_raw['ansrel'].append(result.get('answer_relevancy_mean'))
        
        # Convert hallucination_rate to non_hallucination (higher is better)
        hall_rate = result.get('hallucination_rate_mean')
        metrics_raw['nonhall'].append(1.0 - hall_rate if hall_rate is not None else None)
        
        metrics_raw['ctxalign'].append(result.get('context_alignment_mean'))
        metrics_raw['judtot'].append(result.get('judge_Total_mean'))
        metrics_raw['win'].append(result['win_rate'])
    
    # Min-max normalization function
    def minmax_normalize(values: list) -> list:
        """Normalize values to [0, 1] range, handling None values."""
        valid_values = [v for v in values if v is not None]
        
        if not valid_values:
            # No valid values → return neutral 0.5 for all
            return [0.5 if v is None else 0.5 for v in values]
        
        vmin, vmax = min(valid_values), max(valid_values)
        
        if vmax > vmin:
            normalized = [
                (v - vmin) / (vmax - vmin) if v is not None else 0.5
                for v in values
            ]
        else:
            # All equal → neutral 0.5
            normalized = [0.5 for _ in values]
        
        return [max(0.0, min(1.0, v)) for v in normalized]
    
    # Normalize all metrics
    metrics_norm = {
        name: minmax_normalize(values)
        for name, values in metrics_raw.items()
    }
    
    # Set default weights (emphasize win_rate)
    if weights is None:
        weights = {
            'faith': 1.0,
            'ansrel': 1.0,
            'nonhall': 1.0,
            'ctxalign': 1.0,
            'judtot': 1.0,
            'win': 4.0  # emphasize win_rate
        }
    
    # Normalize weights to sum to 1
    w_sum = sum(weights.values())
    if w_sum <= 0:
        raise ValueError("Weights must sum to a positive value.")
    weights_norm = {k: v / w_sum for k, v in weights.items()}
    
    # Compute composite scores
    for i, result in enumerate(results):
        composite = 0.0
        for name, weight in weights_norm.items():
            composite += weight * metrics_norm[name][i]
        
        result['composite_score'] = round(composite, 4)
    
    logger.info(f"Computed stats for {len(results)} models")
    
    # Sort by composite_score descending
    results.sort(key=lambda x: -x['composite_score'])
    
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
