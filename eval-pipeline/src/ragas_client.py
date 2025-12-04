"""
Client wrapper for calling the external RAGAS+LettuceDetect evaluation system.

This module integrates with the ragas_lettuce.py module which implements
the actual evaluation logic using Ragas metrics and LettuceDetect.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Import the external RAGAS+LettuceDetect implementation
try:
    from src.ragas_lettuce import evaluate_model_sample
    RAGAS_LETTUCE_AVAILABLE = True
except ImportError as e:
    logger.error(f"Failed to import ragas_lettuce module: {e}")
    logger.error("Ensure src/ragas_lettuce.py exists and dependencies are installed:")
    logger.error("  - ragas, datasets, langchain-google-genai (for RAGAS)")
    logger.error("  - sentence-transformers (for LettuceDetect)")
    RAGAS_LETTUCE_AVAILABLE = False


def call_ragas_lettuce(
    id: str,
    model_name: str,
    master_query: str,
    answer_text: str,
    context_list: list[str],
    ground_truth: str | None = None,
    enable_ragas: bool = True,
    enable_lettuce: bool = True
) -> dict[str, Any]:
    """
    Call the external RAGAS+LettuceDetect system to evaluate a single model response.
    
    This function wraps the evaluate_model_sample() function from ragas_lettuce.py
    and maps its output to the expected format for the pipeline.
    
    Args:
        id: Test case identifier
        model_name: Name of the model being evaluated
        master_query: The combined query string
        answer_text: Model's answer text
        context_list: List of context strings used by the model
        ground_truth: Optional ground truth answer for recall/precision metrics
        enable_ragas: Whether to run RAGAS metrics
        enable_lettuce: Whether to run LettuceDetect metrics
        
    Returns:
        Dictionary with EXACT keys (all numeric fields as float or None):
        {
            "id": str or None,
            "model": str,
            "Faithfulness": float or None,
            "answer_relevancy": float or None,
            "answer_correctness": float or None,
            "context_recall": float or None,
            "context_precision": float or None,
            "hallucination_rate": float or None,
            "context_alignment": float or None
        }
    """
    
    if not RAGAS_LETTUCE_AVAILABLE:
        logger.warning(
            f"RAGAS+LettuceDetect system not available - returning null metrics "
            f"for model={model_name}, id={id}"
        )
        return _null_result(id, model_name)
    
    try:
        # Call the external evaluation function
        result = evaluate_model_sample(
            query=master_query,
            answer_text=answer_text,
            context_list=context_list,
            enable_ragas=enable_ragas,
            enable_lettuce=enable_lettuce,
            ground_truth=ground_truth
        )
        
        # Extract RAGAS metrics
        ragas_data = result.get("ragas") or {}
        lettuce_data = result.get("lettuce") or {}
        
        # Map to expected output format
        output = {
            "id": id,
            "model": model_name,
            "RAGAS_evaluation_model": ragas_data.get("RAGAS_evaluation_model") if ragas_data else None,
            "Faithfulness": ragas_data.get("faithfulness") if ragas_data else None,
            "answer_relevancy": ragas_data.get("answer_relevancy") if ragas_data else None,
            "answer_correctness": ragas_data.get("answer_correctness") if ragas_data else None,
            "context_recall": ragas_data.get("context_recall") if ragas_data else None,
            "context_precision": ragas_data.get("context_precision") if ragas_data else None,
            "hallucination_rate": lettuce_data.get("hallucination_rate") if lettuce_data else None,
            "context_alignment": lettuce_data.get("context_alignment") if lettuce_data else None
        }
        
        logger.debug(
            f"RAGAS+LettuceDetect completed for model={model_name}, id={id}. "
            f"Faithfulness={output['Faithfulness']}, "
            f"hallucination_rate={output['hallucination_rate']}"
        )
        
        return output
        
    except Exception as e:
        logger.error(f"RAGAS+LettuceDetect call failed for {model_name} (id={id}): {e}")
        return _null_result(id, model_name)


def _null_result(id: str, model_name: str) -> dict[str, Any]:
    """
    Return a result dictionary with all metrics set to None.
    
    Used when the external system is unavailable or fails.
    """
    return {
        "id": id,
        "model": model_name,
        "Faithfulness": None,
        "answer_relevancy": None,
        "answer_correctness": None,
        "context_recall": None,
        "context_precision": None,
        "hallucination_rate": None,
        "context_alignment": None
    }