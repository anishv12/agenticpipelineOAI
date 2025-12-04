"""
Client wrapper for calling the existing LLM-as-Judge module.

This module does NOT implement the judge logic itself - it only provides
a clean interface to the existing src.llm_judge module.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def run_llm_judge_client(row: dict[str, Any]) -> dict[str, Any]:
    """
    Call the existing LLM-as-Judge module to evaluate model responses comparatively.
    
    This is a thin wrapper that imports and calls the actual run_llm_judge function
    from src.llm_judge (which must already exist and be implemented separately).
    
    Args:
        row: Raw CSV row dictionary with keys such as:
            - "id": test case identifier
            - "Query1": optional first query part
            - "Query": main query text
            - "Query category": optional category
            - "Ground truth": optional ground truth answer
            - "Model 1", "Model 2", ...: model outputs
            
    Returns:
        Dictionary with EXACT keys:
        {
            "Best_Model": str,              # Name of best performing model
            "Ranking": list[str],           # Ordered list of model names
            "Reasoning": str,               # Judge's reasoning
            "Agreement_Level": str,         # e.g., "High", "Medium", "Low"
            "Eval1_Gemini_Response": str,   # Raw response from first evaluator
            "Eval2_Llama_Response": str,    # Raw response from second evaluator
            "per_model": {
                "<model_name>": {
                    "Accuracy": float,
                    "Completeness": float,
                    "Clarity": float,
                    "Relevance": float,
                    "Total": float
                },
                ...
            }
        }
        
    Raises:
        ImportError: If src.llm_judge module doesn't exist
        AttributeError: If run_llm_judge function not found in module
    """
    
    try:
        # Import the existing LLM judge module
        from src.llm_judge import run_llm_judge
        
        # Call the judge and return its result
        result = run_llm_judge(row)
        
        logger.info(f"LLM judge completed for id={row.get('id')}, best={result.get('Best_Model')}")
        
        return result
        
    except ImportError as e:
        logger.error(
            f"Failed to import src.llm_judge module: {e}. "
            f"Ensure src/llm_judge.py exists and implements run_llm_judge(row) -> dict"
        )
        # Return a null result to allow pipeline to continue
        return _null_judge_result()
        
    except AttributeError as e:
        logger.error(
            f"src.llm_judge module exists but run_llm_judge function not found: {e}"
        )
        return _null_judge_result()
        
    except Exception as e:
        logger.error(f"LLM judge call failed for id={row.get('id')}: {e}")
        return _null_judge_result()


def _null_judge_result() -> dict[str, Any]:
    """
    Return a null judge result when the judge system is unavailable.
    
    Returns dictionary matching expected output structure with empty/null values.
    """
    return {
        "Best_Model": None,
        "Ranking": [],
        "Reasoning": "",
        "Agreement_Level": "Unknown",
        "Eval1_Gemini_Response": "",
        "Eval2_Llama_Response": "",
        "per_model": {}
    }
