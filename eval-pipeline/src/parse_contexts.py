"""
Parse model output cells to extract answer text and context list.
Supports delimiter-based parsing and optional groq API fallback.
"""

import re
import os
import json
import logging
import pandas as pd
from typing import Any
from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)

# Context delimiter constant
CONTEXT_DELIMITER = "---CONTEXT---"


def parse_with_groq(raw_text: str, api_key: str | None = None) -> dict[str, Any]:
    """
    Fallback parser using Groq API to extract answer and contexts from raw text.

    Args:
        raw_text: The raw model output text
        api_key: Groq API key (or None to read from environment)

    Returns:
        Dictionary with:
            - 'answer_text' (str)
            - 'context_list' (list[str])
    """

    try:
        if api_key is None:
            api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not provided")

        llm = ChatGroq(
            model_name="moonshotai/kimi-k2-instruct",
            temperature=0,
            groq_api_key=api_key,
        )

        prompt = f"""
        You are a strict JSON formatter.

        Extract:
        1. The final answer.
        2. The supporting context passages.

        Rules:
        - Return ONLY valid JSON.
        - No markdown.
        - No explanations.

        JSON format:
        {{
        "answer": "string",
        "contexts": ["string", "string"]
        }}

        TEXT:
        {raw_text}
        """

        response = llm.invoke(prompt)
        content = response.content.strip()

        parsed = json.loads(content)

        return {
            "answer_text": parsed.get("answer", "").strip(),
            "context_list": parsed.get("contexts", []) or [],
        }

    except json.JSONDecodeError:
        logger.error("Groq returned invalid JSON. Falling back to raw text.")
    except Exception as e:
        logger.error(f"Groq parsing failed: {e}")

    # ✅ Safe fallback
    return {
        "answer_text": raw_text.strip() if raw_text else "",
        "context_list": []
    }

def parse_model_cell(raw_text: str, groq_fallback: bool = False) -> dict[str, Any]:
    """
    Parse a model output cell to extract answer and context list.
    
    Expected format:
        [ANSWER]
        ...answer text...
        ---CONTEXT---
        context line 1
        context line 2
        ...
    
    Args:
        raw_text: Raw model output string
        groq_fallback: If True and parsing fails, use groq API fallback
        
    Returns:
        Dictionary with keys:
            - 'answer_text': str, the extracted answer
            - 'context_list': list[str], list of context strings
    """
    if not raw_text or not isinstance(raw_text, str):
        return {"answer_text": "", "context_list": []}
    
    # Try delimiter-based parsing
    if CONTEXT_DELIMITER in raw_text:
        try:
            parts = raw_text.split(CONTEXT_DELIMITER, 1)
            
            # Extract answer (everything before delimiter)
            answer_text = parts[0].strip()
            # Remove optional [ANSWER] marker
            answer_text = re.sub(r'^\[ANSWER\]\s*', '', answer_text, flags=re.IGNORECASE)
            
            # Extract contexts (everything after delimiter)
            context_raw = parts[1].strip() if len(parts) > 1 else ""
            context_list = [
                line.strip() 
                for line in context_raw.split('\n') 
                if line.strip()
            ]
            
            
            return {
                "answer_text": answer_text,
                "context_list": context_list
            }
            
        except Exception as e:
            logger.warning(f"Delimiter parsing failed: {e}")
            if groq_fallback:
                logger.info("Attempting groq fallback parsing")
                return parse_with_groq(raw_text)
    
    # No delimiter found
    if groq_fallback:
        logger.debug("No context delimiter found, attempting groq fallback")
        return parse_with_groq(raw_text)
    else:
        logger.debug("No context delimiter found, treating entire text as answer")
        return {
            "answer_text": raw_text.strip(),
            "context_list": []
        }


def split_all_models(row: dict[str, Any], model_prefix: str = "Model") -> dict[str, dict[str, Any]]:
    """
    Parse all model output columns in a row.
    
    Automatically detects columns containing the model_prefix substring (case-insensitive).
    
    Args:
        row: Dictionary representing a CSV row
        model_prefix: Substring to identify model columns (e.g., "Model")
        
    Returns:
        Dictionary mapping model column names to parsed outputs:
        {
            "Model 1": {"answer_text": "...", "context_list": [...]},
            "Model 2": {"answer_text": "...", "context_list": [...]},
            ...
        }
    """
    results = {}
    
    # Find all columns containing the model prefix (case-insensitive)
    model_cols = [
        col for col in row.keys() 
        if isinstance(col, str) and model_prefix.lower() in col.lower()
    ]
    #print("cols:",row.keys())
    #print("model_prefix =", repr(model_prefix))
    #print("model cols:",model_cols)
    
    if not model_cols:
        logger.warning(f"No model columns found with prefix '{model_prefix}'")
    
    # Parse each model column
    for col in model_cols:
        raw_text = row.get(col, "")
        if pd.isna(raw_text):
            raw_text = ""
        
        # Note: groq_fallback flag should come from config, but here we default to False
        # The caller should pass groq_fallback status if needed

        parsed = parse_model_cell(str(raw_text), groq_fallback=True)
        results[col] = parsed
    
    logger.debug(f"Parsed {len(results)} model columns")
    return results