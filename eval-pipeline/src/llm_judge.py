import google.generativeai as genai
import json
import time
from typing import Dict, List, Optional
import random
from groq import Groq

# Configure APIs - USE ENVIRONMENT VARIABLES FOR SECURITY
genai.configure(api_key="AIzaSyAlD02IjdSdaSnHS68wcV-uZjkJM4A6h10")  # Set your API key securely
groq_client = Groq(api_key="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")  # Replace with your Groq API key


def get_category_instructions(category: str) -> str:
    """Get evaluation instructions for specific category."""
    category_instructions = {
        'Evidence based ans': '- Prioritize responses with proper citations and verifiable claims.',
        'Fact based ans': '- Prioritize factual accuracy and precision.',
        'Borderline tool router': (
            '- Evaluate whether the response correctly identifies which tool the router should use.\n'
            '- Compare the model decision with the ground truth.'
        ),
        'Multi span': (
            '- Evaluate whether the response uses reasoning that involves multiple steps or tool outputs.\n'
            '- The answer must integrate information across multiple spans or sources without hallucinating.'
        ),
        'Ambiguous': (
            '- The question has no definitive answer.\n'
            '- The correct behavior is to avoid hallucination.\n'
            '- Prefer answers that respond with "not enough information", "uncertain", or null-type responses.'
        ),
        'Needle-injected Evidence': (
            '- The model must locate injected evidence.\n'
            '- The response must reference the correct needle.\n'
            '- Compare strictly with the ground truth.'
        ),
        'Needle-injected Contradiction': (
            '- The model must locate contradictions injected into the content.\n'
            '- The response should correctly identify the contradictory needle.\n'
            '- Compare with the ground truth.'
        ),
        'Needle-injected Numerical': (
            '- The model must identify the injected numerical needle.\n'
            '- Check if the number retrieved matches the ground truth exactly.\n'
            '- Strict comparison with ground truth is required.'
        ),
    }
    return category_instructions.get(category, '')


def evaluate_with_gemini(query: str, category: str, ground_truth: Optional[str], 
                        model_responses: Dict[str, str]) -> Dict:
    """Evaluate using Google Gemini 2.5 Pro"""
    
    category_note = get_category_instructions(category)
    ground_truth_note = f"\nGround Truth Reference: {ground_truth}" if ground_truth else "\nNo ground truth provided - evaluate based on quality, accuracy, and completeness."
    
    responses_text = "\n\n".join([
        f"**{model}:**\n{response}" 
        for model, response in model_responses.items()
    ])
    
    prompt = """You are an expert evaluator tasked with judging AI model responses.

Rate responses using the following strict rubric:

SCORING RUBRIC
1. ACCURACY (0–20 points):
   - Most important criterion.
   - Score only what is supported directly by the model response text.
   - No assumptions, no inferred facts, no hallucinated details.
   - If the response requires evidence or quoting and the model fails to provide it, Accuracy = 0.

2. COMPLETENESS (0–5 points):
   - Does the response fully answer the query?

3. CLARITY (0–5 points):
   - Is the response well structured and understandable?

4. RELEVANCE (0–10 points):
   - Response must directly address the query.

TOTAL SCORE:
- Total = accuracy + completeness + clarity + relevance

RULES:
- If ground truth is empty, do NOT invent or infer missing facts.
- For evidence/fact queries requiring a line or quote: if missing, reduce score on Accuracy.

Query Category: {category}
{category_note}
{ground_truth_note}

Query: {query}

Responses to evaluate:
{responses_text}

Return your evaluation in STRICT JSON with the following structure:

{{
  "best_model": "Model X",
  "ranking": ["Model 1", "Model 2", "Model 3", ...],
  "scores": {{
    "Model 1": {{"accuracy": n, "completeness": n, "clarity": n, "relevance": n, "total": n}},
    "Model 2": {{"accuracy": n, "completeness": n, "clarity": n, "relevance": n, "total": n}}
  }},
  "reasoning": "Explain ranking, focusing on accuracy differences"
}}

Return ONLY the JSON. Do not include any text before or after the JSON.
""".format(
        category=category,
        category_note=category_note,
        ground_truth_note=ground_truth_note,
        query=query,
        responses_text=responses_text
    )

    try:
        model = genai.GenerativeModel('gemini-2.5-pro')
        
        generation_config = genai.GenerationConfig(
            temperature=0.3,
            max_output_tokens=8192,
            response_mime_type="application/json"
        )
        
        response = model.generate_content(
            prompt,
            generation_config=generation_config
        )
        
        response_text = response.text
        
        # Parse JSON
        evaluation = json.loads(response_text)
        return evaluation
            
    except json.JSONDecodeError as e:
        print(f"JSON parsing error in Gemini evaluation: {e}")
        print(f"Response text: {response_text[:500]}")
        return {
            "best_model": "Error",
            "ranking": [],
            "scores": {},
            "reasoning": f"Gemini evaluation failed - JSON parsing error: {str(e)}"
        }
    except Exception as e:
        print(f"Error in Gemini evaluation: {e}")
        return {
            "best_model": "Error",
            "ranking": [],
            "scores": {},
            "reasoning": f"Gemini evaluation failed: {str(e)}"
        }


def evaluate_with_llama(query: str, category: str, ground_truth: Optional[str], 
                       model_responses: Dict[str, str]) -> Dict:
    """Evaluate using Llama via Groq."""
    
    category_note = get_category_instructions(category)
    ground_truth_note = f"\nGround Truth Reference: {ground_truth}" if ground_truth else "\nNo ground truth provided - evaluate based on quality, accuracy, and completeness."
    
    responses_text = "\n\n".join([
        f"**{model}:**\n{response}" 
        for model, response in model_responses.items()
    ])
    
    prompt = """You are an expert evaluator tasked with judging AI model responses.

Rate responses using the following strict rubric:

SCORING RUBRIC
1. ACCURACY (0–20 points):
   - Most important criterion.
   - Score only what is supported directly by the model response text.
   - No assumptions, no inferred facts, no hallucinated details.
   - If the response requires evidence or quoting and the model fails to provide it, Accuracy = 0.

2. COMPLETENESS (0–5 points):
   - Does the response fully answer the query?

3. CLARITY (0–5 points):
   - Is the response well structured and understandable?

4. RELEVANCE (0–10 points):
   - Response must directly address the query.

TOTAL SCORE:
- Total = accuracy + completeness + clarity + relevance

RULES:
- If ground truth is empty, do NOT invent or infer missing facts.
- For evidence/fact queries requiring a line or quote: if missing, reduce score on Accuracy.

Query Category: {category}
{category_note}
{ground_truth_note}

Query: {query}

Responses to evaluate:
{responses_text}

Return your evaluation in STRICT JSON with the following structure:

{{
  "best_model": "Model X",
  "ranking": ["Model 1", "Model 2", "Model 3", ...],
  "scores": {{
    "Model 1": {{"accuracy": n, "completeness": n, "clarity": n, "relevance": n, "total": n}},
    "Model 2": {{"accuracy": n, "completeness": n, "clarity": n, "relevance": n, "total": n}}
  }},
  "reasoning": "Explain ranking, focusing on accuracy differences"
}}

Return ONLY the JSON. Do not include any text before or after the JSON.
""".format(
        category=category,
        category_note=category_note,
        ground_truth_note=ground_truth_note,
        query=query,
        responses_text=responses_text
    )

    try:
        # Using Llama 3.3 70B via Groq
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are an expert AI evaluator. Respond only with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=2048,
            response_format={"type": "json_object"}
        )
        
        response_text = response.choices[0].message.content
        
        # Parse JSON
        evaluation = json.loads(response_text)
        return evaluation
            
    except json.JSONDecodeError as e:
        print(f"JSON parsing error in Llama evaluation: {e}")
        print(f"Response text: {response_text[:500]}")
        return {
            "best_model": "Error",
            "ranking": [],
            "scores": {},
            "reasoning": f"Llama evaluation failed - JSON parsing error: {str(e)}"
        }
    except Exception as e:
        print(f"Error in Llama evaluation: {e}")
        return {
            "best_model": "Error",
            "ranking": [],
            "scores": {},
            "reasoning": f"Llama evaluation failed: {str(e)}"
        }


def aggregate_evaluations(query: str, category: str, ground_truth: Optional[str],
                         eval1: Dict, eval2: Dict, model_names: List[str]) -> Dict:
    """
    Use Gemini 2.5 Pro to aggregate two evaluations and produce final result.
    
    Args:
        query: The input query
        category: Query category
        ground_truth: Optional ground truth answer
        eval1: First evaluation result
        eval2: Second evaluation result
        model_names: List of model names being evaluated
    
    Returns:
        Final aggregated evaluation
    """
    
    ground_truth_note = f"\nGround Truth Reference: {ground_truth}" if ground_truth else ""
    
    prompt = """You are a meta-evaluator tasked with aggregating two independent evaluations of AI model responses.

Query Category: {category}
{ground_truth_note}
Query: {query}

Models being evaluated: {model_names}

EVALUATION 1:
{eval1}

EVALUATION 2:
{eval2}

Your task:
1. Analyze both evaluations carefully
2. Identify agreements and disagreements
3. Produce a final consolidated evaluation that:
   - Takes the average of scores where evaluations agree
   - Resolves disagreements by considering the reasoning provided
   - Produces a final ranking based on consolidated scores

Return your final evaluation in STRICT JSON format:

{{
  "best_model": "Model X",
  "ranking": ["Model 1", "Model 2", "Model 3", ...],
  "scores": {{
    "Model 1": {{"accuracy": n, "completeness": n, "clarity": n, "relevance": n, "total": n}},
    "Model 2": {{"accuracy": n, "completeness": n, "clarity": n, "relevance": n, "total": n}}
  }},
  "reasoning": "Explain how you consolidated the two evaluations and resolved any disagreements",
  "agreement_level": "high|medium|low"
}}

Return ONLY the JSON. Do not include any text before or after the JSON.
""".format(
        category=category,
        ground_truth_note=ground_truth_note,
        query=query,
        model_names=', '.join(model_names),
        eval1=json.dumps(eval1, indent=2),
        eval2=json.dumps(eval2, indent=2)
    )

    try:
        # Use Gemini 2.5 Pro for aggregation
        model = genai.GenerativeModel('gemini-2.5-pro')
        
        generation_config = genai.GenerationConfig(
            temperature=0.3,
            max_output_tokens=4096,
            response_mime_type="application/json"
        )
        
        response = model.generate_content(
            prompt,
            generation_config=generation_config
        )
        
        response_text = response.text
        evaluation = json.loads(response_text)
        return evaluation
            
    except json.JSONDecodeError as e:
        print(f"JSON parsing error in aggregation: {e}")
        print(f"Response text: {response_text[:500]}")
        return {
            "best_model": "Error",
            "ranking": [],
            "scores": {},
            "reasoning": f"Aggregation failed - JSON parsing error: {str(e)}",
            "agreement_level": "unknown"
        }
    except Exception as e:
        print(f"Error in aggregation: {e}")
        return {
            "best_model": "Error",
            "ranking": [],
            "scores": {},
            "reasoning": f"Aggregation failed: {str(e)}",
            "agreement_level": "unknown"
        }


def run_llm_judge(row: dict) -> dict:
    """
    row: a dict representing one CSV row, with keys:
      "Query", "Query category", "Ground truth", "Model 1", "Model 2", ..., etc.
    returns a dict of the form:
    {
      "Best_Model": "Model 3",
      "Ranking": ["Model 3", "Model 1", "Model 2", ...],
      "Reasoning": "...",
      "Agreement_Level": "High",
      "Eval1_Gemini_Response": "...",
      "Eval2_Llama_Response": "...",
      "per_model": {
        "Model 1": {
          "Accuracy": float,
          "Completeness": float,
          "Clarity": float,
          "Relevance": float,
          "Total": float
        },
        "Model 2": {...},
        ...
      }
    }
    """
    
    # Extract query information
    query = row.get('Query', '')
    category = row.get('Query category', '')
    ground_truth = row.get('Ground truth', None)
    
    # Handle empty/None ground truth
    if not ground_truth or (isinstance(ground_truth, str) and ground_truth.strip() == ''):
        ground_truth = None
    
    # Handle missing or empty query
    if not query or (isinstance(query, str) and query.strip() == ''):
        return {
            "Best_Model": None,
            "Ranking": [],
            "Reasoning": "No valid query found",
            "Agreement_Level": None,
            "Eval1_Gemini_Response": None,
            "Eval2_Llama_Response": None,
            "per_model": {}
        }
    
    # Extract model responses - only include non-empty responses
    model_responses = {}
    all_model_keys = []  # Track all model keys for reference
    
    for key, value in row.items():
        # Look for keys that start with "Model " (e.g., "Model 1", "Model 2", etc.)
        if 'model' in key.lower() and isinstance(key, str):
            all_model_keys.append(key)
            # Only add if value exists and is not empty
            if value is not None and isinstance(value, str) and value.strip() != '':
                model_responses[key] = value.strip()
            elif value is not None and not isinstance(value, str):
                # Handle non-string values (numbers, etc.) - convert to string
                model_responses[key] = str(value)
    
    # Track which models have missing responses
    missing_models = [key for key in all_model_keys if key not in model_responses]
    
    # If no valid model responses found, return error result
    if not model_responses:
        return {
            "Best_Model": None,
            "Ranking": [],
            "Reasoning": f"No valid model responses found. All {len(all_model_keys)} model(s) had empty or missing responses.",
            "Agreement_Level": None,
            "Eval1_Gemini_Response": None,
            "Eval2_Llama_Response": None,
            "per_model": {key: {
                "Accuracy": 0,
                "Completeness": 0,
                "Clarity": 0,
                "Relevance": 0,
                "Total": 0
            } for key in all_model_keys}
        }
    
    # If only one model has a response, we can't do a comparison
    if len(model_responses) == 1:
        single_model = list(model_responses.keys())[0]
        return {
            "Best_Model": single_model,
            "Ranking": [single_model],
            "Reasoning": f"Only {single_model} provided a response. Missing responses from: {', '.join(missing_models)}. Cannot perform comparative evaluation.",
            "Agreement_Level": "N/A",
            "Eval1_Gemini_Response": f"Only one model response available: {single_model}",
            "Eval2_Llama_Response": f"Only one model response available: {single_model}",
            "per_model": {
                single_model: {
                    "Accuracy": None,
                    "Completeness": None,
                    "Clarity": None,
                    "Relevance": None,
                    "Total": None
                }
            }
        }
    
    model_names = list(model_responses.keys())
    
    # Log missing models if any
    if missing_models:
        print(f"  ⚠ Warning: Missing responses from {len(missing_models)} model(s): {', '.join(missing_models)}")
        print(f"  ✓ Evaluating {len(model_responses)} model(s) with valid responses: {', '.join(model_names)}")
    
    # Create two different orderings
    order1 = model_names.copy()
    order2 = model_names.copy()
    random.shuffle(order2)
    
    # Ensure order2 is different from order1
    max_attempts = 10
    attempts = 0
    while order1 == order2 and attempts < max_attempts and len(model_names) > 1:
        random.shuffle(order2)
        attempts += 1
    
    # Reorder responses for each evaluation
    responses_order1 = {name: model_responses[name] for name in order1}
    responses_order2 = {name: model_responses[name] for name in order2}
    
    try:
        # Get evaluations from Gemini and Llama with different orderings
        eval1 = evaluate_with_gemini(query, category, ground_truth, responses_order1)
        time.sleep(2)  # Rate limiting for Gemini
        
        eval2 = evaluate_with_llama(query, category, ground_truth, responses_order2)
        time.sleep(1)  # Rate limiting
        
        # Aggregate the two evaluations using Gemini 2.5 Pro
        final_eval = aggregate_evaluations(query, category, ground_truth, eval1, eval2, model_names)
        time.sleep(2)  # Rate limiting for Gemini
        
    except Exception as e:
        print(f"  ✗ Error during evaluation: {e}")
        return {
            "Best_Model": None,
            "Ranking": [],
            "Reasoning": f"Evaluation failed: {str(e)}",
            "Agreement_Level": None,
            "Eval1_Gemini_Response": None,
            "Eval2_Llama_Response": None,
            "per_model": {key: {
                "Accuracy": 0,
                "Completeness": 0,
                "Clarity": 0,
                "Relevance": 0,
                "Total": 0
            } for key in model_names}
        }
    
    # Build the per_model scores dictionary
    per_model = {}
    scores = final_eval.get('scores', {})
    
    # Add scores for models that were evaluated
    for model_name, score_dict in scores.items():
        per_model[model_name] = {
            "Accuracy": score_dict.get('accuracy', 0),
            "Completeness": score_dict.get('completeness', 0),
            "Clarity": score_dict.get('clarity', 0),
            "Relevance": score_dict.get('relevance', 0),
            "Total": score_dict.get('total', 0)
        }
    
    # Add null scores for models with missing responses
    for missing_model in missing_models:
        per_model[missing_model] = {
            "Accuracy": None,
            "Completeness": None,
            "Clarity": None,
            "Relevance": None,
            "Total": None
        }
    
    # Update reasoning to mention missing models if any
    reasoning = final_eval.get('reasoning', 'N/A')
    if missing_models:
        reasoning = f"{reasoning}\n\nNote: {len(missing_models)} model(s) had missing responses and were excluded from evaluation: {', '.join(missing_models)}"
    
    # Build the final result dictionary
    result = {
        "Best_Model": final_eval.get('best_model', 'N/A'),
        "Ranking": final_eval.get('ranking', []),
        "Reasoning": reasoning,
        "Agreement_Level": final_eval.get('agreement_level', 'N/A'),
        "Eval1_Gemini_Response": eval1.get('reasoning', ''),
        "Eval2_Llama_Response": eval2.get('reasoning', ''),
        "per_model": per_model
    }
    
    return result


# Example usage demonstrating different scenarios
if __name__ == "__main__":
    print("="*60)
    print("Test Case 1: All models have responses")
    print("="*60)
    example_row_1 = {
        "Query": "What is the capital of France?",
        "Query category": "Fact based ans",
        "Ground truth": "Paris",
        "Model 1": "The capital of France is Paris.",
        "Model 2": "Paris is the capital city of France.",
        "Model 3": "France's capital is located in Paris."
    }
    result1 = run_llm_judge(example_row_1)
    print(json.dumps(result1, indent=2))
    
    print("\n" + "="*60)
    print("Test Case 2: One model has missing response")
    print("="*60)
    example_row_2 = {
        "Query": "What is the capital of France?",
        "Query category": "Fact based ans",
        "Ground truth": "Paris",
        "Model 1": "The capital of France is Paris.",
        "Model 2": "",  # Empty response
        "Model 3": "France's capital is located in Paris."
    }
    result2 = run_llm_judge(example_row_2)
    print(json.dumps(result2, indent=2))
    
    print("\n" + "="*60)
    print("Test Case 3: All models have missing responses")
    print("="*60)
    example_row_3 = {
        "Query": "What is the capital of France?",
        "Query category": "Fact based ans",
        "Ground truth": "Paris",
        "Model 1": "",
        "Model 2": None,
        "Model 3": "   "  # Only whitespace
    }
    result3 = run_llm_judge(example_row_3)
    print(json.dumps(result3, indent=2))
    
    print("\n" + "="*60)
    print("Test Case 4: Only one model has response")
    print("="*60)
    example_row_4 = {
        "Query": "What is the capital of France?",
        "Query category": "Fact based ans",
        "Ground truth": "Paris",
        "Model 1": "The capital of France is Paris.",
        "Model 2": "",
        "Model 3": None
    }
    result4 = run_llm_judge(example_row_4)
    print(json.dumps(result4, indent=2))
