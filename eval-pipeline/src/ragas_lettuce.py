"""
RAGAS+LettuceDetect Implementation with API Cycling

Requirements:
- GROQ_API_KEY_1 and GROQ_API_KEY_2 environment variables
- pip install ragas datasets langchain-groq langchain-community sentence-transformers lettucedetect
"""

import os
import logging
import math
import warnings
from typing import Optional, List, Dict, Any
from groq import Groq, RateLimitError, APIError
from lettucedetect.models.inference import HallucinationDetector
from langchain.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# IMPORTS & SETUP
# ---------------------------------------------------------

try:
    from ragas import evaluate
    from ragas.metrics import (
        context_recall,
        context_precision,
        faithfulness,
        answer_relevancy,
        answer_correctness,
    )
    from datasets import Dataset
    from langchain_community.embeddings import HuggingFaceEmbeddings
    RAGAS_AVAILABLE = True
except ImportError as e:
    RAGAS_AVAILABLE = False
    logger.warning(f"Ragas dependencies not available: {e}")

# ---------------------------------------------------------
# GLOBAL MODELS
# ---------------------------------------------------------

_RAGAS_LLM = None
_RAGAS_EMBEDDINGS = None
_LETTUCE_MODEL = None
_CALL_COUNTER = 0

# ---------------------------------------------------------
# GROQ API CYCLING
# ---------------------------------------------------------

def call_kimi_with_fallback(
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    stop: Optional[List[str]] = None,
    max_retries_per_combo: int = 1,
):
    """
    Cycle through models and keys: model1_key1, model1_key2, model2_key1, model2_key2
    """
    global _CALL_COUNTER
    
    key1 = os.getenv("GROQ_API_KEY_1")
    key2 = os.getenv("GROQ_API_KEY_2")
    
    models = [
        "moonshotai/kimi-k2-instruct-0905",
        "moonshotai/kimi-k2-instruct",
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile"
    ]
    
    keys = [key1, key2]
    
    combos = []
    for model in models:
        for key in keys:
            if key:
                combos.append((key, model))
    
    if not combos:
        raise RuntimeError("No valid Groq API keys configured.")
    
    start_index = _CALL_COUNTER % len(combos)
    _CALL_COUNTER += 1
    
    last_err: Optional[Exception] = None
    
    for i in range(len(combos)):
        idx = (start_index + i) % len(combos)
        api_key, model_name = combos[idx]
        
        client = Groq(api_key=api_key)
        
        for _ in range(max_retries_per_combo):
            try:
                return client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    stop=stop,
                )
            except RateLimitError as e:
                last_err = e
                break
            except APIError as e:
                last_err = e
                status = getattr(e, "status", None)
                if status and status >= 500:
                    break
                raise
    
    if last_err:
        raise last_err
    raise RuntimeError("All API attempts failed.")

# ---------------------------------------------------------
# GROQ CHAT MODEL
# ---------------------------------------------------------

class GroqChatModel(BaseChatModel):
    """Groq-backed chat model with API cycling support."""
    
    model_name: str
    temperature: float
    client: Any

    def __init__(self, model_name: str, temperature: float = 0.01, **kwargs: Any):
        # Validate at least one key exists
        if not os.getenv("GROQ_API_KEY_1") and not os.getenv("GROQ_API_KEY_2"):
            raise ValueError("Neither GROQ_API_KEY_1 nor GROQ_API_KEY_2 set")
        
        # Use dummy client since we'll call via cycling function
        client = Groq(api_key=os.getenv("GROQ_API_KEY_1") or os.getenv("GROQ_API_KEY_2"))
        
        super().__init__(
            model_name=model_name,
            temperature=temperature,
            client=client,
            **kwargs,
        )

    @property
    def _llm_type(self) -> str:
        return "groq-cycling"

    def _convert_messages(self, messages: List[BaseMessage]) -> List[Dict[str, str]]:
        """Convert LangChain messages to OpenAI-style messages."""
        converted = []
        for m in messages:
            if isinstance(m, HumanMessage):
                role = "user"
            elif isinstance(m, AIMessage):
                role = "assistant"
            elif isinstance(m, SystemMessage):
                role = "system"
            else:
                role = "user"
            converted.append({"role": role, "content": m.content})
        return converted

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Call Groq with API cycling."""
        payload_messages = self._convert_messages(messages)
        
        resp = call_kimi_with_fallback(
            messages=payload_messages,
            temperature=self.temperature,
            stop=stop,
        )
        
        text = resp.choices[0].message.content or ""
        ai_msg = AIMessage(content=text)
        gen = ChatGeneration(message=ai_msg)
        return ChatResult(generations=[gen])

# ---------------------------------------------------------
# MODEL INITIALIZATION
# ---------------------------------------------------------

def _get_ragas_models():
    """Initialize Groq LLM + embeddings for Ragas."""
    global _RAGAS_LLM, _RAGAS_EMBEDDINGS

    if not RAGAS_AVAILABLE:
        return None, None

    if _RAGAS_LLM is None:
        try:
            logger.info("Initializing Groq LLM + HuggingFace embeddings for Ragas...")
            
            _RAGAS_LLM = GroqChatModel(
                model_name="llama-3.3-70b-versatile",
                temperature=0,
            )
            
            _RAGAS_EMBEDDINGS = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-mpnet-base-v2"
            )
        except Exception as e:
            logger.error(f"Failed to init models for Ragas: {e}")
            _RAGAS_LLM, _RAGAS_EMBEDDINGS = None, None

    return _RAGAS_LLM, _RAGAS_EMBEDDINGS

def _get_lettuce_model():
    """Initialize HallucinationDetector for LettuceDetect."""
    global _LETTUCE_MODEL
    
    if _LETTUCE_MODEL is None:
        try:
            logger.info("Loading HallucinationDetector for LettuceDetect...")
            _LETTUCE_MODEL = HallucinationDetector(
                method="transformer",
                model_path="KRLabsOrg/lettucedect-base-modernbert-en-v1",
            )
        except Exception as e:
            logger.error(f"Failed to load HallucinationDetector: {e}")
            
    return _LETTUCE_MODEL

# ---------------------------------------------------------
# EVALUATION FUNCTIONS
# ---------------------------------------------------------

def evaluate_model_sample(
    query: str,
    answer_text: str,
    context_list: List[str],
    enable_ragas: bool = True,
    enable_lettuce: bool = True,
    ground_truth: Optional[str] = None
) -> Dict[str, Any]:
    """Evaluate a single model sample."""
    result = {"ragas": None, "lettuce": None}

    if enable_ragas:
        result["ragas"] = _run_ragas(query, answer_text, context_list, ground_truth)

    if enable_lettuce:
        result["lettuce"] = _run_lettuce(query, answer_text, context_list)

    return result

def _run_ragas(
    query: str,
    answer_text: str,
    context_list: List[str],
    ground_truth: Optional[str] = None
) -> Dict[str, float]:
    """Run Ragas metrics."""
    llm, embeddings = _get_ragas_models()

    # Validate inputs
    if not query or not isinstance(query, str) or not query.strip():
        return None
    if not answer_text or not isinstance(answer_text, str) or not answer_text.strip():
        return None

    query = query.strip()
    answer_text = answer_text.strip()

    if not llm or not embeddings:
        logger.warning("Skipping Ragas: Models not initialized")
        return None

    try:
        print("API call count = ",_CALL_COUNTER)
        data = {
            "question": [query],
            "answer": [answer_text],
            "contexts": [context_list if context_list else [""]]
        }
        
        if ground_truth:
            data["ground_truth"] = [ground_truth]
            data["reference"] = [ground_truth]

        dataset = Dataset.from_dict(data)

        metrics = [faithfulness, answer_relevancy]
        if ground_truth:
            metrics.extend([context_recall, context_precision, answer_correctness])

        results = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings
        )
        
        scores = {}
        expected_metrics = [
            "faithfulness",
            "answer_relevancy",
            "context_recall",
            "context_precision",
            "answer_correctness"
        ]

        for metric in expected_metrics:
            try:
                val = results[metric]
                scores[metric] = 0.0 if (isinstance(val, float) and math.isnan(val)) else val
            except KeyError:
                scores[metric] = 0.0
            except Exception as e:
                logger.warning(f"Could not retrieve {metric}: {e}")
                scores[metric] = 0.0
        
        scores["RAGAS_evaluation_model"] = str(llm)

        return scores

    except Exception as e:
        logger.error(f"Error running Ragas: {e}")
        return None

def _run_lettuce(
    query: str,
    answer_text: str,
    context_list: List[str]
) -> Dict[str, float]:
    """Run LettuceDetect hallucination check."""
    model = _get_lettuce_model()
    if not model:
        return None

    try:
        combined_context = " ".join(ctx for ctx in context_list if ctx.strip())
        if not combined_context:
            return {"hallucination_rate": 0.5, "context_alignment": 0.0}
        
        predictions = model.predict(
            context=combined_context,
            question=query,
            answer=answer_text,
            output_format="spans"
        )

        answer_length = len(answer_text)
        hallucination_rate = 0.0
        
        for pred in predictions:
            span_length = pred['end'] - pred['start']
            hallucination_rate += (span_length / answer_length) * pred['confidence']
        
        context_alignment = 1 - hallucination_rate

        return {
            "hallucination_rate": round(hallucination_rate, 4),
            "context_alignment": round(context_alignment, 4)
        }

    except Exception as e:
        logger.error(f"Error running LettuceDetect: {e}")
        return None