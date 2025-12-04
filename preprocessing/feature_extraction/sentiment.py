"""
Sentiment Analysis Feature Extraction

This module extracts sentiment-based features from conversation transcripts.
It analyzes customer and agent sentiment, talk ratios, and conversation dynamics.

Features extracted:
- Last customer sentiment direction
- Customer/Agent talk ratio
- Average talk lengths
- Average sentiment scores
"""

import json
from typing import Dict, List, Optional, Any


def calculate_sentiment_direction(sentiment_score: float) -> int:
    """
    Convert sentiment score to direction.
    
    Args:
        sentiment_score: Sentiment score (typically -1 to 1)
        
    Returns:
        1 for positive, -1 for negative, 0 for neutral
    """
    if sentiment_score > 0:
        return 1
    elif sentiment_score < 0:
        return -1
    else:
        return 0


def calculate_talk_ratio(customer_word_count: int, agent_word_count: int) -> Optional[float]:
    """
    Calculate customer to agent talk ratio.
    
    Args:
        customer_word_count: Total words spoken by customer
        agent_word_count: Total words spoken by agent
        
    Returns:
        Ratio of customer words to agent words, or None if agent_word_count is 0
    """
    if agent_word_count > 0:
        return customer_word_count / agent_word_count
    return None


def extract_conversation_features(transcript: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract sentiment and conversation features from a single transcript.
    
    Args:
        transcript: Transcript dictionary with 'conversation' key
        
    Returns:
        Dictionary with extracted features
    """
    conversation = transcript.get("conversation", [])
    
    # Separate speaker lines
    cust_lines = [t for t in conversation if t.get("speaker", "").lower() == "customer"]
    agent_lines = [t for t in conversation if t.get("speaker", "").lower() == "agent"]
    
    # -------------------------------------------------
    # 1. Last customer sentiment direction
    # -------------------------------------------------
    if len(cust_lines) > 0:
        last_sent = cust_lines[-1].get("sentiment_score", 0)
        direction = calculate_sentiment_direction(last_sent)
    else:
        direction = 0
    
    # -------------------------------------------------
    # 2. Talking ratio (word-based)
    # -------------------------------------------------
    cust_word_count = sum(len(t.get("text", "").split()) for t in cust_lines)
    agent_word_count = sum(len(t.get("text", "").split()) for t in agent_lines)
    
    talk_ratio = calculate_talk_ratio(cust_word_count, agent_word_count)
    
    # -------------------------------------------------
    # 3. Average talk lengths
    # -------------------------------------------------
    avg_agent_len = (
        agent_word_count / len(agent_lines) if len(agent_lines) > 0 else None
    )
    avg_customer_len = (
        cust_word_count / len(cust_lines) if len(cust_lines) > 0 else None
    )
    
    # -------------------------------------------------
    # 4. Average sentiment
    # -------------------------------------------------
    avg_cust_sent = (
        sum(t.get("sentiment_score", 0) for t in cust_lines) / len(cust_lines)
        if len(cust_lines) > 0
        else None
    )
    
    avg_agent_sent = (
        sum(t.get("sentiment_score", 0) for t in agent_lines) / len(agent_lines)
        if len(agent_lines) > 0
        else None
    )
    
    # Return features dictionary
    return {
        "last_customer_sentiment_direction": direction,
        "customer_agent_talk_ratio": talk_ratio,
        "avg_agent_talk_length": avg_agent_len,
        "avg_customer_talk_length": avg_customer_len,
        "avg_customer_sentiment": avg_cust_sent,
        "avg_agent_sentiment": avg_agent_sent
    }


def add_conversation_features(input_path: str, output_path: str) -> None:
    """
    Process transcripts and add conversation features.
    
    Args:
        input_path: Path to input JSON file with transcripts
        output_path: Path to save output JSON with added features
    """
    # Load transcripts
    with open(input_path, "r") as f:
        transcripts = json.load(f)
    
    updated = []
    
    for transcript in transcripts:
        # Extract features
        features = extract_conversation_features(transcript)
        
        # Add features to transcript
        transcript.update(features)
        
        updated.append(transcript)
    
    # Save output JSON
    with open(output_path, "w") as f:
        json.dump(updated, f, indent=2)
    
    print(f"Saved updated JSON to {output_path}")
    print(f"Processed {len(updated)} transcripts")


def process_batch(transcripts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Process a batch of transcripts and add features.
    
    Args:
        transcripts: List of transcript dictionaries
        
    Returns:
        List of transcripts with added features
    """
    updated = []
    
    for transcript in transcripts:
        features = extract_conversation_features(transcript)
        transcript.update(features)
        updated.append(transcript)
    
    return updated


# CLI interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Extract sentiment and conversation features from transcripts"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input JSON file path"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON file path"
    )
    
    args = parser.parse_args()
    
    add_conversation_features(args.input, args.output)
