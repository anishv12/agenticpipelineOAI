"""
Test script to verify the pipeline returns structured output with answer and evidence.
Sets the API key before importing to ensure it's loaded correctly.
"""

import os
from dotenv import load_dotenv

# Load API key from .env file
load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY not found in .env file")

from src.pipeline import AgenticPipeline, GeminiClient
from src.tools.evidence import EvidenceTool
from pathlib import Path
import json

def main():
    print("=" * 70)
    print("Testing Pipeline with Structured Output (Answer + Evidence)")
    print("=" * 70)
    print()
    
    # Initialize the pipeline with evidence tool
    data_path = Path("data/evidence/proprocessed_20kdata.json")
    
    tools = {
        "evidence": EvidenceTool(data_path)
    }
    
    pipeline = AgenticPipeline(tools=tools)
    
    print("Pipeline initialized successfully!")
    print()
    
    # Test query
    test_query = "What are common customer complaints about billing?"
    print(f"Query: {test_query}")
    print()
    print("Running pipeline...")
    print()
    
    result = pipeline.run(test_query, max_rounds=1)
    
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print()
    
    # Check if we have the structured output
    if "answer" in result:
        print("[OK] Answer field found")
        print(f"\nAnswer:\n{result['answer']}")
        print()
    else:
        print("[ERROR] Answer field NOT found")
    
    if "evidence" in result:
        print(f"[OK] Evidence field found ({len(result['evidence'])} items)")
        print("\nEvidence:")
        for i, ev in enumerate(result['evidence'], 1):
            print(f"\n  Evidence {i}:")
            print(f"    Speaker: {ev.get('speaker', 'N/A')}")
            text = ev.get('text', 'N/A')
            if len(text) > 100:
                text = text[:100] + "..."
            print(f"    Text: {text}")
    else:
        print("[ERROR] Evidence field NOT found")
    
    print()
    print("=" * 70)
    print("Test completed!")
    print("=" * 70)

if __name__ == "__main__":
    main()
