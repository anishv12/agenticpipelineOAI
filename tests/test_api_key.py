"""
Simple script to test if your Gemini API key is valid.
Run this before using the full pipeline to verify your API key works.
"""

import os
from dotenv import load_dotenv
from google import generativeai as genai

def test_api_key():
    # Load environment variables
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        print("[X] ERROR: No GEMINI_API_KEY found in .env file")
        return False
    
    print(f"[OK] Found API key: {api_key[:20]}...{api_key[-4:]}")
    print(f"     (Length: {len(api_key)} characters)")
    
    # Configure Gemini
    try:
        genai.configure(api_key=api_key)
        print("[OK] API key configured")
    except Exception as e:
        print(f"[X] ERROR configuring API key: {e}")
        return False
    
    # Test with a simple generation
    try:
        print("\n[...] Testing API key with a simple query...")
        model = genai.GenerativeModel("gemini-2.5-pro")
        response = model.generate_content("Say 'Hello, the API key works!'")
        
        print(f"[SUCCESS] API key is valid!")
        print(f"\nResponse from Gemini:")
        print(f"  {response.text}")
        return True
        
    except Exception as e:
        print(f"[X] ERROR: API key test failed")
        print(f"    Error type: {type(e).__name__}")
        print(f"    Error message: {str(e)}")
        
        # Provide specific guidance based on error
        if "expired" in str(e).lower() or "invalid" in str(e).lower():
            print("\nSOLUTION:")
            print("  1. Go to https://aistudio.google.com/app/apikey")
            print("  2. Create a NEW API key")
            print("  3. Copy it carefully (no extra spaces)")
            print("  4. Update your .env file")
        elif "quota" in str(e).lower() or "rate" in str(e).lower():
            print("\nSOLUTION:")
            print("  You've hit the rate limit. Wait a few minutes and try again.")
        
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Gemini API Key Test")
    print("=" * 60)
    print()
    
    success = test_api_key()
    
    print()
    print("=" * 60)
    if success:
        print("[SUCCESS] Your API key is working! You can now run the pipeline.")
    else:
        print("[FAILED] API key test failed. Please fix the issue above.")
    print("=" * 60)
