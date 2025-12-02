"""
Quick API Key Test Script
Tests if the new Gemini API key is working correctly
"""
import os
from dotenv import load_dotenv
from google import generativeai as genai

# Force reload .env
if 'GEMINI_API_KEY' in os.environ:
    del os.environ['GEMINI_API_KEY']
load_dotenv(override=True)

def test_api_key():
    """Test if the API key works with a simple query"""
    api_key = os.getenv("GEMINI_API_KEY")
    
    print("=" * 60)
    print("API KEY TEST")
    print("=" * 60)
    
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not found in environment")
        return False
    
    print(f"[OK] API Key loaded: {api_key[:20]}...")
    
    try:
        # Configure Gemini
        genai.configure(api_key=api_key)
        print("[OK] Gemini configured successfully")
        
        # Test with a simple query
        model = genai.GenerativeModel("gemini-2.5-flash")
        print("[OK] Model initialized: gemini-2.5-flash")
        
        print("\nSending test query...")
        response = model.generate_content("Say 'API key is working!' if you can read this.")
        
        print("\n" + "=" * 60)
        print("RESPONSE:")
        print("=" * 60)
        print(response.text)
        print("=" * 60)
        
        print("\n[SUCCESS] API key is working correctly!")
        return True
        
    except Exception as e:
        print(f"\n[ERROR] {str(e)}")
        return False

if __name__ == "__main__":
    test_api_key()

