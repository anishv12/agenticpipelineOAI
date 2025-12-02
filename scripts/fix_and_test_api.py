"""
Script to remove the old GEMINI_API_KEY system environment variable
and test the new API key from the .env file.
"""

import os
import subprocess
import sys

def remove_system_env_var():
    """Remove GEMINI_API_KEY from user environment variables."""
    print("=" * 60)
    print("Removing old GEMINI_API_KEY from system environment...")
    print("=" * 60)
    
    try:
        # Remove from user environment variables (requires admin for system-level)
        result = subprocess.run(
            ['setx', 'GEMINI_API_KEY', '""'],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("[OK] Environment variable cleared")
            print("\nIMPORTANT: You need to restart your terminal for this to take effect.")
            print("However, we'll test with the .env file directly in this script.\n")
        else:
            print(f"[WARNING] Could not clear environment variable: {result.stderr}")
            print("This is okay - we'll use the .env file directly.\n")
    except Exception as e:
        print(f"[WARNING] Could not clear environment variable: {e}")
        print("This is okay - we'll use the .env file directly.\n")

def test_with_dotenv():
    """Test API key by explicitly loading from .env file."""
    print("=" * 60)
    print("Testing API key from .env file...")
    print("=" * 60)
    print()
    
    # Clear any existing environment variable in this process
    if 'GEMINI_API_KEY' in os.environ:
        del os.environ['GEMINI_API_KEY']
    
    # Load from .env file
    from dotenv import load_dotenv
    load_dotenv(override=True)  # Force override of any existing env vars
    
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        print("[X] ERROR: No GEMINI_API_KEY found in .env file")
        return False
    
    print(f"[OK] Found API key from .env: {api_key[:20]}...{api_key[-4:]}")
    print(f"     (Length: {len(api_key)} characters)")
    
    # Test with Gemini
    try:
        from google import generativeai as genai
        
        genai.configure(api_key=api_key)
        print("[OK] API key configured")
        
        print("\n[...] Testing API key with a simple query...")
        model = genai.GenerativeModel("gemini-2.5-pro")
        response = model.generate_content("Say 'Hello, the API key works!'")
        
        print("[SUCCESS] API key is valid!")
        print(f"\nResponse from Gemini:")
        print(f"  {response.text}")
        return True
        
    except Exception as e:
        print(f"[X] ERROR: API key test failed")
        print(f"    Error type: {type(e).__name__}")
        print(f"    Error message: {str(e)}")
        
        if "expired" in str(e).lower() or "invalid" in str(e).lower():
            print("\nThe API key in your .env file is expired or invalid.")
            print("Please update it with a fresh key from:")
            print("  https://aistudio.google.com/app/apikey")
        
        return False

if __name__ == "__main__":
    # Step 1: Try to remove old environment variable
    remove_system_env_var()
    
    # Step 2: Test with .env file
    success = test_with_dotenv()
    
    print()
    print("=" * 60)
    if success:
        print("[SUCCESS] Your API key works! You can now run:")
        print("  py interactive_session.py")
    else:
        print("[FAILED] API key test failed.")
        print("Please update your .env file with a valid API key.")
    print("=" * 60)
