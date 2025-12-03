from __future__ import annotations

import os
from typing import Dict, List, Optional

from dotenv import load_dotenv
from google import generativeai as genai


class GeminiClient:
    """Lightweight wrapper around Gemini Pro 2.5 with graceful fallback."""

    def __init__(self, model_name: str = "gemini-2.5-pro") -> None:
        load_dotenv()
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.model_name = model_name
        self.client = None
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.client = genai.GenerativeModel(model_name)
        else:
            print(f"Warning: GEMINI_API_KEY not found. GeminiClient will return stubs.")

    def generate(self, prompt: str) -> str:
        if not self.client:
            return f"[Gemini stub response]\n{prompt}"
        try:
            response = self.client.generate_content(prompt)
            return response.text or ""
        except Exception as e:
            return f"[Gemini Error: {e}]"

    def choose_tools(self, query: str, tool_descriptions: Dict[str, str]) -> List[str]:
        """Ask Gemini which tools to invoke for the current query."""
        if not tool_descriptions:
            return []
        catalog = "\n".join(f"- {name}: {desc}" for name, desc in tool_descriptions.items())
        prompt = (
            "System: You decide which tools to call for the user query. "
            "Respond with a comma-separated list of tool names and nothing else.\n"
            f"Available tools:\n{catalog}\n\n"
            f"User query: {query}\n"
            "Answer:"
        )
        raw = self.generate(prompt)
        selections: List[str] = []
        for token in raw.replace("\n", ",").split(","):
            cleaned = token.strip().lower().strip("-• ")
            if cleaned and cleaned in tool_descriptions:
                selections.append(cleaned)
        return selections
