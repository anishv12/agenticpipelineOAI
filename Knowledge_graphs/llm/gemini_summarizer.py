import google.generativeai as genai
from triplet_pipeline.config import GEMINI_MODEL

genai.configure(api_key="YOUR_GEMINI_KEY")

def summarize_groups(groups, query, n=5):
    batches = []
    for i in range(0, len(groups), n):
        batch = groups[i:i+n]

        context = "\n".join(batch)
        prompt = f"""
Strict rules...
USER QUESTION:
{query}

CONTEXT:
{context}
"""

        model = genai.GenerativeModel(GEMINI_MODEL)
        resp = model.generate_content(prompt)

        batches.append(resp.text.strip())
    return batches
