from groq import Groq
from triplet_pipeline.config import GROQ_API_KEY, GROQ_MODEL

def call_groq(context_text, query):
    client = Groq(api_key=GROQ_API_KEY)

    system_msg = (
        "You are an expert customer-service analyst. Only use the provided context."
    )

    user_msg = f"""
User Question: {query}
Consolidated Topic Summaries:
{context_text}

Instructions:
- Use only evidence in the summaries.
- Explain each summary’s relevance.
"""

    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ],
        temperature=0.2
    )
    return resp.choices[0].message.content
