import openai
from config import OPENAI_API_KEY, LLM_MODEL, TEMPERATURE, MAX_TOKENS

client = openai.OpenAI(api_key=OPENAI_API_KEY)


def generate_answer(query: str, contexts: list[dict]) -> str:
    """
    Generate a grounded, citation-aware answer using GPT-4o.
    Temperature=0.1 for deterministic but natural responses.
    """
    context_text = '\n\n'.join([
        f"[Source: {c['title']}]\n{c['content']}"
        for c in contexts
    ])

    system_prompt = """You are a legal document assistant. Answer questions
based ONLY on the provided context. If the answer is not in the context,
say 'I don't have enough information.' Always cite the source document."""

    user_prompt = f"""Context:\n{context_text}

Question: {query}

Answer (with citations):"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt}
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS
    )

    return response.choices[0].message.content
