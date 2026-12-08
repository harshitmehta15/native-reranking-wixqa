"""The support chatbot. It answers a ticket using only the top 5 articles retrieval returned.

Every setup uses the same provider, model and prompt, so the only thing that changes between
replies is which articles retrieval handed over. Reasoning is off on both providers, so the model
can't think its way around weak articles and hide the retrieval differences being measured.

LLM_PROVIDER picks the API: "anthropic" (default, needs ANTHROPIC_API_KEY) or "openai" (needs
OPENAI_API_KEY). CHAT_MODEL overrides the provider's default model. PRODUCT_NAME is the product the
chatbot supports, Wix by default.
"""
import os

DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-6-luna"}
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()
if LLM_PROVIDER not in DEFAULT_MODELS:
    raise SystemExit(f"LLM_PROVIDER must be one of {sorted(DEFAULT_MODELS)}, got {LLM_PROVIDER!r}")
CHAT_MODEL = os.environ.get("CHAT_MODEL") or DEFAULT_MODELS[LLM_PROVIDER]
ARTICLES_READ = 5
PRODUCT_NAME = os.environ.get("PRODUCT_NAME") or "Wix"

PROMPT = (
    f"You are a support agent for {PRODUCT_NAME}. Answer the customer's question using only the help "
    "articles below. Keep the reply short and practical, under 120 words."
)


def reply(question, articles, client=None):
    """articles: the retrieved documents in rank order, each with a title and contents."""
    context = "\n\n".join(f"Article {i}: {a['title']}\n{a['contents']}"
                          for i, a in enumerate(articles[:ARTICLES_READ], 1))
    message = f"{context}\n\nCustomer question: {question}"

    if LLM_PROVIDER == "anthropic":
        if client is None:
            from anthropic import Anthropic
            client = Anthropic()
        # Thinking off (Haiku 5.5 accepts this at its default medium effort). Current Claude models
        # reject temperature, so replies can vary between runs; walkthrough.py saves every one.
        response = client.messages.create(
            model=CHAT_MODEL,
            max_tokens=1000,
            thinking={"type": "disabled"},
            system=PROMPT,
            messages=[{"role": "user", "content": message}],
        )
        return "".join(block.text for block in response.content if block.type == "text").strip()

    if client is None:
        from openai import OpenAI
        client = OpenAI()
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        reasoning_effort="none",
        temperature=0,
        messages=[{"role": "system", "content": PROMPT},
                  {"role": "user", "content": message}],
    )
    return response.choices[0].message.content.strip()
