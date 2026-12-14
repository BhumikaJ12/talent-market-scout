"""One place that creates the LLM, so the provider is easy to swap via .env."""
import os

from dotenv import load_dotenv

load_dotenv()

# A request that hangs is cancelled after this many seconds, then retried by structured().
TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "90"))


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model = os.getenv("LLM_MODEL", "")
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model or "claude-sonnet-4-5", temperature=0,
                             timeout=TIMEOUT_S, max_retries=1)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model or "gemini-3.5-flash-lite", temperature=0,
                                      timeout=TIMEOUT_S, max_retries=1)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model or "gpt-4o-mini", temperature=0,
                      timeout=TIMEOUT_S, max_retries=1)


def is_quota_error(e: Exception) -> bool:
    text = str(e).lower()
    return any(k in text for k in ("429", "resource_exhausted", "quota", "rate limit"))


def structured(schema, prompt: str, attempts: int = 3):
    """Ask the model for an answer in `schema` (a Pydantic class).

    Retries if the output is malformed; the last attempt raises.
    """
    model = get_llm().with_structured_output(schema)
    last = None
    for attempt in range(1, attempts + 1):
        try:
            print(f"  [LLM] {schema.__name__} (attempt {attempt}/{attempts})...", flush=True)
            result = model.invoke(prompt)
            if result is not None:
                return result
        except Exception as e:
            if is_quota_error(e):  # retrying only burns more quota, so fail fast
                raise RuntimeError(
                    "LLM quota or rate limit reached. Wait for the quota to reset, "
                    "or switch LLM_MODEL / LLM_PROVIDER in .env. Details: "
                    f"{str(e)[:200]}") from e
            last = e
    raise RuntimeError(f"LLM output invalid after {attempts} attempts: {last}")