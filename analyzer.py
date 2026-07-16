"""
analyzer.py
-----------
Core logic for the Sentence Analyzer app: talks to Groq (via LangChain),
enforces a structured output schema, and batches sentences into requests
that respect a tight tokens-per-minute (TPM) budget.

Kept separate from app.py so the UI code stays clean and this module can
be tested / reused independently.
"""

import os
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Small, fast Groq-hosted model. Llama 3.1 8B Instant is a good fit here:
# it's one of the cheapest/fastest models Groq offers, which keeps each
# request's token footprint low -- important when working under an 8K TPM cap.
MODEL_NAME = "llama-3.1-8b-instant"

# Hard output cap as a safety net against runaway generations.
MAX_OUTPUT_TOKENS = 1024

# Rough safety margin under the 8,000 TPM limit. We leave headroom because
# our word-based estimate is approximate and Groq counts input + output
# tokens together against the same budget.
TPM_BUDGET = 8000
SAFETY_MARGIN = 0.7  # only use 70% of the budget per call
USABLE_TOKENS_PER_CALL = int(TPM_BUDGET * SAFETY_MARGIN)


# ---------------------------------------------------------------------------
# Structured output schema
# ---------------------------------------------------------------------------

class SentenceResult(BaseModel):
    sentence: str = Field(description="The original sentence being analyzed")
    sentiment: str = Field(description="One word: positive, negative, or neutral")
    main_topic: str = Field(description="Main topic in 5 words or fewer")
    follow_up_question: str = Field(description="One short, relevant follow-up question")


class AnalysisBatch(BaseModel):
    results: List[SentenceResult] = Field(description="One result per input sentence, in the same order")


# ---------------------------------------------------------------------------
# Token estimation (rough heuristic, no external tokenizer needed)
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """
    Rough estimate: ~1.3 tokens per word for English text. Good enough for a
    pre-flight warning -- we don't need exact counts, just a sanity check.
    """
    word_count = len(text.split())
    return int(word_count * 1.3)


def estimate_batch_tokens(sentences: List[str]) -> int:
    """Estimate total tokens for a batch, including a fixed prompt overhead
    and a rough allowance for the model's output."""
    prompt_overhead = 150  # system instructions + schema description
    input_tokens = sum(estimate_tokens(s) for s in sentences)
    # Output is capped and short per sentence (sentiment + topic + question)
    output_tokens_per_sentence = 40
    output_tokens = len(sentences) * output_tokens_per_sentence
    return prompt_overhead + input_tokens + output_tokens


def chunk_sentences(sentences: List[str]) -> List[List[str]]:
    """
    Split sentences into batches that each fit comfortably under the
    per-call token budget, so a large input doesn't blow the 8K TPM limit
    in a single request.
    """
    batches: List[List[str]] = []
    current: List[str] = []

    for sentence in sentences:
        candidate = current + [sentence]
        if estimate_batch_tokens(candidate) > USABLE_TOKENS_PER_CALL and current:
            batches.append(current)
            current = [sentence]
        else:
            current = candidate

    if current:
        batches.append(current)

    return batches


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You analyze sentences. For EACH sentence given, return: "
     "sentiment (one word: positive/negative/neutral), "
     "main_topic (5 words max), and a short follow_up_question. "
     "Be concise. Return results in the same order as the input."),
    ("human", "Sentences:\n{sentences}"),
])


def _get_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Copy .env.example to .env and add your key."
        )
    return ChatGroq(
        model=MODEL_NAME,
        api_key=api_key,
        max_tokens=MAX_OUTPUT_TOKENS,
        temperature=0.2,
    )


def analyze_batch(sentences: List[str]) -> List[SentenceResult]:
    """Send a single batch of sentences to Groq and return structured results."""
    if not sentences:
        return []

    llm = _get_llm()
    structured_llm = llm.with_structured_output(AnalysisBatch)

    numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))
    chain = _PROMPT | structured_llm

    response: AnalysisBatch = chain.invoke({"sentences": numbered})
    return response.results


def analyze_sentences(sentences: List[str], progress_callback=None) -> List[SentenceResult]:
    """
    Analyze a full list of sentences, automatically chunking into multiple
    batched API calls if needed to stay under the TPM budget.

    progress_callback(batch_index, total_batches) is called before each
    batch is sent, so the UI can show progress.
    """
    batches = chunk_sentences(sentences)
    all_results: List[SentenceResult] = []

    for i, batch in enumerate(batches):
        if progress_callback:
            progress_callback(i + 1, len(batches))
        all_results.extend(analyze_batch(batch))

    return all_results
