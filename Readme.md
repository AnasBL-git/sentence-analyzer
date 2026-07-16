# Sentence Analyzer

A small Streamlit app that analyzes one or more sentences using LangChain +
the Groq API, returning **sentiment**, **main topic**, and a **follow-up
question** for each one.

Built to stay within an **8,000 tokens/minute** Groq rate limit: all
sentences are sent in as few batched API calls as possible (never one call
per sentence), with automatic chunking for larger inputs.

## Project structure

```
sentence-analyzer/
├── app.py              # Streamlit UI
├── analyzer.py         # LangChain/Groq logic, structured output, batching
├── requirements.txt
├── .env.example         # Template for your API key
└── README.md
```

## Setup

1. **Create and activate a virtual environment**

   ```PowerShell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**

   ```PowerShell
   pip install -r requirements.txt
   ```

3. **Add your Groq API key**

   Copy-Item .env.example .env and paste in your key (get one free at
   https://console.groq.com/keys):

   ```PowerShell
   cp .env.example .env
   ```

   Then edit `.env`:

   ```
   GROQ_API_KEY=your_actual_key_here
   ```

4. **Run the app**

   ```PowerShell
   streamlit run app.py
   ```

   It should open automatically in your browser at `http://localhost:8501`.

## How it respects the 8K tokens/min limit

- All sentences in one request are sent as a **single batched API call**
  using a structured output schema (`analyzer.py`), instead of looping
  one call per sentence.
- Output length is constrained by the prompt (short sentiment/topic/question)
  and a `max_tokens` cap on the model call.
- A simple word-count-based **token estimator** checks input size before
  calling the API.
- If the estimated size would exceed the safe per-call budget, the app
  automatically **splits sentences into multiple batches** and processes
  them sequentially, showing progress in the UI.
- Uses `llama-3.1-8b-instant`, one of Groq's fastest/cheapest models — good
  for keeping individual requests small.

## Notes for presenting this project

- `analyzer.py` is kept separate from `app.py` so the LLM/Groq logic (model
  config, structured output schema, batching, token estimation) is isolated
  from the Streamlit UI code — easier to explain and easier to test.
- The structured output is enforced via a Pydantic model
  (`with_structured_output`), so results are reliably parsed instead of
  regex-parsing raw text.