"""
app.py
------
Streamlit UI for the Sentence Analyzer.

Takes one or more sentences as input, sends them (batched, to respect an
8K tokens/min Groq rate limit) to analyzer.py, and displays the results.
"""

import pandas as pd
import streamlit as st

from analyzer import (
    analyze_sentences,
    estimate_batch_tokens,
    chunk_sentences,
    USABLE_TOKENS_PER_CALL,
    TPM_BUDGET,
)

st.set_page_config(page_title="Sentence Analyzer", page_icon="🔎", layout="centered")

st.title("🔎 Sentence Analyzer")
st.caption("Streamlit + LangChain + Groq — sentiment, main topic, and a follow-up question for each sentence.")

st.markdown(
    "Enter **one sentence**, or **multiple sentences (one per line)**, then click **Analyze**."
)

user_input = st.text_area(
    "Your sentence(s):",
    height=160,
    placeholder="I loved the new coffee shop downtown.\nThe traffic this morning was terrible.",
)

analyze_clicked = st.button("Analyze", type="primary")

if analyze_clicked:
    sentences = [line.strip() for line in user_input.split("\n") if line.strip()]

    if not sentences:
        st.warning("Please enter at least one sentence.")
    else:
        # Pre-flight token estimate so the user gets a heads-up before we call the API.
        estimated_tokens = estimate_batch_tokens(sentences)
        num_batches = len(chunk_sentences(sentences))

        if estimated_tokens > TPM_BUDGET:
            st.info(
                f"Estimated ~{estimated_tokens} tokens for this input, which exceeds the "
                f"{TPM_BUDGET} tokens/min limit in a single call. "
                f"Splitting into {num_batches} batch(es) automatically."
            )

        progress_bar = st.progress(0, text="Starting...")

        def update_progress(current_batch, total_batches):
            fraction = current_batch / total_batches
            progress_bar.progress(
                fraction, text=f"Processing batch {current_batch} of {total_batches}..."
            )

        try:
            with st.spinner("Analyzing..."):
                results = analyze_sentences(sentences, progress_callback=update_progress)

            progress_bar.empty()

            if not results:
                st.error("No results returned. Please try again.")
            else:
                st.success(f"Analyzed {len(results)} sentence(s).")

                df = pd.DataFrame([r.model_dump() for r in results])
                df.columns = ["Sentence", "Sentiment", "Main Topic", "Follow-up Question"]
                st.dataframe(df, use_container_width=True, hide_index=True)

                with st.expander("View as cards instead"):
                    for r in results:
                        st.markdown(f"**Sentence:** {r.sentence}")
                        st.markdown(
                            f"- **Sentiment:** {r.sentiment}\n"
                            f"- **Main topic:** {r.main_topic}\n"
                            f"- **Follow-up question:** {r.follow_up_question}"
                        )
                        st.divider()

        except ValueError as e:
            # Missing API key
            progress_bar.empty()
            st.error(str(e))
        except Exception as e:
            progress_bar.empty()
            error_text = str(e).lower()
            if "rate limit" in error_text or "429" in error_text:
                st.error(
                    "Groq rate limit reached (8K tokens/min). "
                    "Please wait a minute and try again, or reduce the amount of input."
                )
            else:
                st.error(f"Something went wrong while calling the API: {e}")

st.markdown("---")
st.caption(
    "⚠️ This app is configured for a Groq tier capped at 8,000 tokens/min. "
    "Large inputs are automatically split into smaller batches to stay under that limit."
)
