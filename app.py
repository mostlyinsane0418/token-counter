import streamlit as st

from token_utils import (
    CONTEXT_LIMIT,
    MAX_INPUT_CHARS,
    build_breakdown,
    build_client,
    compress_system_prompt,
    get_encoder,
    limit_percentage,
)

st.title("Token Counter + Prompt Compressor")
system_prompt = st.text_area("System prompt", height=150, max_chars=MAX_INPUT_CHARS)
conversation_history = st.text_area("Conversation history", height=100, max_chars=MAX_INPUT_CHARS)
new_message = st.text_area("New message", height=80, max_chars=MAX_INPUT_CHARS)
if st.button("Count + Compress"):
    if not system_prompt.strip():
        st.warning("Enter a system prompt to count and compress.")
        st.stop()
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        st.error("GROQ_API_KEY is not configured. Add it to Streamlit secrets.")
        st.stop()
    encoder = get_encoder()
    breakdown = build_breakdown(encoder, system_prompt, conversation_history, new_message)
    st.subheader("Token breakdown")
    st.write(f"System prompt: **{breakdown.system} tokens**")
    st.write(f"Conversation history: **{breakdown.history} tokens**")
    st.write(f"New message: **{breakdown.message} tokens**")
    st.write(
        f"Total: **{breakdown.total} tokens** "
        f"({limit_percentage(breakdown.total, CONTEXT_LIMIT)}% of limit)"
    )
    st.subheader("Compressed system prompt")
    try:
        result = compress_system_prompt(build_client(api_key), encoder, system_prompt)
    except Exception:
        st.error("Compression request failed. Please try again later.")
        st.stop()
    st.text_area("Compressed version", value=result.text, height=150)
    st.write(
        f"Before: **{result.before} tokens** → After: **{result.after} tokens** "
        f"→ Saved: **{result.saved} tokens**"
    )
