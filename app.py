import streamlit as st
from token_utils import (
    MAX_INPUT_CHARS,
    build_client,
    compress_prompt,
    count_tokens,
    count_tokens_for,
    format_savings,
    format_token_count,
    format_total,
    get_encoder,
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
    counts = count_tokens_for(
        {
            "System prompt": system_prompt,
            "Conversation history": conversation_history,
            "New message": new_message,
        },
        encoder,
    )
    total_tokens = sum(counts.values())
    st.subheader("Token breakdown")
    for label, tokens in counts.items():
        st.write(format_token_count(label, tokens))
    st.write(format_total(total_tokens))
    st.subheader("Compressed system prompt")
    try:
        compressed = compress_prompt(build_client(api_key), system_prompt)
    except Exception:
        st.error("Compression request failed. Please try again later.")
        st.stop()
    compressed_tokens = count_tokens(compressed, encoder)
    st.text_area("Compressed version", value=compressed, height=150)
    st.write(format_savings(counts["System prompt"], compressed_tokens))
