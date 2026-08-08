import streamlit as st

from token_utils import (
    CONTEXT_LIMIT,
    build_breakdown,
    build_client,
    compress_system_prompt,
    get_encoder,
    limit_percentage,
)

st.title("Token Counter + Prompt Compressor")
system_prompt = st.text_area("System prompt", height=150)
conversation_history = st.text_area("Conversation history", height=100)
new_message = st.text_area("New message", height=80)
if st.button("Count + Compress"):
    api_key = st.secrets["GROQ_API_KEY"]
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
    result = compress_system_prompt(build_client(api_key), encoder, system_prompt)
    st.text_area("Compressed version", value=result.text, height=150)
    st.write(
        f"Before: **{result.before} tokens** → After: **{result.after} tokens** "
        f"→ Saved: **{result.saved} tokens**"
    )
