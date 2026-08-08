import streamlit as st
from groq import Groq
from token_utils import (
    count_tokens,
    count_tokens_for,
    format_savings,
    format_token_count,
    format_total,
    get_encoder,
)

st.title("Token Counter + Prompt Compressor")
system_prompt = st.text_area("System prompt", height=150)
conversation_history = st.text_area("Conversation history", height=100)
new_message = st.text_area("New message", height=80)
if st.button("Count + Compress"):
    api_key = st.secrets["GROQ_API_KEY"]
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
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are an expert at making AI system prompts shorter without losing meaning. Remove filler, redundancy, and over-explanation. Keep all instructions intact."},
            {"role": "user", "content": f"Compress this system prompt:\n\n{system_prompt}"}
        ]
    )
    compressed = response.choices[0].message.content
    compressed_tokens = count_tokens(compressed, encoder)
    st.text_area("Compressed version", value=compressed, height=150)
    st.write(format_savings(counts["System prompt"], compressed_tokens))
