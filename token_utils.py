import tiktoken

ENCODING_NAME = "cl100k_base"
CONTEXT_LIMIT = 131072


def get_encoder(encoding_name=ENCODING_NAME):
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text, encoder=None):
    encoder = encoder or get_encoder()
    return len(encoder.encode(text or ""))


def count_tokens_for(texts, encoder=None):
    encoder = encoder or get_encoder()
    return {label: count_tokens(text, encoder) for label, text in texts.items()}


def limit_percentage(total_tokens, context_limit=CONTEXT_LIMIT):
    return round((total_tokens / context_limit) * 100, 1)


def format_token_count(label, tokens):
    return f"{label}: **{tokens} tokens**"


def format_total(total_tokens, context_limit=CONTEXT_LIMIT):
    percentage = limit_percentage(total_tokens, context_limit)
    return f"Total: **{total_tokens} tokens** ({percentage}% of limit)"


def format_savings(before_tokens, after_tokens):
    saved = before_tokens - after_tokens
    return (
        f"Before: **{before_tokens} tokens** → After: **{after_tokens} tokens** "
        f"→ Saved: **{saved} tokens**"
    )
