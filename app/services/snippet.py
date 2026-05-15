def make_snippet(text: str, query: str, length: int = 160) -> str:
    if not text:
        return ""
    query = query.strip()
    lower_text = text.lower()
    pos = lower_text.find(query.lower()) if query else -1
    if pos < 0:
        return text[:length]
    start = max(0, pos - length // 3)
    end = min(len(text), start + length)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"
