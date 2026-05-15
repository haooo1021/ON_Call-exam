import re

import jieba


TOKEN_RE = re.compile(r"[A-Za-z0-9_+#.-]+|&|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text):
        value = match.group(0)
        if re.fullmatch(r"[\u4e00-\u9fff]+", value):
            cutter = jieba.lcut if hasattr(jieba, "lcut") else jieba.cut
            tokens.extend(token.lower() for token in cutter(value) if token.strip())
        else:
            tokens.append(value.lower())
    return tokens
