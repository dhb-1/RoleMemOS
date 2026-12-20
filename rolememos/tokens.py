"""轻量 Token 估算：无第三方依赖，针对中英混排文本的经验估计。

如需精确计数，可安装 tiktoken 后自动启用（以 cl100k_base 近似）。
"""
from __future__ import annotations

import re

_CJK = re.compile(r"[一-鿿㐀-䶿]")
_WORD = re.compile(r"[A-Za-z0-9_]+")
_PUNCT = re.compile(r"[^\sA-Za-z0-9_一-鿿㐀-䶿]")

try:  # pragma: no cover - 可选依赖
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        if not text:
            return 0
        return len(_ENC.encode(text, disallowed_special=()))

except Exception:  # 回退到启发式

    def count_tokens(text: str) -> int:
        if not text:
            return 0
        cjk = len(_CJK.findall(text))
        words = len(_WORD.findall(text))
        punct = len(_PUNCT.findall(text))
        est = cjk * 0.8 + words * 1.3 + punct * 0.3
        return max(1, int(est + 0.5))


def count_messages(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        total += count_tokens(str(m.get("role", ""))) + count_tokens(str(m.get("content", "")))
    return total
