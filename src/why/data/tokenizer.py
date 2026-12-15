"""Real BPE Tokenizer Wrapper (transformers / tiktoken) + Multimodal Control Tokens.

Replaces synthetic/byte test tokens with a real production BPE tokenizer while
preserving reserved multimodal control token IDs for `WhyShard v1`:
  - <|vision_start|>, <|vision_end|>
  - <|phys_start|>, <|phys_end|>
  - <|world_state|>, <|world_action|>
"""

from __future__ import annotations

from typing import Dict, List, Optional

MULTIMODAL_SPECIAL_TOKENS: List[str] = [
    "<|vision_start|>",
    "<|vision_end|>",
    "<|phys_start|>",
    "<|phys_end|>",
    "<|world_state|>",
    "<|world_action|>",
]


class WhyTokenizer:
    """Unified BPE tokenizer supporting HuggingFace AutoTokenizer, tiktoken, and offline fallback."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-0.5B",
        max_vocab_size: Optional[int] = None,
        allow_fallback: bool = True,
    ):
        self.model_name = model_name
        self.max_vocab_size = max_vocab_size
        self.backend = "fallback_byte"
        self._hf_tok = None
        self._tiktoken_enc = None

        # 1. Try HuggingFace AutoTokenizer (real 128K-151K BPE)
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
            tok.add_special_tokens({"additional_special_tokens": MULTIMODAL_SPECIAL_TOKENS})
            self._hf_tok = tok
            self.backend = f"hf:{model_name}"
        except Exception:
            # 2. Try tiktoken (cl100k_base / o200k_base)
            try:
                import tiktoken  # type: ignore

                self._tiktoken_enc = tiktoken.get_encoding("cl100k_base")
                self.backend = "tiktoken:cl100k_base"
            except Exception:
                if not allow_fallback:
                    raise
                self.backend = "fallback_byte"

        self.special_token_ids: Dict[str, int] = self._resolve_special_ids()

    def _resolve_special_ids(self) -> Dict[str, int]:
        if self._hf_tok is not None:
            return {
                tok: int(self._hf_tok.convert_tokens_to_ids(tok))
                for tok in MULTIMODAL_SPECIAL_TOKENS
            }
        base = (self.max_vocab_size or 32768) - len(MULTIMODAL_SPECIAL_TOKENS) - 1
        return {tok: base + i for i, tok in enumerate(MULTIMODAL_SPECIAL_TOKENS)}

    @property
    def vocab_size(self) -> int:
        if self._hf_tok is not None:
            v = len(self._hf_tok)
            return min(v, self.max_vocab_size) if self.max_vocab_size else v
        if self._tiktoken_enc is not None:
            v = self._tiktoken_enc.n_vocab
            return min(v, self.max_vocab_size) if self.max_vocab_size else v
        return self.max_vocab_size or 32768

    def encode(self, text: str, max_length: Optional[int] = None) -> List[int]:
        if self._hf_tok is not None:
            ids = self._hf_tok.encode(text, add_special_tokens=False)
        elif self._tiktoken_enc is not None:
            ids = self._tiktoken_enc.encode(text, disallowed_special=())
        else:
            ids = [b + 10 for b in text.encode("utf-8")]

        if self.max_vocab_size is not None:
            cap = self.max_vocab_size - 1
            ids = [i % cap for i in ids]
        if max_length is not None:
            ids = ids[:max_length]
        return [int(i) for i in ids]

    def decode(self, ids: List[int]) -> str:
        if self._hf_tok is not None:
            return self._hf_tok.decode(ids, skip_special_tokens=False)
        if self._tiktoken_enc is not None:
            return self._tiktoken_enc.decode(ids)
        return bytes(max(0, min(255, i - 10)) for i in ids).decode("utf-8", errors="replace")
