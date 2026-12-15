"""2-Stage Quality Classifier Worker (CPU Heuristic + 4-6 GiB GPU Neural Scorer).

Designed so weaker contributor machines filter out low-quality web/code noise
before packing into `WhyShard v1`:
  - Stage 1 (CPU Fast Heuristic): Length, alpha/code density, repetition ratio,
    and replacement-char corruption filter.
  - Stage 2 (4-6 GiB GPU Neural Classifier): HuggingFace educational/code quality
    scorer (e.g., `HuggingFaceFW/fineweb-edu-classifier`, < 1 GiB FP16 VRAM)
    scoring documents on [0.0, 5.0] and keeping docs >= min_score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class QualityResult:
    passed: bool
    score: float
    reason: str
    backend: str


class QualityFilterWorker:
    """Fast heuristic + optional neural quality classifier for 4-6 GiB contributor GPUs."""

    def __init__(
        self,
        min_chars: int = 80,
        max_repetition_ratio: float = 0.45,
        min_neural_score: float = 2.0,
        classifier_model: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.min_chars = min_chars
        self.max_repetition_ratio = max_repetition_ratio
        self.min_neural_score = min_neural_score
        self.backend = "heuristic_only"
        self._tok = None
        self._model = None
        self._device = device

        if classifier_model:
            self._try_load_neural_classifier(classifier_model, device)

    def _try_load_neural_classifier(self, model_name: str, device: Optional[str]) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

            dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._device = dev
            self._tok = AutoTokenizer.from_pretrained(model_name)
            dtype = torch.float16 if dev == "cuda" else torch.float32
            self._model = AutoModelForSequenceClassification.from_pretrained(
                model_name, torch_dtype=dtype
            ).to(dev)
            self._model.eval()
            self.backend = f"neural:{model_name}"
        except Exception:
            self.backend = "heuristic_only"

    def _heuristic_score(self, text: str) -> Tuple[bool, float, str]:
        stripped = text.strip()
        if len(stripped) < self.min_chars:
            return False, 0.0, "too_short"
        if "\ufffd" in stripped and stripped.count("\ufffd") / len(stripped) > 0.02:
            return False, 0.0, "corrupted_encoding"

        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(lines) >= 4:
            unique_ratio = len(set(lines)) / len(lines)
            if (1.0 - unique_ratio) > self.max_repetition_ratio:
                return False, 0.5, "high_line_repetition"

        # Score signal richness (code symbols + alphanumeric diversity)
        alnum = sum(ch.isalnum() for ch in stripped) / len(stripped)
        if alnum < 0.35:
            return False, 0.5, "low_alnum_density"

        words = stripped.split()
        vocab_div = len(set(words)) / max(len(words), 1)
        score = min(5.0, 2.0 + 3.0 * vocab_div)
        return True, round(score, 3), "heuristic_ok"

    def evaluate(self, text: str) -> QualityResult:
        ok, h_score, reason = self._heuristic_score(text)
        if not ok:
            return QualityResult(False, h_score, reason, self.backend)

        if self._model is not None and self._tok is not None:
            import torch

            with torch.no_grad():
                inputs = self._tok(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                ).to(self._device)
                logits = self._model(**inputs).logits
                score = float(logits.squeeze().float().item())
            passed = score >= self.min_neural_score
            return QualityResult(
                passed=passed,
                score=round(score, 3),
                reason="neural_ok" if passed else f"neural_below_{self.min_neural_score}",
                backend=self.backend,
            )

        return QualityResult(True, h_score, reason, self.backend)
