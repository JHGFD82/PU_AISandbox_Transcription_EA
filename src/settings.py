"""Transcription plugin settings (East Asian languages).

Defaults come from this plugin's own ``settings.toml``. Anyone can override any
of them without touching that file — a shared settings file, then
``preferences.toml``, apply on top, in that order. See ``plugin_settings()`` in
the main repository's ``src/settings.py``.
"""

from src.max_tokens import MaxTokens
from src.settings import max_tokens_setting, plugin_settings

_s = plugin_settings(__file__, "ocr", "transcription_review")
_ocr = _s["ocr"]
_transcription_review = _s["transcription_review"]

# ── OCR ────────────────────────────────────────────────────────────────────────
OCR_TEMPERATURE: float = _ocr.get("temperature", 0.0)
OCR_TOP_P: float = _ocr.get("top_p", 0.1)
OCR_MAX_TOKENS: MaxTokens = max_tokens_setting(_ocr, fallback=4000, where="[ocr] max_tokens")
OCR_FREQUENCY_PENALTY: float = _ocr.get("frequency_penalty", 0.5)
OCR_PRESENCE_PENALTY: float = _ocr.get("presence_penalty", 0.3)

# ── Transcription review ───────────────────────────────────────────────────────
TRANSCRIPTION_REVIEW_TEMPERATURE: float = _transcription_review.get("temperature", 0.1)
TRANSCRIPTION_REVIEW_TOP_P: float = _transcription_review.get("top_p", 0.5)
TRANSCRIPTION_REVIEW_MAX_TOKENS: MaxTokens = max_tokens_setting(
    _transcription_review, fallback=4000, where="[transcription_review] max_tokens",
)
