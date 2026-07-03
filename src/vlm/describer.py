"""Describers turn a frame into a short natural-language description.

The interface is tiny so a fake stands in for tests; the real SmolVLM (torch +
transformers, CPU) only loads inside the vlm container. Input frames are BGR
uint8 arrays (OpenCV layout), matching the rest of the pipeline.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

DEFAULT_PROMPT = "In one short sentence, describe what the person is doing."


class Describer(Protocol):
    def describe(self, frame_bgr: np.ndarray) -> str:
        ...


class SmolVLMDescriber:
    """SmolVLM-500M-Instruct via transformers, on CPU. Loads lazily on first use."""

    def __init__(self, model_id: str = "HuggingFaceTB/SmolVLM-500M-Instruct",
                 prompt: str = DEFAULT_PROMPT, max_new_tokens: int = 64):
        self.model_id = model_id
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _ensure_loaded(self):
        if self._model is None:
            import torch  # noqa: F401  (lazy heavy import)
            from transformers import AutoProcessor

            # Renamed in recent transformers; keep a fallback for older versions.
            try:
                from transformers import AutoModelForImageTextToText as _VLM
            except ImportError:  # pragma: no cover - version-dependent
                from transformers import AutoModelForVision2Seq as _VLM

            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = _VLM.from_pretrained(self.model_id)
            self._model.eval()
        return self._model, self._processor

    def describe(self, frame_bgr: np.ndarray) -> str:
        import torch
        from PIL import Image

        model, processor = self._ensure_loaded()
        # BGR (OpenCV) -> RGB PIL for the model.
        image = Image.fromarray(frame_bgr[:, :, ::-1])

        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": self.prompt}],
        }]
        chat = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=chat, images=[image], return_tensors="pt")

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        text = processor.batch_decode(out, skip_special_tokens=True)[0]
        return _strip_prompt_echo(text)


def _strip_prompt_echo(text: str) -> str:
    """SmolVLM decodes the whole conversation; keep only the assistant's reply."""
    marker = "Assistant:"
    if marker in text:
        return text.split(marker, 1)[1].strip()
    return text.strip()
