"""pyannote-audio speaker embedding extraction."""

from __future__ import annotations

from typing import Any

import numpy as np


def load_model(hf_token: str) -> Any:
    """
    Load the pyannote/embedding model from HuggingFace.

    Requires accepting the model license at:
    https://huggingface.co/pyannote/embedding
    """
    from pyannote.audio import Inference, Model

    model = Model.from_pretrained("pyannote/embedding", token=hf_token)
    inference = Inference(model, window="whole")
    return inference


def compute_embedding(inference: Any, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Compute a 512-dim speaker embedding from a mono waveform array.

    waveform: float32 numpy array of shape (samples,)
    """
    import torch

    tensor = torch.from_numpy(waveform).unsqueeze(0)  # (1, T)
    embedding = inference({"waveform": tensor, "sample_rate": sample_rate})
    return np.array(embedding).flatten()
