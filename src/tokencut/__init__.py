"""TokenCut: Compress long videos for multimodal LLMs without losing comprehension."""

from tokencut.config import CompressionConfig, OutputMode, PresetName
from tokencut.pipeline import CompressionResult, compress_video

__all__ = [
    "CompressionConfig",
    "CompressionResult",
    "OutputMode",
    "PresetName",
    "compress_video",
]

__version__ = "0.5.2"
