"""A private, OpenAI-compatible LLM server (vLLM or Ollama) on a RunPod GPU pod."""

__version__ = "0.3.1"  # before the imports: pod.py reads it for its User-Agent

from .pod import Pod, PodConfig, PodError  # noqa: E402

__all__ = ["Pod", "PodConfig", "PodError", "__version__"]
