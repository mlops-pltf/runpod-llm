# runpod-llm

A daily-use CLI for RunPod, and one command to a private, OpenAI-compatible LLM server on a GPU pod.

```bash
runpod-llm balance                     # credit, spend, how long it lasts
runpod-llm gpus --min-vram 48          # what is in stock and how long your balance lasts on each
runpod-llm up                          # vLLM server; or --backend ollama
```

You get:

- **Account views**: balance, GPU stock and prices, every pod on the account.
- **vLLM** (or **Ollama** with `--backend ollama`) serving a model through the OpenAI API (`/v1/chat/completions`, `/v1/models`).
- **Tool calling** on, with the right parser for the model family, and thinking text kept apart from the answer.
- **An API key** that the server requires; the pod's URL is public, the server is not.
- **The weights on a volume**, so `stop` and `start` don't download them again.
- **Client settings** printed in the shape you need: OpenAI SDK, LiteLLM, JSON, or your own variable names.

It is made for testing agents and apps against open models when per-token APIs are too expensive or not allowed.

!!! warning "Billing"
    A running pod bills per hour until you `stop` or `down` it. There is no automatic shutdown.

You need your own RunPod account with credit and an API key: see
[Before you start](getting-started.md#before-you-start).

Package: [PyPI](https://pypi.org/project/runpod-llm/) · Source and issues: [GitHub](https://github.com/mlops-pltf/runpod-llm)

Next: [Getting started](getting-started.md).
