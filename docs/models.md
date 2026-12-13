# Models and GPUs

## Choosing a model

Any model vLLM can serve works. For agents, pick one trained for tool calling. The default,
`Qwen/Qwen3-32B-AWQ`, is a 4-bit Qwen3 32B: about 19 GB of weights, good tool calling, and room for a 32k
context on a 48 GB GPU.

```bash
runpod-llm up --model Qwen/Qwen3-14B --gpu "NVIDIA L40S"
runpod-llm up --name coder --model Qwen/Qwen3-Coder-30B-A3B-Instruct
```

## Ollama

`--backend ollama` serves a model from the [Ollama library](https://ollama.com/library) through Ollama's
OpenAI-compatible API (`/v1`). Once the server is up, `runpod-llm` pulls the model onto the volume, so
`stop`/`start` keep it. `runpod-llm pull <tag>` adds more models to the same pod.

```bash
runpod-llm up --name ol --backend ollama --model qwen3:14b --gpu "NVIDIA RTX 4090"
runpod-llm pull --name ol llama3.1:8b
```

Ollama has no API key; see [Security](security.md). Parser options do not apply.

## Parsers picked automatically (vLLM)

vLLM turns the model's tool calls and thinking into structured fields only with the right parser. `auto` picks
them from the model id:

| Model id contains | Tool-call parser | Reasoning parser |
|---|---|---|
| `qwen3-coder` | `qwen3_coder` | |
| `qwen3` | `hermes` | `qwen3` |
| `qwq` | `hermes` | `deepseek_r1` |
| `qwen2.5` | `hermes` | |
| `deepseek-r1` | | `deepseek_r1` |
| `deepseek-v3` | `deepseek_v3` | |
| `llama-4` | `llama4_pythonic` | |
| `llama-3` | `llama3_json` | |
| `mistral` | `mistral` | |
| `hermes` | `hermes` | |

For other models, set `--tool-parser` and `--reasoning-parser` yourself (see vLLM's tool calling docs), or `none`.

## Choosing a GPU

`runpod-llm gpus --min-vram 24` lists what is in stock, with prices and how long your balance lasts on each;
`up --pick` lets you choose from that list. `--gpu` takes RunPod GPU type ids and tries them in order. A rough
guide to the memory needed:

| Model | Weights | GPU |
|---|---|---|
| 7-8B, 16-bit | ~16 GB | 24 GB (RTX 4090, L4) |
| 14B, 16-bit | ~28 GB | 48 GB (L40S, A6000, A40) |
| 32B, 4-bit AWQ | ~19 GB | 48 GB |
| 70B, 4-bit AWQ | ~40 GB | 80 GB (A100, H100) |

Leave room for the context: a longer `--max-len` needs more memory. If vLLM fails to start with an out-of-memory
error, lower `--max-len` or choose a bigger GPU.
