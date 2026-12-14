# CLI reference

`rpl` is a short alias for `runpod-llm`; every command below works with either name.

Pod commands take `--name` (default `default`) to choose the pod, so several can run side by side.
Commands that talk to RunPod need `RUNPOD_API_KEY`.

| Command | Does |
|---|---|
| `balance` | Credit left, spend per hour across the account, how long it lasts |
| `gpus` | GPU types in stock: VRAM, secure/community $/hour, stock level, how long your balance lasts on each |
| `list` | Every pod on the account, with the local name of the ones this tool created |
| `up` | Create the pod, wait until the model answers, print the client settings |
| `status` | State, GPU, cost per hour, uptime, whether the model answers, balance left |
| `env` | Print the client settings again (no RunPod call) |
| `stop` | Stop the pod: GPU billing ends, the volume stays |
| `start` | Resume a stopped pod and wait until the model answers |
| `down` | Terminate the pod and its volume, and drop the local record |
| `pull MODEL` | Ollama only: download another model onto the pod |
| `tunnel` | Forward a local port to the server on the pod over SSH and print localhost client settings (needs `up --ssh`) |
| `ssh` | Open a shell on the pod (needs `up --ssh`) |
| `config` | Show the config files that apply and the options they set |
| `forget` | Drop the local record of a pod that no longer exists on RunPod |

## `gpus`

| Option | Default | |
|---|---|---|
| `--cloud` | `ALL` | `ALL`, `SECURE` or `COMMUNITY`; the "lasts" column uses the cheapest price in it |
| `--min-vram` | `0` | Hide GPUs with less memory (GB) |
| `--all` | | Include GPU types that are out of stock |

## `up`

| Option | Default | |
|---|---|---|
| `--backend` | `vllm` | `vllm` or `ollama` |
| `--model` | `Qwen/Qwen3-32B-AWQ` / `qwen3:32b` | vLLM: Hugging Face id (`HF_TOKEN` for gated models); Ollama: library tag |
| `--gpu` | L40S, RTX A6000, A40, RTX 6000 Ada | GPU type id, repeatable, tried in order until one has capacity |
| `--pick` | | Choose the GPUs from a numbered list of what is in stock |
| `--min-vram` | `0` | With `--pick`, hide GPUs with less memory (GB) |
| `--cloud` | `ALL` | `ALL` (Secure Cloud first, then Community), `SECURE` or `COMMUNITY` |
| `--max-len` | `32768` | Context length (Ollama: `OLLAMA_CONTEXT_LENGTH`) |
| `--volume-gb` | `60` | Volume for the weights |
| `--image` | `vllm/vllm-openai:v0.11.0` / `ollama/ollama:0.12.6` | Container image |
| `--tool-parser` | `auto` | vLLM only: tool-call parser; `auto` picks it from the model, `none` disables tool calling |
| `--reasoning-parser` | `auto` | vLLM only: reasoning parser; `auto` or `none` |
| `--vllm-arg` | | vLLM only: extra argument, repeatable, e.g. `--vllm-arg "--max-num-seqs 8"` |
| `--ssh` | | Install and start sshd at pod start, expose `22/tcp` on a public IP |
| `--ssh-key` | `~/.ssh/id_ed25519` (then ecdsa, rsa) | Private key for `--ssh`; its `.pub` goes to the pod. Implies `--ssh` |
| `--no-wait` | | Return as soon as the pod is created |
| `--timeout` | `1800` | Seconds to wait for the model |
| `--format` | `openai` | `openai`, `litellm` or `json` |
| `--prefix` | | Prefix for the variable names, e.g. `MYAPP_` |

## `tunnel`

| Option | Default | |
|---|---|---|
| `--local-port` | the server's (`8000` vLLM, `11434` Ollama) | Local end of the tunnel |
| `--format`, `--prefix` | `openai` | As for `env`, with `http://localhost:<port>/v1` as the base URL |

It runs until Ctrl+C. The SSH host key is pinned per pod in `~/.config/runpod-llm/<name>.known_hosts`.

## Config file

Every option can have a default in TOML. Files are read in this order, later ones winning, and the command line
wins over both:

1. `~/.config/runpod-llm/config.toml` (or `$RUNPOD_LLM_HOME/config.toml`)
2. `./runpod-llm.toml` in the current directory

`--config PATH` (before the command: `runpod-llm --config x.toml up`) uses that one file instead.

```toml
cloud = "SECURE"                       # top level: every pod and command that has the option
gpu = ["NVIDIA L40S", "NVIDIA A40"]    # repeatable options take lists; --gpu on the command line replaces it
ssh = true

[pods.local]                           # only with --name local
backend = "ollama"
model = "qwen3:14b"
max-len = 16384
```

Keys are long option names, with `-` or `_`. Unknown keys and invalid choices are errors. `runpod-llm config
--name local` prints the merged result. Keep secrets such as `HF_TOKEN` in the environment, not here.

## Output formats

| `--format` | Variables |
|---|---|
| `openai` | `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` |
| `litellm` | `MODEL` (`hosted_vllm/<model>`, or `ollama_chat/<model>` with `API_BASE` without `/v1`), `API_BASE`, `API_KEY` |
| `json` | `{"base_url", "api_key", "model"}` |

## Environment

| Variable | |
|---|---|
| `RUNPOD_API_KEY` | RunPod API key; falls back to `~/.runpod/config.toml` (runpod SDK or runpodctl) |
| `HF_TOKEN` | Passed to the pod for gated Hugging Face models |
| `RUNPOD_LLM_HOME` | Where pod records are kept (default `~/.config/runpod-llm`) |

## Exit codes

`0` success, `1` a reported error (no capacity, unknown pod, timeout), `130` interrupted.
