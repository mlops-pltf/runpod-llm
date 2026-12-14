# runpod-llm

A daily-use CLI for RunPod: see which GPUs are in stock and how long your balance lasts on each, manage pods,
and get a private, OpenAI-compatible LLM server in one command, with **vLLM** (tool calling on, API key
required) or **Ollama**. The weights stay on a volume so restarts are quick.

**Documentation: <https://runpod-llm.readthedocs.io/>**

Unofficial; not affiliated with RunPod.

## Before you start

runpod-llm drives your own RunPod account; it does not provide GPUs, credit or keys. You need:

- **A RunPod account with credit.** RunPod is prepaid: add credit in the console under **Billing**.
  Pods you start are billed to that balance by the hour, and a stopped pod's volume is billed at storage rates
  until `down`. Nothing stops automatically.
- **A RunPod API key** with read and write access (console → **Settings → API Keys**). runpod-llm looks for it in
  this order: the `RUNPOD_API_KEY` environment variable, then `~/.runpod/config.toml` (written by
  `runpod config` or `runpodctl config --apiKey`).
- **Python 3.10 or newer**, with [uv](https://docs.astral.sh/uv/) or [pipx](https://pipx.pypa.io/) to install
  the CLI.
- **Only for some models and options:** a Hugging Face token in `HF_TOKEN` for gated models, and an SSH client
  and key pair (`~/.ssh/id_ed25519`, `id_ecdsa` or `id_rsa`, or `--ssh-key`) for `--ssh`, `tunnel` and `ssh`.

## Install

```bash
uv tool install runpod-llm      # or: pipx install runpod-llm
```

This installs two commands that do the same thing: `runpod-llm` and the short alias `rpl`.

Intel Mac: install 0.3.2 or newer. Older versions need a Rust toolchain, because their `cryptography` and `bcrypt`
have no x86_64 macOS wheels.

## Use

```bash
export RUNPOD_API_KEY=...       # RunPod console → Settings → API Keys (or runpodctl's ~/.runpod/config.toml)

runpod-llm balance              # credit left, spend per hour, how long it lasts
runpod-llm gpus --min-vram 48   # GPU types in stock: price, stock level, how long your balance lasts on each
runpod-llm list                 # every pod on the account

runpod-llm up                   # vLLM pod: create, wait until the model answers, print the client settings
runpod-llm up --name local --backend ollama --model qwen3:14b --pick   # Ollama; choose GPUs from a list
runpod-llm status               # state, $/hour, uptime, whether the model answers, balance left
runpod-llm stop                 # stop GPU billing; the volume with the weights stays
runpod-llm start                # resume
runpod-llm down                 # terminate the pod and its volume
runpod-llm pull llama3.1:8b --name local   # Ollama: add another model to the pod
```

### SSH tunnel

```bash
runpod-llm up --name local --backend ollama --ssh   # also starts sshd on the pod (uses ~/.ssh/id_ed25519)
runpod-llm tunnel --name local                      # localhost:11434 -> pod; prints localhost client settings
runpod-llm ssh --name local                         # shell on the pod
```

`--ssh` installs and starts `sshd` when the pod starts (about 30 s) and exposes `22/tcp` on a public IP.
`tunnel` takes `--local-port` and the same `--format`/`--prefix` as `env`. The pod's host key is pinned on first
connect, per pod.

### Config file

Defaults for any option, so daily commands stay short. `~/.config/runpod-llm/config.toml` is read first, then
`./runpod-llm.toml` in the current directory (one per repository), then the command line wins:

```toml
# top level: every pod
cloud = "SECURE"
gpu = ["NVIDIA L40S", "NVIDIA A40"]
ssh = true

# [pods.<name>]: only for --name <name>
[pods.local]
backend = "ollama"
model = "qwen3:14b"
max-len = 16384

[pods.coder]
model = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
vllm-arg = ["--max-num-seqs 8"]
```

Keys are the long option names (`max-len` or `max_len`). `runpod-llm config --name local` shows which files
apply and what they set; `--config PATH` uses one file instead.

> A running pod bills per hour until `stop` or `down`. There is no automatic shutdown.

`up` prints the settings on stdout (progress goes to stderr), so they can go straight into a `.env`:

```bash
runpod-llm up >> .env
```

```text
OPENAI_BASE_URL=https://<pod id>-8000.proxy.runpod.net/v1
OPENAI_API_KEY=<generated>
OPENAI_MODEL=Qwen/Qwen3-32B-AWQ
```

Other shapes: `--format litellm` (`MODEL=hosted_vllm/...`, `API_BASE`, `API_KEY`), `--format json`, and
`--prefix MYAPP_LLM_` for your own variable names. `runpod-llm env` prints them again.

## Options for `up`

| Option | Default | |
|---|---|---|
| `--backend` | `vllm` | `vllm` or `ollama` |
| `--model` | `Qwen/Qwen3-32B-AWQ` / `qwen3:32b` | vLLM: a Hugging Face id (`HF_TOKEN` for gated models). Ollama: a library tag |
| `--gpu` | L40S, RTX A6000, A40, RTX 6000 Ada | Repeatable; tried in order until one has capacity |
| `--pick` | | Choose the GPUs from a numbered list of what is in stock (`--min-vram` filters it) |
| `--cloud` | `ALL` | `SECURE` or `COMMUNITY` |
| `--max-len` | `32768` | Context length |
| `--volume-gb` | `60` | Volume for the weights |
| `--tool-parser`, `--reasoning-parser` | `auto` | Picked from the model family (Qwen3, Qwen2.5, QwQ, DeepSeek, Llama 3/4, Mistral, Hermes); `none` to disable |
| `--vllm-arg` | | Extra vLLM argument, repeatable, e.g. `--vllm-arg "--max-num-seqs 8"` (vLLM only) |
| `--ssh`, `--ssh-key` | | Start sshd on the pod for `tunnel`/`ssh`; key defaults to `~/.ssh/id_ed25519` (then ecdsa, rsa) |
| `--name` | `default` | Keep several pods apart (every command takes it); `runpod-llm list` shows them |
| `--no-wait` | | Return as soon as the pod is created |

## As a library

```python
from runpod_llm import Pod, PodConfig

pod = Pod.create("tests", PodConfig(model="Qwen/Qwen3-32B-AWQ"))
pod.wait_ready()
print(pod.base_url, pod.api_key)
pod.terminate()
```

## Security

- The RunPod proxy URL is public; vLLM rejects any request without the generated key.
- **Ollama has no API key**: anyone who has the pod's URL can use it while it runs. Use vLLM when that matters.
- With `--ssh`, root login is by key only (yours, plus any keys in your RunPod account settings).
- The key and pod id are stored in `~/.config/runpod-llm/<name>.json` (mode 600). Override with `RUNPOD_LLM_HOME`.
- SSH is not started on the pod unless you pass `--ssh`.

## Notes

- RunPod's Cloudflare proxy rejects Python's default `urllib` user agent (error 1010); clients that send their own
  (curl, the OpenAI SDK, LiteLLM) are fine.
- The images are pinned (`vllm/vllm-openai:v0.11.0`, `ollama/ollama:0.12.6`); `--image` overrides them.
- Ollama pods pull the model through the server's API once it is up; `--max-len` sets `OLLAMA_CONTEXT_LENGTH`.
- Pods are created through RunPod's REST API v2 (`api.runpod.io/v2`; it can replace the image's start command for
  `--ssh`). It takes one GPU type per request, so `up` tries the `--gpu` list in order; `--cloud ALL` tries Secure
  Cloud first, then Community.

## Contributing

Development setup, tests, docs and releases: [CONTRIBUTING.md](https://github.com/mlops-pltf/runpod-llm/blob/main/CONTRIBUTING.md).
