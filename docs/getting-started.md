# Getting started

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

## 1. Install

```bash
uv tool install runpod-llm      # or: pipx install runpod-llm
```

## 2. RunPod API key

In the RunPod console: **Settings → API Keys → Create API Key** (read/write). Then either export it:

```bash
export RUNPOD_API_KEY=...
```

or store it once with `runpodctl config --apiKey ...`, which writes `~/.runpod/config.toml`. Check that it works,
for free: `runpod-llm balance`.

## 3. Start a server

```bash
runpod-llm up
```

The first start downloads the weights and usually takes 5 to 15 minutes. When the model answers, the client
settings are printed on stdout:

```text
OPENAI_BASE_URL=https://<pod id>-8000.proxy.runpod.net/v1
OPENAI_API_KEY=<generated>
OPENAI_MODEL=Qwen/Qwen3-32B-AWQ
```

Progress goes to stderr, so `runpod-llm up >> .env` appends only the settings.

## 4. Call it

=== "OpenAI SDK"

    ```python
    import os
    from openai import OpenAI

    client = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])
    reply = client.chat.completions.create(model=os.environ["OPENAI_MODEL"],
                                           messages=[{"role": "user", "content": "Hello"}])
    print(reply.choices[0].message.content)
    ```

=== "LiteLLM"

    ```bash
    runpod-llm env --format litellm --prefix LLM_
    ```

    ```python
    import os, litellm

    reply = litellm.completion(model=os.environ["LLM_MODEL"], api_base=os.environ["LLM_API_BASE"],
                               api_key=os.environ["LLM_API_KEY"], messages=[{"role": "user", "content": "Hello"}])
    ```

=== "curl"

    ```bash
    curl -s $OPENAI_BASE_URL/models -H "Authorization: Bearer $OPENAI_API_KEY"
    ```

## 5. Stop paying

```bash
runpod-llm stop      # GPU billing stops; the volume (weights) stays, billed at storage rates
runpod-llm start     # resume later, no download
runpod-llm down      # terminate the pod and its volume
```
