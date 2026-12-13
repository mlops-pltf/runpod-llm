# Getting started

## 1. Install

```bash
uv tool install runpod-llm      # or: pipx install runpod-llm
```

## 2. RunPod API key

In the RunPod console: **Settings → API Keys → Create API Key** (read/write).

```bash
export RUNPOD_API_KEY=...
```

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
