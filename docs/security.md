# Security and cost

## Access

- The pod is reached through RunPod's HTTPS proxy (`https://<pod id>-8000.proxy.runpod.net`), which is public.
- vLLM starts with a random 48-character API key (`VLLM_API_KEY`) and rejects any request without it.
- **Ollama has no API key.** Its URL (`https://<pod id>-11434.proxy.runpod.net`) is hard to guess but anyone who
  has it can use the server, and pull models, while the pod runs. Prefer vLLM for anything sensitive.
- SSH is off unless you pass `--ssh`. Then the pod installs `openssh-server` at start, exposes `22/tcp` on a
  public IP and accepts root login by key only: your local public key plus any keys in your RunPod account
  settings. `tunnel` and `ssh` pin the pod's host key on first connect.
- The key and pod id are stored in `~/.config/runpod-llm/<name>.json`, readable only by you (mode 600).
  Treat that file like a password. `RUNPOD_LLM_HOME` moves it.
- `HF_TOKEN`, when set, is passed to the pod as an environment variable and is visible in the RunPod console.

## Cost

| State | Billed |
|---|---|
| Running (`up`, `start`) | GPU per hour, plus storage |
| Stopped (`stop`) | Volume storage only |
| Terminated (`down`) | Nothing |

`runpod-llm status` shows the current cost per hour, uptime and how long your balance lasts; `runpod-llm balance`
and `runpod-llm list` show the whole account. There is no automatic shutdown: stop or
terminate the pod when you are done. If `up` times out or is interrupted, the pod may already exist and be
billing; `runpod-llm status` or `runpod-llm down` handles it.
