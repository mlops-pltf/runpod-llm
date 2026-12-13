# Python library

The CLI is a thin layer over two classes, so tests and scripts can manage a pod themselves.

```python
import runpod
from runpod_llm import Pod, PodConfig

runpod.api_key = "..."   # or set RUNPOD_API_KEY and read it yourself

pod = Pod.create("tests", PodConfig(model="Qwen/Qwen3-32B-AWQ", gpus=["NVIDIA L40S"]))
try:
    pod.wait_ready(timeout_s=1800)
    print(pod.base_url, pod.api_key, pod.models())
    ...                  # run your tests against pod.base_url
finally:
    pod.terminate()
```

## `PodConfig`

| Field | Default |
|---|---|
| `backend` | `"vllm"` or `"ollama"` |
| `model` | `None`: `Qwen/Qwen3-32B-AWQ` (vLLM) / `qwen3:32b` (Ollama) |
| `gpus` | L40S, RTX A6000, A40, RTX 6000 Ada |
| `cloud` | `ALL` |
| `max_len` | `32768` |
| `volume_gb`, `container_disk_gb` | `60`, `30` |
| `image` | `None`: `vllm/vllm-openai:v0.11.0` / `ollama/ollama:0.12.6` |
| `gpu_memory_utilization` | `0.92` |
| `tool_parser`, `reasoning_parser` | `"auto"` (from the model), a parser name, or `None` |
| `extra_args` | `[]` |
| `hf_token` | `None` |
| `ssh_key` | `None`; a private key path starts sshd on the pod (`default_ssh_key()` finds one in `~/.ssh`) |

## `Pod`

| Member | |
|---|---|
| `Pod.create(name, config, log=print)` | Create the pod (trying each GPU type) and save its record |
| `Pod.load(name)`, `Pod.names()` | Read saved records |
| `base_url`, `api_key`, `model`, `pod_id`, `gpu` | Connection details |
| `models()` | Model ids the server answers with, or `None` while it is not up |
| `pull(model, log)` | Ollama only: download a model onto the pod |
| `tunnel(local_port)` | `subprocess.Popen` running `ssh -L`; end it with `.terminate()` |
| `ssh_command(*args)` | ssh argv for the pod's public SSH port |
| `wait_ready(timeout_s, every_s, log)` | Seconds until ready; raises `PodError` on timeout |
| `info()` | RunPod's view of the pod (status, `costPerHr`, `uptimeSeconds`) |
| `stop()`, `start()`, `terminate()` | Lifecycle; `terminate()` also drops the record |
| `env(fmt, prefix, base_url=None)` | Client settings as a dict (`openai` or `litellm`); `base_url` e.g. for a tunnel |

## Account

```python
from runpod_llm import account

runpod.api_key = account.api_key()        # env, then ~/.runpod/config.toml
bal = account.balance()                    # .balance, .spend_per_hr, .hours_left(rate=None)
for gpu in account.gpus(min_vram=48):      # in stock, cheapest first
    print(gpu.id, gpu.price(), bal.hours_left(gpu.price()))
account.pods()                             # every pod on the account
```

Errors the caller should handle are raised as `PodError`.
