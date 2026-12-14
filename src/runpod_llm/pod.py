"""Create, watch and remove a vLLM or Ollama pod on RunPod. Usable as a library; the CLI is a thin layer on top."""

from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import runpod

from . import __version__
from .presets import parsers_for

BACKENDS = ("vllm", "ollama")
IMAGES = {"vllm": "vllm/vllm-openai:v0.11.0", "ollama": "ollama/ollama:0.12.6"}
PORTS = {"vllm": 8000, "ollama": 11434}
# vLLM takes a Hugging Face id, Ollama a tag from its library (ollama.com/library).
DEFAULT_MODELS = {"vllm": "Qwen/Qwen3-32B-AWQ", "ollama": "qwen3:32b"}
IMAGE, PORT, DEFAULT_MODEL = IMAGES["vllm"], PORTS["vllm"], DEFAULT_MODELS["vllm"]
# Tried in order until one has capacity. 48 GB fits a 32B AWQ model with a 32k context.
DEFAULT_GPUS = ["NVIDIA L40S", "NVIDIA RTX A6000", "NVIDIA A40", "NVIDIA RTX 6000 Ada Generation"]
# RunPod's Cloudflare proxy rejects the default Python-urllib agent (error 1010).
USER_AGENT = f"runpod-llm/{__version__}"
# Pods are created through the REST API (v2; v1 at rest.runpod.io was retired on 2026-11-15): unlike the SDK's
# GraphQL call it can replace the image's entrypoint.
API_URL = "https://api.runpod.io/v2"
CLOUDS = ("ALL", "SECURE", "COMMUNITY")
# Neither image ships an SSH server: install one at start, then hand over to the inference server.
_SSHD = ("(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server >/dev/null"
         " && mkdir -p /root/.ssh /run/sshd && chmod 700 /root/.ssh"
         " && printf '%s\\n' \"$RUNPOD_LLM_SSH_KEY\" \"$PUBLIC_KEY\" > /root/.ssh/authorized_keys"
         " && chmod 600 /root/.ssh/authorized_keys && /usr/sbin/sshd)"
         " || echo 'runpod-llm: sshd setup failed' >&2; exec ")
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")


class PodError(RuntimeError):
    pass


class NotPlaced(PodError):
    """RunPod could not place the pod (no capacity for that GPU type and cloud); another one may work."""


def state_dir() -> Path:
    base = os.environ.get("RUNPOD_LLM_HOME") or Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "runpod-llm"
    return Path(base)


@dataclass
class PodConfig:
    backend: str = "vllm"
    model: str | None = None  # None: DEFAULT_MODELS[backend]
    gpus: list[str] = field(default_factory=lambda: list(DEFAULT_GPUS))
    cloud: str = "ALL"
    max_len: int = 32768
    volume_gb: int = 60
    container_disk_gb: int = 30
    image: str | None = None  # None: IMAGES[backend]
    gpu_memory_utilization: float = 0.92
    tool_parser: str | None = "auto"
    reasoning_parser: str | None = "auto"
    extra_args: list[str] = field(default_factory=list)
    hf_token: str | None = None
    ssh_key: str | None = None  # private key path; set to start sshd on the pod and expose 22/tcp

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise PodError(f"unknown backend {self.backend!r} ({' | '.join(BACKENDS)})")
        self.model = self.model or DEFAULT_MODELS[self.backend]
        self.image = self.image or IMAGES[self.backend]
        if self.cloud not in CLOUDS:
            raise PodError(f"unknown cloud {self.cloud!r} ({' | '.join(CLOUDS)})")

    def vllm_args(self) -> list[str]:
        tool, reasoning = parsers_for(self.model)
        tool = tool if self.tool_parser == "auto" else self.tool_parser
        reasoning = reasoning if self.reasoning_parser == "auto" else self.reasoning_parser
        args = ["--model", self.model, "--port", str(PORT), "--max-model-len", str(self.max_len),
                "--gpu-memory-utilization", str(self.gpu_memory_utilization), "--download-dir", "/workspace/hf"]
        if tool:
            args += ["--enable-auto-tool-choice", "--tool-call-parser", tool]
        if reasoning:
            args += ["--reasoning-parser", reasoning]
        for extra in self.extra_args:  # "--max-num-seqs 8" is one entry from the CLI
            args += shlex.split(extra)
        return args

    def container(self, api_key: str) -> tuple[list[str], list[str], dict[str, str]]:
        """Entrypoint ([] keeps the image's), start command and environment for the backend's image."""
        if self.backend == "ollama":
            if self.extra_args:
                raise PodError("extra vLLM arguments do not apply to the ollama backend")
            # Models live on the volume; keep_alive -1 keeps the loaded model in GPU memory between requests.
            cmd, server = ["serve"], ["ollama", "serve"]
            env = {"OLLAMA_HOST": f"0.0.0.0:{PORTS['ollama']}", "OLLAMA_MODELS": "/workspace/ollama",
                   "OLLAMA_KEEP_ALIVE": "-1", "OLLAMA_CONTEXT_LENGTH": str(self.max_len)}
        else:
            cmd = self.vllm_args()
            server = ["python3", "-m", "vllm.entrypoints.openai.api_server", *cmd]
            env = {"VLLM_API_KEY": api_key, "HF_HOME": "/workspace/hf"}
            if self.hf_token:
                env["HF_TOKEN"] = self.hf_token
        if not self.ssh_key:
            return [], cmd, env
        env["RUNPOD_LLM_SSH_KEY"] = _public_key(self.ssh_key)
        return ["bash", "-c", _SSHD + shlex.join(server)], [], env


def _public_key(private_key: str) -> str:
    pub = Path(private_key).expanduser().with_name(Path(private_key).name + ".pub")
    if not pub.exists():
        raise PodError(f"no public key at {pub}; create one with `ssh-keygen -t ed25519` or pass --ssh-key")
    return pub.read_text().strip()


def default_ssh_key() -> str:
    for name in ("id_ed25519", "id_ecdsa", "id_rsa"):
        key = Path.home() / ".ssh" / name
        if key.with_name(f"{name}.pub").exists():
            return str(key)
    raise PodError("no SSH key in ~/.ssh; create one with `ssh-keygen -t ed25519` or pass --ssh-key")


def _rest_create(body: dict) -> dict:
    req = urllib.request.Request(f"{API_URL}/pods", data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {runpod.api_key}", "User-Agent": USER_AGENT,
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:  # RFC 9457 problem details: {"title", "status", "detail"}
            problem = json.loads(raw)
            detail = problem.get("detail") or problem.get("title") or raw
        except ValueError:
            detail = raw
        # 400 is also a rule violation, but RunPod uses it for "could not be placed"; 409 for a full data center.
        error = NotPlaced if exc.code in (400, 409) else PodError
        raise error(f"HTTP {exc.code}: {str(detail)[:300]}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise PodError(f"RunPod API not reachable ({API_URL}): {exc}") from exc


@dataclass
class Pod:
    name: str
    pod_id: str
    api_key: str
    model: str
    gpu: str
    backend: str = "vllm"  # records written before 0.2 have no backend
    ssh_key: str | None = None

    @property
    def base_url(self) -> str:
        return f"https://{self.pod_id}-{PORTS[self.backend]}.proxy.runpod.net/v1"

    # -- state -------------------------------------------------------------------------------------------------
    @staticmethod
    def path(name: str) -> Path:
        if not _NAME.match(name):
            raise PodError("pod name: letters, digits, '.', '_' or '-', at most 40 characters")
        return state_dir() / f"{name}.json"

    def save(self) -> None:
        p = self.path(self.name)
        p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        p.write_text(json.dumps(asdict(self), indent=2))
        p.chmod(0o600)

    @classmethod
    def load(cls, name: str) -> "Pod":
        p = cls.path(name)
        if not p.exists():
            raise PodError(f"no pod named {name!r} (state in {state_dir()}); run `up` first")
        return cls(**json.loads(p.read_text()))

    @staticmethod
    def names() -> list[str]:
        return sorted(p.stem for p in state_dir().glob("*.json")) if state_dir().exists() else []

    def forget(self) -> None:
        self.path(self.name).unlink(missing_ok=True)
        self._known_hosts().unlink(missing_ok=True)

    # -- lifecycle ---------------------------------------------------------------------------------------------
    @classmethod
    def create(cls, name: str, config: PodConfig, log: Callable[[str], None] = print) -> "Pod":
        if cls.path(name).exists():
            raise PodError(f"pod {name!r} already exists; use `status`, `start` or `down`")
        # Ollama has no API key of its own; clients still need a non-empty one.
        api_key = secrets.token_hex(24) if config.backend == "vllm" else "ollama"
        entrypoint, cmd, env = config.container(api_key)
        ports = [f"{PORTS[config.backend]}/http"] + (["22/tcp"] if config.ssh_key else [])
        body = {"name": f"runpod-llm-{name}", "image": config.image, "disk": config.container_disk_gb,
                "mounts": {"persistent": {"size": config.volume_gb, "path": "/workspace"}}, "ports": ports, "env": env}
        # An empty entrypoint or command keeps the image's own; in the API, [] would clear it.
        body.update({key: value for key, value in (("entrypoint", entrypoint), ("cmd", cmd)) if value})
        # The API takes one GPU type and one cloud per request; ALL tries Secure Cloud first, then Community.
        for cloud in ("SECURE", "COMMUNITY") if config.cloud == "ALL" else (config.cloud,):
            for gpu_type in config.gpus:
                log(f"Requesting {gpu_type} ({cloud}) ...")
                try:
                    created = _rest_create({**body, "gpu": {"id": gpu_type, "count": 1}, "cloud": cloud})
                except NotPlaced as exc:
                    log(f"  not available: {exc}")
                    continue
                gpu = (created.get("gpu") or {}).get("id") or gpu_type
                pod = cls(name=name, pod_id=created["id"], api_key=api_key, model=config.model, gpu=gpu,
                          backend=config.backend, ssh_key=config.ssh_key)
                pod.save()
                return pod
        raise PodError("no GPU type in the list had capacity; try later, another --cloud, or other --gpu types")

    def info(self) -> dict | None:
        return runpod.get_pod(self.pod_id)

    def stop(self) -> None:
        runpod.stop_pod(self.pod_id)

    def start(self) -> None:
        try:
            runpod.resume_pod(self.pod_id, gpu_count=1)
        except runpod.error.QueryError as exc:
            # A stopped pod resumes only on its own host; once that host's GPU is taken it never comes back.
            if "not enough free gpu" in str(exc).lower():
                raise PodError(f"the GPU on pod {self.pod_id}'s host is taken, so it can't resume there. Recreate it on"
                               f" another host: `runpod-llm down --name {self.name}` then `runpod-llm up --name"
                               f" {self.name}` (the weights download again)") from exc
            raise PodError(f"RunPod API: {exc}") from exc

    def terminate(self) -> None:
        runpod.terminate_pod(self.pod_id)
        self.forget()

    # -- ssh ---------------------------------------------------------------------------------------------------
    def _known_hosts(self) -> Path:
        return state_dir() / f"{self.name}.known_hosts"

    def ssh_command(self, *args: str) -> list[str]:
        """ssh argv for the pod's public SSH port; the host key is pinned per pod on first use."""
        if not self.ssh_key:
            raise PodError(f"pod {self.name!r} was created without --ssh")
        ports = ((self.info() or {}).get("runtime") or {}).get("ports") or []
        ssh = next((p for p in ports if p["privatePort"] == 22 and p["isIpPublic"]), None)
        if not ssh:
            raise PodError("no public SSH port yet: the pod is stopped or still starting (sshd installs at start)")
        return ["ssh", "-i", str(Path(self.ssh_key).expanduser()), "-p", str(ssh["publicPort"]),
                "-o", f"UserKnownHostsFile={self._known_hosts()}", "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ServerAliveInterval=30", *args, f"root@{ssh['ip']}"]

    def tunnel(self, local_port: int | None = None) -> subprocess.Popen:
        """Forward localhost:local_port to the server on the pod; the caller ends it with .terminate()."""
        local = local_port or PORTS[self.backend]
        return subprocess.Popen(self.ssh_command("-N", "-o", "ExitOnForwardFailure=yes",
                                                 "-L", f"{local}:localhost:{PORTS[self.backend]}"))

    # -- readiness ---------------------------------------------------------------------------------------------
    def _request(self, url: str, body: dict | None = None) -> urllib.request.Request:
        return urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                      headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT,
                                               "Content-Type": "application/json"})

    def models(self, timeout: float = 10) -> list[str] | None:
        """Model ids the server answers with, or None while it is not up (Ollama: [] until a model is pulled)."""
        try:
            with urllib.request.urlopen(self._request(f"{self.base_url}/models"), timeout=timeout) as resp:
                return [m["id"] for m in json.load(resp)["data"] or []]
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
            return None

    def pull(self, model: str | None = None, log: Callable[[str], None] = print) -> None:
        """Ollama only: download a model onto the pod's volume (quick when it is already there)."""
        if self.backend != "ollama":
            raise PodError("pull is for the ollama backend; vLLM loads its one model at start")
        model = model or self.model
        # Streamed, so the proxy sees traffic during a long download instead of timing the request out.
        req = self._request(f"{self.base_url.removesuffix('/v1')}/api/pull", {"model": model, "stream": True})
        last = ""
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for line in filter(bytes.strip, resp):
                    event = json.loads(line)
                    if event.get("error"):
                        raise PodError(f"pull {model}: {event['error']}")
                    status, total = event.get("status", ""), event.get("total")
                    pct = f" {100 * event.get('completed', 0) // total}%" if total else ""
                    if f"{status}{pct}" != last and (not pct or pct.endswith("0%")):
                        log(f"  {model}: {status}{pct}")
                        last = f"{status}{pct}"
        except (urllib.error.URLError, TimeoutError) as exc:
            raise PodError(f"pull {model}: {exc}") from exc

    def wait_ready(self, timeout_s: int = 1800, every_s: int = 20, log: Callable[[str], None] = print) -> int:
        """Seconds until the model answered; PodError on timeout (the pod keeps running and billing)."""
        start = time.monotonic()
        while (elapsed := int(time.monotonic() - start)) < timeout_s:
            ids = self.models()
            if ids is not None and self.backend == "ollama":
                self.pull(log=log)
                return int(time.monotonic() - start)
            if ids:
                return elapsed
            log(f"  ... {elapsed}s")
            time.sleep(every_s)
        raise PodError(f"not ready after {timeout_s}s; the pod is still running and billing. Check its logs in the "
                       "RunPod console, then `status`, or `down` to terminate")

    # -- client settings ---------------------------------------------------------------------------------------
    def env(self, fmt: str = "openai", prefix: str = "", base_url: str | None = None) -> dict[str, str]:
        """Client settings; base_url overrides the proxy URL (e.g. http://localhost:8000/v1 through a tunnel)."""
        base_url = base_url or self.base_url
        if fmt == "openai":
            return {f"{prefix}OPENAI_BASE_URL": base_url, f"{prefix}OPENAI_API_KEY": self.api_key,
                    f"{prefix}OPENAI_MODEL": self.model}
        if fmt == "litellm" and self.backend == "ollama":
            return {f"{prefix}MODEL": f"ollama_chat/{self.model}", f"{prefix}API_BASE": base_url.removesuffix("/v1"),
                    f"{prefix}API_KEY": self.api_key}
        if fmt == "litellm":
            return {f"{prefix}MODEL": f"hosted_vllm/{self.model}", f"{prefix}API_BASE": base_url,
                    f"{prefix}API_KEY": self.api_key}
        raise PodError(f"unknown env format {fmt!r} (openai | litellm)")
