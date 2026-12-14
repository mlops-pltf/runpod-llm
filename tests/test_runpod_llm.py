import json

import pytest

import runpod_llm.pod as podmod
from runpod_llm import Pod, PodConfig, PodError
from runpod_llm.cli import main
from runpod_llm.presets import parsers_for


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNPOD_LLM_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("RUNPOD_API_KEY", "test")
    return tmp_path / "state"


@pytest.fixture
def fake_runpod(monkeypatch):
    calls = []

    def rest_create(body):
        calls.append(body)
        gpu = body["gpu"]["id"]
        if gpu == "busy" or (body["cloud"] == "SECURE" and gpu == "community-only"):
            raise podmod.NotPlaced("HTTP 400: could not be placed")
        if gpu == "forbidden":
            raise PodError("HTTP 401: unauthorized")
        return {"id": "abc123", "gpu": {"id": gpu, "count": 1}}

    monkeypatch.setattr(podmod, "_rest_create", rest_create)
    monkeypatch.setattr(podmod.runpod, "terminate_pod", lambda pid: calls.append(("terminate", pid)))
    return calls


def test_parsers_by_family():
    assert parsers_for("Qwen/Qwen3-32B-AWQ") == ("hermes", "qwen3")
    assert parsers_for("Qwen/Qwen3-Coder-30B-A3B-Instruct") == ("qwen3_coder", None)
    assert parsers_for("meta-llama/Llama-3.3-70B-Instruct") == ("llama3_json", None)
    assert parsers_for("some/unknown-model") == (None, None)


def test_vllm_args():
    args = " ".join(PodConfig().vllm_args())
    assert "--enable-auto-tool-choice --tool-call-parser hermes" in args and "--reasoning-parser qwen3" in args
    bare = PodConfig(model="some/unknown", tool_parser="auto", reasoning_parser=None).vllm_args()
    assert "--tool-call-parser" not in bare and "--reasoning-parser" not in bare
    assert PodConfig(extra_args=['--chat-template "a b"', "--max-num-seqs 8"]).vllm_args()[-4:] == [
        "--chat-template", "a b", "--max-num-seqs", "8"]
    with pytest.raises(PodError):
        PodConfig(cloud="ANY")


def test_create_falls_back_and_saves(fake_runpod, home):
    pod = Pod.create("t", PodConfig(gpus=["community-only", "NVIDIA L40S"]), log=lambda m: None)
    assert [(c["cloud"], c["gpu"]["id"]) for c in fake_runpod] == [("SECURE", "community-only"),
                                                                  ("SECURE", "NVIDIA L40S")]
    body = fake_runpod[-1]
    assert body["gpu"] == {"id": "NVIDIA L40S", "count": 1} and body["image"].startswith("vllm/")
    assert body["mounts"] == {"persistent": {"size": 60, "path": "/workspace"}} and body["disk"] == 30
    assert body["env"]["VLLM_API_KEY"] == pod.api_key and body["ports"] == ["8000/http"]
    assert "entrypoint" not in body and body["cmd"][:2] == ["--model", "Qwen/Qwen3-32B-AWQ"]  # image's entrypoint
    assert pod.gpu == "NVIDIA L40S" and pod.ssh_key is None
    saved = home / "t.json"
    assert json.loads(saved.read_text())["pod_id"] == "abc123" and oct(saved.stat().st_mode)[-3:] == "600"
    assert pod.base_url == "https://abc123-8000.proxy.runpod.net/v1"
    with pytest.raises(PodError, match="already exists"):
        Pod.create("t", PodConfig(), log=lambda m: None)


def test_create_tries_community_after_secure(fake_runpod):
    pod = Pod.create("t", PodConfig(gpus=["community-only"]), log=lambda m: None)
    assert [c["cloud"] for c in fake_runpod] == ["SECURE", "COMMUNITY"] and pod.gpu == "community-only"


def test_no_capacity(fake_runpod):
    with pytest.raises(PodError, match="capacity"):
        Pod.create("t", PodConfig(gpus=["busy"]), log=lambda m: None)
    assert Pod.names() == [] and [c["cloud"] for c in fake_runpod] == ["SECURE", "COMMUNITY"]
    with pytest.raises(PodError):
        Pod.create("c", PodConfig(gpus=["community-only"], cloud="SECURE"), log=lambda m: None)


def test_other_errors_are_not_reported_as_no_capacity(fake_runpod):
    with pytest.raises(PodError, match="401"):
        Pod.create("t", PodConfig(gpus=["forbidden", "NVIDIA L40S"]), log=lambda m: None)
    assert len(fake_runpod) == 1 and Pod.names() == []


def test_start_on_full_host_suggests_recreate(fake_runpod, capsys, monkeypatch):
    def resume(pod_id, gpu_count):
        raise podmod.runpod.error.QueryError("There are not enough free GPUs on the host machine to start this pod.")

    monkeypatch.setattr(Pod, "models", lambda self, timeout=10: ["m"])
    assert main(["up", "--name", "t"]) == 0
    monkeypatch.setattr(podmod.runpod, "resume_pod", resume)
    assert main(["start", "--name", "t"]) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err and "runpod-llm down --name t" in err and "runpod-llm up --name t" in err


def test_unreachable_api_says_so(monkeypatch):
    def fail(request, timeout):
        raise podmod.urllib.error.URLError("nodename nor servname provided")

    monkeypatch.setattr(podmod.urllib.request, "urlopen", fail)
    with pytest.raises(PodError, match="not reachable"):
        podmod._rest_create({"name": "x"})


def test_bad_name():
    with pytest.raises(PodError):
        Pod.path("../etc")


def test_env_formats():
    pod = Pod(name="t", pod_id="p1", api_key="k", model="Qwen/Qwen3-32B-AWQ", gpu="g")
    assert pod.env() == {"OPENAI_BASE_URL": "https://p1-8000.proxy.runpod.net/v1", "OPENAI_API_KEY": "k",
                         "OPENAI_MODEL": "Qwen/Qwen3-32B-AWQ"}
    assert pod.env("litellm", "APP_LLM_")["APP_LLM_MODEL"] == "hosted_vllm/Qwen/Qwen3-32B-AWQ"


def test_readiness_sends_user_agent(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, *a): return b'{"data": [{"id": "m"}]}'

    def urlopen(req, timeout):
        seen.update(req.headers)
        return Resp()

    monkeypatch.setattr(podmod.urllib.request, "urlopen", urlopen)
    assert Pod(name="t", pod_id="p", api_key="k", model="m", gpu="g").models() == ["m"]
    assert seen["User-agent"].startswith("runpod-llm/") and seen["Authorization"] == "Bearer k"


def test_cli_up_env_down(fake_runpod, capsys, monkeypatch):
    monkeypatch.setattr(Pod, "models", lambda self, timeout=10: ["m"])
    assert main(["up", "--name", "t", "--format", "litellm", "--prefix", "X_"]) == 0
    out = capsys.readouterr().out
    assert "X_MODEL=hosted_vllm/Qwen/Qwen3-32B-AWQ" in out and "X_API_BASE=https://abc123" in out
    assert main(["env", "--name", "t", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["base_url"].startswith("https://abc123")
    assert main(["down", "--name", "t"]) == 0
    assert ("terminate", "abc123") in fake_runpod and Pod.names() == []
    assert main(["status", "--name", "t"]) == 1


# -- ollama --------------------------------------------------------------------------------------------------------
def test_ollama_create(fake_runpod):
    pod = Pod.create("o", PodConfig(backend="ollama", gpus=["NVIDIA L40S"]), log=lambda m: None)
    call = fake_runpod[-1]
    assert call["image"].startswith("ollama/ollama:") and call["ports"] == ["11434/http"]
    assert call["cmd"] == ["serve"] and call["env"]["OLLAMA_MODELS"] == "/workspace/ollama"
    assert pod.model == "qwen3:32b" and pod.base_url == "https://abc123-11434.proxy.runpod.net/v1"
    assert Pod.load("o").backend == "ollama"
    assert pod.env("litellm") == {"MODEL": "ollama_chat/qwen3:32b", "API_BASE": "https://abc123-11434.proxy.runpod.net",
                                  "API_KEY": "ollama"}
    with pytest.raises(PodError):
        PodConfig(backend="ollama", extra_args=["--x"]).container("k")
    with pytest.raises(PodError):
        PodConfig(backend="tgi")


def test_old_record_defaults_to_vllm(home):
    home.mkdir(parents=True)
    (home / "old.json").write_text(json.dumps({"name": "old", "pod_id": "p", "api_key": "k", "model": "m", "gpu": "g"}))
    assert Pod.load("old").backend == "vllm" and Pod.load("old").base_url.endswith("-8000.proxy.runpod.net/v1")


def test_ollama_pull_streams(monkeypatch):
    seen, logs = {}, []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def __iter__(self):
            return iter([b'{"status": "pulling manifest"}\n', b"\n",
                         b'{"status": "pulling abc", "total": 100, "completed": 50}\n',
                         b'{"status": "success"}\n'])

    def urlopen(req, timeout):
        seen["url"], seen["body"] = req.full_url, json.loads(req.data)
        return Resp()

    monkeypatch.setattr(podmod.urllib.request, "urlopen", urlopen)
    Pod(name="t", pod_id="p", api_key="ollama", model="qwen3:8b", gpu="g", backend="ollama").pull(log=logs.append)
    assert seen == {"url": "https://p-11434.proxy.runpod.net/api/pull", "body": {"model": "qwen3:8b", "stream": True}}
    assert logs[-1] == "  qwen3:8b: success" and "  qwen3:8b: pulling abc 50%" in logs
    with pytest.raises(PodError):
        Pod(name="t", pod_id="p", api_key="k", model="m", gpu="g").pull()


def test_ollama_wait_ready_pulls(monkeypatch):
    pulled = []
    monkeypatch.setattr(Pod, "models", lambda self, timeout=10: [])
    monkeypatch.setattr(Pod, "pull", lambda self, model=None, log=print: pulled.append(self.model))
    Pod(name="t", pod_id="p", api_key="ollama", model="qwen3:8b", gpu="g", backend="ollama").wait_ready(log=print)
    assert pulled == ["qwen3:8b"]


# -- account -------------------------------------------------------------------------------------------------------
GPU_ROWS = [
    {"id": "NVIDIA L40S", "displayName": "L40S", "memoryInGb": 48, "secureCloud": True, "communityCloud": True,
     "securePrice": 0.86, "communityPrice": 0.79, "lowestPrice": {"stockStatus": "High"}},
    {"id": "NVIDIA H100", "displayName": "H100", "memoryInGb": 80, "secureCloud": True, "communityCloud": False,
     "securePrice": 2.99, "communityPrice": 2.5, "lowestPrice": {"stockStatus": None}},
    {"id": "NVIDIA RTX 4090", "displayName": "4090", "memoryInGb": 24, "secureCloud": False, "communityCloud": True,
     "securePrice": 0, "communityPrice": 0.34, "lowestPrice": {"stockStatus": "Low"}},
]


@pytest.fixture
def fake_api(monkeypatch):
    import runpod_llm.account as acct

    def query(q):
        if "gpuTypes" in q:
            return {"gpuTypes": GPU_ROWS}
        if "pods" in q:
            return {"myself": {"pods": [{"id": "abc123", "name": "runpod-llm-t", "desiredStatus": "RUNNING",
                                         "costPerHr": 0.79, "imageName": "x", "machine": {"gpuDisplayName": "L40S"},
                                         "runtime": None}]}}
        return {"myself": {"clientBalance": 10.0, "currentSpendPerHr": 0.5}}

    monkeypatch.setattr(acct, "_query", query)
    return acct


def test_gpus_filter_and_sort(fake_api):
    assert [g.id for g in fake_api.gpus()] == ["NVIDIA RTX 4090", "NVIDIA L40S"]
    assert [g.id for g in fake_api.gpus(min_vram=48, include_unavailable=True)] == ["NVIDIA L40S", "NVIDIA H100"]
    assert [g.id for g in fake_api.gpus("SECURE")] == ["NVIDIA L40S"]
    h100 = fake_api.gpus(include_unavailable=True)[-1]
    assert h100.community_price is None and h100.price("COMMUNITY") is None


def test_balance_hours(fake_api):
    bal = fake_api.balance()
    assert bal.hours_left() == 20 and bal.hours_left(2.0) == 5 and bal.hours_left(0) is None
    assert fake_api.fmt_hours(1.5) == "1h30m" and fake_api.fmt_hours(72) == "3.0d" and fake_api.fmt_hours(None) == "-"


def test_api_key_from_runpodctl_config(monkeypatch, tmp_path):
    import runpod_llm.account as acct

    monkeypatch.delenv("RUNPOD_API_KEY")
    monkeypatch.setattr(acct.runpod, "api_key", None)
    monkeypatch.setattr(acct.Path, "home", lambda: tmp_path)
    with pytest.raises(PodError):
        acct.api_key()
    (tmp_path / ".runpod").mkdir()
    (tmp_path / ".runpod" / "config.toml").write_text('apikey = "rpa_123"\napiurl = "https://api.runpod.io/graphql"\n')
    assert acct.api_key() == "rpa_123"


def test_cli_account_views(fake_api, fake_runpod, capsys):
    assert main(["balance"]) == 0
    assert "Balance $10.00" in (out := capsys.readouterr().out) and "Lasts 20h00m" in out
    assert main(["gpus", "--min-vram", "40"]) == 0
    out = capsys.readouterr().out
    assert "NVIDIA L40S" in out and "12h39m" in out and "RTX 4090" not in out  # $10 at $0.79/h
    Pod.create("t", PodConfig(gpus=["NVIDIA L40S"]), log=lambda m: None)
    Pod(name="gone", pod_id="zzz", api_key="k", model="m", gpu="g").save()
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "abc123" in out and out.splitlines()[1].rstrip().endswith("t") and "'gone' points at zzz" in out


# -- ssh -----------------------------------------------------------------------------------------------------------
@pytest.fixture
def ssh_key(tmp_path):
    key = tmp_path / "id_test"
    key.write_text("private")
    (tmp_path / "id_test.pub").write_text("ssh-ed25519 AAAA test\n")
    return str(key)


def test_ssh_pod_runs_sshd_then_server(fake_runpod, ssh_key):
    pod = Pod.create("s", PodConfig(ssh_key=ssh_key), log=lambda m: None)
    body = fake_runpod[-1]
    assert body["ports"] == ["8000/http", "22/tcp"]
    assert body["env"]["RUNPOD_LLM_SSH_KEY"] == "ssh-ed25519 AAAA test" and "cmd" not in body
    entry = body["entrypoint"]
    assert entry[:2] == ["bash", "-c"] and "/usr/sbin/sshd" in entry[2]
    assert "; exec python3 -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-32B-AWQ --port 8000 " in entry[2]
    assert Pod.load("s").ssh_key == ssh_key
    ollama = PodConfig(backend="ollama", ssh_key=ssh_key).container("ollama")[0][2]
    assert ollama.endswith("; exec ollama serve")
    with pytest.raises(PodError, match="public key"):
        PodConfig(ssh_key=ssh_key + "-missing").container("k")


def test_ssh_command_and_tunnel(monkeypatch, ssh_key, home):
    pod = Pod(name="s", pod_id="p", api_key="k", model="m", gpu="g", ssh_key=ssh_key)
    monkeypatch.setattr(Pod, "info", lambda self: {"runtime": {"ports": [
        {"ip": "10.0.0.1", "isIpPublic": False, "privatePort": 22, "publicPort": 22},
        {"ip": "1.2.3.4", "isIpPublic": True, "privatePort": 22, "publicPort": 40022}]}})
    cmd = pod.ssh_command()
    assert cmd[0] == "ssh" and cmd[-1] == "root@1.2.3.4" and cmd[cmd.index("-p") + 1] == "40022"
    assert f"UserKnownHostsFile={home / 's.known_hosts'}" in cmd
    started = []
    monkeypatch.setattr(podmod.subprocess, "Popen", lambda argv: started.append(argv) or "proc")
    assert pod.tunnel(9000) == "proc" and "9000:localhost:8000" in started[0] and "-N" in started[0]
    with pytest.raises(PodError, match="without --ssh"):
        Pod(name="n", pod_id="p", api_key="k", model="m", gpu="g").ssh_command()
    monkeypatch.setattr(Pod, "info", lambda self: {"runtime": None})
    with pytest.raises(PodError, match="no public SSH port"):
        pod.ssh_command()


def test_tunnel_env_uses_localhost():
    pod = Pod(name="t", pod_id="p", api_key="ollama", model="qwen3:8b", gpu="g", backend="ollama")
    assert pod.env("litellm", base_url="http://localhost:11434/v1")["API_BASE"] == "http://localhost:11434"


# -- config file ---------------------------------------------------------------------------------------------------
def test_config_files_merge(fake_runpod, home, tmp_path, monkeypatch, capsys):
    home.mkdir(parents=True)
    (home / "config.toml").write_text('cloud = "SECURE"\ngpu = ["NVIDIA A40", "NVIDIA L40S"]\nmax-len = 8192\n'
                                      '[pods.ol]\nbackend = "ollama"\nmodel = "qwen3:8b"\n')
    project = tmp_path / "repo"
    project.mkdir()
    (project / "runpod-llm.toml").write_text('max_len = 16384\n')
    monkeypatch.chdir(project)
    monkeypatch.setattr(Pod, "models", lambda self, timeout=10: ["m"])
    monkeypatch.setattr(Pod, "pull", lambda self, model=None, log=print: None)

    assert main(["up", "--name", "ol"]) == 0
    body = fake_runpod[-1]
    assert body["cloud"] == "SECURE" and body["gpu"]["id"] == "NVIDIA A40"
    assert body["image"].startswith("ollama/") and body["env"]["OLLAMA_CONTEXT_LENGTH"] == "16384"
    assert main(["up", "--name", "v", "--gpu", "NVIDIA H100", "--max-len", "4096"]) == 0
    body = fake_runpod[-1]
    assert body["gpu"]["id"] == "NVIDIA H100" and body["image"].startswith("vllm/")
    assert "4096" in body["cmd"]
    capsys.readouterr()
    assert main(["config", "--name", "ol"]) == 0
    out = capsys.readouterr().out
    assert "runpod-llm.toml" in out and 'backend = "ollama"' in out and "max_len = 16384" in out


def test_config_rejects_bad_values(home, capsys):
    home.mkdir(parents=True)
    (home / "config.toml").write_text('gpus = ["x"]\n')
    assert main(["config"]) == 1 and "unknown option 'gpus'" in capsys.readouterr().err
    (home / "config.toml").write_text('cloud = "ANY"\n')
    assert main(["balance"]) == 1 and "cloud must be one of" in capsys.readouterr().err
    (home / "config.toml").write_text('cloud = \n')
    assert main(["balance"]) == 1 and "config.toml" in capsys.readouterr().err
