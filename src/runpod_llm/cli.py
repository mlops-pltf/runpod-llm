"""runpod-llm: a private, OpenAI-compatible LLM server (vLLM or Ollama) on a RunPod GPU pod.

    export RUNPOD_API_KEY=...            # RunPod console → Settings → API Keys
    runpod-llm balance                   # credit left, spend per hour, how long it lasts
    runpod-llm gpus [--min-vram 48]      # GPU types in stock, $/hour, how long your balance lasts on each
    runpod-llm up                        # create the pod, wait until the model answers, print the client settings
    runpod-llm up --backend ollama --pick   # Ollama instead of vLLM; choose the GPUs from a list
    runpod-llm status                    # state, cost per hour, uptime, whether the model answers
    runpod-llm env [--format litellm]    # print the client settings again
    runpod-llm stop                      # stop GPU billing; the volume with the weights stays
    runpod-llm start                     # resume a stopped pod
    runpod-llm down                      # terminate: pod and volume gone, billing ends
    runpod-llm list                      # every pod on the account, with the names this machine gave them
    runpod-llm pull MODEL                # ollama: download another model onto the pod
    runpod-llm up --ssh                  # also start sshd on the pod, then:
    runpod-llm tunnel                    # forward localhost:<port> to the server (prints localhost client settings)
    runpod-llm ssh                       # shell on the pod
    runpod-llm config                    # which config files apply and what they set

Defaults for any option can live in ~/.config/runpod-llm/config.toml and ./runpod-llm.toml; see `config`.

A running pod bills per hour until `stop` or `down`. Use --name to keep several pods apart.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__, account, config
from .pod import BACKENDS, CLOUDS, DEFAULT_GPUS, DEFAULT_MODELS, IMAGES, PORTS, Pod, PodConfig, PodError, default_ssh_key


class _Repeat(argparse.Action):
    """Like action="append", but values given on the command line replace a list from the config file."""

    def __call__(self, parser, namespace, value, option_string=None):
        items = getattr(namespace, self.dest)
        setattr(namespace, self.dest, [value] if items is self.default or items is None else [*items, value])


def _print_env(pod: Pod, fmt: str, prefix: str, base_url: str | None = None) -> None:
    if fmt == "json":
        print(json.dumps({"base_url": base_url or pod.base_url, "api_key": pod.api_key, "model": pod.model}, indent=2))
        return
    for key, value in pod.env(fmt, prefix, base_url).items():
        print(f"{key}={value}")


def _status(pod: Pod) -> None:
    info = pod.info()
    if not info:
        raise PodError(f"pod {pod.pod_id} not found on RunPod (terminated elsewhere?); `forget` removes the record")
    up = info.get("uptimeSeconds") or 0
    print(f"{pod.name}: pod {pod.pod_id}  {info.get('desiredStatus')}  {pod.gpu}  ${info.get('costPerHr')}/h  "
          f"uptime {up // 3600}h{up % 3600 // 60:02d}m")
    print(f"  {pod.backend} {pod.model}: {'answering' if pod.models() else 'not answering'} at {pod.base_url}")
    _balance_line()


def _balance_line() -> None:
    bal = account.balance()
    lasts = account.fmt_hours(bal.hours_left())
    print(f"  balance ${bal.balance:.2f}, spending ${bal.spend_per_hr:.3f}/h across the account, lasts {lasts}")


def _gpu_table(rows: list[account.Gpu], cloud: str, numbered: bool = False) -> None:
    bal = account.balance()
    print(f"{'#   ' if numbered else ''}{'GPU':<34} {'VRAM':>5} {'secure':>8} {'community':>9} {'stock':<6}  "
          f"lasts (${bal.balance:.2f})")
    money = lambda v: f"${v:.2f}" if v else "-"  # noqa: E731
    for i, g in enumerate(rows, 1):
        print(f"{f'{i:<3} ' if numbered else ''}{g.id:<34} {g.vram_gb:>3}GB {money(g.secure_price):>8} "
              f"{money(g.community_price):>9} {g.stock or '-':<6}  {account.fmt_hours(bal.hours_left(g.price(cloud)))}")


def _pick(cloud: str, min_vram: int) -> list[str]:
    if not sys.stdin.isatty():
        raise PodError("--pick needs a terminal; pass --gpu instead")
    rows = account.gpus(cloud, min_vram)
    if not rows:
        raise PodError(f"no GPU type with {min_vram}+ GB is in stock in {cloud} right now")
    _gpu_table(rows, cloud, numbered=True)
    answer = input("GPUs to try, in order (e.g. 1,3,4): ")
    try:
        return [rows[int(i) - 1].id for i in answer.replace(" ", "").split(",") if i]
    except (ValueError, IndexError):
        raise PodError(f"pick numbers between 1 and {len(rows)}, separated by commas") from None


def _parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    p = argparse.ArgumentParser(prog="runpod-llm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"runpod-llm {__version__}")
    p.add_argument("--config", help="config file to use instead of the default lookup")
    sub = p.add_subparsers(dest="cmd", required=True)

    def cmd(name: str, help: str, named: bool = True) -> argparse.ArgumentParser:
        s = sub.add_parser(name, help=help)
        if named:
            s.add_argument("--name", default="default", help="which pod (default: default)")
        return s

    up = cmd("up", "create the pod and wait until the model answers")
    up.add_argument("--backend", default="vllm", choices=BACKENDS, help="inference server (default vllm)")
    up.add_argument("--model", help="vLLM: Hugging Face id; ollama: library tag "
                                    f"(default {DEFAULT_MODELS['vllm']} / {DEFAULT_MODELS['ollama']})")
    up.add_argument("--gpu", action=_Repeat, help=f"GPU type id, repeatable, tried in order (default {', '.join(DEFAULT_GPUS)})")
    up.add_argument("--pick", action="store_true", help="choose the GPUs from a list of what is in stock")
    up.add_argument("--min-vram", type=int, default=0, help="with --pick, hide GPUs with less memory (GB)")
    up.add_argument("--cloud", default="ALL", choices=CLOUDS, help="ALL tries Secure Cloud first, then Community")
    up.add_argument("--max-len", type=int, default=32768, help="context length (default 32768)")
    up.add_argument("--volume-gb", type=int, default=60, help="volume for the weights (default 60)")
    up.add_argument("--image", help=f"container image (default {IMAGES['vllm']} / {IMAGES['ollama']})")
    up.add_argument("--tool-parser", default="auto", help="vLLM tool-call parser, 'auto' from the model, 'none' to disable")
    up.add_argument("--reasoning-parser", default="auto", help="vLLM reasoning parser, 'auto' from the model, 'none'")
    up.add_argument("--vllm-arg", action=_Repeat, default=[], help="extra vLLM argument, repeatable")
    up.add_argument("--ssh", action="store_true", help="start sshd on the pod for `tunnel` and `ssh` (public IP, 22/tcp)")
    up.add_argument("--ssh-key", help="private key for --ssh (default ~/.ssh/id_ed25519, id_ecdsa or id_rsa); implies --ssh")
    up.add_argument("--no-wait", action="store_true", help="return once the pod is created")
    up.add_argument("--timeout", type=int, default=1800, help="seconds to wait for the model (default 1800)")
    tunnel = cmd("tunnel", "forward a local port to the server on the pod (needs `up --ssh`)")
    tunnel.add_argument("--local-port", type=int, help="local port (default: the server's, 8000 or 11434)")
    for s in (up, cmd("env", "print the client settings"), tunnel):
        s.add_argument("--format", default="openai", choices=["openai", "litellm", "json"])
        s.add_argument("--prefix", default="", help="prefix for the variable names, e.g. MYAPP_")
    cmd("ssh", "open a shell on the pod (needs `up --ssh`)")
    cmd("config", "show the config files that apply and the options they set")
    cmd("status", "state, cost, uptime, whether the model answers")
    cmd("stop", "stop GPU billing, keep the volume")
    start = cmd("start", "resume a stopped pod")
    start.add_argument("--timeout", type=int, default=900)
    cmd("down", "terminate the pod and its volume")
    cmd("forget", "drop the local record of a pod that no longer exists")
    pull = cmd("pull", "ollama: download another model onto the pod")
    pull.add_argument("model", help="Ollama library tag, e.g. llama3.1:8b")
    cmd("list", "every pod on the account", named=False)
    cmd("balance", "credit left, spend per hour, how long it lasts", named=False)
    gpus = cmd("gpus", "GPU types in stock, price, how long your balance lasts on each", named=False)
    gpus.add_argument("--cloud", default="ALL", choices=CLOUDS)
    gpus.add_argument("--min-vram", type=int, default=0, help="hide GPUs with less memory (GB)")
    gpus.add_argument("--all", action="store_true", help="include GPU types that are out of stock")
    return p, sub.choices


def _parse(argv: list[str] | None) -> argparse.Namespace:
    """Parse twice: once to learn the command and --name, again with the config files' values as defaults."""
    p, subs = _parser()
    args = p.parse_args(argv)
    opts = config.options(getattr(args, "name", "default"), args.config)
    actions = {a.dest: a for s in subs.values() for a in s._actions if a.dest not in ("help", "name")}
    for key, value in opts.items():
        if key not in actions:
            raise PodError(f"config: unknown option {key!r}")
        if actions[key].choices and value not in actions[key].choices:
            raise PodError(f"config: {key} must be one of {', '.join(map(str, actions[key].choices))}")
    own = {a.dest for a in subs[args.cmd]._actions}
    subs[args.cmd].set_defaults(**{k: v for k, v in opts.items() if k in own})
    args = p.parse_args(argv)
    args.options = opts
    return args


def _list() -> None:
    local = {Pod.load(n).pod_id: n for n in Pod.names()}
    remote = account.pods()
    print(f"{'ID':<16} {'NAME':<28} {'STATUS':<10} {'GPU':<26} {'$/H':>6}  {'UPTIME':>7}  LOCAL NAME")
    for r in remote:
        print(f"{r['id']:<16} {r['name'][:28]:<28} {r['status']:<10} {r['gpu'][:26]:<26} {r['cost_per_hr']:>6.2f}  "
              f"{account.fmt_hours(r['uptime_s'] / 3600):>7}  {local.pop(r['id'], '')}")
    if not remote:
        print("(no pods on the account)")
    for pod_id, name in local.items():
        print(f"local record {name!r} points at {pod_id}, which no longer exists; `forget --name {name}` drops it")


def run(args: argparse.Namespace) -> None:
    if args.cmd == "config":
        files = config.paths(args.config)
        print("\n".join(f"file: {f}" for f in files) or "no config files (looked for ~/.config/runpod-llm/config.toml "
                                                       f"and ./{config.PROJECT_FILE})")
        for key, value in args.options.items():
            print(f"  {key} = {json.dumps(value)}")
        return
    if args.cmd == "forget":
        Pod.load(args.name).forget()
        print(f"Forgot {args.name}.")
        return
    if args.cmd == "env":
        _print_env(Pod.load(args.name), args.format, args.prefix)
        return

    import runpod

    runpod.api_key = account.api_key()
    log = lambda msg: print(msg, file=sys.stderr)  # noqa: E731  progress on stderr, settings on stdout

    if args.cmd == "list":
        _list()
    elif args.cmd == "balance":
        bal = account.balance()
        print(f"Balance ${bal.balance:.2f}")
        print(f"Spending ${bal.spend_per_hr:.3f}/h (running pods and storage)")
        print(f"Lasts {account.fmt_hours(bal.hours_left())} at this rate")
    elif args.cmd == "gpus":
        rows = account.gpus(args.cloud, args.min_vram, include_unavailable=args.all)
        _gpu_table(rows, args.cloud) if rows else print("No GPU type matches; try --all or a lower --min-vram.")
    elif args.cmd == "up":
        none = lambda v: None if v == "none" else v  # noqa: E731
        gpus = _pick(args.cloud, args.min_vram) if args.pick else args.gpu or list(DEFAULT_GPUS)
        cfg = PodConfig(backend=args.backend, model=args.model, gpus=gpus, cloud=args.cloud, max_len=args.max_len,
                        volume_gb=args.volume_gb, image=args.image, tool_parser=none(args.tool_parser),
                        reasoning_parser=none(args.reasoning_parser), extra_args=args.vllm_arg,
                        hf_token=os.environ.get("HF_TOKEN"),
                        ssh_key=args.ssh_key or (default_ssh_key() if args.ssh else None))
        pod = Pod.create(args.name, cfg, log=log)
        log(f"Pod {pod.pod_id} created on {pod.gpu}. Billing has started.")
        if pod.backend == "ollama":
            log("Note: Ollama has no API key; anyone with the URL can use the server while it runs.")
        if not args.no_wait:
            log("Waiting for the model (the first start downloads the weights, often 5-15 min) ...")
            log(f"Ready after {pod.wait_ready(args.timeout, log=log)}s.")
        _print_env(pod, args.format, args.prefix)
        log("When done: `runpod-llm stop` (keeps the weights) or `runpod-llm down` (removes everything).")
    elif args.cmd == "status":
        _status(Pod.load(args.name))
    elif args.cmd == "stop":
        pod = Pod.load(args.name)
        pod.stop()
        print(f"Pod {pod.pod_id} stopped. GPU billing ended; the volume is billed at storage rates until `down`.")
    elif args.cmd == "start":
        pod = Pod.load(args.name)
        pod.start()
        log(f"Pod {pod.pod_id} resuming. Billing has started.")
        log(f"Ready after {pod.wait_ready(args.timeout, log=log)}s.")
    elif args.cmd == "pull":
        Pod.load(args.name).pull(args.model, log=log)
        print(f"Pulled {args.model}; use it as the model name.")
    elif args.cmd == "tunnel":
        pod = Pod.load(args.name)
        local = args.local_port or PORTS[pod.backend]
        proc = pod.tunnel(local)
        _print_env(pod, args.format, args.prefix, base_url=f"http://localhost:{local}/v1")
        log(f"Tunnel open: localhost:{local} -> pod {pod.pod_id}. Ctrl+C closes it.")
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            log("Tunnel closed. The pod keeps running.")
            return
        raise PodError(f"ssh exited with code {code}")
    elif args.cmd == "ssh":
        os.execvp("ssh", Pod.load(args.name).ssh_command())
    elif args.cmd == "down":
        pod = Pod.load(args.name)
        pod.terminate()
        print(f"Pod {pod.pod_id} terminated.")


def main(argv: list[str] | None = None) -> int:
    try:
        run(_parse(argv))
    except PodError as exc:
        print(f"runpod-llm: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. The pod (if created) keeps running: `runpod-llm status` or `runpod-llm down`.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
