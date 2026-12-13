"""Account-level views: API key, balance, GPU types with price and stock, every pod on the account."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import runpod
from runpod.api.graphql import run_graphql_query

from .pod import PodError

_RUNPODCTL_KEY = re.compile(r"""^\s*apikey\s*=\s*["']([^"']+)["']""", re.M)
_STOCK_RANK = {"High": 3, "Medium": 2, "Low": 1}


def api_key() -> str:
    """RUNPOD_API_KEY, else the runpod SDK's ~/.runpod/config.toml profile, else runpodctl's `apikey` there."""
    key = os.environ.get("RUNPOD_API_KEY") or runpod.api_key
    if not key:
        cfg = Path.home() / ".runpod" / "config.toml"
        found = _RUNPODCTL_KEY.search(cfg.read_text()) if cfg.exists() else None
        key = found.group(1) if found else None
    if not key:
        raise PodError("no RunPod API key: set RUNPOD_API_KEY (RunPod console → Settings → API Keys)")
    return key


def _query(query: str) -> dict:
    try:
        return run_graphql_query(query)["data"]
    except Exception as exc:  # the SDK raises its own error types and requests errors
        raise PodError(f"RunPod API: {exc}") from exc


@dataclass
class Balance:
    balance: float
    spend_per_hr: float

    def hours_left(self, rate: float | None = None) -> float | None:
        """Hours the balance lasts at `rate` $/h (default: the current spend); None when nothing is spending."""
        rate = self.spend_per_hr if rate is None else rate
        return self.balance / rate if rate > 0 else None


def balance() -> Balance:
    me = _query("query { myself { clientBalance currentSpendPerHr } }")["myself"]
    return Balance(balance=float(me["clientBalance"] or 0), spend_per_hr=float(me["currentSpendPerHr"] or 0))


@dataclass
class Gpu:
    id: str
    name: str
    vram_gb: int
    secure_price: float | None  # on-demand $/h for one GPU, None when not offered in that cloud
    community_price: float | None
    stock: str | None  # High, Medium, Low, or None when none is free right now

    def price(self, cloud: str = "ALL") -> float | None:
        prices = {"SECURE": [self.secure_price], "COMMUNITY": [self.community_price]}.get(
            cloud, [self.secure_price, self.community_price])
        return min((p for p in prices if p), default=None)

    @property
    def available(self) -> bool:
        return self.stock in _STOCK_RANK


def gpus(cloud: str = "ALL", min_vram: int = 0, include_unavailable: bool = False) -> list[Gpu]:
    """GPU types sorted by price for `cloud`, cheapest first."""
    rows = _query("""query { gpuTypes { id displayName memoryInGb secureCloud communityCloud securePrice
        communityPrice lowestPrice(input: {gpuCount: 1}) { stockStatus } } }""")["gpuTypes"]
    out = []
    for r in rows:
        gpu = Gpu(id=r["id"], name=r["displayName"], vram_gb=r["memoryInGb"] or 0,
                  secure_price=r["securePrice"] if r["secureCloud"] else None,
                  community_price=r["communityPrice"] if r["communityCloud"] else None,
                  stock=(r.get("lowestPrice") or {}).get("stockStatus"))
        if gpu.price(cloud) is None or gpu.vram_gb < min_vram or not (include_unavailable or gpu.available):
            continue
        out.append(gpu)
    return sorted(out, key=lambda g: (g.price(cloud), -g.vram_gb))


def pods() -> list[dict]:
    """Every pod on the account: id, name, desiredStatus, costPerHr, gpu name, uptime seconds."""
    rows = _query("""query { myself { pods { id name desiredStatus costPerHr imageName
        machine { gpuDisplayName } runtime { uptimeInSeconds } } } }""")["myself"]["pods"]
    return [{"id": r["id"], "name": r["name"], "status": r["desiredStatus"], "cost_per_hr": r["costPerHr"] or 0,
             "image": r["imageName"], "gpu": (r.get("machine") or {}).get("gpuDisplayName") or "",
             "uptime_s": (r.get("runtime") or {}).get("uptimeInSeconds") or 0} for r in rows]


def fmt_hours(hours: float | None) -> str:
    if hours is None:
        return "-"
    if hours >= 48:
        return f"{hours / 24:.1f}d"
    return f"{int(hours)}h{int(hours * 60) % 60:02d}m"
