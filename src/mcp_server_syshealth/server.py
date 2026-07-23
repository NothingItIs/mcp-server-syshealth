"""mcp-server-syshealth — read-only system health tools over MCP.

Every tool is local, read-only OS introspection: nothing here mutates state,
touches the network, or needs a credential. The single subprocess call
(``systemctl is-active``/``is-enabled``) uses list-args with a strict
unit-name allowlist pattern, because an MCP tool's string parameter is
effectively model-controlled input.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time

import psutil
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

mcp = FastMCP(name="System Health")

# systemd unit names: word characters plus the separators systemd itself allows.
# Deliberately strict — rejects spaces, slashes, and anything shell-meaningful.
_UNIT_RE = re.compile(r"^[a-zA-Z0-9_.@:\\-]+$")
_UNIT_SUFFIXES = (".service", ".timer", ".socket", ".mount", ".target", ".path")
_SYSTEMCTL_TIMEOUT = 5.0


class UptimeInfo(BaseModel):
    """How long the host has been up."""

    booted_at_epoch: float = Field(description="Boot time as a Unix timestamp (UTC)")
    uptime_seconds: float = Field(description="Seconds elapsed since boot")
    uptime_human: str = Field(description="Uptime as a short human string, e.g. '3d 4h 12m'")


class CpuInfo(BaseModel):
    """CPU utilisation snapshot."""

    percent: float = Field(description="Total CPU utilisation percent over the sample window")
    per_core_percent: list[float] = Field(description="Per-logical-core utilisation percent")
    cores_logical: int = Field(description="Logical core count")
    cores_physical: int | None = Field(description="Physical core count, if determinable")
    load_avg_1m: float = Field(description="1-minute load average")
    load_avg_5m: float = Field(description="5-minute load average")
    load_avg_15m: float = Field(description="15-minute load average")


class MemoryInfo(BaseModel):
    """Physical memory and swap usage."""

    total_bytes: int = Field(description="Total physical memory, in bytes")
    available_bytes: int = Field(description="Memory available for new work, in bytes")
    used_bytes: int = Field(description="Memory in use, in bytes")
    percent_used: float = Field(description="Percent of physical memory in use")
    swap_total_bytes: int = Field(description="Total swap, in bytes")
    swap_used_bytes: int = Field(description="Swap in use, in bytes")
    swap_percent_used: float = Field(description="Percent of swap in use")


class DiskInfo(BaseModel):
    """Disk usage for one mounted filesystem path."""

    path: str = Field(description="The path that was measured")
    total_bytes: int = Field(description="Filesystem size, in bytes")
    used_bytes: int = Field(description="Bytes in use")
    free_bytes: int = Field(description="Bytes free for unprivileged users")
    percent_used: float = Field(description="Percent of the filesystem in use")


class ServiceStatus(BaseModel):
    """systemd unit state, as reported by systemctl."""

    unit: str = Field(description="The unit that was queried (suffix normalised)")
    active: bool = Field(description="True when the unit state is 'active'")
    state: str = Field(description="Raw is-active output: active/inactive/failed/…")
    enabled: str = Field(description="Raw is-enabled output: enabled/disabled/static/…")


class Overview(BaseModel):
    """One-call summary of the host's health."""

    uptime: UptimeInfo
    cpu_percent: float = Field(description="Instantaneous total CPU percent")
    memory_percent_used: float = Field(description="Percent of physical memory in use")
    root_disk_percent_used: float = Field(description="Percent of '/' in use")
    process_count: int = Field(description="Number of running processes")


def _humanize(seconds: float) -> str:
    seconds = int(seconds)
    days, seconds = divmod(seconds, 86_400)
    hours, seconds = divmod(seconds, 3_600)
    minutes = seconds // 60
    parts = [f"{days}d" if days else "", f"{hours}h" if hours else "", f"{minutes}m"]
    return " ".join(p for p in parts if p)


def _uptime_info() -> UptimeInfo:
    booted = psutil.boot_time()
    up = time.time() - booted
    return UptimeInfo(booted_at_epoch=booted, uptime_seconds=up, uptime_human=_humanize(up))


@mcp.tool()
def get_uptime() -> UptimeInfo:
    """Get the host's boot time and uptime."""
    return _uptime_info()


@mcp.tool()
def get_cpu(sample_seconds: float = 0.5) -> CpuInfo:
    """Measure CPU utilisation over a short sample window.

    sample_seconds must be between 0.1 and 5.0 — long samples block the
    calling session for their full duration.
    """
    if not 0.1 <= sample_seconds <= 5.0:
        raise ToolError(f"sample_seconds must be between 0.1 and 5.0, got {sample_seconds!r}")
    per_core = psutil.cpu_percent(interval=sample_seconds, percpu=True)
    load1, load5, load15 = psutil.getloadavg()
    return CpuInfo(
        percent=round(sum(per_core) / len(per_core), 1),
        per_core_percent=per_core,
        cores_logical=psutil.cpu_count(logical=True) or len(per_core),
        cores_physical=psutil.cpu_count(logical=False),
        load_avg_1m=load1,
        load_avg_5m=load5,
        load_avg_15m=load15,
    )


@mcp.tool()
def get_memory() -> MemoryInfo:
    """Get current physical memory and swap usage."""
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    return MemoryInfo(
        total_bytes=vm.total,
        available_bytes=vm.available,
        used_bytes=vm.used,
        percent_used=vm.percent,
        swap_total_bytes=sw.total,
        swap_used_bytes=sw.used,
        swap_percent_used=sw.percent,
    )


@mcp.tool()
def get_disk(path: str = "/") -> DiskInfo:
    """Get disk usage for the filesystem containing `path`.

    The path must be absolute and must exist; the tool only reads usage
    statistics — it never lists or opens files.
    """
    if not path.startswith("/"):
        raise ToolError(f"path must be absolute, got {path!r}")
    if not os.path.exists(path):
        raise ToolError(f"path does not exist: {path!r}")
    du = psutil.disk_usage(path)
    return DiskInfo(
        path=path, total_bytes=du.total, used_bytes=du.used,
        free_bytes=du.free, percent_used=du.percent,
    )


@mcp.tool()
def get_service_status(unit: str) -> ServiceStatus:
    """Get the systemd active/enabled state of one unit (e.g. 'docker' or 'nginx.service').

    Read-only: this calls `systemctl is-active` / `is-enabled` and reports
    what they say. Unknown units come back state='inactive' rather than as
    an error, matching systemctl's own behaviour.
    """
    unit = unit.strip()
    if not unit or not _UNIT_RE.match(unit):
        raise ToolError(f"invalid unit name: {unit!r}")
    if not unit.endswith(_UNIT_SUFFIXES):
        unit += ".service"
    if shutil.which("systemctl") is None:
        raise ToolError("systemctl is not available on this host")

    def _ask(verb: str) -> str:
        try:
            out = subprocess.run(
                ["systemctl", verb, "--", unit],
                capture_output=True, text=True, timeout=_SYSTEMCTL_TIMEOUT,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolError(f"systemctl {verb} timed out after {_SYSTEMCTL_TIMEOUT}s") from exc
        return (out.stdout.strip() or out.stderr.strip() or "unknown").splitlines()[0]

    state = _ask("is-active")
    enabled = _ask("is-enabled")
    return ServiceStatus(unit=unit, active=state == "active", state=state, enabled=enabled)


@mcp.tool()
def get_overview() -> Overview:
    """Get a one-call health summary: uptime, CPU, memory, root disk, process count."""
    return Overview(
        uptime=_uptime_info(),
        cpu_percent=psutil.cpu_percent(interval=0.2),
        memory_percent_used=psutil.virtual_memory().percent,
        root_disk_percent_used=psutil.disk_usage("/").percent,
        process_count=len(psutil.pids()),
    )
