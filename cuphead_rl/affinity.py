"""CPU placement for several game instances on one machine (Windows).

Measured on the Ryzen 9 8945HX (2 CCDs, each 8 cores / 16 logical processors with its own L3 cache),
random play, steps/s summed over instances (scripts/bench_random.py, 2026-12-14):
    1 game: 162 unpinned, 198 pinned     2 games: 237 unpinned, 360 one per CCD
    3 games: 323 unpinned, 535 pinned (CCD0 cores 0-3, CCD0 cores 4-7, CCD1)
The client and the game hand every step over through shared memory with a spin wait; when Windows puts
the two on different CCDs, every hand-over crosses the L3 caches. So each game and the Python process
that drives it are pinned to the same block of cores, and the blocks of different games do not overlap.
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from ctypes import wintypes

_RELATION_CORE, _RELATION_CACHE = 0, 2


def _records(relation: int) -> list[bytes]:
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    n = wintypes.DWORD(0)
    k.GetLogicalProcessorInformationEx(relation, None, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    if not k.GetLogicalProcessorInformationEx(relation, buf, ctypes.byref(n)):
        raise OSError(ctypes.get_last_error(), "GetLogicalProcessorInformationEx failed")
    raw, out, off = buf.raw[:n.value], [], 0
    while off < len(raw):
        size = int.from_bytes(raw[off + 4:off + 8], "little")
        out.append(raw[off:off + size])
        off += size
    return out


def topology() -> tuple[list[int], list[int]]:
    """(L3 groups, cores): bitmasks of the logical processors sharing an L3 cache, and of each physical
    core (SMT siblings), in processor-group 0. Falls back to one group of all CPUs, one core per CPU."""
    n = os.cpu_count() or 1
    try:
        l3 = sorted({int.from_bytes(r[40:48], "little") for r in _records(_RELATION_CACHE) if r[8] == 3})
        cores = sorted(int.from_bytes(r[32:40], "little") for r in _records(_RELATION_CORE))
        if l3 and cores:
            return l3, cores
    except (OSError, AttributeError, ValueError):
        pass
    return [(1 << n) - 1], [1 << i for i in range(n)]


def blocks(n: int) -> list[int]:
    """Affinity masks for n game instances: spread over the L3 groups (instance 0 -> group 0, 1 -> group 1,
    2 -> group 0, ...), each group's cores split into equal contiguous blocks, one per instance there.
    E.g. 2 CCDs x 8 cores: n=2 -> 0-15 | 16-31; n=3 -> 0-7, 16-31, 8-15; n=4 -> 0-7, 16-23, 8-15, 24-31."""
    groups, cores = topology()
    per = [[c for c in cores if c & g == c] for g in groups]
    count = [n // len(groups) + (1 if gi < n % len(groups) else 0) for gi in range(len(groups))]
    split: list[list[int]] = []
    for gi, cs in enumerate(per):
        k = max(count[gi], 1)
        parts = []
        for j in range(k):
            lo, hi = j * len(cs) // k, (j + 1) * len(cs) // k
            chosen = cs[lo:hi] or [cs[j % len(cs)]]  # more instances than cores: blocks share cores
            m = 0
            for c in chosen:
                m |= c
            parts.append(m)
        split.append(parts)
    out, used = [], [0] * len(groups)
    for i in range(n):
        gi = i % len(groups)
        out.append(split[gi][used[gi]])
        used[gi] += 1
    return out


def describe(mask: int) -> str:
    """'0-7' style list of the CPUs in a mask."""
    cpus = [i for i in range(mask.bit_length()) if mask >> i & 1]
    runs, start = [], None
    for j, c in enumerate(cpus):
        if start is None:
            start = c
        if j + 1 == len(cpus) or cpus[j + 1] != c + 1:
            runs.append(f"{start}" if start == c else f"{start}-{c}")
            start = None
    return ",".join(runs)


def pin_pid(pid: int, mask: int) -> bool:
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    h = k.OpenProcess(0x0200 | 0x0400, False, int(pid))  # PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION
    if not h:
        return False
    try:
        return bool(k.SetProcessAffinityMask(h, mask))
    finally:
        k.CloseHandle(h)


def pin_self(mask: int) -> bool:
    return pin_pid(os.getpid(), mask)


def game_pid(port: int) -> int | None:
    """The process listening on 127.0.0.1:port (the game with -rlport port)."""
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=20,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        f = line.split()
        if len(f) >= 5 and f[1].endswith(f":{port}") and f[3].upper() == "LISTENING":
            return int(f[4])
    return None


def pin_pair(port: int, mask: int, log=print) -> None:
    """Pins this process and the game on `port` to `mask`."""
    me = pin_self(mask)
    pid = game_pid(port)
    game = pid is not None and pin_pid(pid, mask)
    log(f"[port {port}] CPUs {describe(mask)}: this process {'pinned' if me else 'NOT pinned'}, "
        f"game {'pid %d pinned' % pid if game else 'NOT pinned (not found)' if pid is None else 'NOT pinned'}")


def parse_ports(spec: str) -> list[int]:
    """'50555,50556' or '50555-50558' (or a mix) -> list of ports."""
    ports: list[int] = []
    for part in re.split(r"[,\s]+", spec.strip()):
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            ports += list(range(a, b + 1))
        else:
            ports.append(int(part))
    if len(set(ports)) != len(ports):
        raise ValueError(f"duplicate ports in {spec!r}")
    return ports


if __name__ == "__main__":
    g, c = topology()
    print(f"L3 groups: {[describe(m) for m in g]}; {len(c)} cores")
    for n in range(1, int(sys.argv[1]) + 1 if len(sys.argv) > 1 else 7):
        print(n, [describe(m) for m in blocks(n)])
