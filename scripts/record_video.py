"""Play a trained policy's fights at normal speed with the game drawn, for recording a video.

    uv run python scripts/record_video.py runs/goopy_expert_ppo_v1/best_eval.pt --episodes 3
    uv run python scripts/record_video.py runs/goopy_ppo_bc_v1/latest.pt --capture ffmpeg --name normal_ppo
    uv run python scripts/record_video.py runs/goopy_expert_ppo_v1/best_eval.pt --capture ffmpeg --speed 4

Start Cuphead in the Goopy fight first. --speed N lets the game run N times faster (fps cap 60*N; the
fight itself is the same, frame by frame), so a 60 fps recording plays N times faster, as far as the
game keeps up with drawing 60*N frames a second (the log shows the speed it reached).

--capture none (default): record with your own recorder (e.g. NVIDIA App, Alt+F9; it also gets the
    sound). The script counts down, plays the fights and prints when each one starts and ends,
    counted from the end of the countdown, so the video can be cut.
--capture ffmpeg: one file per fight in videos/<name>/, named with result and hits; by default only
    won fights are kept. Video only (no loopback audio device here). It grabs the screen with Desktop
    Duplication (ddagrab), because grabbing the window itself (gdigrab) only returns a stale frame
    for this DirectX game, so nothing may cover the game window while recording.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from cuphead_rl import CupheadGoopyEnv
from cuphead_rl.dreamer import load_policy

ROOT = Path(__file__).resolve().parent.parent


def game_region(title: str):
    """Screen rectangle of the game window's client area and of the monitor it is on (physical pixels)."""
    import ctypes
    from ctypes import wintypes
    u = ctypes.windll.user32
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except OSError:
        pass
    hwnd = u.FindWindowW(None, title)
    if not hwnd:
        raise SystemExit(f"no window titled {title!r}: is the game running?")
    if u.IsIconic(hwnd):
        raise SystemExit("the game window is minimised")
    c = wintypes.RECT()
    u.GetClientRect(hwnd, ctypes.byref(c))
    pt = wintypes.POINT(0, 0)
    u.ClientToScreen(hwnd, ctypes.byref(pt))

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]
    mi = MONITORINFO()
    mi.cbSize = ctypes.sizeof(mi)
    u.GetMonitorInfoW(u.MonitorFromWindow(hwnd, 2), ctypes.byref(mi))
    m = mi.rcMonitor
    return (pt.x, pt.y, c.right, c.bottom), (m.left, m.top, m.right - m.left, m.bottom - m.top)


def find_output(width: int, height: int) -> int:
    """ddagrab numbers displays its own way: probe outputs for the one with the monitor's size."""
    for i in range(4):
        p = subprocess.run(["ffmpeg", "-hide_banner", "-f", "lavfi", "-i", f"ddagrab=output_idx={i}:framerate=1",
                            "-frames:v", "1", "-f", "null", "-"], capture_output=True, text=True)
        m = re.search(r"(\d{3,5})x(\d{3,5})", p.stderr)
        if p.returncode == 0 and m and (int(m.group(1)), int(m.group(2))) == (width, height):
            return i
    raise SystemExit(f"no display output of {width}x{height} found for ddagrab")


def ffmpeg_source(title: str) -> str:
    (x, y, w, h), (mx, my, mw, mh) = game_region(title)
    ch = min(h, w * 9 // 16) // 2 * 2  # cut the letterbox bars to 16:9
    w2 = w // 2 * 2
    idx = find_output(mw, mh)
    print(f"game area {w}x{h} at ({x},{y}) on display {idx} ({mw}x{mh}); recording {w2}x{ch}")
    return (f"ddagrab=output_idx={idx}:framerate=60:draw_mouse=0:video_size={w2}x{ch}:"
            f"offset_x={x - mx}:offset_y={y - my + (h - ch) // 2},hwdownload,format=bgra")


def start_ffmpeg(path: Path, src: str, encoder: str) -> subprocess.Popen:
    enc = (["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19"] if encoder == "nvenc"
           else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"])
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", src,
           *enc, "-pix_fmt", "yuv420p", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def stop_ffmpeg(ff: subprocess.Popen) -> str:
    try:
        ff.stdin.write(b"q")
        ff.stdin.flush()
    except OSError:
        pass
    try:
        _, err = ff.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        ff.kill()
        _, err = ff.communicate()
    return err.decode(errors="replace").strip()


def clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--capture", choices=["none", "ffmpeg"], default="none")
    ap.add_argument("--countdown", type=float, default=10.0, help="seconds before the first fight (--capture none)")
    ap.add_argument("--name", default=None, help="output folder under videos/ (--capture ffmpeg)")
    ap.add_argument("--keep", choices=["won", "all"], default="won", help="which fights to keep (--capture ffmpeg)")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--title", default="Cuphead", help="game window title")
    ap.add_argument("--tail", type=float, default=4.0, help="game seconds to keep playing after a fight ends")
    ap.add_argument("--speed", type=float, default=1.0, help="game speed while recording (1 = normal)")
    ap.add_argument("--encoder", choices=["nvenc", "x264"], default="nvenc")
    ap.add_argument("--port", type=int, default=50555)
    args = ap.parse_args()

    ffmpeg = args.capture == "ffmpeg"
    if ffmpeg:
        name = args.name or args.checkpoint.parent.name + (f"_{args.speed:g}x" if args.speed != 1 else "")
        out = ROOT / "videos" / name
        out.mkdir(parents=True, exist_ok=True)
        src = ffmpeg_source(args.title)

    policy = load_policy(args.checkpoint)
    rng = np.random.default_rng(args.seed)
    env = CupheadGoopyEnv(port=args.port, render_game=True, mute=False)
    env.client.configure(render=True, mute=False, fps_cap=int(round(60 * args.speed)))
    if not ffmpeg and args.countdown > 0:
        print(f"start your recorder now: the first fight begins in {args.countdown:.0f} s", flush=True)
        time.sleep(args.countdown)
    t0 = time.perf_counter()
    wins = 0
    try:
        for ep in range(1, args.episodes + 1):
            if ffmpeg:
                tmp = out / f"_recording_{ep:02d}.mp4"
                ff = start_ffmpeg(tmp, src, args.encoder)
                time.sleep(1.0)  # ffmpeg needs a moment before the first frame
                if ff.poll() is not None:
                    raise SystemExit("ffmpeg stopped: " + ff.stderr.read().decode(errors="replace"))
            start = time.perf_counter() - t0
            obs, info = env.reset()
            policy.reset()
            t_fight = time.perf_counter()
            done, hits, steps = False, 0.0, 0
            while not done:
                obs, r, term, trunc, info = env.step(policy.act(obs, rng, args.greedy))
                hits += info.get("hits_taken", 0.0)
                steps += 1
                done = term or trunc
            end = time.perf_counter() - t0
            reached = steps * 4 / 60 / max(time.perf_counter() - t_fight, 1e-6)
            for _ in range(int(args.tail * 15)):  # let the knockout animation play
                env.client.step(0, 4)
            won = bool(info["won"])
            wins += won
            tag = f"{'won' if won else 'lost'}_{int(hits)}hit_{steps * 4 / 60:.0f}s"
            line = (f"fight {ep}: {'WON' if won else 'lost'}, {int(hits)} hit(s), {steps * 4 / 60:.0f} s of fight, "
                    f"boss hp left {max(info['boss_hp_frac'], 0):.0%}, played at {reached:.1f}x")
            if ffmpeg:
                err = stop_ffmpeg(ff)
                if won or args.keep == "all":
                    final = out / f"{name}_{ep:02d}_{tag}.mp4"
                    tmp.replace(final)
                    line += f" -> {final.name}"
                else:
                    tmp.unlink(missing_ok=True)
                    line += " (not kept)"
                if err:
                    line += f"\nffmpeg: {err[-300:]}"
            else:
                line += f" | in the recording from {clock(start)} to {clock(end + args.tail / args.speed)}"
            print(line, flush=True)
    finally:
        env.close()
    print(f"done: {wins} of {args.episodes} won" + ("" if ffmpeg else "; you can stop the recorder now"))


if __name__ == "__main__":
    main()
