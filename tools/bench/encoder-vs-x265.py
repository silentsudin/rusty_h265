#!/usr/bin/env python3
"""Reproducible rusty_h265 encoder benchmark against stock x265.

Generates deterministic clips with ffmpeg, encodes them with both encoders at
matched GOP structure/QP/thread count, measures PSNR/SSIM with ffmpeg, and
writes JSON + Markdown summaries under --out (default target/bench/x265_compare).

No third-party Python packages are required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

W, H, FPS, FRAMES = 1280, 720, 30, 30
RAW_SIZE = W * H * 3 // 2 * FRAMES

CLIPS = {
    "testsrc2": "testsrc2=size=1280x720:rate=30",
    "mandelbrot": "mandelbrot=size=1280x720:rate=30:maxiter=100",
}

MODES = ["AI", "P", "B"]
MODE_TEXT = {"AI": "all-intra", "P": "P-only GOP30", "B": "B(2) GOP30"}
X265_MODE = {
    "AI": ["--keyint", "1", "--bframes", "0"],
    "P": ["--keyint", "30", "--min-keyint", "30", "--bframes", "0"],
    "B": ["--keyint", "30", "--min-keyint", "30", "--bframes", "2", "--b-adapt", "0", "--no-b-pyramid"],
}
OUR_MODE = {"AI": (1, 0), "P": (30, 0), "B": (30, 2)}


def run(cmd, timeout=1800):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"command failed rc={p.returncode}:\n  {' '.join(map(str, cmd))}\n{p.stderr.decode(errors='replace')[-2000:]}")
    return dt


def ensure_clip(name: str, clip_dir: Path) -> Path:
    path = clip_dir / f"{name}_{W}x{H}_{FRAMES}f.yuv"
    if path.exists() and path.stat().st_size == RAW_SIZE:
        return path
    clip_dir.mkdir(parents=True, exist_ok=True)
    src = CLIPS[name]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src,
           "-frames:v", str(FRAMES), "-pix_fmt", "yuv420p", "-f", "rawvideo", str(path)]
    run(cmd)
    if path.stat().st_size != RAW_SIZE:
        raise RuntimeError(f"generated clip {name} has {path.stat().st_size} bytes, expected {RAW_SIZE}")
    return path


def parse_psnr(stderr: str):
    m = re.search(r"PSNR y:([\d.]+) u:([\d.]+) v:([\d.]+) average:([\d.]+)", stderr)
    if not m:
        raise RuntimeError("could not parse ffmpeg psnr output:\n" + stderr[-1000:])
    return {"psnr_y": float(m.group(1)), "psnr": float(m.group(4))}


def parse_ssim(stderr: str):
    m = re.search(r"SSIM Y:([\d.]+) .*?All:([\d.]+)", stderr)
    return float(m.group(2)) if m else None


def measure(hevc: Path, raw: Path, tag: str, out_dir: Path):
    """Decode with ffmpeg and compute PSNR/SSIM against the raw source."""
    dec = out_dir / f"{tag}.dec.yuv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(hevc), "-f", "rawvideo",
                    "-pix_fmt", "yuv420p", str(dec)], check=True)
    if dec.stat().st_size != RAW_SIZE:
        raise RuntimeError(f"{tag}: decoded {dec.stat().st_size} bytes, expected {RAW_SIZE}")
    common = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}"]
    p = subprocess.run(["ffmpeg", "-hide_banner", *common, "-i", str(dec), *common, "-i", str(raw),
                        "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"],
                       capture_output=True, text=True, check=True)
    psnr = parse_psnr(p.stderr)
    s = subprocess.run(["ffmpeg", "-hide_banner", *common, "-i", str(dec), *common, "-i", str(raw),
                        "-lavfi", "[0:v][1:v]ssim", "-f", "null", "-"],
                       capture_output=True, text=True, check=True)
    psnr["ssim"] = parse_ssim(s.stderr)
    size = hevc.stat().st_size
    psnr["size"] = size
    psnr["kbps"] = size * 8 / (FRAMES / FPS) / 1000.0
    try:
        dec.unlink()
    except OSError:
        pass
    return psnr


def x265_thread_args(threads: int):
    if threads == 1:
        return ["--pools", "1", "--frame-threads", "1", "--lookahead-threads", "1"]
    return ["--pools", str(threads), "--frame-threads", str(threads), "--lookahead-threads", "1"]


def raw_high_detail(raw: Path) -> bool:
    """Mirror the encoder's sampled luma-gradient content probe."""
    with open(raw, "rb") as f:
        data = f.read(W * H)
    total = 0
    count = 0
    for y in range(0, H - 4, 4):
        row = y * W
        for x in range(0, W - 6, 4):
            a = data[row + x]
            b = data[row + x + 4]
            c = data[row + x + 1]
            d = data[row + x + 2]
            total += abs(a - b) + abs(c - d)
            count += 2
    return count > 0 and total / count > 2.0


def our_args(bin_path: str, raw: Path, out: Path, mode: str, qp: int, threads: int, tiles: int | None, extra=()):
    ip, bf = OUR_MODE[mode]
    tile_rows = 0
    if tiles is None:
        if threads <= 1:
            tiles = 1
        elif mode == "B":
            # Tile-free B runs: parallel B pictures still use the worker pool
            # and the tile boundaries cost the most compression here.
            tiles = 1
        elif raw_high_detail(raw):
            # The thorough high-detail profile is RD-sensitive: a tile grid
            # costs more than its parallelism gains on this clip.
            tiles = 1
        elif mode == "P":
            # Low-detail P-only: 4x2 rectangular tiles give eight workers
            # exactly one tile each and, with the early temporal-skip split
            # exit, measure +0.63% BD-rate (inside the 1% budget) while
            # improving 8T time over the older 3x3 grid.
            tiles = 4
            tile_rows = 2
        else:
            # Low-detail all-intra: 2x2 tiles stay well inside the target.
            tiles = 2
    tile_args = ["--tiles", str(tiles)]
    if tile_rows:
        tile_args += ["--tile-rows", str(tile_rows)]
    # x265 preset medium uses up to 3 reference pictures per list; our
    # encoder is given up to 4 (the thorough high-detail profile uses all 4,
    # low-detail B streams cap back to one reference).
    return [bin_path, str(raw), str(out), "--width", str(W), "--height", str(H), "--qp", str(qp),
            "--intra-period", str(ip), "--b-frames", str(bf), "--threads", str(threads),
            "--refs", "4", *tile_args, *extra]


def x265_args(bin_path: str, raw: Path, out: Path, mode: str, qp: int, threads: int, preset: str, extra=()):
    return [bin_path, "--input-res", f"{W}x{H}", "--fps", str(FPS), "--frames", str(FRAMES),
            "--no-progress", "--qp", str(qp), "--preset", preset, *X265_MODE[mode],
            *x265_thread_args(threads), *extra, "--output", str(out), str(raw)]


def interpolate_at_psnr(points, target):
    """Piecewise-linear x265 size/time at our target PSNR (larger PSNR = smaller QP)."""
    pts = sorted(points, key=lambda r: r["psnr"])
    for a, b in zip(pts, pts[1:]):
        if a["psnr"] <= target <= b["psnr"]:
            if b["psnr"] == a["psnr"]:
                f = 0.0
            else:
                f = (target - a["psnr"]) / (b["psnr"] - a["psnr"])
            size = math.exp(math.log(a["size"]) + (math.log(b["size"]) - math.log(a["size"])) * f)
            t = a["time"] + (b["time"] - a["time"]) * f
            return {"size": size, "time": t, "qp": a["qp"] + f * (b["qp"] - a["qp"])}
    return None


def interpolate_at_size(points, target_size):
    pts = sorted(points, key=lambda r: r["size"])
    for a, b in zip(pts, pts[1:]):
        if a["size"] <= target_size <= b["size"]:
            f = (math.log(target_size) - math.log(a["size"])) / (math.log(b["size"]) - math.log(a["size"]))
            psnr = a["psnr"] + f * (b["psnr"] - a["psnr"])
            t = a["time"] + f * (b["time"] - a["time"])
            return {"psnr": psnr, "time": t, "qp": a["qp"] + f * (b["qp"] - a["qp"])}
    return None


def polyfit(xs, ys, degree):
    """Least-squares polynomial fit (normal equations, Gaussian elimination)."""
    n = degree + 1
    a = [[sum(x ** (i + j) for x in xs) for j in range(n)] + [sum(y * x ** i for x, y in zip(xs, ys))] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        pv = a[col][col]
        a[col] = [v / pv for v in a[col]]
        for r in range(n):
            if r != col:
                f = a[r][col]
                a[r] = [v - f * w for v, w in zip(a[r], a[col])]
    return [a[i][n] for i in range(n)]


def polyval(coef, x):
    return sum(c * x ** i for i, c in enumerate(coef))


def bd_rate(ours, ref):
    """Bjontegaard BD-rate (%) of ours relative to ref over overlapping PSNR range.

    Integrates log10(rate) as a piecewise-linear function of PSNR. A global
    cubic fit through only 5-7 QP points is unstable when the two encoders'
    QP-to-PSNR curves have very different offsets (it extrapolated to +400% on
    a valid P sweep); piecewise interpolation stays monotone and robust.
    """
    def curve(points):
        pts = sorted((p["psnr"], math.log10(p["kbps"])) for p in points)
        return [p for p, _ in pts], [r for _, r in pts]

    def interp(xs, ys, x):
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        for i in range(1, len(xs)):
            if x <= xs[i]:
                t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
                return ys[i - 1] + (ys[i] - ys[i - 1]) * t
        return ys[-1]

    ox, oy = curve(ours)
    rx, ry = curve(ref)
    lo = max(ox[0], rx[0])
    hi = min(ox[-1], rx[-1])
    if hi <= lo:
        return None
    n = 2000
    acc = 0.0
    for i in range(n):
        y = lo + (hi - lo) * (i + 0.5) / n
        acc += interp(ox, oy, y) - interp(rx, ry, y)
    avg_log_rate_diff = acc / n
    return (10 ** avg_log_rate_diff - 1.0) * 100.0


def fmt_size(n):
    return f"{n:,.0f}"


def markdown_report(results, out_dir: Path):
    lines = ["# rusty_h265 vs stock x265 benchmark", ""]
    lines.append("Generated by `tools/bench/encoder-vs-x265.py`; raw data in `results.json`.")
    lines.append("")
    clips = sorted({r["clip"] for r in results["runs"]})
    for clip in clips:
        lines += [f"## Clip: `{clip}` ({W}x{H}x{FRAMES} @ {FPS} fps)", ""]
        for threads in sorted({r["threads"] for r in results["runs"] if r["clip"] == clip}):
            lines += [f"### {threads} thread{'s' if threads != 1 else ''}", ""]
            lines += ["| mode | QP | ours bytes | x265 bytes | ours PSNR | x265 PSNR | ours ms | x265 ms | speed x265/ours | x265-ours size |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for mode in MODES:
                for qp in sorted({r["qp"] for r in results["runs"] if r["clip"] == clip and r["threads"] == threads and r["mode"] == mode}):
                    o = next((r for r in results["runs"] if r["clip"] == clip and r["threads"] == threads and r["mode"] == mode and r["qp"] == qp and r["arm"] == "ours"), None)
                    x = next((r for r in results["runs"] if r["clip"] == clip and r["threads"] == threads and r["mode"] == mode and r["qp"] == qp and r["arm"] == "x265"), None)
                    if not o or not x:
                        continue
                    lines.append(f"| {MODE_TEXT[mode]} | {qp} | {fmt_size(o['size'])} | {fmt_size(x['size'])} | {o['psnr']:.2f} | {x['psnr']:.2f} | {o['time']*1000:.0f} | {x['time']*1000:.0f} | {o['time']/x['time']:.2f}x | {(x['size']/o['size']-1)*100:+.1f}% |")
            lines.append("")
        # Equal-PSNR comparison at our QP26 measurements (if x265 sweep covers them)
        lines += ["### Equal-PSNR comparison at our QP26 result (x265 interpolated over its QP sweep)", ""]
        lines += ["| mode | threads | our PSNR | our bytes | our ms | x265 bytes at same PSNR | x265 ms | x265 QP | size vs ours | speed |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for mode in MODES:
            for threads in sorted({r["threads"] for r in results["runs"] if r["clip"] == clip}):
                ours = [r for r in results["runs"] if r["clip"] == clip and r["threads"] == threads and r["mode"] == mode and r["arm"] == "ours"]
                xs = [r for r in results["runs"] if r["clip"] == clip and r["threads"] == threads and r["mode"] == mode and r["arm"] == "x265"]
                if not ours or len(xs) < 2:
                    continue
                o = next((r for r in ours if r["qp"] == 26), None)
                if not o:
                    continue
                eq = interpolate_at_psnr(xs, o["psnr"])
                if eq:
                    lines.append(f"| {MODE_TEXT[mode]} | {threads} | {o['psnr']:.2f} | {fmt_size(o['size'])} | {o['time']*1000:.0f} | {fmt_size(eq['size'])} | {eq['time']*1000:.0f} | {eq['qp']:.1f} | {(eq['size']/o['size']-1)*100:+.1f}% | {o['time']/eq['time']:.2f}x faster x265 |")
        lines.append("")
        # BD-rate table
        lines += ["### BD-rate (ours relative to x265; negative means ours is better)", ""]
        lines += ["| mode | threads | BD-rate |", "|---|---:|---:|"]
        for mode in MODES:
            for threads in sorted({r["threads"] for r in results["runs"] if r["clip"] == clip}):
                ours = [r for r in results["runs"] if r["clip"] == clip and r["threads"] == threads and r["mode"] == mode and r["arm"] == "ours"]
                xs = [r for r in results["runs"] if r["clip"] == clip and r["threads"] == threads and r["mode"] == mode and r["arm"] == "x265"]
                if len(ours) >= 2 and len(xs) >= 2:
                    bd = bd_rate(ours, xs)
                    if bd is not None:
                        lines.append(f"| {MODE_TEXT[mode]} | {threads} | {bd:+.2f}% |")
        lines.append("")
    if results.get("rc"):
        lines += ["## Rate control (target 2500 kbit/s, B(2) GOP30, 1 thread)", "",
                  "| arm | actual kbit/s | delta | PSNR | ms |", "|---|---:|---:|---:|---:|"]
        for r in results["rc"]:
            lines.append(f"| {r['arm']} | {r['kbps']:.0f} | {(r['kbps']/2500-1)*100:+.1f}% | {r['psnr']:.2f} | {r['time']*1000:.0f} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", default="testsrc2,mandelbrot")
    ap.add_argument("--modes", default="AI,P,B")
    ap.add_argument("--qps", default="20,22,24,26,28,30,32")
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--x265-reps", type=int, default=2)
    ap.add_argument("--our-bin", default="target/release/rusty_h265_enc")
    ap.add_argument("--x265-bin", default="/opt/local/bin/x265")
    ap.add_argument("--out", default="target/bench/x265_compare")
    ap.add_argument("--clip-dir", default="target/bench/clips")
    ap.add_argument("--resume", action="store_true", help="reuse prior results and existing output files")
    ap.add_argument("--rc", action="store_true", help="also run the 2500 kbit/s rate-control suite on testsrc2")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--our-extra", default="", help="extra args passed to our encoder")
    ap.add_argument("--x265-extra", default="", help="extra args passed to x265")
    a = ap.parse_args()

    clips = [c.strip() for c in a.clips.split(",") if c.strip()]
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    qps = [int(q) for q in a.qps.split(",") if q.strip()]
    threads_list = [int(t) for t in a.threads.split(",") if t.strip()]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_dir = Path(a.clip_dir)
    our_extra = a.our_extra.split() if a.our_extra else []
    x265_extra = a.x265_extra.split() if a.x265_extra else []

    results_path = out_dir / "results.json"
    results = {"runs": [], "rc": []}
    if a.resume and results_path.exists():
        results = json.loads(results_path.read_text())
    done = {(r["clip"], r["mode"], r["qp"], r["threads"], r["arm"]) for r in results["runs"]}

    def save():
        results_path.write_text(json.dumps(results, indent=1))

    for clip in clips:
        raw = ensure_clip(clip, clip_dir)
        for threads in threads_list:
            for mode in modes:
                for qp in qps:
                    # ours
                    key = (clip, mode, qp, threads, "ours")
                    if key not in done:
                        tag = f"{clip}_{mode}_q{qp}_{threads}T_ours"
                        hevc = out_dir / f"{tag}.hevc"
                        cmd = our_args(a.our_bin, raw, hevc, mode, qp, threads, None, our_extra)
                        t = run(cmd)
                        m = measure(hevc, raw, tag, out_dir)
                        r = {"clip": clip, "mode": mode, "qp": qp, "threads": threads, "arm": "ours",
                             "time": t, **m}
                        results["runs"].append(r)
                        done.add(key)
                        save()
                        print(f"OURS {clip} {mode} q{qp} {threads}T {t:.2f}s {m['size']}B {m['psnr']:.2f}dB", flush=True)
                    # x265
                    key = (clip, mode, qp, threads, "x265")
                    if key not in done:
                        tag = f"{clip}_{mode}_q{qp}_{threads}T_x265"
                        hevc = out_dir / f"{tag}.hevc"
                        cmd = x265_args(a.x265_bin, raw, hevc, mode, qp, threads, a.preset, x265_extra)
                        ts = [run(cmd) for _ in range(a.x265_reps)]
                        t = statistics.median(ts)
                        m = measure(hevc, raw, tag, out_dir)
                        r = {"clip": clip, "mode": mode, "qp": qp, "threads": threads, "arm": "x265",
                             "time": t, "times": ts, **m}
                        results["runs"].append(r)
                        done.add(key)
                        save()
                        print(f"X265 {clip} {mode} q{qp} {threads}T {t:.2f}s {m['size']}B {m['psnr']:.2f}dB", flush=True)

    if a.rc:
        raw = ensure_clip("testsrc2", clip_dir)
        rc_path = out_dir / "rc_results.json"
        if a.resume and rc_path.exists():
            results["rc"] = json.loads(rc_path.read_text())
        if not results["rc"]:
            def our_rc(arm, extra):
                tag = "ours_rc_" + arm.replace(" ", "_")
                hevc = out_dir / f"{tag}.hevc"
                cmd = [a.our_bin, str(raw), str(hevc), "--width", str(W), "--height", str(H), "--qp", "38",
                       "--intra-period", "30", "--b-frames", "2", "--bitrate", "2500", "--threads", "1", *extra]
                t = run(cmd)
                m = measure(hevc, raw, tag, out_dir)
                r = {"arm": "ours " + arm, "time": t, **m}
                results["rc"].append(r)
                print(f"RC ours {arm}: {t:.2f}s {m['kbps']:.0f}kbps {m['psnr']:.2f}dB", flush=True)
            def x265_rc(arm, extra):
                tag = "x265_rc_" + arm.replace(" ", "_")
                hevc = out_dir / f"{tag}.hevc"
                cmd = [a.x265_bin, "--input-res", f"{W}x{H}", "--fps", str(FPS), "--frames", str(FRAMES),
                       "--no-progress", "--preset", a.preset, *X265_MODE["B"], *x265_thread_args(1),
                       "--bitrate", "2500", *extra, "--output", str(hevc), str(raw)]
                t = run(cmd)
                m = measure(hevc, raw, tag, out_dir)
                r = {"arm": "x265 " + arm, "time": t, **m}
                results["rc"].append(r)
                print(f"RC x265 {arm}: {t:.2f}s {m['kbps']:.0f}kbps {m['psnr']:.2f}dB", flush=True)
            our_rc("single-pass ABR", [])
            our_rc("two-pass ABR", ["--two-pass"])
            our_rc("two-pass CBR", ["--two-pass", "--cbr"])
            x265_rc("single-pass ABR", [])
            stats = out_dir / "x265_rc.stats"
            for suffix in ("", ".cutree"):
                try:
                    (Path(str(stats) + suffix)).unlink()
                except FileNotFoundError:
                    pass
            p1 = out_dir / "x265_rc_TwoPass_ABR_pass1.hevc"
            p2 = out_dir / "x265_rc_TwoPass_ABR.hevc"
            base = [a.x265_bin, "--input-res", f"{W}x{H}", "--fps", str(FPS), "--frames", str(FRAMES),
                    "--no-progress", "--preset", a.preset, *X265_MODE["B"], *x265_thread_args(1),
                    "--bitrate", "2500", "--stats", str(stats)]
            t1 = run([*base, "--pass", "1", "--output", str(p1), str(raw)])
            t2 = run([*base, "--pass", "2", "--output", str(p2), str(raw)])
            m = measure(p2, raw, "x265_rc_TwoPass_ABR", out_dir)
            results["rc"].append({"arm": "x265 two-pass ABR", "time": t1 + t2, **m})
            print(f"RC x265 two-pass ABR: {t1+t2:.2f}s {m['kbps']:.0f}kbps {m['psnr']:.2f}dB", flush=True)
            rc_path.write_text(json.dumps(results["rc"], indent=1))
            save()

    save()
    if not a.no_report:
        md = markdown_report(results, out_dir)
        (out_dir / "summary.md").write_text(md)
        print(f"\nWrote {out_dir/'summary.md'} and {results_path}")


if __name__ == "__main__":
    main()
