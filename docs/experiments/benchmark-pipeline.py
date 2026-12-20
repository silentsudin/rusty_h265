"""Repeat the fixed-tile comparison from the repository root.

python3 docs/experiments/benchmark-pipeline.py BASE FAST OUTPUT_DIRECTORY
Pass two release executable paths and a new directory. x265 and ffmpeg must
be on PATH. The script stops on any difference between the Rust streams.
"""

import argparse
import json
import importlib.util
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("fast", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cycles", type=int, help="four runs per cycle")
    parser.add_argument("--frames", type=int, default=30, help="continuous frames per generated clip")
    parser.add_argument("--threads", type=int, nargs="+", default=[8, 1])
    parser.add_argument("--clips", nargs="+", default=["mandelbrot", "testsrc2"],
                        choices=["mandelbrot", "testsrc2"])
    parser.add_argument("--repeat", type=int, default=1, help="copies of the generated input per encode")
    args = parser.parse_args()
    if min(args.frames, args.repeat, *args.threads) < 1:
        parser.error("frames, repeat and threads must be positive")
    if args.cycles is not None and args.cycles < 1:
        parser.error("cycles must be positive")
    spec = importlib.util.spec_from_file_location("bench", "tools/bench/encoder-vs-x265.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bench = vars(module)
    args.out.mkdir(parents=True, exist_ok=False)
    binaries = {"base": str(args.base.resolve()), "fast": str(args.fast.resolve())}
    arms = ["base", "fast", 22, 24]
    results = []
    for threads in args.threads:
        repetitions = 4 * (args.cycles or (2 if threads == 8 else 1))
        for clip in args.clips:
            module.FRAMES = args.frames
            module.RAW_SIZE = module.W * module.H * 3 // 2 * module.FRAMES
            raw = bench["ensure_clip"](clip, Path("target/bench/clips"))
            if args.repeat > 1:
                data = raw.read_bytes()
                raw = args.out / f"{clip}-repeated.yuv"
                with raw.open("wb") as dest:
                    for _ in range(args.repeat):
                        dest.write(data)
                del data
                module.FRAMES *= args.repeat
                module.RAW_SIZE *= args.repeat
            for mode in ("P", "B"):
                times = {arm: [] for arm in arms}
                paths = {arm: args.out / f"{clip}-{mode}-{threads}-{arm}.hevc" for arm in arms}
                baseline = None
                for i in range(repetitions):
                    shift = i % len(arms)
                    for arm in arms[shift:] + arms[:shift]:
                        path = paths[arm]
                        if arm in binaries:
                            cmd = bench["our_args"](binaries[arm], raw, path, mode, 26, threads, 1)
                        else:
                            cmd = bench["x265_args"]("x265", raw, path, mode, arm, threads, "medium")
                        times[arm].append(round(1000 * bench["run"](cmd), 2))
                        if arm in binaries:
                            data = path.read_bytes()
                            if baseline is None:
                                baseline = data
                            if data != baseline:
                                raise RuntimeError(f"bitstream changed at {path}, run {i + 1}")
                points = []
                for arm in ("fast", 22, 24):
                    metrics = bench["measure"](paths[arm], raw, "eval", args.out)
                    points.append(dict(qp=26 if arm == "fast" else arm,
                                       time=statistics.median(times[arm]), **metrics))
                candidate = points[0]
                matched = bench["interpolate_at_psnr"](points[1:], candidate["psnr"])
                if matched is None:
                    raise RuntimeError(f"x265 QP22–24 does not bracket {clip} {mode} PSNR")
                results.append(dict(clip=clip, frames=args.frames, repeat=args.repeat, threads=threads, mode=mode, wall_ms=times,
                                    candidate=candidate, x265=points[1:], matched=matched))
                (args.out / "paired.json").write_text(json.dumps(results, indent=2) + "\n")
                ratio = candidate["time"] / matched["time"]
                print(f"{clip} {threads}T {mode} candidate / x265 {ratio:.3f}", flush=True)


if __name__ == "__main__":
    main()
