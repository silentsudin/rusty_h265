"""Run the extra format checks for the encoder pipeline patch.

Usage: python3 docs/experiments/check-pipeline-formats.py BASE FAST
Requires ffmpeg. Runs each encoder against the same generated source.

For every format but 4:4:4 the patched encoder must reproduce BASE byte for
byte. The pre-fix threaded path assembled 4:4:4 chroma at half width, so its
threaded 4:4:4 output was neither sequential-equivalent nor deterministic;
for 4:4:4 the threaded output is instead compared with FAST's own
single-threaded (sequential) output, which is the reference.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path


FORMATS = ["yuv420p", "yuv420p10le", "yuv420p12le", "yuv422p", "yuv444p", "gray"]
OPTIONS = [
    "--qp 20", "--qp 34 --b-frames 2", "--qp 0", "--qp 51", "--wpp",
    "--weights", "--no-sao", "--tiles 2", "--bitrate 500", "--intra-period 1",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("fast", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        raw = Path(scratch) / "input.yuv"
        for fmt in FORMATS:
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                "testsrc2=s=256x160:rate=30", "-frames:v", "12", "-pix_fmt",
                fmt, "-f", "rawvideo", raw,
            ], check=True)
            for options in OPTIONS:
                def run(binary, threads, name):
                    output = Path(scratch) / name
                    subprocess.run([
                        binary.resolve(), raw, output, "--width", "256",
                        "--height", "160", "--input-format", fmt, "--refs", "4",
                        "--intra-period", "6", "--threads", str(threads),
                        *options.split(),
                    ], check=True, stdout=subprocess.DEVNULL)
                    data = output.read_bytes()
                    output.unlink()
                    return data

                threaded = run(args.fast, 4, "fast.hevc")
                if fmt == "yuv444p":
                    reference = run(args.fast, 1, "fast-1t.hevc")
                    if not threaded or threaded != reference:
                        raise RuntimeError(f"4:4:4 thread mismatch for {options}")
                else:
                    reference = run(args.base, 4, "base.hevc")
                    if not threaded or threaded != reference:
                        raise RuntimeError(f"output mismatch for {fmt} {options}")
            kind = "sequential-reference comparisons" if fmt == "yuv444p" else "comparisons"
            print(f"{fmt} passed {len(OPTIONS)} {kind}")


if __name__ == "__main__":
    main()
