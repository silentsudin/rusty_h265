"""Run the extra format checks for the encoder pipeline patch.

Usage: python3 docs/experiments/check-pipeline-formats.py BASE FAST
Requires ffmpeg. Runs each encoder against the same generated source.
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
                streams = []
                for i, binary in enumerate((args.base, args.fast)):
                    output = Path(scratch) / f"{i}.hevc"
                    subprocess.run([
                        binary.resolve(), raw, output, "--width", "256",
                        "--height", "160", "--input-format", fmt, "--refs", "4",
                        "--intra-period", "6", "--threads", "4", *options.split(),
                    ], check=True, stdout=subprocess.DEVNULL)
                    streams.append(output.read_bytes())
                    output.unlink()
                if not streams[0] or streams[0] != streams[1]:
                    raise RuntimeError(f"output mismatch for {fmt} {options}")
            print(f"{fmt} passed {len(OPTIONS)} comparisons")


if __name__ == "__main__":
    main()
