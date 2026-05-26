import os
import shutil
import subprocess
import sys
from pathlib import Path

MSCORE_CANDIDATES = [
    os.environ.get("MSCORE"),
    "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
    "/Applications/MuseScore 3.app/Contents/MacOS/mscore",
    shutil.which("mscore"),
    shutil.which("musescore"),
]


def find_mscore():
    for path in MSCORE_CANDIDATES:
        if path and Path(path).exists():
            return path
    print(
        "MuseScore CLI not found. Install MuseScore 4 from "
        "https://musescore.org/download, or set the MSCORE env var to its "
        "mscore binary."
    )
    sys.exit(1)


def main():
    if len(sys.argv) < 2:
        print("Usage: python to_score.py <input.mid> [output_basename]")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    base = Path(sys.argv[2]) if len(sys.argv) > 2 else input_path.with_suffix("")

    mscore = find_mscore()
    print(f"Using MuseScore: {mscore}")

    for ext in ("musicxml", "pdf"):
        out = base.with_suffix(f".{ext}")
        print(f"Converting -> {out}")
        # MuseScore 4's macOS CLI often writes the file correctly but then
        # aborts (SIGABRT) during teardown, returning nonzero. Judge success
        # by the output file, not the exit code.
        result = subprocess.run(
            [mscore, "-o", str(out), str(input_path)],
            capture_output=True,
            text=True,
        )
        if not out.exists() or out.stat().st_size == 0:
            print(f"Conversion failed; no output produced for {out}.")
            print(result.stderr[-2000:])
            sys.exit(1)

    print("Done.")


if __name__ == "__main__":
    main()
