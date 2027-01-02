"""Build the match_sync_autocrop PyO3 abi3 extension and copy it into plugins/match_sync/."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "crates" / "match_sync_autocrop" / "Cargo.toml"
RELEASE_DIR = ROOT / "crates" / "match_sync_autocrop" / "target" / "release"
DEST_DIR = ROOT / "plugins" / "match_sync"


def built_library_path() -> tuple[Path, Path]:
    if sys.platform == "win32":
        return RELEASE_DIR / "_autocrop_rs.dll", DEST_DIR / "_autocrop_rs.pyd"
    if sys.platform == "darwin":
        return RELEASE_DIR / "lib_autocrop_rs.dylib", DEST_DIR / "_autocrop_rs.abi3.so"
    return RELEASE_DIR / "lib_autocrop_rs.so", DEST_DIR / "_autocrop_rs.abi3.so"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="Build the release binary without copying it into plugins/match_sync/.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Optional explicit output path for the compiled Python extension.",
    )
    args = parser.parse_args()

    cmd = ["cargo", "build", "--release", "--manifest-path", str(MANIFEST)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)

    src, default_dst = built_library_path()
    if not src.is_file():
        raise FileNotFoundError(f"Expected built library not found: {src}")

    if args.no_copy:
        print(f"Built {src} ({src.stat().st_size} bytes)")
        return 0

    dst = args.dest if args.dest is not None else default_dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Copied {src} -> {dst} ({dst.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
