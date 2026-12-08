"""Delete all files under **/chop_data/spectrograms/* beneath a parent directory."""
import argparse
from pathlib import Path


def delete_chop_spectrograms(parent_dir, dry_run=False):
    """Delete every file under any `chop_data/spectrograms` dir below parent_dir.

    Directories themselves are kept; symlinks are unlinked, never followed.
    Returns the number of files deleted (or that would be, if dry_run).
    """
    parent = Path(parent_dir)
    count = 0
    for spec_dir in parent.rglob("chop_data/spectrograms"):
        if not spec_dir.is_dir():
            continue
        for f in spec_dir.rglob("*"):
            if f.is_file() or f.is_symlink():
                if not dry_run:
                    f.unlink()
                count += 1
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parent_dir", nargs="?", default="/home/labs/yardenc/vak/data")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    n = delete_chop_spectrograms(a.parent_dir, a.dry_run)
    print(f"{'Would delete' if a.dry_run else 'Deleted'} {n} files")
