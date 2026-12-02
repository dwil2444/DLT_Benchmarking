"""Install the saved answers used to reproduce the paper."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory

from reproduction.paper_figures import FIGURES, paired_inputs


def extract_bundle(archive_path: Path, staging: Path) -> None:
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if (
                parts[:1] != ("chatjson",)
                or ".." in parts
                or "\\" in member.name
                or ":" in member.name
            ):
                raise ValueError(f"Expected a path under chatjson/ in the archive, got {member.name!r}")

            path = staging.joinpath(*parts[1:])
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile() and len(parts) > 1:
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, path.open("xb") as destination:
                    shutil.copyfileobj(source, destination)
            else:
                raise ValueError(f"Expected a regular file or directory in the archive, got {member.name!r}")


def install_bundle(archive: Path, destination: Path) -> None:
    with FIGURES.open(encoding="utf-8") as handle:
        runs = json.load(handle)["surprisal"]

    if destination.exists() or destination.is_symlink():
        try:
            paired_inputs(runs, destination)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Existing bundle at {destination} failed verification. "
                             f"Choose a new ANSWER_DIR. {exc}") from exc
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".answer-bundle-") as temporary:
            staging = Path(temporary) / "chatjson"
            staging.mkdir()
            extract_bundle(archive, staging)
            paired_inputs(runs, staging)
            try:
                staging.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
                # Another invocation may have installed the bundle first.
                paired_inputs(runs, destination)

    print(f"Verified {2 * len(runs)} paper answers in {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="tar.gz with a top-level chatjson/ directory")
    parser.add_argument("--answers-dir", type=Path, required=True, help="destination for the extracted answers")
    args = parser.parse_args()
    try:
        install_bundle(args.archive, args.answers_dir)
    except (OSError, ValueError, tarfile.TarError, EOFError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
