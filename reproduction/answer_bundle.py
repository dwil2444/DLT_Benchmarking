"""Install the saved answers used to reproduce the paper."""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory

from reproduction.artifacts import checked_path
from reproduction.paper_figures import FIGURES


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


def required_answers() -> dict:
    with FIGURES.open(encoding="utf-8") as handle:
        runs = json.load(handle)["surprisal"]
    inputs = {run[mode]: run[f"{mode}_sha256"] for run in runs for mode in ("base", "instruct")}
    with FIGURES.with_name("length_control_manifest.csv").open(newline="", encoding="utf-8") as handle:
        for run in csv.DictReader(handle):
            if run["answer_path"]:
                path, digest = run["answer_path"], run["answer_sha256"]
                if inputs.setdefault(path, digest) != digest:
                    raise ValueError(f"Conflicting SHA-256 hashes for {path}")
    return inputs


def verify_answers(directory: Path, inputs: dict) -> None:
    for path, digest in inputs.items():
        checked_path(directory / path, digest)


def install_bundle(archive: Path, destination: Path) -> None:
    inputs = required_answers()
    if destination.exists() or destination.is_symlink():
        try:
            verify_answers(destination, inputs)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Existing bundle at {destination} failed verification. "
                             f"Choose a new ANSWER_DIR. {exc}") from exc
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".answer-bundle-") as temporary:
            staging = Path(temporary) / "chatjson"
            staging.mkdir()
            extract_bundle(archive, staging)
            verify_answers(staging, inputs)
            try:
                staging.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
                # Another invocation may have installed the bundle first.
                verify_answers(destination, inputs)

    print(f"Verified {len(inputs)} paper answers in {destination}")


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
