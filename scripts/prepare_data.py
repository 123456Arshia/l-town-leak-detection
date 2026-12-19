"""Prepare the course inputs or the public BattLeDIM 2018 inference inputs."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


REPO = Path(__file__).resolve().parents[1]
# SHA-256 fingerprints of the eight course inputs used for the reported results.
COURSE_FILES = {
    "historical_2018/demands_Lh.csv": "e0bd720b263cf56a80732202d66614e3852c7a5993311e1df4eb2adc69a7e7ac",
    "historical_2018/flows_m3h.csv": "ba90e1eb641a14734958a2160ea45e8898522ff340c343eac1c69cc492c0f621",
    "historical_2018/labels.csv": "a49812df57079a17389481bb17a59e1ec38a9eab39b65265ab2eaf8db80aa874",
    "historical_2018/leak_flows_m3h.csv": "7f698909e271e4fb10064cb303216cb8ced5129246449ab4a1fffc2fa14df486",
    "historical_2018/leaks.csv": "7b0c2701adff6d71cc0051ce6dd0fa453fa0c1458c54ab5da109f2fa6cb7ce96",
    "historical_2018/levels_m.csv": "55ec0b9f02a084a9f69ae60a3d2337465a4eccfb09d9974a4f1561bf346b4967",
    "historical_2018/pressures_m.csv": "0a6f7d52d7f295d0ab3c6223a85e9e1f4bcf02e8aa850db798874621544cb94e",
    "network/L-TOWN_Model.inp": "1b9ba161e3aebe02a916876d60c2126ee76f75e9f0d23c9ec4dfffd59cc0c366",
}
# Zenodo publishes MD5 checksums for these immutable record files.
RECORD = "https://zenodo.org/api/records/4017659/files"
PUBLIC_FILES = {
    "2018_SCADA_Demands.csv": ("demands_Lh.csv", "8803afcb1da2428de169237be3d911fb"),
    "2018_SCADA_Flows.csv": ("flows_m3h.csv", "d0602c06946b46287e956f007e4264ee"),
    "2018_SCADA_Levels.csv": ("levels_m.csv", "92a512d6749ddf66fd6d99f2bdde6cc4"),
    "2018_SCADA_Pressures.csv": ("pressures_m.csv", "d389d8541350c19ff0bfc6b80f246d35"),
}


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def verify(path, expected, algorithm):
    actual = digest(path, algorithm)
    if actual != expected:
        raise ValueError(f"{path.name}: expected {algorithm} {expected}, got {actual}")


def course_destination(name):
    if name.startswith("network/"):
        return Path("networks") / Path(name).name
    return Path("data") / name


def prepare_course(source, stage):
    """Read only the selected inputs, using fixed target names."""
    if source.is_dir():
        for name, expected in COURSE_FILES.items():
            target = stage / course_destination(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
            verify(target, expected, "sha256")
        return
    with ZipFile(source) as archive:
        members = archive.namelist()
        # The course ZIP has one enclosing DL_P1/ directory. Also accept
        # the identical files zipped directly at the root.
        prefix = "DL_P1/" if "DL_P1/network/L-TOWN_Model.inp" in members else ""
        for name, expected in COURSE_FILES.items():
            member = prefix + name
            if members.count(member) != 1:
                raise ValueError(f"Expected one copy of {member} in the course archive")
            if archive.getinfo(member).file_size > 64 * 1024 * 1024:
                raise ValueError(f"Unexpected size for {member}")
            target = stage / course_destination(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as stream, target.open("wb") as out:
                shutil.copyfileobj(stream, out)
            verify(target, expected, "sha256")


def convert_public(source, target):
    with source.open(encoding="utf-8-sig", newline="") as inp, target.open(
        "w", encoding="utf-8", newline=""
    ) as out:
        reader = csv.reader(inp, delimiter=";")
        writer = csv.writer(out, lineterminator="\n")
        columns = next(reader)
        order = list(range(len(columns)))
        if target.name == "flows_m3h.csv":
            order = [columns.index(k) for k in ("Timestamp", "PUMP_1", "p227", "p235")]
        writer.writerow([columns[i] for i in order])
        for row in reader:
            writer.writerow([row[i].replace(",", ".") for i in order])


def prepare_public(source_dir, stage, scratch):
    output = stage / "data" / "battledim_2018"
    output.mkdir(parents=True)
    for filename, (target_name, checksum) in PUBLIC_FILES.items():
        if source_dir is None:
            source = scratch / filename
            print(f"Downloading {filename}", flush=True)
            request = Request(f"{RECORD}/{filename}/content", headers={"User-Agent": "l-town-leak-detection/1"})
            with urlopen(request, timeout=90) as response, source.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        else:
            source = source_dir / filename
        verify(source, checksum, "md5")
        convert_public(source, output / target_name)


def install_verified(stage, root):
    # Validate the whole staged input before touching existing files. Hard links
    # install without overwriting, including if another preparation runs concurrently.
    staged = sorted(path for path in stage.rglob("*") if path.is_file())
    for path in staged:
        target = root / path.relative_to(stage)
        if target.exists() and digest(path) != digest(target):
            raise FileExistsError(f"Existing input differs: {target}. Choose a separate --output-root.")
    for path in staged:
        target = root / path.relative_to(stage)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except FileExistsError:
            if digest(path) != digest(target):
                raise
    print(f"Verified {len(staged)} files under {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    course = modes.add_parser("course", help="prepare the original labeled course scenario")
    course.add_argument("source", type=Path, help="extracted DL_P1 directory or original DL_P1.zip")
    public = modes.add_parser("public", help="prepare public 2018 sensor tables for inference")
    public.add_argument("--source-dir", type=Path, help="directory containing the four original Zenodo CSVs")
    for command in (course, public):
        command.add_argument("--output-root", type=Path, default=REPO, help="destination project root")
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".prepare-") as tmp:
        scratch = Path(tmp)
        stage = scratch / "staged"
        if args.mode == "course":
            prepare_course(args.source, stage)
        else:
            prepare_public(args.source_dir, stage, scratch)
        install_verified(stage, root)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile, URLError) as error:
        sys.exit(str(error))
