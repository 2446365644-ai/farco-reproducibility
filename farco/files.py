"""Read sealed inputs and write case-specific artifacts."""

from hashlib import file_digest, sha256
from pathlib import Path
import gzip
import json
import os
import pickle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "instances"


def read_json(path):
    return json.loads(Path(path).read_bytes())


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def save_pickle(path, value):
    path = Path(path).resolve()
    path.relative_to(Path(os.environ["FARCO_RELEASE_RUN"]).resolve())
    with path.open("xb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def gzip_bytes(path, expected):
    with gzip.open(path, "rb") as stream:
        raw = stream.read()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Input checksum mismatch: {path.name}")
    return raw


def case_index():
    return {r["case_id"]: r for r in read_json(DATA / "index.json")["cases"]}


def unpack_planning(case, work):
    name = case["case_id"]
    for directory, filename, key in (
        ("contexts", "context", "context_sha256"),
        ("releases", "reports", "reports_sha256"),
    ):
        data = gzip_bytes(DATA / "planning" / name / (filename + ".json.gz"), case[key])
        dest = work / "inputs" / directory / (name + ".json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(data)
    context = read_json(work / "inputs/contexts" / (name + ".json"))
    key = sha256(
        json.dumps([context["source_id"], "farco"], separators=(",", ":")).encode()
    ).hexdigest()
    save_json(
        work / "inputs/metadata/planning_rows" / (key + ".json"),
        {"outer_timeout_sec": case["outer_timeout_sec"]},
    )


def protect_evaluation(event, args):
    if event != "open" or not args or not isinstance(args[0], (str, bytes)):
        return
    # Most audit events are imports. Resolve candidate paths only for benchmark/evaluation data.
    name = os.fsdecode(args[0])
    if Path(name).suffix.lower() not in (".json", ".gz", ".csv", ".pkl", ".npz", ".npy"):
        return
    path = Path(name).resolve()
    if path.is_relative_to(DATA / "evaluation") or path.is_relative_to(ROOT / "reference"):
        raise PermissionError(
            "Fresh planning and pricing may not read stop geometry or published reference costs."
        )


def check_inputs(case, work):
    """Check the planning inputs and the loaded release against their recorded checksums."""
    for folder, key in (("contexts", "context_sha256"), ("releases", "reports_sha256")):
        path = work / "inputs" / folder / (case["case_id"] + ".json")
        if file_sha256(path) != case[key]:
            raise ValueError(f"Changed planning input: {path.name}")
    for relative_path, entries in read_json(ROOT / "SOURCE_MAP.json").items():
        if file_sha256(ROOT / relative_path) != entries[0]["release_sha256"]:
            raise ValueError(f"Changed release file: {relative_path}")
