"""Render or launch an accepted entry point in a separately provisioned runtime."""
import argparse
import json
import os
from pathlib import Path
import string
import subprocess

from evaluate import DATASETS, HERE, digest, read, require
from execute import METHOD_NAMES


def placeholders(specification):
    template = string.Formatter()
    return {field for value in (*specification["arguments"], *specification["environment"].values())
            for _, field, _, _ in template.parse(value) if field and field != "root"}


def resolve_plan(spec, runtime, python, bindings):
    require(set(bindings) == placeholders(spec),
            f"Expected bindings: {', '.join(sorted(placeholders(spec)))}")
    runtime = runtime.resolve()
    require(runtime.is_dir(), "Runtime root does not exist")
    entry = (runtime / spec["entry"]).resolve()
    require(entry.is_relative_to(runtime) and entry.is_file(), "Missing or out-of-runtime deployed entry point")
    require(digest(entry) == spec["sha256"], "Deployed entry point differs from accepted bytes")
    require(not (runtime / "evaluation_only").exists() and not (runtime / "local/evaluation_only").exists(),
            "Stage the runtime separately from evaluation gold")
    values = {"root": str(runtime)}
    for key, value in bindings.items():
        if key == "round":
            require(value in tuple(map(str, range(1, 7))), "Invalid Taxoria round")
            values[key] = value
            continue
        path = Path(value).resolve()
        require(not {"evaluation_only", "gold"} & set(path.parts)
                and not (path / "evaluation_only").exists(), f"Evaluation-only binding: {key}")
        values[key] = str(path)
        if key in spec.get("required_assets", {}):
            require(digest(path) == spec["required_assets"][key], f"Asset bytes differ: {key}")
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONNOUSERSITE": "1"}
    env.update({key: value.format_map(values) for key, value in spec["environment"].items()})
    if spec["import_roots"]:
        paths = [(runtime / item).resolve() for item in spec["import_roots"]]
        require(all(p.is_dir() and p.is_relative_to(runtime) for p in paths), "Missing staged import roots")
        env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    command = [str(python), "-B", str(entry), *(arg.format_map(values) for arg in spec["arguments"])]
    return command, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHOD_NAMES)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("stage", nargs="?")
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--bind", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--run", action="store_true", help="Execute after verifying the external entry point")
    args = parser.parse_args()
    protocol = read(HERE / args.method / "protocol.json")["datasets"][args.dataset]
    stages = protocol["stages"]
    if args.stage is None:
        print(json.dumps({key: sorted(placeholders(spec)) for key, spec in stages.items()}, indent=2))
        return
    require(args.stage in stages and args.runtime is not None and args.python is not None,
            "Specify a listed stage, --runtime, and --python")
    assignments = [item.split("=", 1) for item in args.bind]
    require(all(len(item) == 2 and item[0] and item[1] for item in assignments), "Expected NAME=VALUE")
    bindings = dict(assignments)
    require(len(bindings) == len(assignments), "Duplicate stage binding")
    command, env = resolve_plan(stages[args.stage], args.runtime, args.python.resolve(), bindings)
    if args.run:
        subprocess.run(command, cwd=args.runtime, env={**os.environ, **env}, check=True)
    else:
        print(json.dumps({"command": command, "environment_overrides": env}, indent=2))


if __name__ == "__main__":
    main()
