"""A variant starts from the pair folder of its control and changes only the tasks: the new folder gets the same skeleton
files and the tasks of the chosen seeds, renamed.
"""

import json
import os
import shutil
from pathlib import Path

REWRITTEN = ("tasks.json", "tasks_meta.json")  # written again for the variant
# outputs of the control: its results, its generation logs, its measures
LEFT_BEHIND = ("results_", "generate_", "arrival_")


def link_or_copy(src, dst):
    """The skeleton files are read, never changed: a hard link costs no disk space. Falls back to a copy across volumes."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def read_pair_folder(folder):
    """(skeletons, tasks, tasks_meta) of a pair folder written by 06_full_system/run_pair.py prepare."""
    folder = Path(folder)
    return (
        json.load(open(folder / "skeletons.json")),
        json.loads((folder / "tasks.json").read_text()),
        json.load(open(folder / "tasks_meta.json")),
    )


def clone_pair_folder(witness, new, seeds, suffix):
    """Copy the files of the control folder into a new folder and keep the tasks of the given seeds, their id followed by `suffix`.
    The seeds must belong to one skeleton (one exit and one arrival).
    Returns (tasks, tasks_meta, skeleton index); the caller changes the tasks and calls write_tasks().
    """
    witness, new = Path(witness), Path(new)
    _, tasks, meta = read_pair_folder(witness)
    kept = [t for t in tasks if t["seed"] in seeds]
    places = {meta[t["id"]]["k"] for t in kept}
    if len(kept) != len(seeds) or len(places) != 1:
        raise SystemExit(
            f"seeds {sorted(seeds)}: found {[t['seed'] for t in kept]} in {witness / 'tasks.json'}, over skeletons {sorted(places)} (one skeleton expected)"
        )
    if new.exists():
        shutil.rmtree(new)
    new.mkdir(parents=True)
    for f in sorted(witness.iterdir()):
        if f.is_file() and f.name not in REWRITTEN and not f.name.startswith(LEFT_BEHIND):
            link_or_copy(f, new / f.name)
    new_tasks, new_meta = [], {}
    for t in kept:
        nt = json.loads(json.dumps(t))
        nt["id"] = t["id"] + suffix
        for key in ("canvas", "guide"):  # the task reads its files from its own folder
            nt[key] = str((new / Path(t[key]).name).resolve())
        if nt.get("impose"):
            nt["impose"]["drums"] = str((new / Path(t["impose"]["drums"]).name).resolve())
        new_tasks.append(nt)
        new_meta[nt["id"]] = dict(meta[t["id"]], witness_id=t["id"])
    return new_tasks, new_meta, places.pop()


def write_tasks(folder, tasks, meta):
    folder = Path(folder)
    json.dump(tasks, open(folder / "tasks.json", "w"))
    json.dump(meta, open(folder / "tasks_meta.json", "w"), indent=1)


def parse_seeds(text):
    return [int(x) for x in str(text).split(",") if x.strip()]
