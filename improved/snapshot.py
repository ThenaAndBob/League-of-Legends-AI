"""
Freeze everything score_game.py uses, so a game can be scored LATER exactly as it would have been scored at the
moment of the snapshot (for forward tests: snapshot before the game, score after it with the real picks).

    python3 improved/snapshot.py save DIR       copy the history and margin states and the final models into DIR
    python3 improved/snapshot.py verify DIR     check every file still matches its fingerprint
    python3 improved/score_game.py --snapshot DIR --manual games.csv     score from the snapshot

DIR gets data/ (history_state.pkl, margin_state.pkl, margin_player_state.pkl), models/<final models>/ and
manifest.json (time, git commit, the history's last game, SHA-256 of every file). Missing files are listed,
not skipped silently; the score from a snapshot without a model simply lacks that model's line.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
STATES = ["history_state.pkl", "margin_state.pkl", "margin_player_state.pkl"]
MODELS = ["lgbm_nodraft_final", "lgbm_final", "lgbm_draft_final", "lgbm_nodraft_margin_final",
          "lgbm_draft_margin_final", "draft_final", "lgbm_soloq_final", "draft_soloq_final"]
NEEDED = {"history_state.pkl", "lgbm_nodraft_final"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(out):
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"{out} exists and is not empty: snapshots are never overwritten")
    os.makedirs(os.path.join(out, "data"))
    os.makedirs(os.path.join(out, "models"))
    files, missing = {}, []
    for s in STATES:
        src = os.path.join(HERE, "data", s)
        if not os.path.exists(src):
            missing.append(f"data/{s}")
            continue
        shutil.copy2(src, os.path.join(out, "data", s))
    for m in MODELS:
        src = os.path.join(HERE, "models", m)
        if not os.path.isdir(src):
            missing.append(f"models/{m}")
            continue
        shutil.copytree(src, os.path.join(out, "models", m))
    for root, _, names in os.walk(out):
        for n in names:
            p = os.path.join(root, n)
            files[os.path.relpath(p, out)] = sha(p)
    lost = [x for x in missing if os.path.basename(x) in NEEDED]
    if lost:
        shutil.rmtree(out)
        sys.exit(f"cannot snapshot: {lost} missing")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                                text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE,
                                    capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = "unknown", False
    import pickle
    with open(os.path.join(out, "data", "history_state.pkl"), "rb") as f:
        names = pickle.load(f)["names"]
    man = {"saved_at": datetime.now().isoformat(timespec="seconds"),
           "git_commit": commit + (" + uncommitted changes" if dirty else ""),
           "history_last_game": str(names["last_game"]), "history_games": int(names["games"]),
           "missing": missing, "files": files}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=2)
    print(f"snapshot -> {out}: {len(files)} files, history up to {man['history_last_game']}"
          + (f"; missing (those models won't be scored): {missing}" if missing else ""))


def verify(d):
    with open(os.path.join(d, "manifest.json")) as f:
        man = json.load(f)
    bad = [p for p, h in man["files"].items() if not os.path.exists(os.path.join(d, p)) or sha(os.path.join(d, p)) != h]
    if bad:
        sys.exit(f"snapshot {d} changed since it was saved: {bad}")
    print(f"snapshot {d} ok: {len(man['files'])} files unchanged since {man['saved_at']}")
    return man


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("save", "verify"):
        sys.exit(__doc__)
    (save if sys.argv[1] == "save" else verify)(sys.argv[2])
