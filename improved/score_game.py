"""
Score upcoming / live pro games in seconds, typed by hand or read from the lolesports live feed.

    python3 improved/score_game.py --template               writes improved/user_games/template.csv
    python3 improved/score_game.py --manual my_games.csv    games typed by hand (one row per game)
    python3 improved/score_game.py --live                   games live on lolesports right now
    python3 improved/score_game.py --live --watch 20        keep checking every 20 s, score each new game once
    python3 improved/score_game.py --snapshot DIR --manual f.csv   score from a frozen snapshot (snapshot.py)

Before champion select leave the pick columns empty: only the pre-draft model is used.
After champion select fill them in: the post-draft models are used too.
(The live feed only has games once they've started, typically 1-2 minutes in.)

Models:
  lgbm_nodraft_final   no champion information (pre-draft)                       always
  lgbm_final           with the champion features                                picks known
  lgbm_draft_final     with the champion features + the draft model's value      picks known
  lgbm_nodraft_margin_final  + margin ratings (pre-draft; best measured)         always, once trained
  lgbm_draft_margin_final    + margin ratings + draft value (best measured)        picks known, once trained
                       (margin_ratings.py, margin_players.py, train_final_margin.py; tested 2026-12-15:
                        about 0.011-0.012 lower log loss than lgbm_nodraft / lgbm_draft_rolling)
  lgbm_soloq_final     the same with the solo-queue + pro draft model's value    picks known, once trained
                       (draft_soloq.py, draft_soloq.py --final, train_final_draft.py)
Optional: blue_odds / red_odds (decimal) in the manual file: the bookmaker's implied probabilities with
the margin removed are shown next to the model's, with the difference (model - bookmaker).

Needs (rerun after each Oracle's Elixir download / retrain):
  improved/data/history_state.pkl   python3 improved/history_state.py
  models/draft_final                python3 improved/draft_final.py
  models/lgbm_final                 python3 improved/train_final.py lgbm
  models/lgbm_*draft_final          python3 improved/train_final_draft.py

Nothing is filled in silently. Reported:
  - team / player / league names not in the history (with close matches), which start with no history;
    add the right spelling to improved/name_aliases.csv (kind,name,oracle_name) to fix one for good
  - champions not in the history, picks missing, a patch not seen in the history
  - the series score used (the history usually doesn't have today's earlier games yet: Oracle's Elixir
    updates about daily, so earlier maps of today's series are NOT in Elo / form; the typed or live series
    score is used for the series features)

Output: printed, and appended to improved/predictions/scored_games.csv.
"""
import argparse
import copy
import difflib
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import build_features as bf  # noqa: E402
from common import MODEL_DIR, PRED_DIR, oriented  # noqa: E402

STATE = os.path.join(HERE, "data", "history_state.pkl")
DATA_DIR = os.path.join(HERE, "data")          # margin states; both change with --snapshot


def use_snapshot(d):
    """Read states and models from a snapshot folder (snapshot.py) instead of improved/data and models/.
    The draft child process inherits it through the environment."""
    global MODEL_DIR, DATA_DIR, STATE
    import snapshot
    man = snapshot.verify(d)
    MODEL_DIR, DATA_DIR = os.path.join(d, "models"), os.path.join(d, "data")
    STATE = os.path.join(DATA_DIR, "history_state.pkl")
    os.environ["LOL_SNAPSHOT"] = d
    print(f"scoring from snapshot {d} (saved {man['saved_at']}, history up to {man['history_last_game']}, "
          f"code {man['git_commit']})" + (f"; not in it: {man['missing']}" if man["missing"] else ""))
ALIASES = os.path.join(HERE, "name_aliases.csv")
OUT = os.path.join(PRED_DIR, "scored_games.csv")
USER_DIR = os.path.join(HERE, "user_games")
ROLES = bf.ROLES
PLAYER_COLS = [f"{s}_{r}_player" for s in ("blue", "red") for r in ROLES]
PICK_COLS = [f"{s}_{r}" for s in ("blue", "red") for r in ROLES]
TEMPLATE_COLS = (["league", "date", "patch", "game_in_series", "blue_series_wins", "red_series_wins", "playoffs",
                  "blue_team", "red_team"] + PLAYER_COLS + PICK_COLS + ["blue_odds", "red_odds"])


# ------------------------------------------------------------------ names ----
def load_aliases():
    if not os.path.exists(ALIASES):
        return {}
    a = pd.read_csv(ALIASES, dtype=str).dropna()
    return {(k.strip().lower(), n.strip().lower()): o.strip() for k, n, o in a[["kind", "name", "oracle_name"]].to_numpy()}


class AmbiguousTeam(Exception):
    """A team name used by several teams, and the game's league doesn't settle which: the game is refused."""


CROSS_LEAGUE = set(bf.INTERNATIONAL) | {"EM", "EUM"}    # events whose teams come from several leagues


class Names:
    def __init__(self, names):
        self.n = names
        self.aliases = load_aliases()
        self.problems = []

    def _alias(self, kind, name):
        return self.aliases.get((kind, str(name).strip().lower()), name)

    def _close(self, name, options):
        return difflib.get_close_matches(str(name).lower(), options, n=3, cutoff=0.6)

    def team(self, name, league=None):
        name = self._alias("team", name)
        low = str(name).strip().lower()
        shared = self.n.get("shared_team_names", {}).get(low)
        if shared:   # one name, several teams: only the game's league may settle it, otherwise refuse
            same = [c for c in shared if c[1] == league]
            listed = "; ".join(f"{tid} ({lg}, last game {d})" for tid, lg, d in shared)
            if len(same) == 1 and league not in CROSS_LEAGUE:
                self.problems.append(f"team name '{name}' is used by {len(shared)} teams: {listed}. Took {same[0][0]} "
                                     "(the only one whose last game was in this game's league)")
                return same[0][0]
            why = ("this is a cross-league event" if league in CROSS_LEAGUE else
                   "none of them played last in this game's league" if not same else
                   "several of them played last in this game's league")
            raise AmbiguousTeam(f"team name '{name}' is used by {len(shared)} teams ({listed}) and {why}: "
                                "type the team id instead of the name, or add an alias to name_aliases.csv")
        key = self.n["team_by_name"].get(low)
        split = self.n.get("split_team_names", {}).get(low)
        if key is not None and split:
            self.problems.append(f"team '{name}': {split[0]} of its games (last {split[1]}) are stored WITHOUT a team id, "
                                 "so the history counts them as a separate team; used the games with the id")
        if key is None:
            if name in self.n["known_team_keys"]:              # old games without ids use the name as the key
                return name
            close = self._close(name, list(self.n["team_by_name"]))
            self.problems.append(f"team '{name}' not in the history (starts with no history)"
                                 + (f"; close: {close}" if close else ""))
            return name
        return key

    def player(self, name, team, team_key=None):
        if name is None or (isinstance(name, float) and np.isnan(name)) or str(name).strip() == "":
            self.problems.append(f"a player of {team} is missing (treated as a new player)")
            return f"?missing:{team}"
        name = self._alias("player", name)
        low = str(name).strip().lower()
        key = self.n.get("player_by_team_name", {}).get((team_key, low))      # this name in this team
        if key is not None:
            return key
        key = self.n["player_by_name"].get(low)
        if key is None:
            if name in self.n["known_player_keys"]:
                return name
            close = self._close(name, list(self.n["player_by_name"]))
            self.problems.append(f"player '{name}' ({team}) not in the history (starts at the team's Elo)"
                                 + (f"; close: {close}" if close else ""))
            return name
        if low in self.n.get("ambiguous_player_names", ()):
            self.problems.append(f"player name '{name}' ({team}) is used by more than one player and never "
                                 "for this team: took the one who used it most recently (check, or add an alias)")
        return key

    def league(self, name):
        name = self._alias("league", name)
        if name not in self.n["leagues"]:
            close = difflib.get_close_matches(str(name), list(self.n["leagues"]), n=3, cutoff=0.5)
            self.problems.append(f"league '{name}' not in the history (a NEW team in it would start at 1500 Elo)"
                                 + (f"; close: {close}" if close else ""))
        return name

    def champion(self, name, where):
        if name is None or (isinstance(name, float) and np.isnan(name)) or str(name).strip() == "":
            return None
        name = self._alias("champion", str(name).strip())
        if name not in self.n["champions"]:
            close = difflib.get_close_matches(name, list(self.n["champions"]), n=3, cutoff=0.6)
            self.problems.append(f"champion '{name}' ({where}) not in the history"
                                 + (f"; close: {close}" if close else ""))
        return name


def norm_patch(p, latest, problems, known_patches=None):
    if p is None or (isinstance(p, float) and np.isnan(p)) or str(p).strip() == "":
        problems.append(f"no patch given: using the latest patch in the history ({latest})")
        return latest
    s = str(p).strip()
    m = re.fullmatch(r"(\d+)\.(\d+)(\..*)?", s) or re.fullmatch(r"(\d{2})(\d{2})", s)   # 16.7 / 16.07 / 1607
    if not m:
        problems.append(f"patch '{s}' not understood: using the latest patch in the history ({latest})")
        return latest
    out = f"{int(m.group(1))}.{int(m.group(2)):02d}"
    if known_patches is not None and out not in known_patches:
        problems.append(f"patch {out} has no games in the history yet: champion and team win rates on it "
                        "start at 50% (normal on the first days of a new patch)")
    return out


# ------------------------------------------------------------------ one game ----
def build_game(row, names, latest_patch):
    """row: dict with the template columns. Returns (game tuple for FeatureState, picks complete?, info)."""
    N = Names(names)
    probs = N.problems
    league = N.league(row.get("league"))
    if row.get("date") not in (None, "") and not pd.isna(row.get("date")):
        date = pd.Timestamp(row["date"])
    else:
        date = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
        probs.append(f"no date given: used now ({date:%Y-%m-%d %H:%M} UTC); days of rest and recency use it")
    patch = norm_patch(row.get("patch"), latest_patch, probs, names.get("patches"))
    bt, rt = N.team(row["blue_team"], league), N.team(row["red_team"], league)
    picks = {c: N.champion(row.get(c), c) for c in PICK_COLS}
    n_picks = sum(v is not None for v in picks.values())
    if 0 < n_picks < 10:
        probs.append(f"only {n_picks} of 10 picks given: the post-draft models need all 10, so only the "
                     "pre-draft model is used")
    complete = n_picks == 10

    def num(v, default, what):
        x = pd.to_numeric(v, errors="coerce")
        if pd.isna(x):
            if what:
                probs.append(f"{what} not given: using {default}")
            return default
        return x

    game_no = int(num(row.get("game_in_series"), 1, "game_in_series"))
    bw = int(num(row.get("blue_series_wins"), 0, "blue_series_wins" if game_no > 1 else None))
    rw = int(num(row.get("red_series_wins"), 0, "red_series_wins" if game_no > 1 else None))
    playoffs = str(int(num(row.get("playoffs"), 0, "playoffs")))

    def team_row(t, name, side):
        return pd.Series({"league": league, "patch": patch, "playoffs": playoffs, "game": str(game_no),
                          "teamkey": t, "teamname": name, "side": side, "result": "1" if side == "blue" else "0"})

    def players(side, team):
        tkey = bt if side == "blue" else rt
        return pd.DataFrame({"playerkey": [N.player(row.get(f"{side}_{r}_player"), team, tkey) for r in ROLES],
                             "champion": [picks[f"{side}_{r}"] if complete else "?" for r in ROLES]})

    game = (date, "NEW", team_row(bt, row["blue_team"], "blue"), team_row(rt, row["red_team"], "red"),
            players("blue", row["blue_team"]), players("red", row["red_team"]))
    return game, complete, {"series": (bw, rw), "game_no": game_no, "patch": patch, "league": league,
                            "date": date, "picks": picks, "problems": probs}


def features(state, game, info):
    st = copy.deepcopy(state)            # scoring never changes the saved history
    rec, _ = st.features(game)
    rec["blue_series_wins"], rec["red_series_wins"] = info["series"]
    rec.pop("blue_win", None)
    df = pd.DataFrame([rec])
    df["blue_win"] = np.nan              # unknown: the game hasn't been played
    return df


# ------------------------------------------------------------------ models ----
def draft_child(tmp):
    """Draft values in a child process: PyTorch and LightGBM crash when loaded together on macOS."""
    from draft_final import draft_values, load_draft
    picks = pd.read_pickle(os.path.join(tmp, "picks.pkl"))
    patches = list(pd.read_pickle(os.path.join(tmp, "patches.pkl")))
    if os.environ.get("LOL_SNAPSHOT"):
        global MODEL_DIR
        MODEL_DIR = os.path.join(os.environ["LOL_SNAPSHOT"], "models")
    if not os.path.exists(os.path.join(MODEL_DIR, "draft_final", "model.pt")):
        raise SystemExit(f"{MODEL_DIR}/draft_final/model.pt not found: no post-draft models possible")
    D = load_draft(os.path.join(MODEL_DIR, "draft_final"))
    msgs = []
    d = draft_values(D, picks, say=msgs.append)
    np.save(os.path.join(tmp, "d.npy"), d)
    if os.path.exists(os.path.join(MODEL_DIR, "draft_soloq_final", "model.pt")):
        import draft_soloq
        from draft_soloq import final_draft_values, load_final
        draft_soloq.FINAL = os.path.join(MODEL_DIR, "draft_soloq_final")
        F = load_final()
        np.save(os.path.join(tmp, "d_sq.npy"), final_draft_values(F, picks, patches, say=msgs.append))
    with open(os.path.join(tmp, "msgs.txt"), "w") as f:
        f.write("\n".join(msgs))


def draft_values(picks, patches):
    """(pro-only draft value, solo-queue + pro draft value or None, messages)."""
    with tempfile.TemporaryDirectory() as tmp:
        picks.to_pickle(os.path.join(tmp, "picks.pkl"))
        pd.Series(patches).to_pickle(os.path.join(tmp, "patches.pkl"))
        subprocess.run([sys.executable, os.path.abspath(__file__), "--draft-child", tmp], check=True)
        msgs = open(os.path.join(tmp, "msgs.txt")).read().strip()
        sq = os.path.join(tmp, "d_sq.npy")
        return np.load(os.path.join(tmp, "d.npy")), (np.load(sq) if os.path.exists(sq) else None), msgs


def margin_rows(built, names):
    """Margin-rating features for each game from the ratings after the last saved game (margin_live.py), or
    None if the states or the margin models are missing (reported, not silent)."""
    have = [os.path.exists(os.path.join(MODEL_DIR, m, "model.txt"))
            for m in ("lgbm_nodraft_margin_final", "lgbm_draft_margin_final")]
    if not any(have):
        return None, "margin models not trained (train_final_margin.py): margin models skipped"
    from margin_live import MarginLive
    ts, ps = os.path.join(DATA_DIR, "margin_state.pkl"), os.path.join(DATA_DIR, "margin_player_state.pkl")
    if not (os.path.exists(ts) and os.path.exists(ps)):
        return None, f"margin rating states missing in {DATA_DIR} (run margin_ratings.py --fixed and margin_players.py --fixed): margin models skipped"
    M = MarginLive(ts, ps)
    rows = []
    for game, _, info in built:
        _, _, b, r, bp, rp = game
        for key, nm in ((b["teamkey"], b["teamname"]), (r["teamkey"], r["teamname"])):
            if not M.known(key):
                info["problems"].append(f"team '{nm}' has no margin-rating history: margin models treat it as average")
        rows.append(M.features(b["teamkey"], r["teamkey"], list(bp["playerkey"]), list(rp["playerkey"]), info["date"]))
    msg = ""
    if str(pd.Timestamp(M.last_game)) != str(pd.Timestamp(names["last_game"])):
        msg = (f"margin ratings go up to {M.last_game} but the history up to {names['last_game']}: rerun "
               "margin_ratings.py --fixed and margin_players.py --fixed")
    return pd.DataFrame(rows), msg


def predict_all(feats, picks_df, complete, patches, margin=None):
    import lightgbm as lgb
    from train_lgbm_nodraft import no_draft
    out = {}
    msgs = ""

    def booster(name):
        path = os.path.join(MODEL_DIR, name, "model.txt")
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found: train it first (see the top of score_game.py)")
        return lgb.Booster(model_file=path)

    def sym(b, extra=None, marg=None):
        cols = b.feature_name()
        Xb, _, _ = oriented(feats, False)
        Xr, _, _ = oriented(feats, True)
        if extra is not None:
            Xb = pd.concat([Xb, pd.DataFrame({"draft_t1": extra})], axis=1)
            Xr = pd.concat([Xr, pd.DataFrame({"draft_t1": -extra})], axis=1)
        if marg is not None:                   # red as team 1: differences flip, uncertainties (_sd) don't
            flip = marg.copy()
            dcols = [c for c in flip if not c.endswith("_sd")]
            flip[dcols] = -flip[dcols]
            Xb = pd.concat([Xb, marg.reset_index(drop=True)], axis=1)
            Xr = pd.concat([Xr, flip.reset_index(drop=True)], axis=1)
        return 0.5 * (b.predict(Xb[cols]) + (1 - b.predict(Xr[cols])))

    out["lgbm_nodraft_final"] = sym(booster("lgbm_nodraft_final"))
    if margin is not None and os.path.exists(os.path.join(MODEL_DIR, "lgbm_nodraft_margin_final", "model.txt")):
        out["lgbm_nodraft_margin_final"] = sym(booster("lgbm_nodraft_margin_final"), marg=margin)
    if complete.any():
        out["lgbm_final"] = np.where(complete, sym(booster("lgbm_final")), np.nan)
        d, d_sq, msgs = draft_values(picks_df, patches)
        out["lgbm_draft_final"] = np.where(complete, sym(booster("lgbm_draft_final"), d), np.nan)
        out["draft_advantage_blue"] = np.where(complete, d, np.nan)
        if margin is not None and os.path.exists(os.path.join(MODEL_DIR, "lgbm_draft_margin_final", "model.txt")):
            out["lgbm_draft_margin_final"] = np.where(complete, sym(booster("lgbm_draft_margin_final"), d, margin), np.nan)
        if d_sq is not None and os.path.exists(os.path.join(MODEL_DIR, "lgbm_soloq_final", "model.txt")):
            out["lgbm_soloq_final"] = np.where(complete, sym(booster("lgbm_soloq_final"), d_sq), np.nan)
            out["draft_advantage_blue_soloq"] = np.where(complete, d_sq, np.nan)
    return out, msgs


# ------------------------------------------------------------------ inputs ----
def manual_rows(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ("blue_team", "red_team") if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns {missing} (see --template)")
    absent = [c for c in TEMPLATE_COLS if c not in df.columns]
    if absent:
        print(f"columns not in the file (treated as blank): {absent}")
    return [{k: (v if v != "" else None) for k, v in r.items()} for r in df.to_dict("records")]


def live_parser():
    sys.path.insert(0, os.path.join(REPO, "lolesportsdata"))
    from get_live_games import LiveGameParser
    key = os.environ.get("LOLESPORTS_API_KEY")
    if not key:
        src = open(os.path.join(REPO, "lolesportsdata", "get_live_games.py"), encoding="utf-8").read()
        m = re.search(r'LiveGameParser\(api_key="([^"]+)"', src)
        if not m:
            raise SystemExit("No lolesports API key: set LOLESPORTS_API_KEY (none found in get_live_games.py)")
        key = m.group(1)
    return LiveGameParser(api_key=key)


TEAM_SUFFIXES = (" esports", " e-sports", " gaming", " team", " club", " academy")


def match_feed_team(name, names):
    """lolesports names are often longer than Oracle's Elixir's ('Gen.G Esports' vs 'Gen.G'): try the name,
    then without a common suffix. Returns (name to use, note or None)."""
    by = names["team_by_name"]
    if str(name).strip().lower() in by:
        return name, None
    low = str(name).strip()
    for suf in TEAM_SUFFIXES:
        if low.lower().endswith(suf) and low[: -len(suf)].strip().lower() in by:
            short = low[: -len(suf)].strip()
            return short, f"feed team '{name}' matched to '{short}' in the history (suffix removed)"
    return name, None


def live_rows(parser, names):
    """One row per game from the live feed, built with get_live_games.py's parsing helpers. Differences from
    its game_to_json (that file is unchanged): team names / codes come from the match details by team id
    (so player-name prefixes like 'GEN ' are removed), the series score from the teams' game wins in the
    match details, and every gap is reported instead of filled in."""
    rows = []
    for g in parser.get_live_games():
        probs = []
        md = g["stats"].get("gameMetadata") or {}
        details_match = (g["event_details"].get("data", {}).get("event", {}).get("match") or {})
        by_id = {str(t.get("id")): t for t in details_match.get("teams") or []}
        side_team, side_parts = {}, {}
        for side in ("blue", "red"):
            meta = md.get(f"{side}TeamMetadata") or {}
            t = by_id.get(str(meta.get("esportsTeamId")), {})
            if not t:
                probs.append(f"{side} team id {meta.get('esportsTeamId')} not in the match details")
            side_team[side] = t
            side_parts[side] = parser._participants_by_role(meta.get("participantMetadata"))
        row = {"league": g.get("league"), "date": None, "patch": md.get("patchVersion"),
               "live_game_id": g["game_id"]}
        block = (g["event_details"].get("data", {}).get("event", {}).get("blockName")
                 or (g.get("event") or {}).get("blockName") or "")
        row["playoffs"] = parser._is_playoffs({"data": {"event": {"blockName": block}}})
        probs.append(f"playoffs = {row['playoffs']} (guessed from the stage name '{block}' by get_live_games.py's rule"
                     + ("; no stage name in the feed" if not block else "") + ")")
        for side in ("blue", "red"):
            t = side_team[side]
            nm, note = match_feed_team(t.get("name", "Unknown"), names)
            if note:
                probs.append(note)
            row[f"{side}_team"] = nm
            for role, feed_role in zip(ROLES, parser.ROLE_ORDER):
                part = side_parts[side].get(feed_role, {})
                row[f"{side}_{role}_player"] = parser._clean_player_name(part.get("name"), team_name=t.get("name"),
                                                                         team_code=t.get("code"))
                champ = part.get("champion")
                if champ is None:
                    probs.append(f"feed has no {side} {role} champion")
                    row[f"{side}_{role}"] = None
                else:
                    name = parser._champion_name(champ)
                    if name == str(champ) and str(champ) not in parser.champion_names.values():
                        probs.append(f"feed champion id '{champ}' ({side} {role}) has no Data Dragon name")
                    row[f"{side}_{role}"] = name
        # series: game number and the teams' game wins so far, from the match details
        games = details_match.get("games") or []
        num = next((x.get("number") for x in games if str(x.get("id")) == str(g["game_id"])), None)
        row["game_in_series"] = num
        wins = [((side_team[s].get("result") or {}).get("gameWins")) for s in ("blue", "red")]
        if None in wins:
            probs.append("series score not in the match details")
        else:
            row["blue_series_wins"], row["red_series_wins"] = wins
            if num is not None and sum(wins) != num - 1:
                probs.append(f"series score {wins[0]}-{wins[1]} doesn't fit game {num} "
                             "(the feed may already count this game, or have skipped one)")
        if not row["patch"]:
            probs.append("feed has no patch")
        row["_feed_problems"] = probs
        rows.append(row)
    return rows


# ------------------------------------------------------------------ main ----
def score_rows(rows, saved, source, out_path=OUT):
    if not rows:
        print("no games to score")
        return
    names, state = saved["names"], saved["state"]
    built, kept = [], []
    for r in rows:
        try:
            built.append(build_game(r, names, names["latest_patch"]))
            kept.append(r)
        except AmbiguousTeam as e:
            print(f"\n=== {r.get('blue_team')} (blue) vs {r.get('red_team')} (red) | {r.get('league')}: NOT SCORED\n  ! {e}")
    rows = kept
    if not rows:
        print("no games left to score")
        return
    feats = pd.concat([features(state, g, info) for g, _, info in built], ignore_index=True)
    complete = np.array([c for _, c, _ in built])
    picks_df = pd.DataFrame([{c: (info["picks"][c] if comp else None) for c in PICK_COLS}
                             for _, comp, info in built])
    margin, margin_msg = margin_rows(built, names)
    preds, draft_msgs = predict_all(feats, picks_df, complete, [info["patch"] for _, _, info in built], margin)
    if margin_msg:
        draft_msgs = (draft_msgs + "\n" if draft_msgs else "") + margin_msg

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = []
    for i, (row, (game, comp, info)) in enumerate(zip(rows, built)):
        print(f"\n=== {row['blue_team']} (blue) vs {row['red_team']} (red) | {info['league']} | patch {info['patch']} "
              f"| game {info['game_no']}, series {info['series'][0]}-{info['series'][1]} "
              f"| {'AFTER' if comp else 'BEFORE'} champion select")
        for p in row.get("_feed_problems", []) + info["problems"]:
            print(f"  ! {p}")
        rec = {"scored_at": stamp, "source": source, "league": info["league"], "patch": info["patch"],
               "blue_team": row["blue_team"], "red_team": row["red_team"], "game_in_series": info["game_no"],
               "blue_series_wins": info["series"][0], "red_series_wins": info["series"][1],
               "picks_known": bool(comp), "live_game_id": row.get("live_game_id"),
               "warnings": " | ".join(row.get("_feed_problems", []) + info["problems"])}
        bo, ro = pd.to_numeric(row.get("blue_odds"), errors="coerce"), pd.to_numeric(row.get("red_odds"), errors="coerce")
        book = None
        if pd.notna(bo) and pd.notna(ro) and bo > 1 and ro > 1:
            ib, ir = 1 / bo, 1 / ro
            book = ib / (ib + ir)
            rec.update({"blue_odds": bo, "red_odds": ro, "book_p_blue": book, "book_margin": ib + ir - 1})
            print(f"  bookmaker: blue {bo:.2f} / red {ro:.2f} -> p(blue) {book:.3f} after removing the "
                  f"{(ib + ir - 1):.1%} margin")
        elif any(v is not None and not pd.isna(v) and str(v).strip() != "" for v in (row.get("blue_odds"), row.get("red_odds"))):
            msg = (f"bookmaker odds incomplete or not decimal odds above 1 (blue {row.get('blue_odds')!r}, "
                   f"red {row.get('red_odds')!r}): no bookmaker line")
            print(f"  ! {msg}")
            rec["warnings"] = (rec["warnings"] + " | " if rec["warnings"] else "") + msg
        for m, p in preds.items():
            v = p[i]
            rec[m if m.startswith("draft") else f"p_blue_{m}"] = v
            if np.isnan(v) or m.startswith("draft"):
                continue
            edge = f"   model - bookmaker: {v - book:+.3f}" if book is not None else ""
            print(f"  {m:<26} p(blue) {v:.3f}  p(red) {1 - v:.3f}   fair odds {1 / v:.2f} / {1 / (1 - v):.2f}{edge}")
        if comp and "draft_advantage_blue" in preds:
            print(f"  draft model: blue's draft advantage {preds['draft_advantage_blue'][i]:+.3f} log-odds"
                  + (f" (solo-queue + pro model: {preds['draft_advantage_blue_soloq'][i]:+.3f})"
                     if "draft_advantage_blue_soloq" in preds else ""))
        out.append(rec)
    if draft_msgs:
        print("\n" + draft_msgs)
    print(f"\nhistory up to {names['last_game']} ({names['games']:,} games). Games played after that "
          "(including earlier maps today) are not in Elo / form yet.")
    os.makedirs(PRED_DIR, exist_ok=True)
    pd.DataFrame(out).to_csv(out_path, mode="a", header=not os.path.exists(out_path), index=False)
    print(f"appended to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--manual")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--watch", type=int, default=0, help="with --live: check again every N seconds")
    ap.add_argument("--state", default=None, help="history state file (default improved/data/history_state.pkl)")
    ap.add_argument("--snapshot", help="score from a snapshot folder (snapshot.py save DIR): states and models "
                                       "as they were when it was saved")
    ap.add_argument("--out", default=OUT, help="CSV the scored games are appended to")
    a = ap.parse_args()
    if a.template:
        os.makedirs(USER_DIR, exist_ok=True)
        path = os.path.join(USER_DIR, "template.csv")
        ex = {"league": "LCK", "date": "", "patch": "16.23", "game_in_series": "1", "blue_series_wins": "0",
              "red_series_wins": "0", "playoffs": "0", "blue_team": "T1", "red_team": "Gen.G",
              "blue_odds": "", "red_odds": ""}
        pd.DataFrame([{c: ex.get(c, "") for c in TEMPLATE_COLS}]).to_csv(path, index=False)
        print(f"wrote {path}: one row per game. Leave the 10 pick columns (blue_top .. red_sup) empty before "
              "champion select; date empty = now; odds optional (decimal).")
        return
    if not (a.manual or a.live):
        ap.error("use --manual FILE, --live or --template")
    if a.snapshot:
        if a.state:
            ap.error("--snapshot already sets the history state; leave out --state")
        use_snapshot(a.snapshot)
    a.state = a.state or STATE
    if not os.path.exists(a.state):
        raise SystemExit(f"{a.state} not found: run python3 improved/history_state.py first")
    t0 = time.time()
    with open(a.state, "rb") as f:
        saved = pickle.load(f)
    print(f"history loaded ({time.time() - t0:.1f}s): {saved['names']['games']:,} games up to {saved['names']['last_game']}")
    if a.manual:
        score_rows(manual_rows(a.manual), saved, "manual", a.out)
        return
    parser = live_parser()
    seen = set()
    while True:
        rows = [r for r in live_rows(parser, saved["names"]) if r["live_game_id"] not in seen]
        if rows:
            score_rows(rows, saved, "live", a.out)
            seen.update(r["live_game_id"] for r in rows)
        elif not a.watch:
            print("no live games with stats right now")
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--draft-child":
        draft_child(sys.argv[2])
    else:
        main()
