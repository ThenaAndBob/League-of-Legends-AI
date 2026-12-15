"""
Download high-elo ranked solo-queue games from the Riot API, for pre-training the draft model.
An improved version of soloqAPI.py (left as it is). Differences:

  - API key from the RIOT_API_KEY environment variable or improved/soloq/.riot_key (git-ignored),
    never written in the code
  - roles from each player's teamPosition (not the order of the players)
  - saves patch, date, game length and bans, so games can be matched to pro patches
  - champion names from Riot's champion ids + Data Dragon, written the way Oracle's Elixir writes
    them (Kai'Sa, Wukong, Nunu & Willump ...); any id it can't name is reported, never dropped silently
  - remakes / early surrenders and games without a clean set of roles are skipped AND counted
  - resumable: rerun at any time; players, ids and games already fetched are not fetched again,
    and new runs only ask for games played since the last run (keeps collecting patch after patch)
  - one rate limiter for all calls (default: development key limits), retries on 429 / 5xx

Usage:
    export RIOT_API_KEY=RGAPI-...            (or put the key alone in improved/soloq/.riot_key)
    python3 improved/soloq/fetch_soloq.py players            # Challenger/GM(/Master) player lists
    python3 improved/soloq/fetch_soloq.py ids --days 30      # their ranked game ids since last run
    python3 improved/soloq/fetch_soloq.py games              # download the games not fetched yet
    python3 improved/soloq/fetch_soloq.py all --days 30      # all three
  options: --regions kr,euw1,...   --tiers CHALLENGER,GRANDMASTER,MASTER   --max-games N
           --rate 100/120,20/1     (requests/seconds; use your key's limits if it's a production key)

Each region is kept in its own folder, improved/soloq/data/<region>/, so one process per region can run
in parallel: Riot counts the rate limit separately per region (checked: the X-App-Rate-Limit-Count
headers of kr/asia and euw1/europe count independently), so three regions download ~3x faster:
    for r in kr euw1 na1; do python3 improved/soloq/fetch_soloq.py all --regions $r --days 365 & done
Several regions in one process still works (one after the other). Game ids are saved after every
player, so a stopped run loses at most one player's ids.

Output (improved/soloq/data/<region>/, git-ignored; the same files per region):
    games.csv        one row per game: match_id, region, date, patch, duration_s, blue_win,
                     blue_top .. red_sup (champions), blue_ban1 .. red_ban5
    skipped.csv      match_id, region, reason   (remake, roles missing, ...)
    players_<region>.txt, ids_<region>.txt, state.json
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, deque

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(HERE, "data")
DATA = DATA_ROOT            # set to DATA_ROOT/<region> by main() for each region
KEY_FILE = os.path.join(HERE, ".riot_key")

SOLO_QUEUE = 420
REGIONS = ["kr", "euw1", "eun1", "na1", "br1"]
ROUTING = {"kr": "asia", "jp1": "asia", "euw1": "europe", "eun1": "europe", "tr1": "europe", "ru": "europe",
           "me1": "europe", "na1": "americas", "br1": "americas", "la1": "americas", "la2": "americas",
           "oc1": "sea", "vn2": "sea", "sg2": "sea", "tw2": "sea"}
ROLES = {"TOP": "top", "JUNGLE": "jng", "MIDDLE": "mid", "BOTTOM": "bot", "UTILITY": "sup"}
ROLE_ORDER = ["top", "jng", "mid", "bot", "sup"]
SAMPLE_PASSES = 10           # download every 10th game of the year first, then the next tenth, ...
MIN_GAME_SECONDS = 15 * 60   # shorter = remake or early surrender: the draft didn't get to matter

COLUMNS = (["match_id", "region", "date", "patch", "duration_s", "blue_win"]
           + [f"{s}_{r}" for s in ("blue", "red") for r in ROLE_ORDER]
           + [f"{s}_ban{i}" for s in ("blue", "red") for i in range(1, 6)])


# ------------------------------------------------------------------ API key / HTTP ----
def api_key():
    key = os.environ.get("RIOT_API_KEY", "").strip()
    if not key and os.path.exists(KEY_FILE):
        key = open(KEY_FILE, encoding="utf-8").read().strip()
    if not key:
        sys.exit("No API key: set RIOT_API_KEY or put the key in improved/soloq/.riot_key")
    return key


FAILED = object()      # Riot.get's 'gave up' result: distinct from None (404)


class Riot:
    """Every call goes through one limiter that respects all the key's limits at once."""

    def __init__(self, key, limits):
        self.s = requests.Session()
        self.s.headers["X-Riot-Token"] = key
        self.limits = [(n, secs, deque()) for n, secs in limits]
        self.calls = 0

    def _wait(self):
        while True:
            now = time.monotonic()
            pause = 0.0
            for n, secs, q in self.limits:
                while q and now - q[0] >= secs:
                    q.popleft()
                if len(q) >= n:
                    pause = max(pause, secs - (now - q[0]) + 0.05)
            if pause <= 0:
                for _, _, q in self.limits:
                    q.append(now)
                return
            time.sleep(pause)

    def get(self, url, params=None):
        """JSON, None for 404 (not found), or FAILED after 8 attempts (network or server trouble: callers
        must not treat that as 'not found', so the request is retried on the next run). Stops on a bad key."""
        for attempt in range(8):
            self._wait()
            try:
                r = self.s.get(url, params=params, timeout=30)
            except requests.RequestException as e:
                print(f"  network error ({e.__class__.__name__}), retrying", flush=True)
                time.sleep(5 * (attempt + 1))
                continue
            self.calls += 1
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 10))
                print(f"  rate limited, waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            if r.status_code in (401, 403):
                sys.exit(f"API key refused ({r.status_code}): it may have expired (development keys last 24 hours).")
            if r.status_code >= 500:
                print(f"  Riot server error {r.status_code}, retrying", flush=True)
                time.sleep(5 * (attempt + 1))
                continue
            print(f"  unexpected {r.status_code} for {url}: {r.text[:200]}", flush=True)
            return FAILED
        print(f"  gave up on {url} after 8 attempts", flush=True)
        return FAILED


# ------------------------------------------------------------------ champion names ----
def champion_names():
    """Riot champion id -> name as Oracle's Elixir writes it (Data Dragon display names)."""
    versions = requests.get("https://ddragon.leagueoflegends.com/api/versions.json", timeout=30).json()
    data = requests.get(f"https://ddragon.leagueoflegends.com/cdn/{versions[0]}/data/en_US/champion.json",
                        timeout=30).json()["data"]
    return {int(c["key"]): c["name"] for c in data.values()}


# ------------------------------------------------------------------ state ----
def load_state():
    path = os.path.join(DATA, "state.json")
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"ids_until": {}}


def save_state(state):
    tmp = os.path.join(DATA, "state.json.tmp")
    json.dump(state, open(tmp, "w", encoding="utf-8"), indent=1)
    os.replace(tmp, os.path.join(DATA, "state.json"))


def read_lines(path):
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


# ------------------------------------------------------------------ stage 1: players ----
def fetch_players(riot, regions, tiers):
    for region in regions:
        puuids = set()
        for tier in tiers:
            page = 1
            while True:
                url = f"https://{region}.api.riotgames.com/lol/league-exp/v4/entries/RANKED_SOLO_5x5/{tier}/I"
                entries = riot.get(url, {"page": page})
                if entries is FAILED:
                    sys.exit(f"{region} {tier} page {page}: gave up after 8 attempts; the old player list is kept. "
                             "Rerun later.")
                if not entries:
                    break
                missing = sum(1 for e in entries if not e.get("puuid"))
                if missing:
                    print(f"  {region} {tier} page {page}: {missing} entries without a puuid, skipped")
                puuids.update(e["puuid"] for e in entries if e.get("puuid"))
                page += 1
        path = os.path.join(DATA, f"players_{region}.txt")
        old = set(read_lines(path))
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(puuids)) + "\n")
        print(f"{region}: {len(puuids):,} players ({len(puuids - old):,} new since last run)", flush=True)


# ------------------------------------------------------------------ stage 2: game ids ----
def fetch_ids(riot, regions, days, state):
    now = int(time.time())
    for region in regions:
        players = read_lines(os.path.join(DATA, f"players_{region}.txt"))
        if not players:
            print(f"{region}: no player list yet, run 'players' first")
            continue
        # only ask for games since the last run (or the last `days` days, whichever is later)
        since = max(now - days * 86400, int(state["ids_until"].get(region, 0)))
        path = os.path.join(DATA, f"ids_{region}.txt")
        known = set(read_lines(path))
        new = set()
        failed = 0
        out = open(path, "a", encoding="utf-8")
        for i, puuid in enumerate(players, 1):
            before = len(new)
            start = 0
            while True:
                ids = riot.get(f"https://{ROUTING[region]}.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids",
                               {"startTime": since, "endTime": now, "queue": SOLO_QUEUE, "start": start, "count": 100})
                if ids is FAILED:
                    failed += 1
                    break
                if not ids:
                    break
                fresh = [x for x in ids if x not in known and x not in new]
                new.update(fresh)
                for x in fresh:             # saved straight away: a stopped run keeps what it found
                    out.write(x + "\n")
                if len(ids) < 100:
                    break
                start += 100
            if len(new) > before:
                out.flush()
            if i % 100 == 0:
                print(f"  {region}: {i:,}/{len(players):,} players, {len(new):,} new game ids", flush=True)
        out.close()
        if failed:
            print(f"{region}: {failed} player(s) had a request that failed after 8 attempts, so their id lists may "
                  "be incomplete. The 'since' date is NOT moved forward, so the next run asks for those dates again "
                  "(ids already saved are not added twice).", flush=True)
        else:
            state["ids_until"][region] = now
            save_state(state)
        print(f"{region}: {len(new):,} new game ids (total {len(known) + len(new):,})", flush=True)


# ------------------------------------------------------------------ stage 3: games ----
def match_number(mid):
    try:
        return int(mid.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return float("inf")          # unreadable id: downloaded last, still downloaded


def parse_game(m, names, unknown):
    """One games.csv row, or (None, reason) when the game can't be used."""
    info = m["info"]
    if info.get("queueId") != SOLO_QUEUE:
        return None, "not ranked solo queue"
    duration = info.get("gameDuration", 0)
    if duration > 100000:            # very old games report milliseconds
        duration //= 1000
    if duration < MIN_GAME_SECONDS or any(p.get("gameEndedInEarlySurrender") for p in info["participants"]):
        return None, "remake or early surrender"
    teams = {t["teamId"]: t for t in info["teams"]}
    if set(teams) != {100, 200} or teams[100]["win"] == teams[200]["win"]:
        return None, "no clear winner"

    def champ(cid, name_from_api):
        if cid in names:
            return names[cid]
        unknown[(cid, name_from_api)] += 1
        return f"UNKNOWN_{cid}_{name_from_api}"

    picks = {}
    for p in info["participants"]:
        side = "blue" if p["teamId"] == 100 else "red"
        role = ROLES.get(p.get("teamPosition", ""))
        if role is None:
            return None, f"role missing ({p.get('teamPosition') or 'blank'})"
        key = f"{side}_{role}"
        if key in picks:
            return None, f"two players in {key}"
        picks[key] = champ(p["championId"], p.get("championName", "?"))
    if len(picks) != 10:
        return None, "not 10 players with roles"

    row = {"match_id": m["metadata"]["matchId"], "date": time.strftime("%Y-%m-%d %H:%M:%S",
                                                                       time.gmtime(info["gameCreation"] / 1000)),
           "patch": ".".join(info.get("gameVersion", "?").split(".")[:2]), "duration_s": duration,
           "blue_win": int(bool(teams[100]["win"]))}
    row.update(picks)
    for tid, side in ((100, "blue"), (200, "red")):
        bans = sorted(teams[tid].get("bans", []), key=lambda b: b.get("pickTurn", 0))
        for i in range(5):
            cid = bans[i]["championId"] if i < len(bans) else -1
            row[f"{side}_ban{i + 1}"] = "" if cid in (-1, None) else champ(cid, "ban")
    return row, None


def fetch_games(riot, regions, max_games):
    names = champion_names()
    games_path, skipped_path = os.path.join(DATA, "games.csv"), os.path.join(DATA, "skipped.csv")
    done = set()
    for path in (games_path, skipped_path):
        if os.path.exists(path):
            done.update(r["match_id"] for r in csv.DictReader(open(path, encoding="utf-8")))
    new_g = not os.path.exists(games_path)
    new_s = not os.path.exists(skipped_path)
    gf = open(games_path, "a", newline="", encoding="utf-8")
    sf = open(skipped_path, "a", newline="", encoding="utf-8")
    gw = csv.DictWriter(gf, fieldnames=COLUMNS)
    sw = csv.DictWriter(sf, fieldnames=["match_id", "region", "reason"])
    if new_g:
        gw.writeheader()
    if new_s:
        sw.writeheader()
    unknown, reasons = Counter(), Counter()
    saved = 0
    try:
        for region in regions:
            # Order: date order (match ids grow over time within a server; ids from another server, a few
            # e.g. TR1_ in EUW, go after this server's, also in their own date order). Then SAMPLED: pass 1
            # downloads every 10th game of the whole year, oldest first, pass 2 the next tenth, and so on, so
            # every month gets games early instead of waiting days for the newest. Positions are taken in the
            # full id list (games already fetched included), so the passes stay the same across restarts;
            # games already in games.csv / skipped.csv are never fetched again.
            ordered = sorted(read_lines(os.path.join(DATA, f"ids_{region}.txt")),
                             key=lambda m: (not m.upper().startswith(region.upper() + "_"), match_number(m)))
            todo = [m for _, _, m in sorted((i % SAMPLE_PASSES, i, m) for i, m in enumerate(ordered) if m not in done)]
            print(f"{region}: {len(todo):,} games to download", flush=True)
            t0 = time.time()
            for i, mid in enumerate(todo, 1):
                if max_games and saved >= max_games:
                    break
                m = riot.get(f"https://{ROUTING[region]}.api.riotgames.com/lol/match/v5/matches/{mid}")
                if m is FAILED:              # not recorded anywhere: fetched again on the next run
                    reasons["failed after 8 attempts (will retry next run)"] += 1
                    continue
                if m is None:
                    row, reason = None, "not found"
                else:
                    row, reason = parse_game(m, names, unknown)
                if row is None:
                    sw.writerow({"match_id": mid, "region": region, "reason": reason})
                    reasons[reason] += 1
                else:
                    row["region"] = region
                    gw.writerow(row)
                    saved += 1
                done.add(mid)
                if i % 200 == 0:
                    gf.flush(); sf.flush()
                    rate = i / (time.time() - t0)
                    print(f"  {region}: {i:,}/{len(todo):,} ({rate * 60:.0f}/min, about "
                          f"{(len(todo) - i) / rate / 3600:.1f} h left for this region)", flush=True)
    finally:
        gf.close(); sf.close()
        print(f"\nsaved {saved:,} games -> {games_path}")
        for r, n in reasons.most_common():
            print(f"  skipped {n:,}: {r}")
        for (cid, nm), n in unknown.most_common():
            print(f"  champion id {cid} ('{nm}') not in Data Dragon: written as UNKNOWN_{cid}_{nm} ({n:,} times)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["players", "ids", "games", "all"])
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--tiers", default="CHALLENGER,GRANDMASTER")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--rate", default="100/120,20/1", help="requests/seconds pairs (development key default)")
    a = ap.parse_args()
    regions = a.regions.split(",")
    bad = [r for r in regions if r not in ROUTING]
    if bad:
        sys.exit(f"unknown region(s): {bad}")
    limits = [tuple(int(x) for x in part.split("/")) for part in a.rate.split(",")]
    global DATA
    riot = Riot(api_key(), limits)
    for region in regions:
        DATA = os.path.join(DATA_ROOT, region)
        os.makedirs(DATA, exist_ok=True)
        state = load_state()
        if a.stage in ("players", "all"):
            fetch_players(riot, [region], a.tiers.split(","))
        if a.stage in ("ids", "all"):
            fetch_ids(riot, [region], a.days, state)
        if a.stage in ("games", "all"):
            fetch_games(riot, [region], a.max_games)
    print(f"{riot.calls:,} API calls")


if __name__ == "__main__":
    main()
