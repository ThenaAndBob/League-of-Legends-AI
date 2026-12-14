"""
lol_split_by_league.compute_derived, made resumable.

compute_derived walks a league's games in date order and keeps running counts (patch win rates,
last 5, head-to-head, series score, champion win rates). A game's features only use EARLIER
games, so the counts can be saved after a run and carried on for new games.

The loop below is the same as compute_derived's, line for line; only the containers changed
(plain dicts, so the state can be pickled). test_incremental.py checks that it gives exactly the
same output as compute_derived.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import lol_split_by_league as lsl  # noqa: E402  (has a __main__ guard, so importing runs nothing)

clean, find_col, ROLES = lsl.clean, lsl.find_col, lsl.ROLES


def game_key(date, gid):
    """Processing order of games: by date, then gameid (as compute_derived sorts them)."""
    return (date if isinstance(date, str) else "", str(gid))


class LeagueHistory:
    def __init__(self, league):
        self.league = league
        self.min_games = lsl.MIN_GAMES_SMALL if league.upper() not in lsl.LARGE_LEAGUES else lsl.MIN_GAMES_LARGE
        self.cpw, self.cpg = {}, {}          # (patch, champion) -> wins / games
        self.tpw, self.tpg = {}, {}          # (patch, team)     -> wins / games
        self.h2h = {}                        # (team, opponent)  -> wins
        self.form = {}                       # team -> list of 1/0 results
        self.series = {}                     # (teamA, teamB, day) -> [wins of min team, wins of max team]
        self.last_key = None                 # (date, gameid) of the latest game processed: games are
                                             # processed in this order, so new games must come after it
        self.seen = {}                       # gameid -> date, for every game processed

    def advance(self, ldf):
        """Process the games in ldf (all of them after last_key). Returns
        {gameid: features} for those games, as compute_derived would have."""
        gid_c = find_col(ldf, "gameid", "game_id")
        patch_c = find_col(ldf, "patch", "version")
        champ_c = find_col(ldf, "champion", "champ")
        res_c = find_col(ldf, "result", "win")
        team_c = find_col(ldf, "teamname", "team")
        pos_c = find_col(ldf, "position")
        side_c = find_col(ldf, "side", "teamside")
        date_c = find_col(ldf, "date", "datetime", "starttime")
        if not all([gid_c, patch_c, champ_c, res_c, team_c, pos_c, date_c]):
            return {}
        min_games = self.min_games

        t_rows = ldf[ldf[pos_c].astype(str).str.lower() == "team"].sort_values(date_c, kind="stable").copy()
        p_rows = ldf[ldf[pos_c].astype(str).str.lower().isin(ROLES)].sort_values(date_c, kind="stable").copy()
        game_meta = t_rows.drop_duplicates(subset=[gid_c])[[gid_c, date_c, patch_c]].sort_values(
            [date_c, gid_c], kind="stable")

        t_by_game = {g: grp for g, grp in t_rows.groupby(gid_c)}
        p_by_game = {g: grp for g, grp in p_rows.groupby(gid_c)}
        ctx = {}

        for _, meta in game_meta.iterrows():
            gid = meta[gid_c]; patch = clean(meta.get(patch_c, ""))
            dt = clean(meta.get(date_c, "")); dbkt = dt[:10] if len(dt) >= 10 else dt
            raw_date = meta[date_c]
            self.seen[str(gid)] = raw_date if isinstance(raw_date, str) else ""
            key = game_key(raw_date, gid)
            if self.last_key is None or key > self.last_key:
                self.last_key = key
            tg = t_by_game.get(gid); pg = p_by_game.get(gid)
            if tg is None or len(tg) < 2: continue
            if side_c and side_c in tg.columns:
                sl = tg[side_c].str.lower(); bt = tg[sl == "blue"]; rt = tg[sl == "red"]
                if bt.empty or rt.empty: bt, rt = tg.head(1), tg.tail(1)
            else: bt, rt = tg.head(1), tg.tail(1)
            blue_t = bt.iloc[0]; red_t = rt.iloc[0]
            t1 = clean(blue_t.get(team_c, "")); t2 = clean(red_t.get(team_c, ""))
            sk = (min(t1, t2), max(t1, t2), dbkt); sc = self.series.setdefault(sk, [0, 0])
            ss = f"{sc[0]}-{sc[1]}" if t1 <= t2 else f"{sc[1]}-{sc[0]}"

            cwr = {}
            if pg is not None:
                for _, pr in pg.iterrows():
                    ch = clean(pr.get(champ_c, "")); key = (patch, ch)
                    g = self.cpg.get(key, 0)
                    cwr[ch] = round(self.cpw.get(key, 0) / g, 3) if g >= min_games else ""

            def twr(t):
                key = (patch, t); g = self.tpg.get(key, 0)
                return round(self.tpw.get(key, 0) / g, 3) if g >= min_games else ""

            def l5(t):
                h = self.form.get(t, []); rec = h[-5:] if len(h) >= 5 else h
                return f"{sum(rec)}W-{len(rec) - sum(rec)}L"

            ctx[str(gid)] = {
                "team1_patch_winrate": twr(t1),
                "team2_patch_winrate": twr(t2),
                "head_to_head": f"{self.h2h.get((t1, t2), 0)}-{self.h2h.get((t2, t1), 0)}",
                "team1_last5": l5(t1),
                "team2_last5": l5(t2),
                "series_score_before_game": ss,
                "champ_wr": cwr,
            }

            b_won = clean(blue_t.get(res_c, "")) == "1"
            r_won = clean(red_t.get(res_c, "")) == "1"
            for t in (t1, t2):
                self.tpg[(patch, t)] = self.tpg.get((patch, t), 0) + 1
            if b_won:
                self.tpw[(patch, t1)] = self.tpw.get((patch, t1), 0) + 1
                self.form.setdefault(t1, []).append(1); self.form.setdefault(t2, []).append(0)
                self.h2h[(t1, t2)] = self.h2h.get((t1, t2), 0) + 1
                if t1 <= t2: sc[0] += 1
                else: sc[1] += 1
            elif r_won:
                self.tpw[(patch, t2)] = self.tpw.get((patch, t2), 0) + 1
                self.form.setdefault(t1, []).append(0); self.form.setdefault(t2, []).append(1)
                self.h2h[(t2, t1)] = self.h2h.get((t2, t1), 0) + 1
                if t2 <= t1: sc[0] += 1
                else: sc[1] += 1
            if pg is not None:
                for _, pr in pg.iterrows():
                    ch = clean(pr.get(champ_c, "")); r2 = clean(pr.get(res_c, ""))
                    key = (patch, ch); self.cpg[key] = self.cpg.get(key, 0) + 1
                    if r2 == "1": self.cpw[key] = self.cpw.get(key, 0) + 1
        return ctx
