"""LOBO title odds: Monte Carlo of the rest of the WNBA season + playoffs.

For every rating snapshot, simulate the remaining regular-season games,
seed that season's playoff format from the simulated standings, then play
the bracket. Anything already played as of the snapshot date is fixed.
Replaces the old leave-one-season-out logistic model (which needed ~25
seasons of champion labels per phase and couldn't produce per-round odds).

Game model (fit on 6,813 WNBA games 1997-2025, pre-game snapshot ratings,
probit by log loss):
    P(home win) = Phi(A * (rating_home - rating_away + home_pts))
A = 0.0868 (2026-12 refit for the mock-game ratings; was 0.0654 when realized margin ~ 0.71 x rating gap,
residual SD ~12 pts). Home court shrank over time, so home_pts is by era:
3.7 through 2011, 2.1 from 2012, 0 for the 2020 bubble (refit 2026-12 for the
mock-game ratings; was 4.9 / 2.8).

Output per (snapshot, team): probability of making the playoffs, reaching
each later round, and winning the title (the Title odds column).
"""
import hashlib
import json as _json
import multiprocessing as _mp
import os as _os
import pickle

import numpy as np
import pandas as pd
from scipy.special import ndtr

N_SIMS = 10_000            # every snapshot, playoffs included (fleet standard since 2026-10-02)
# Refit 2026-12 for the mock-game ratings (smaller rating gaps): same procedure as the original fit,
# new value = old value x (refit on new ratings / refit on old ratings). research: goat-face-validity-2026-12/shrink
A = 0.0868   # was 0.0654
# Ratings aren't fixed for the rest of the season: each simulation gives
# every team a random rating offset for the remaining games, SD =
# DRIFT_SD0 * (share of regular season left)**DRIFT_K, fit to how far this
# league's ratings actually moved from each date to the end of the regular
# season. Zero once the regular season is over. (Same fix as DILLON: fixed
# ratings made early-season odds overconfident.)
# WNBA: the measured shape (SD 5.05 * left**0.50) helped at 10% of the
# season but cost a little from 25% on, where WNBA odds were already
# slightly underconfident; fading it faster (**1.5) keeps the early gain
# (champion -log p 2.19 -> 2.02 at 10%) and is neutral later.
DRIFT_SD0, DRIFT_K = 3.73, 1.5   # 2026-12 refit (was 5.05; the 1.5 shape kept)
# Offseason uncertainty (2026-10-17, ported from DUNCAN): ratings going into
# a season still carry last season's games and miss roster changes. Extra
# per-team SD of PRESEASON_SD on opening day, fading linearly to zero over
# PRESEASON_DAYS (two weeks by Ronjan's call: LOBO's ratings window is
# shorter than DUNCAN's, so they catch up faster), combined with the drift
# above in quadrature.
PRESEASON_SD, PRESEASON_DAYS = 2.5, 14   # was 4.0; x opening-weeks rating error ratio for the 2026-12 ratings

# New teams (2026-10-17, ported from DUNCAN): a name the ratings engine
# hasn't seen starts from nothing, so its first games set its rating. For a
# team in its first season under a name, blend its rating with a starting
# point over its first NEW_TEAM_GAMES games (DUNCAN's 30 of 82, scaled to a
# 44-game season): the predecessor's last rating for a relocation,
# EXPANSION_PRIOR for an expansion team (the mean first-season final rating
# of the 13 since 1998, Shock and Mystics through Tempo and the 2026 Fire).
RELOCATED_FROM = {
    'San Antonio Silver Stars': 'Utah Starzz', 'Connecticut Sun': 'Orlando Miracle',
    'Tulsa Shock': 'Detroit Shock', 'Dallas Wings': 'Tulsa Shock',
    'Las Vegas Aces': 'San Antonio Silver Stars',
}
EXPANSION_PRIOR = -4.3   # 2026-12 refit (was -5.5)
NEW_TEAM_GAMES = 16


def new_team_priors(season, ratings_df):
    """{team: starting rating} for teams rated this season but not last.
    ratings_df: (season, date, name, rating) covering at least last season."""
    prev = ratings_df[ratings_df['season'] == season - 1]
    if prev.empty:
        return {}                                   # 1997: everyone is new
    cur = ratings_df[ratings_df['season'] == season]
    new = set(cur['name']) - set(prev['name'])
    out = {}
    for t in new:
        src = prev[prev['name'] == RELOCATED_FROM.get(t, '')]
        out[t] = float(src.sort_values('date')['rating'].iloc[-1]) if len(src) else EXPANSION_PRIOR
    return out


def new_team_weight(n_games):
    return min(n_games / NEW_TEAM_GAMES, 1.0)


def steady_new_teams(ratings, games, priors):
    """ratings: {date: {team: rating}}. Blends each new team's rating toward
    its prior by games played (games: the season's games) up to that date."""
    if not priors:
        return ratings
    played = games[games['home_pts'].notna()]
    out = {}
    for d, day in ratings.items():
        day = dict(day)
        for t, prior in priors.items():
            if t in day:
                n = int(((played['home'] == t) | (played['away'] == t))[played['date'] <= d].sum())
                w = new_team_weight(n)
                day[t] = w * day[t] + (1 - w) * prior
        out[d] = day
    return out


# Standings ties the WNBA broke differently from our head-to-head + point
# differential rule (older tiebreak rules aren't reconstructable from game
# data). Each team listed wins its tie. Found by the bracket-consumption
# check: the real first-round pairings only match with these.
TIEBREAK_WINNERS = {
    1997: ['Charlotte Sting'],   # over Cleveland (15-13) for the 4th spot
    2003: ['Minnesota Lynx'],    # over Seattle (18-16) for West 4th
}


# The real playoff seeds: {season: {'East'/'West': [...]}} in conference
# formats, {season: {'League': [...]}} in league-wide ones. Once the regular
# season is over these ARE the seeds. From Wikipedia's playoff brackets;
# wnba.py adds each new season.
_SEEDS = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'wnba_playoff_seeds.json')
REAL_SEEDS = ({int(k): v for k, v in _json.load(open(_SEEDS)).items()}
              if _os.path.exists(_SEEDS) else {})


def home_pts(season):
    if season == 2020:
        return 0.0
    return 3.7 if season <= 2011 else 2.1   # 2026-12 refit for the mock-game ratings (was 4.9 / 2.8)


# ── Formats ──────────────────────────────────────────────────────────────────
# Seeds: ('conf', conference, k) = k-th in conference; ('lg', k) = k-th
# league-wide; ('W', match_id) = that match's winner; ('RS', match_ids, k) =
# k-th best seed among those matches' winners (re-seeded rounds). Matches:
# (id, round, best_of, slot_a, slot_b). Round 1 = first round played; teams
# with byes enter later.
def _conf_bracket(n_per_conf, first, cf_bo, finals_bo):
    """1998-2015 style: seeded within each conference."""
    m = []
    for c in ('East', 'West'):
        if n_per_conf == 4:
            m += [(f'{c}1', 1, first, ('conf', c, 1), ('conf', c, 4)),
                  (f'{c}2', 1, first, ('conf', c, 2), ('conf', c, 3)),
                  (f'{c}F', 2, cf_bo, ('W', f'{c}1'), ('W', f'{c}2'))]
        elif n_per_conf == 3:  # 1999: 2v3 single game, winner at the 1 seed
            m += [(f'{c}1', 1, 1, ('conf', c, 2), ('conf', c, 3)),
                  (f'{c}F', 2, cf_bo, ('conf', c, 1), ('W', f'{c}1'))]
    last = 3
    m.append(('F', last, finals_bo, ('W', 'EastF'), ('W', 'WestF')))
    return m


FORMAT_1997 = [  # conference winners seeded 1-2, next two best records 3-4
    ('S1', 1, 1, ('lg', 1), ('lg', 4)),
    ('S2', 1, 1, ('lg', 2), ('lg', 3)),
    ('F', 2, 1, ('W', 'S1'), ('W', 'S2')),
]
FORMAT_1998 = [  # top two per conference, crossed
    ('S1', 1, 3, ('conf', 'West', 1), ('conf', 'East', 2)),
    ('S2', 1, 3, ('conf', 'East', 1), ('conf', 'West', 2)),
    ('F', 2, 3, ('W', 'S1'), ('W', 'S2')),
]
FORMAT_2016 = [  # league-wide 8, single-game R1/R2, re-seeded, byes for 1-4
    ('A', 1, 1, ('lg', 5), ('lg', 8)),
    ('B', 1, 1, ('lg', 6), ('lg', 7)),
    ('C', 2, 1, ('lg', 3), ('RS', ('A', 'B'), 2)),
    ('D', 2, 1, ('lg', 4), ('RS', ('A', 'B'), 1)),
    ('S1', 3, 5, ('lg', 1), ('RS', ('C', 'D'), 2)),
    ('S2', 3, 5, ('lg', 2), ('RS', ('C', 'D'), 1)),
    ('F', 4, 5, ('W', 'S1'), ('W', 'S2')),
]


def _league8(finals_bo):  # 2022+: fixed bracket, best-of-3 first round
    return [
        ('A', 1, 3, ('lg', 1), ('lg', 8)),
        ('B', 1, 3, ('lg', 4), ('lg', 5)),
        ('C', 1, 3, ('lg', 2), ('lg', 7)),
        ('D', 1, 3, ('lg', 3), ('lg', 6)),
        ('S1', 2, 5, ('W', 'A'), ('W', 'B')),
        ('S2', 2, 5, ('W', 'C'), ('W', 'D')),
        ('F', 3, finals_bo, ('W', 'S1'), ('W', 'S2')),
    ]


def bracket_for(season):
    if season == 1997:
        return FORMAT_1997
    if season == 1998:
        return FORMAT_1998
    if season == 1999:
        return _conf_bracket(3, 1, 3, 3)
    if season <= 2004:
        return _conf_bracket(4, 3, 3, 3)
    if season <= 2015:
        return _conf_bracket(4, 3, 3, 5)
    if season <= 2021:
        return FORMAT_2016
    if season <= 2024:
        return _league8(5)
    return _league8(7)


def drop_surplus_series_rows(games, season, rs_games_total):
    """Drop scheduled playoff rows a series has no room for. A game moved
    EARLIER keeps its old slot on basketball-reference as an unplayed row
    (2026 Finals Game 3, played 10/21, still listed 10/22), so a series can
    show more games left than best_of minus games played; the surplus is
    the earliest unplayed rows. Round = 1 + earlier playoff opponents (no
    byes: 2022+ formats). games: one season (date, home, away, home_pts)."""
    g = games.sort_values('date', kind='stable')
    counts, ps_idx = {}, []
    for i, h, a in zip(g.index, g['home'], g['away']):
        counts[h], counts[a] = counts.get(h, 0) + 1, counts.get(a, 0) + 1
        if counts[h] > rs_games_total or counts[a] > rs_games_total:
            ps_idx.append(i)
    ps = g.loc[ps_idx]
    bo_by_round = {r: bo for _, r, bo, *_ in bracket_for(season)}
    opps, drop = {}, []
    for k, x in sorted(ps.groupby(ps.apply(lambda r: frozenset((r['home'], r['away'])), axis=1)),
                       key=lambda kx: kx[1]['date'].min()):
        h, a = tuple(k)
        rnd = 1 + max(len(opps.get(h, ())), len(opps.get(a, ())))
        opps.setdefault(h, set()).add(a)
        opps.setdefault(a, set()).add(h)
        bo = bo_by_round.get(rnd)
        if bo is None:
            continue
        open_rows = x[x['home_pts'].isna()]
        surplus = len(open_rows) - (bo - int(x['home_pts'].notna().sum()))
        if surplus > 0:
            drop += list(open_rows.index[:surplus])
    return games.drop(index=drop), drop


def host_pattern(season, best_of):
    """Per game: True = better seed hosts."""
    if best_of == 1:
        return [True]
    if best_of == 3:
        if season <= 2009:
            return [False, True, True]   # lower seed hosted game 1
        if season <= 2015:
            return [True, False, True]   # 1-1-1 (from the game data: 34 of 34 series)
        if 2022 <= season <= 2024:
            return [True, True, False]
        return [True, False, True]       # 2025+: 1-1-1
    if best_of == 5:
        return [True, True, False, False, True]
    return [True, True, False, False, True, False, True]


def round_names(season):
    """(full, short) names for every round, first to last."""
    n = max(r for _, r, *_ in bracket_for(season))
    if n == 2:
        return ['Semifinals', 'Finals'], ['Semi', 'Final']
    if n == 4:
        return (['First Round', 'Second Round', 'Semifinals', 'Finals'],
                ['R1', 'R2', 'Semi', 'Final'])
    if season <= 2015:
        return ['First Round', 'Conference Finals', 'Finals'], ['R1', 'Conf Final', 'Final']
    return ['First Round', 'Semifinals', 'Finals'], ['R1', 'Semi', 'Final']


def entry_rounds(season):
    """Seed slot -> round that seed enters (later than 1 = bye)."""
    out = {}
    for _, rnd, _, *slots in bracket_for(season):
        for sl in slots:
            if sl[0] == 'conf':
                out.setdefault(f"{sl[1][0]}{sl[2]}", rnd)
            elif sl[0] == 'lg':
                out.setdefault(str(sl[1]), rnd)
    return out


class SeasonSim:
    def __init__(self, season, games, rs_games_total, conf_of, ratings):
        """games: season's games (date, home, away, home_pts, visitor_pts; NaN
        pts = scheduled). Regular season = each team's first rs_games_total
        games in date order; everything after is postseason."""
        self.season = season
        g = games.sort_values('date', kind='stable').reset_index(drop=True)
        counts, is_rs = {}, []
        for h, a in zip(g['home'], g['away']):
            ch, ca = counts.get(h, 0) + 1, counts.get(a, 0) + 1
            counts[h], counts[a] = ch, ca
            is_rs.append(ch <= rs_games_total and ca <= rs_games_total)
        g['is_rs'] = is_rs
        rs = g[g['is_rs']]
        self.teams = sorted(set(rs['home']) | set(rs['away']))
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.conf = np.array([conf_of(t, season) for t in self.teams])
        rs = rs.assign(h=rs['home'].map(self.idx), a=rs['away'].map(self.idx))
        self.rs = rs
        self.ps = g[~g['is_rs'] & g['home_pts'].notna()].copy()
        self.ps['winner'] = np.where(self.ps['home_pts'] > self.ps['visitor_pts'],
                                     self.ps['home'], self.ps['away'])
        self.ratings = ratings
        self.bracket = bracket_for(season)
        self.n_rounds = max(r for _, r, *_ in self.bracket)

    def rs_over(self, d):
        return not ((self.rs['date'] > d) | self.rs['home_pts'].isna()).any()

    def _static_tiebreak(self, done):
        """Deterministic tiebreak once the regular season is complete:
        head-to-head win% within each group tied on win%, then point
        differential. Returns a per-team score (higher = better)."""
        T = len(self.teams)
        w = np.zeros(T); gp = np.zeros(T); pd_ = np.zeros(T)
        for h, a, hp, vp in done[['h', 'a', 'home_pts', 'visitor_pts']].itertuples(index=False):
            gp[h] += 1; gp[a] += 1; pd_[h] += hp - vp; pd_[a] += vp - hp
            w[h if hp > vp else a] += 1
        pct = w / np.maximum(gp, 1)
        score = np.zeros(T)
        for p in np.unique(pct):
            grp = np.where(pct == p)[0]
            if len(grp) < 2:
                continue
            gs = set(grp)
            sub = done[done['h'].isin(gs) & done['a'].isin(gs)]
            hw = np.zeros(T); hg = np.zeros(T)
            for h, a, hp, vp in sub[['h', 'a', 'home_pts', 'visitor_pts']].itertuples(index=False):
                hg[h] += 1; hg[a] += 1; hw[h if hp > vp else a] += 1
            h2h = np.where(hg > 0, hw / np.maximum(hg, 1), 0.5)
            score[grp] = h2h[grp] * 1000 + pd_[grp] / 1000
        for t in TIEBREAK_WINNERS.get(self.season, []):
            score[self.idx[t]] += 1e6
        return score

    def odds_at(self, d, n_sims=N_SIMS, capture=None):
        """capture: an optional dict filled with per-simulation results
        (Daily Matchups); draws no extra random numbers."""
        T = len(self.teams)
        rng = np.random.default_rng(int(pd.Timestamp(d).strftime('%Y%m%d')))
        rt = self.ratings.get(d, {})
        R = np.array([rt.get(t, 0.0) for t in self.teams])
        hp = home_pts(self.season)

        def p_home(h, a, edge):
            return ndtr(A * (R[h] - R[a] + edge))

        played = self.rs['home_pts'].notna() & (self.rs['date'] <= d)
        done, rest = self.rs[played], self.rs[~played]
        frac_left = len(rest) / max(len(self.rs), 1)
        sd = DRIFT_SD0 * frac_left ** DRIFT_K if frac_left > 0 else 0.0
        if sd > 0 and PRESEASON_SD > 0:
            days_in = max((pd.Timestamp(d) - self.rs['date'].min()).days, 0)
            extra = PRESEASON_SD * max(0.0, 1 - days_in / PRESEASON_DAYS)
            sd = (sd ** 2 + extra ** 2) ** 0.5
        E = rng.normal(0.0, sd, (n_sims, T)) if sd > 0 else None   # per-sim rating offsets
        w0 = np.zeros(T); g0 = np.zeros(T)
        for h, a, hpt, vpt in done[['h', 'a', 'home_pts', 'visitor_pts']].itertuples(index=False):
            g0[h] += 1; g0[a] += 1; w0[h if hpt > vpt else a] += 1
        W = np.tile(w0, (n_sims, 1)); G = np.tile(g0, (n_sims, 1))
        if len(rest):
            h = rest['h'].to_numpy(); a = rest['a'].to_numpy()
            ph = p_home(h, a, hp) if E is None else ndtr(A * (R[h] - R[a] + E[:, h] - E[:, a] + hp))
            hw = (rng.random((n_sims, len(rest))) < ph).astype(float)
            if capture is not None:
                capture['rest'] = rest.reset_index(drop=True)
                capture['hw'] = hw.astype(bool)
                capture['E'] = E
            Hm = np.zeros((len(rest), T)); Hm[np.arange(len(rest)), h] = 1
            Am = np.zeros((len(rest), T)); Am[np.arange(len(rest)), a] = 1
            W += hw @ Hm + (1 - hw) @ Am
            if capture is not None:
                capture['W'] = W            # final regular-season wins per sim
            G += np.ones_like(hw) @ (Hm + Am)
        # Projected record (Standings' Proj Record bar): 10th/50th/90th
        # percentile of simulated final wins while games remain. Actual
        # simulated values; draws no random numbers.
        proj = ((np.quantile(W, [0.1, 0.5, 0.9], axis=0, method='inverted_cdf'), G[0])
                if len(rest) else None)
        pct = W / np.maximum(G, 1)
        static = self._static_tiebreak(done) if rest.empty else np.zeros(T)
        noise = rng.random((n_sims, T))   # drawn either way: keeps the RNG stream fixed
        sim_ix = np.arange(n_sims)
        # Once the regular season is over every sim has the same final table,
        # so seed one row and broadcast it (same change as DUNCAN, where the
        # full-width sort was ~75% of the post-season cost).
        S = 1 if rest.empty else n_sims
        six = np.arange(S)
        pct_s = pct[:S]
        # Single sortable key per team: win% first, then the tiebreak order
        # (static rank + coin flip), scaled below the smallest possible win%
        # gap so it only ever splits exact ties.
        srank = np.unique(static, return_inverse=True)[1].astype(float)  # equal until broken
        tie_term = (srank[None, :] + noise[:S]) * 1e-8

        # Rank within a team subset: returns (S, k) team idx, best first.
        def ranked(members):
            m = np.array(members)
            return m[np.argsort(-(pct_s[:, m] + tie_term[:, m]), axis=1, kind='stable')]

        lg_all = ranked(range(T))
        by_conf = {c: ranked(np.where(self.conf == c)[0]) for c in ('East', 'West')}
        if self.season == 1997:  # conference winners take seeds 1-2
            winners = np.stack([by_conf['East'][:, 0], by_conf['West'][:, 0]], 1)
            wp = pct_s[six[:, None], winners] + tie_term[six[:, None], winners]
            o = np.argsort(-wp, axis=1)
            top2 = np.take_along_axis(winners, o, 1)
            rest_ = np.array([[t for t in row if t not in set(tp)] for row, tp in zip(lg_all, top2)])
            lg_all = np.concatenate([top2, rest_], 1)
        if rest.empty and self.season in REAL_SEEDS:
            for c, real in REAL_SEEDS[self.season].items():
                top = [self.idx[t] for t in real]
                if c == 'League':
                    lg_all = np.array([top + [t for t in lg_all[0] if t not in top]])
                else:
                    by_conf[c] = np.array([top + [t for t in by_conf[c][0] if t not in top]])
        # overall rank number per team (for home court + re-seeding)
        lg_rank = np.empty((S, T), dtype=int)
        lg_rank[six[:, None], lg_all] = np.arange(T)[None, :]
        if S == 1:
            by_conf = {c: np.broadcast_to(v, (n_sims, v.shape[1])) for c, v in by_conf.items()}
            lg_all = np.broadcast_to(lg_all, (n_sims, T))
            lg_rank = np.broadcast_to(lg_rank, (n_sims, T))

        ps_by_pair = {}
        for r in self.ps[self.ps['date'] <= d].itertuples(index=False):
            ps_by_pair.setdefault(frozenset((r.home, r.away)), []).append(r.winner)

        # Who had home court in each real series, from Game 1's host and the
        # format's pattern (best-of-3 before 2016 opened at the lower seed).
        # Set by the standings before the series, not by its result.
        first_host = {}
        for r in self.ps.itertuples(index=False):
            first_host.setdefault(frozenset((r.home, r.away)), r.home)
        self.host_miss = 0

        self.used_actual = 0  # validation: real PS games the bracket consumed
        # Once the regular season is over the seeds are fixed; record them and
        # every matchup whose teams are settled (for the playoff odds tab).
        self.rs_complete = rest.empty
        self.seeds = {}
        if self.rs_complete:
            conf_fmt = any(sl[0] == 'conf' for m in self.bracket for sl in m[3:])
            if conf_fmt:
                for c, arr in by_conf.items():
                    for k, t in enumerate(arr[0]):
                        self.seeds[self.teams[t]] = f"{c[0]}{k + 1}"
            else:
                for k, t in enumerate(lg_all[0]):
                    self.seeds[self.teams[t]] = str(k + 1)
        self.matchups = []  # (round, best_of, team_a, team_b, [winners so far])
        reach = np.zeros((self.n_rounds + 2, T))  # [0]=playoffs, [k]=reach round k, [-1]=champ
        entered = np.zeros((n_sims, T), dtype=bool)
        res = {}
        if capture is not None:
            capture['ps_next'] = []   # (team_a, team_b, a's result in each sim, best-of, round) for each fixed series' next game

        def slot(s):
            if s[0] == 'conf':
                return by_conf[s[1]][:, s[2] - 1]
            if s[0] == 'lg':
                return lg_all[:, s[1] - 1]
            if s[0] == 'W':
                return res[s[1]]
            pool = np.stack([res[m] for m in s[1]], 1)            # 're-seed'
            o = np.argsort(lg_rank[sim_ix[:, None], pool], axis=1)
            return np.take_along_axis(pool, o, 1)[:, s[2] - 1]

        for mid, rnd, bo, sa, sb in self.bracket:
            a, b = slot(sa), slot(sb)
            for t, arr in ((a, 'a'), (b, 'b')):
                new = ~entered[sim_ix, t]
                entered[sim_ix, t] = True
                np.add.at(reach[0], t[new], 1)
                # A bye counts as getting through the rounds it skipped.
                for k in range(2, rnd):
                    np.add.at(reach[k], t[new], 1)
                np.add.at(reach[rnd], t, 1)
            a_better = lg_rank[sim_ix, a] < lg_rank[sim_ix, b]
            fixed = np.all(a == a[0]) and np.all(b == b[0])
            real_host = first_host.get(frozenset((self.teams[a[0]], self.teams[b[0]]))) if fixed else None
            if real_host is not None and self.season != 2020:     # 2020: bubble, no home court
                real_a = (real_host == self.teams[a[0]]) == host_pattern(self.season, bo)[0]
                self.host_miss += bool(a_better[0]) != real_a
                a_better = np.full(n_sims, real_a)
            actual = ps_by_pair.get(frozenset((self.teams[a[0]], self.teams[b[0]])), []) if fixed else []
            if fixed and self.rs_complete:
                self.matchups.append((rnd, bo, self.teams[a[0]], self.teams[b[0]], list(actual[:bo])))
            need = bo // 2 + 1
            wa = np.zeros(n_sims, dtype=int); wb = np.zeros(n_sims, dtype=int)
            for gi, better_hosts in enumerate(host_pattern(self.season, bo)):
                if gi < len(actual):
                    won = np.full(n_sims, actual[gi] == self.teams[a[0]])
                    self.used_actual += 1
                else:
                    a_home = a_better if better_hosts else ~a_better
                    edge = np.where(a_home, hp, -hp)
                    off = 0.0 if E is None else E[sim_ix, a] - E[sim_ix, b]
                    won = rng.random(n_sims) < ndtr(A * (R[a] - R[b] + off + edge))
                    if capture is not None and fixed and gi == len(actual):
                        capture['ps_next'].append((self.teams[a[0]], self.teams[b[0]], won, bo, rnd))
                live = (wa < need) & (wb < need)
                wa += won & live; wb += ~won & live
            res[mid] = np.where(wa >= need, a, b)
        np.add.at(reach[-1], res['F'], 1)
        if capture is not None:
            capture['teams'] = self.teams
            capture['made'] = entered.copy()
            capture['champ'] = res['F']
        reach /= n_sims
        cols = ['playoffs'] + [f'r{k}' for k in range(2, self.n_rounds + 1)] + ['champ']
        rows = np.vstack([reach[0]] + [reach[k] for k in range(2, self.n_rounds + 1)] + [reach[-1]])
        out = pd.DataFrame(rows.T, index=self.teams, columns=cols)
        if proj is not None:
            (out['proj_lo'], out['proj_mid'], out['proj_hi']), out['proj_games'] = proj
        return out


def compute(games, ratings_df, rs_games_by_season, conf_of, current_season, log=print):
    """games: all WNBA games (season, date, home, away, home_pts, visitor_pts),
    Commissioner's Cup final excluded, scheduled games with NaN points.
    ratings_df: (season, date, name, rating). Returns (odds, brackets):
    odds = long DataFrame (season, date, team, playoffs, r2.., champ);
    brackets = {season: {date: (seeds, matchups)}} for every snapshot on or
    after the end of the regular season."""
    out = []
    brackets = {}
    for season, g in games.groupby('season'):
        season = int(season)
        rsub = ratings_df[ratings_df['season'] == season]
        ratings = {d: dict(zip(x['name'], x['rating'])) for d, x in rsub.groupby('date')}
        if not ratings:
            continue
        ratings = steady_new_teams(ratings, g, new_team_priors(season, ratings_df))
        sim = SeasonSim(season, g, rs_games_by_season(season), conf_of, ratings)
        for d in sorted(ratings):
            n = N_SIMS
            o = sim.odds_at(d, n_sims=n)
            if sim.rs_complete:
                brackets.setdefault(season, {})[d] = (dict(sim.seeds), list(sim.matchups), n)
            o.index.name = 'team'
            o = o.reset_index()
            o['season'] = season
            o['date'] = d
            out.append(o)
        log(f"  {season}: {len(ratings)} snapshots")
    return pd.concat(out, ignore_index=True), brackets


# ---------------------------------------------------------------------------
# Per-season cache. Every snapshot seeds its own RNG from its date, so a
# season's odds depend only on the engine and that season's inputs; finished
# seasons are reused until one of those changes. Fingerprint = this file +
# the season's games (full sort key, so tie order can't change the hash) +
# its ratings to 3dp + its schedule length and conferences.
_JOB = {}


def _fingerprint(season, games, ratings_df, rs_games_by_season, conf_of):
    h = hashlib.sha256(open(_os.path.abspath(__file__), 'rb').read())
    g = games[games['season'] == season]
    h.update(g.sort_values(list(g.columns), kind='stable').to_csv(index=False).encode())
    r = ratings_df[ratings_df['season'] == season].sort_values(['date', 'name']).copy()
    r['rating'] = r['rating'].round(3)
    h.update(r.to_csv(index=False).encode())
    teams = sorted(set(g['home']) | set(g['away']))
    h.update(repr((rs_games_by_season(season), [(t, conf_of(t, season)) for t in teams])).encode())
    h.update(repr(REAL_SEEDS.get(season)).encode())     # this season's real seeds only
    h.update(repr(sorted((t, round(v, 3)) for t, v in new_team_priors(season, ratings_df).items())).encode())
    return h.hexdigest()


def _one(season):
    j = _JOB
    return season, compute(j['games'][j['games']['season'] == season],
                           j['ratings'][j['ratings']['season'].isin([season - 1, season])],
                           j['rsg'], j['conf_of'], j['current'], log=lambda *_: None)


def compute_cached(games, ratings_df, rs_games_by_season, conf_of, current_season,
                   cache_dir='title_odds_cache', workers=None, log=print):
    """compute() over every season, reusing cached seasons whose fingerprint
    still matches and recomputing the rest in parallel."""
    _os.makedirs(cache_dir, exist_ok=True)
    seasons = sorted(int(s) for s in games['season'].unique()
                     if (ratings_df['season'] == s).any())
    results, todo, sigs = {}, [], {}
    for s in seasons:
        sigs[s] = _fingerprint(s, games, ratings_df, rs_games_by_season, conf_of)
        path = _os.path.join(cache_dir, f'{s}.pkl')
        if _os.path.exists(path):
            try:
                sig, payload = pickle.load(open(path, 'rb'))
                if sig == sigs[s]:
                    results[s] = payload
                    continue
            except Exception:
                pass
        todo.append(s)
    log(f"  {len(results)} seasons from cache, computing {len(todo)}: {todo}")
    if todo:
        _JOB.update(games=games, ratings=ratings_df, rsg=rs_games_by_season,
                    conf_of=conf_of, current=current_season)
        ctx = _mp.get_context('fork')   # workers inherit _JOB; no re-import of the caller
        with ctx.Pool(workers or _os.cpu_count()) as pool:
            for s, payload in pool.imap_unordered(_one, todo):
                results[s] = payload
                pickle.dump((sigs[s], payload), open(_os.path.join(cache_dir, f'{s}.pkl'), 'wb'))
                log(f"  {s} done")
    odds = pd.concat([results[s][0] for s in seasons], ignore_index=True)
    brackets = {}
    for s in seasons:
        brackets.update(results[s][1])
    return odds, brackets
