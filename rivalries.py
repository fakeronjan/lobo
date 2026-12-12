"""Rivalries tab (docs/data/rivalries/): every pair of franchises that has met.
Shared module for the daily-matchup sites (WNBA, NHL, MLB here; same as
DUNCAN's NBA version plus ties and per-sport settings). Same files and fields
as DILLON/DUNCAN, so the page code is shared in shape.

index.json           the current season's table (through the latest games),
                     plus the list of seasons with a snapshot.
seasons/<S>.json     the table as of the end of season S (completed seasons;
                     frozen once the season is over).
scores.json          each pair's [Rivalry Score, rank] by season.
pairs/<A>__<B>.json  every meeting, chronological, with both teams' ratings
                     going in and that game's Quality / Stakes / Juice; playoff
                     games carry their round. Only changes when the pair plays.

Teams are DUNCAN's canonical franchises: a rename stays one team (Bullets ->
Wizards, all three Nets cities), a relocation starts a new one (SuperSonics vs
Thunder). Records cover every game from 1977 (the 1976-77 season); the Daily
Matchups metrics start in March 1977.

What differs from the NFL: playoff meetings count by SERIES, not by game (a
seven-game series is one playoff meeting, weighted by its round), and the
per-game weights are halved because NBA pairs meet 2-4 times a regular
season, about double the NFL's division rivals.

Ratings, as of season S, each put on 0-100 among the pairs active in the last
30 seasons (weakest 0, median 50, strongest 100, linear between):
  Zeitgeist  recent seasons: each season's meeting events (one for the regular season, one per postseason
             matchup, one for a conference championship) at their weight, with their Juice, fading by half
             every Z_HALF_LIFE seasons (see the fleet ruleset below).
  Legacy     the whole series: 2 ln(1 + the sum of its events' weight x Quality / 50).
  Rivalry Score  BLEND_Z * Zeitgeist + (1 - BLEND_Z) * Legacy, rescaled the same way.
Quality / Stakes / Juice averages use 30-season linear weights blended with
SHRINK_K average games; the 80+ columns count window games at 80 or more.
"""
import json
import math
import os
import re

import pandas as pd

WINDOW = 30
SHRINK_K = 10
HIGH = 80
Z_HALF_LIFE = 2
Z_FLOOR = 0.01
Z_PLAYOFF, Z_BIG, Z_JUICE_SERIES = 2, 4, 2
BLEND_Z = 0.65
# Per sport. Per-game regular-season weights scale with how often division
# rivals meet (NFL 2/season = 0.25 base, 2 Juice), so a season of division
# games weighs about the same in every league.
SPORTS = {
    'WNBA': {'csv': 'all_wnba_games.csv', 'base': 0.125, 'juice': 1.0, 'close': 3,
             'big': ('Semi', 'Final'), 'final': 'Final', 'round_src': 'odds'},
    'NHL':  {'csv': 'all_nhl_games.csv', 'base': 0.125, 'juice': 1.0, 'close': 1,
             'big': ('Conf Final', 'Final'), 'final': 'Final', 'round_src': 'odds'},
    'MLB':  {'csv': 'all_mlb_games.csv', 'base': 0.04, 'juice': 0.3, 'close': 1,
             'big': ('LCS', 'WS'), 'final': 'WS', 'round_src': 'gametype'},
}
GAMETYPE_ROUND = {'wildcard': 'WC', 'divisionseries': 'DS', 'lcs': 'LCS', 'worldseries': 'WS'}
OUT = 'docs/data/rivalries'




def _write_if_changed(path, obj):
    s = json.dumps(obj, separators=(',', ':'))
    if os.path.exists(path):
        with open(path) as f:
            if f.read() == s:
                return False
    with open(path, 'w') as f:
        f.write(s)
    return True


def _rec(w, l):
    return f"{w}-{l}"


def _rounds(season):
    """(team, opp) -> round code for the season's playoff series, from the
    playoff_odds file written earlier in the same run."""
    path = f'docs/data/playoff_odds/{season}.json'
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        d = json.load(f)
    if not d.get('snapshots'):
        return out
    for t in d['snapshots'][-1]['teams']:
        for x in t.get('series', []):
            out[(t['team'], x['opp'])] = x['round']
    return out


def build(dm_all, display_name, slug_fn, sport, log=print):
    """dm_all: Daily Matchups seasons (canonical team names; stakes keyed home/away).
    slug_fn: the site's generate_data.slug, so pair files match team-page slugs."""
    global _slug, CFG
    _slug = slug_fn
    CFG = SPORTS[sport]
    g = pd.read_csv(CFG['csv'], low_memory=False)
    g['season'] = g['season'].astype(int)
    if 'gametype' in g.columns:
        g = g[g['gametype'].isin(['regular', 'playoff'] + list(GAMETYPE_ROUND))]
    cur = int(g['season'].max())
    first_season = int(g['season'].min())

    metrics, playoff_days = {}, set()
    for season, days in dm_all.items():
        for day in days:
            if day.get('playoffs'):
                playoff_days.add(day['date'])
            for m in day['games']:
                metrics[(day['date'], frozenset((m['home'], m['away'])))] = m
    rounds = {}

    meetings = {}
    for r in g.itertuples(index=False):
        home, away = r.home_team_name, r.visitor_team_name
        if pd.isna(r.home_pts) or pd.isna(r.visitor_pts):
            continue
        a, b = sorted((home, away))
        date = str(r.date_game)[:10]
        m = metrics.get((date, frozenset((home, away))))
        rnd = None
        if CFG['round_src'] == 'gametype':
            rnd = GAMETYPE_ROUND.get(getattr(r, 'gametype', ''))
        elif date in playoff_days or int(getattr(r, 'is_playoff_game_flag', 0) or 0):
            if r.season not in rounds:
                rounds[r.season] = _rounds(int(r.season))
            rnd = rounds[r.season].get((home, away)) or rounds[r.season].get((away, home)) or 'R1'
        row = {
            'season': int(r.season), 'date': date, 'home': home, 'away': away,
            'home_name': display_name(home, r.season), 'away_name': display_name(away, r.season),
            'neutral': bool(int(getattr(r, 'is_neutral', 0) or 0)), 'home_pts': int(r.home_pts), 'away_pts': int(r.visitor_pts),
        }
        if rnd:
            row['round'] = rnd
        if int(getattr(r, 'is_cup_final', 0) or 0):
            row['cup_final'] = True
        if m is not None:
            row.update({
                'kickoff': m.get('kickoff'),
                'home_rank': m.get('home_rank'), 'away_rank': m.get('away_rank'),
                'home_record': m.get('home_record'), 'away_record': m.get('away_record'),
                'p_home': m.get('p_home'),
                'quality': m.get('quality'), 'stakes': m.get('stakes_score'), 'juice': m.get('juice'),
                'odds': m.get('stakes'),
            })
        meetings.setdefault((a, b), []).append(row)
    for ms in meetings.values():
        ms.sort(key=lambda x: (x['date'], x['home']))

    upcoming = {}
    for (date, pair), m in metrics.items():
        if m.get('result') or len(pair) != 2:
            continue
        a, b = sorted(pair)
        if (a, b) in upcoming and upcoming[(a, b)]['date'] <= date:
            continue
        season = max(dm_all)
        upcoming[(a, b)] = {
            'season': season, 'date': date, 'kickoff': m.get('kickoff'), 'home': m['home'], 'away': m['away'],
            'home_name': display_name(m['home'], season), 'away_name': display_name(m['away'], season),
            'neutral': bool(m.get('neutral')), 'p_home': m.get('p_home'), 'line': m.get('line'),
            'quality': m.get('quality'), 'stakes': m.get('stakes_score'), 'juice': m.get('juice'),
            'odds': m.get('stakes'),
        }

    os.makedirs(f'{OUT}/pairs', exist_ok=True)
    os.makedirs(f'{OUT}/seasons', exist_ok=True)
    changed = 0
    written = set()
    for (a, b), ms in meetings.items():
        written.add(f"{_slug(a)}__{_slug(b)}.json")
        changed += _write_if_changed(f"{OUT}/pairs/{_slug(a)}__{_slug(b)}.json", {
            'a': a, 'b': b, 'slug': f"{_slug(a)}__{_slug(b)}", 'first': ms[0]['season'],
            'meetings': ms, 'upcoming': upcoming.get((a, b)),
        })

    for f in os.listdir(f'{OUT}/pairs'):       # pair files from an older naming, or pairs no longer present
        if f.endswith('.json') and f not in written:
            os.remove(f'{OUT}/pairs/{f}')
            changed += 1
    scores, seasons, prev_rank, current = {}, [], {}, None
    for S in range(first_season, cur + 1):
        rows = _season_table(meetings, S, display_name, first_season)
        if not rows:
            continue
        for r in rows:
            r['prev_rank'] = prev_rank.get(r['slug'])
            if r.get('score') is not None:
                scores.setdefault(r['slug'], {})[str(S)] = [r['score'], r['rank']]
        prev_rank = {r['slug']: r['rank'] for r in rows if r.get('rank') is not None}
        doc = {'season': S, 'complete': S < cur, 'window': [max(S - WINDOW + 1, first_season), S], 'pairs': rows}
        seasons.append(S)
        if S < cur:
            changed += _write_if_changed(f'{OUT}/seasons/{S}.json', doc)
        else:
            current = doc
    for (a, b), up in upcoming.items():
        for r in current['pairs']:
            if r['a'] == a and r['b'] == b:
                r['next'] = {k: up[k] for k in ('season', 'date', 'kickoff')}
    current.update({'seasons': sorted(seasons, reverse=True), 'current_season': cur, 'window_seasons': WINDOW,
                    'shrink_k': SHRINK_K, 'high': HIGH, 'metrics_from': min(int(s) for s in dm_all) if dm_all else None})
    changed += _write_if_changed(f'{OUT}/index.json', current)
    changed += _write_if_changed(f'{OUT}/scores.json', scores)
    log(f"  {len(meetings)} rivalries, {len(seasons)} seasons, {changed} file(s) changed")
    return current


def _series(ms):
    """Playoff games grouped into series: (season, round) -> games."""
    out = {}
    for x in ms:
        if x.get('round'):
            out.setdefault((x['season'], x['round']), []).append(x)
    return out


# ── Fleet ruleset (Ronjan, 12/2026; research: power-rankings-research/rivalry-canvass-2026-12) ───────────
# The same rules on every site. A pair's regular-season meetings in a season are one event (its best game);
# each postseason matchup (a series or a single game) is one event at its round's weight; a conference
# championship is its own event at regular-season weight. Weights: 1 regular season, 3 playoff round,
# TITLE_W national semifinal or final. An event's Legacy value is its weight x its best game's Quality / 50
# (no Quality yet = 50); its Zeitgeist value is its weight x (F_BASE + F_JUICE x the best game's high-Juice
# share). Legacy = 2 ln(1 + the sum of the pair's event values through S); Zeitgeist = the event values
# fading by half every Z_HALF_LIFE seasons. No balance factor: Quality already says how competitive the
# games were.
TITLE_W = 8
F_BASE, F_JUICE = 0.125, 1.0


def _fleet_scores(ms, S):
    """(Legacy raw, Zeitgeist raw) for one pair's meetings through season S."""
    by = {}
    for x in ms:
        by.setdefault(x['season'], []).append(x)
    leg = zt = 0.0
    for season, xs in by.items():
        ev = {}
        for x in xs:
            w, k = _level(x)
            ev.setdefault(k, (w, []))[1].append(x)
        leg += sum(w * max(((x['quality'] if x.get('quality') is not None else 50) / 50) for x in g) for w, g in ev.values())
        d = 0.5 ** ((S - season) / Z_HALF_LIFE)
        if d >= Z_FLOOR:
            zt += d * sum(w * max(F_BASE + F_JUICE * (max(0.0, (x['juice'] - 50) / 50) if x.get('juice') is not None else 0.0) for x in g)
                          for w, g in ev.values())
    return 2 * math.log1p(leg), zt


def _level(x):
    """(weight, event): first and second rounds 3; semifinals, conference finals and Finals TITLE_W; the
    Commissioner's Cup final counts as a regular-season meeting."""
    rd = x.get('round')
    if x.get('cup_final') or not rd:
        return 1, 'reg'
    return (TITLE_W if rd in ('Semi', 'Conf Final', 'Final') else 3), ('po', rd)


def _season_table(meetings, S, display_name, first_season):
    lo = S - WINDOW + 1
    pool = {k: [] for k in ('quality', 'stakes', 'juice')}
    rows = []
    for (a, b), all_ms in meetings.items():
        ms = [x for x in all_ms if x['season'] <= S]
        if not ms:
            continue
        r = _summarize(a, b, ms)
        r['current_names'] = [display_name(a, S), display_name(b, S)]
        G = 0.0
        wsum = {k: 0.0 for k in pool}
        wtot = {k: 0.0 for k in pool}
        high = {k: 0 for k in pool}
        for x in ms:
            if x['season'] < lo:
                continue
            w = (x['season'] - lo + 1) / WINDOW
            G += w
            for k in pool:
                v = x.get(k)
                if v is not None:
                    wsum[k] += w * v
                    wtot[k] += w
                    high[k] += v >= HIGH
                    pool[k].append((w, v))
        r['active'] = G > 0
        sr = _series(ms)
        big = sum(1 for (s, rd) in sr if rd in CFG['big'])
        r['_leg'], r['_zeit'] = _fleet_scores(ms, S)   # the fleet ruleset (below)
        r['_w'] = (wsum, wtot)
        for k in pool:
            r[f'{k}_high'] = high[k]
        rows.append(r)

    mean = {k: (sum(w * v for w, v in pool[k]) / sum(w for w, _ in pool[k]) if pool[k] else 50.0) for k in pool}

    def stretch(vals):
        v = sorted(vals.values())
        if not v:
            return {}
        n = len(v)
        med = (v[(n - 1) // 2] + v[n // 2]) / 2
        return {k: (50 + 50 * (x - med) / ((v[-1] - med) or 1) if x >= med else 50 * (x - v[0]) / ((med - v[0]) or 1))
                for k, x in vals.items()}

    act = [r for r in rows if r['active']]
    z = stretch({r['slug']: r['_zeit'] for r in act})
    lg = stretch({r['slug']: r['_leg'] for r in act})
    blend = stretch({k: BLEND_Z * z[k] + (1 - BLEND_Z) * lg[k] for k in z})
    for r in rows:
        wsum, wtot = r.pop('_w')
        for k in pool:
            r[f'{k}_adj'] = round((wsum[k] + SHRINK_K * mean[k]) / (wtot[k] + SHRINK_K), 1) if r['active'] else None
        r.pop('_zeit'); r.pop('_leg')
        if r['slug'] in blend:
            r['score'] = int(round(blend[r['slug']]))
            r['zeitgeist'] = int(round(z[r['slug']]))
            r['legacy'] = int(round(lg[r['slug']]))
            r['raw'] = blend[r['slug']]
        else:
            r['score'] = r['zeitgeist'] = r['legacy'] = None
    ranked = sorted((r for r in rows if r['score'] is not None), key=lambda r: (-r['raw'], r['slug']))
    for i, r in enumerate(ranked, 1):
        r['rank'] = i
    for r in rows:
        r.setdefault('rank', None)
        r.pop('raw', None)
    rows.sort(key=lambda r: (r['rank'] is None, r['rank'] or 0, r['slug']))
    return rows


def _summarize(a, b, ms):
    def tally(rows):
        aw = bw = t = 0
        for x in rows:
            ap = x['home_pts'] if x['home'] == a else x['away_pts']
            bp = x['home_pts'] if x['home'] == b else x['away_pts']
            aw += ap > bp; bw += bp > ap; t += ap == bp
        return aw, bw, t

    aw, bw, ties = tally(ms)
    sr = _series(ms)
    ps_w = ps_l = f_w = f_l = 0
    for (s, rd), games in sr.items():
        x, y, _ = tally(games)
        won = x > y
        ps_w += won; ps_l += not won
        if rd == CFG['final']:
            f_w += won; f_l += not won
    n = len(ms)
    streak_team, streak = None, 0
    for x in reversed(ms):
        if x['home_pts'] == x['away_pts']:
            break
        w = x['home'] if x['home_pts'] > x['away_pts'] else x['away']
        if streak_team in (None, w):
            streak_team, streak = w, streak + 1
        else:
            break
    last = ms[-1]
    return {
        'a': a, 'b': b, 'slug': f"{_slug(a)}__{_slug(b)}",
        'games': n, 'record': _rec(aw, bw) + (f'-{ties}' if ties else ''), 'a_w': aw, 'b_w': bw, 'ties': ties,
        'ps_games': len(sr), 'ps_record': _rec(ps_w, ps_l), 'sb_games': f_w + f_l, 'sb_record': _rec(f_w, f_l),   # sb_* = the league's final round (field names shared with DILLON)
        'first': ms[0]['season'], 'last': last['season'],
        'one_score': round(sum(abs(x['home_pts'] - x['away_pts']) <= CFG['close'] for x in ms) / n, 3),
        'balance': round(1 - abs(aw - bw) / n, 3),
        'streak': {'team': streak_team, 'n': streak},
        'last_meeting': {k: last.get(k) for k in ('season', 'date', 'home', 'away', 'home_pts', 'away_pts', 'neutral', 'round')},
    }


if __name__ == '__main__':
    raise SystemExit('Run via generate_data.py (needs the Daily Matchups build)')
