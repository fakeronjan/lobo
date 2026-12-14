"""WNBA neutral-site games. basketball-reference gives no WNBA venues, so they come from ESPN's scoreboard.

A game is neutral when ESPN flags it (ESPN has the flag from 2013 on) AND it's played outside the home
team's home state: ESPN also flags a team's own second arena in its market (the Dream at McCamish
Pavilion, the Sparks in Long Beach, the Mystics at Capital One Arena), and those stay home games. Every
2020 game is neutral too (the Bradenton bubble, as DUNCAN's 2020 NBA bubble); ESPN doesn't flag them.
Research: power-rankings-research/march-madness-tab-2026-12/wnba_espn_sites.py (every day 1997-2026).

neutral_sites.json keeps the games found ([date, home, away], ESPN's team names), each team's home states
(a count of its unflagged home games by state; the home state is the most common) and the last day
scanned; each run scans only the days since (rechecking the last two for late finishes), in the WNBA's
months (May through October)."""
import datetime as dt
import json
import os
import time

import requests

PATH = 'neutral_sites.json'
BUBBLE_SEASON = 2020
U = 'https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/scoreboard'


def _games(d):
    r = requests.get(U, params={'dates': d.strftime('%Y%m%d')}, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30)
    r.raise_for_status()
    out = []
    for e in r.json().get('events', []):
        c = e['competitions'][0]
        note = ' / '.join(x.get('headline', '') for x in c.get('notes', [])).upper()
        if (e.get('season') or {}).get('type') not in (2, 3) or 'ALL-STAR' in note or not c['status']['type'].get('completed'):
            continue   # regular season and playoffs only (not preseason or the All-Star Game)
        s = {x['homeAway']: x['team'].get('displayName') for x in c['competitors']}
        state = ((c.get('venue') or {}).get('address') or {}).get('state')
        out.append((s['home'], s['away'], bool(c.get('neutralSite')), state))
    return out


def update(today=None, log=print):
    """The neutral games ({(date, home, away)}, ESPN's names), scanning ESPN for days not seen yet."""
    today = today or dt.date.today()
    data = json.load(open(PATH)) if os.path.exists(PATH) else {'games': [], 'home_state': {}, 'scanned_through': '2012-12-31'}
    d = dt.date.fromisoformat(data['scanned_through']) - dt.timedelta(days=2)   # recheck the last days (late finishes)
    last = today - dt.timedelta(days=1)
    games = {tuple(g) for g in data['games']}
    changed = False
    try:
        while d <= last:
            d += dt.timedelta(days=1)
            if not 5 <= d.month <= 10:
                continue
            for home, away, flag, state in _games(d):
                counts = data['home_state'].get(home) or {}
                usual = max(counts, key=counts.get) if counts else None
                if flag:
                    if state and usual and state != usual and (d.isoformat(), home, away) not in games:
                        games.add((d.isoformat(), home, away)); changed = True
                        log(f'  neutral site: {d} {away} at {home} ({state})')
                elif state:
                    counts[state] = counts.get(state, 0) + 1
                    data['home_state'][home] = counts; changed = True
            time.sleep(0.2)
    except (requests.RequestException, ValueError) as err:
        log(f'  neutral sites: ESPN unavailable ({err}); scanned through {d - dt.timedelta(days=1)}')
        d -= dt.timedelta(days=1)
    new_through = min(d, last).isoformat()
    if changed or new_through > data['scanned_through']:
        data['games'] = sorted(list(g) for g in games)
        data['scanned_through'] = max(new_through, data['scanned_through'])
        with open(PATH, 'w') as f:
            json.dump(data, f, indent=1)
    return {tuple(g) for g in data['games']}
