"""In-season cup finals (identical in DUNCAN and LOBO): the NBA Cup and the WNBA Commissioner's Cup, found
from ESPN's scoreboard, which labels the game ("NBA Cup Championship", "NBA In-Season Tournament
Championship", "WNBA Commissioner's Cup Championship"). One exception: the first Commissioner's Cup final
(2021) carries only "WNBA Commissioner's Cup", the label of every Cup game that season, so a window that
ends with no Championship label takes its last Cup game. Checked against every final through 2026, with
no other game in a full season's window labeled a Championship.

cup_finals.json holds every season's final ({year: {date, home, home_pts, away, away_pts}}, year = the
Cup's calendar year; null = the window passed with no final). Each run scans, day by day, only the
windows not settled yet, so a new final lands on the first run after it's played. Dates are ESPN's
scoreboard days (US dates, as basketball-reference lists them)."""
import datetime as dt
import json
import os
import re
import time

import requests

PATH = 'cup_finals.json'
FINAL = re.compile(r"(Cup|In-Season Tournament) Championship")
CUP = re.compile(r"Cup|In-Season Tournament")
# (first Cup year, window start (month, day), window end): every final so far falls well inside
LEAGUES = {'nba': (2023, (12, 1), (12, 31)), 'wnba': (2021, (6, 1), (8, 31))}


def _day(league, d):
    """(the day's labeled final or None, the day's Cup-labeled games), completed games only."""
    u = f'https://site.api.espn.com/apis/site/v2/sports/basketball/{league}/scoreboard'
    r = requests.get(u, params={'dates': d.strftime('%Y%m%d')}, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30)
    r.raise_for_status()
    final, cup = None, []
    for e in r.json().get('events', []):
        c = e['competitions'][0]
        note = ' / '.join(x.get('headline', '') for x in c.get('notes', []))
        if not CUP.search(note) or not c['status']['type'].get('completed'):
            continue
        s = {x['homeAway']: x for x in c['competitors']}
        g = {'date': d.isoformat(), 'home': s['home']['team']['displayName'], 'home_pts': int(s['home']['score']),
             'away': s['away']['team']['displayName'], 'away_pts': int(s['away']['score']),
             'venue': (c.get('venue') or {}).get('fullName', ''), 'neutral': bool(c.get('neutralSite'))}
        cup.append(g)
        if FINAL.search(note):
            final = g
    return final, cup


def update(league, today=None, log=print):
    """Every season's final for this league, scanning ESPN for the ones not found yet. Returns
    (finals, new): new = the years found on this run."""
    today = today or dt.date.today()
    first, (m0, d0), (m1, d1) = LEAGUES[league]
    finals = json.load(open(PATH)) if os.path.exists(PATH) else {}
    new, changed = [], False
    for y in range(first, today.year + 1):
        if str(y) in finals:
            continue
        start, end = dt.date(y, m0, d0), dt.date(y, m1, d1)
        if today < start:
            continue
        found, last_cup, d = None, None, start
        try:
            while d <= min(end, today) and found is None:
                found, cup = _day(league, d)
                last_cup = cup[-1] if cup else last_cup
                d += dt.timedelta(days=1)
                time.sleep(0.2)
            if found is None and today > end:
                found = last_cup   # 2021: no Championship label, the window's last Cup game
        except (requests.RequestException, ValueError) as err:
            log(f'  cup finals: ESPN unavailable ({err}); {y} checked again next run')
            continue
        if found is not None:
            finals[str(y)] = found; new.append(y); changed = True
            log(f"  cup finals: {y} found, {found['date']} {found['away']} {found['away_pts']} at {found['home']} {found['home_pts']}")
        elif today > end:
            finals[str(y)] = None   # the window passed with no final
            changed = True
    if changed:
        with open(PATH, 'w') as f:
            json.dump(dict(sorted(finals.items())), f, indent=1)
    return finals, new


def canon(name, known):
    """ESPN's team name as the site's games spell it: an exact match, else the one known team with the same
    nickname ("LA Clippers" -> "Los Angeles Clippers"), else ESPN's."""
    if name in known:
        return name
    hits = [k for k in known if k.split()[-1] == name.split()[-1]]
    return hits[0] if len(hits) == 1 else name
