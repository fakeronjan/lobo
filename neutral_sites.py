"""WNBA neutral-site games. basketball-reference gives no WNBA venues, so they come from ESPN's scoreboard.

A game is neutral when it's played outside the home team's home state AND at least MIN_MILES from its
home city: the Toronto Tempo's "home" games in Montreal and Vancouver, the 2021 Commissioner's Cup final
in Phoenix, 2025 Seattle at Atlanta in Vancouver. A team's own second arena nearby stays a home game,
across a state line or not (the Sun at TD Garden, the Mystics in Fairfax and Baltimore, the Liberty in
Newark), as on DUNCAN (the Celtics in Hartford, the Spurs in Austin). Every 2020 game is neutral too (the
Bradenton bubble, as DUNCAN's 2020 NBA bubble). ESPN's own neutral-site flag isn't used: it starts in 2013
and also marks in-market second arenas. Research: power-rankings-research/march-madness-tab-2026-12.

neutral_sites.json keeps the games found ([date, home, away], ESPN's team names), each team's home venues
(a count of its home games by "City|ST"; its home city is the most common), each city's coordinates
(Open-Meteo geocoding) and the last day scanned. Each run scans only the days since, in the WNBA's months
(May through October)."""
import datetime as dt
import json
import math
import os
import time

import requests

PATH = 'neutral_sites.json'
BUBBLE_SEASON = 2020
MIN_MILES = 200
U = 'https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/scoreboard'
GEO = 'https://geocoding-api.open-meteo.com/v1/search'
REGIONS = {
    'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas', 'CA': 'California', 'CO': 'Colorado',
    'CT': 'Connecticut', 'DE': 'Delaware', 'DC': 'District of Columbia', 'FL': 'Florida', 'GA': 'Georgia',
    'HI': 'Hawaii', 'ID': 'Idaho', 'IL': 'Illinois', 'IN': 'Indiana', 'IA': 'Iowa', 'KS': 'Kansas',
    'KY': 'Kentucky', 'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland', 'MA': 'Massachusetts', 'MI': 'Michigan',
    'MN': 'Minnesota', 'MS': 'Mississippi', 'MO': 'Missouri', 'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada',
    'NH': 'New Hampshire', 'NJ': 'New Jersey', 'NM': 'New Mexico', 'NY': 'New York', 'NC': 'North Carolina',
    'ND': 'North Dakota', 'OH': 'Ohio', 'OK': 'Oklahoma', 'OR': 'Oregon', 'PA': 'Pennsylvania', 'RI': 'Rhode Island',
    'SC': 'South Carolina', 'SD': 'South Dakota', 'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah', 'VT': 'Vermont',
    'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia', 'WI': 'Wisconsin', 'WY': 'Wyoming',
    'ON': 'Ontario', 'QC': 'Quebec', 'PQ': 'Quebec', 'BC': 'British Columbia', 'AB': 'Alberta', 'MB': 'Manitoba',
    'NS': 'Nova Scotia', 'SK': 'Saskatchewan'}


def _coords(data, place):
    """[lat, lon] of "City|ST" (kept in data['coords']); None if the geocoder can't place it."""
    if place in data['coords']:
        return data['coords'][place]
    city, st = place.split('|')
    r = requests.get(GEO, params={'name': city, 'count': 10}, timeout=30)
    r.raise_for_status()
    hit = next((x for x in r.json().get('results', []) if x.get('admin1') == REGIONS.get(st)), None)
    data['coords'][place] = [round(hit['latitude'], 4), round(hit['longitude'], 4)] if hit else None
    time.sleep(0.2)
    return data['coords'][place]


def _miles(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))


def judge(data, home, city, state):
    """Record one completed regular-season or playoff game at City|ST; True if it's neutral (then it
    doesn't count toward the home team's home venues)."""
    if not (city and state):
        return False
    place = f'{city}|{state}'
    venues = data['home_venues'].setdefault(home, {})
    usual = max(venues, key=venues.get) if venues else None
    if usual and state != usual.split('|')[1]:
        a, b = _coords(data, place), _coords(data, usual)
        if a and b and _miles(a, b) >= MIN_MILES:
            return True
    venues[place] = venues.get(place, 0) + 1
    return False


def allstar_team(name):
    """An All-Star Game side (EAST, WEST, Team Wilson, Team USA, TEAM STEWART), which ESPN doesn't always label."""
    n = (name or '').upper()
    return n in ('EAST', 'WEST') or n.startswith('TEAM ')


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
        if any(allstar_team(t) for t in s.values()):
            continue
        addr = (c.get('venue') or {}).get('address') or {}
        out.append((s['home'], s['away'], addr.get('city'), addr.get('state')))
    return out


def update(today=None, log=print):
    """The neutral games ({(date, home, away)}, ESPN's names), scanning ESPN for days not seen yet (through
    two days ago, so a game that ran past midnight is final)."""
    today = today or dt.date.today()
    data = json.load(open(PATH)) if os.path.exists(PATH) else {'games': [], 'home_venues': {}, 'coords': {}, 'scanned_through': '1997-04-30'}
    d = dt.date.fromisoformat(data['scanned_through'])
    last = today - dt.timedelta(days=2)
    games = {tuple(g) for g in data['games']}
    start = d
    try:
        while d < last:
            nxt = d + dt.timedelta(days=1)
            if 5 <= nxt.month <= 10:
                for home, away, city, state in _games(nxt):
                    if judge(data, home, city, state):
                        games.add((nxt.isoformat(), home, away))
                        log(f'  neutral site: {nxt} {away} at {home} ({city}, {state})')
                time.sleep(0.2)
            d = nxt
    except (requests.RequestException, ValueError) as err:
        log(f'  neutral sites: ESPN or the geocoder unavailable ({err}); scanned through {d}')
    if d > start:
        data['games'] = sorted(list(g) for g in games)
        data['scanned_through'] = d.isoformat()
        with open(PATH, 'w') as f:
            json.dump(data, f, indent=1)
    return {tuple(g) for g in data['games']}
