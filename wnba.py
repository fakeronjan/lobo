# =========================================================
# WNBA POWER RATINGS
# =========================================================

import requests
import pandas as pd
import numpy as np
from datetime import datetime, date
from urllib.error import HTTPError

import cup_finals
import neutral_sites

# =========================================================
# CONFIGURATION
# =========================================================

MIN_SEASON = 1997             # first WNBA season - DO NOT CHANGE

# Season-aware rolling window: window (game-days) = WINDOW_MULTIPLIER * games-per-team-per-season.
# At 1.5, a 44-game modern season gets a 66-day window (~57% of season). Bubble/lockout
# seasons get proportionally smaller windows automatically via REGULAR_SEASON_GAMES.
WINDOW_MULTIPLIER = 1.5

HOME_COURT_ADJUSTMENT = 2.0   # raw-point home advantage, subtracted from home margin pre-transform

# Margin transform: raw | sqrt | cap | log | tanh. cap=25 places the
# threshold at ~p94 of WNBA margins - typical games count linearly (the
# rating reads as an expected point spread), the ~6% of garbage-time
# blowouts get clipped so they don't dominate the solve.
MARGIN_TRANSFORM = "cap"
MARGIN_CAP = 25  # only used by cap / tanh

# Weighting mode: "wls" applies recency weights to observation influence
# via proper weighted least squares. The legacy "margin_scale" mode is
# preserved for historical reproduction only - it inflates margins by
# weight, which produces extreme ratings for thin-data (expansion) teams.
WEIGHTING_MODE = "wls"

# Re-process the most recent N ranking_ids (game-days) on every run so late-
# arriving WNBA data is absorbed. Without this a mid-day cron caches that
# day's snapshot and never re-ranks it even when more games for the same
# day finish hours later.
RECOMPUTE_TAIL_DAYS = 7

# Regular season game count per season (Option B proxy for playoff start).
# WNBA schedule has changed frequently - full lookup is cleaner than a default + overrides.
REGULAR_SEASON_GAMES = {
    1997: 28,
    1998: 30,
    1999: 32,
    2000: 32,
    2001: 32,
    2002: 32,
    2003: 34,
    2004: 34,
    2005: 34,
    2006: 34,
    2007: 34,
    2008: 34,
    2009: 34,
    2010: 34,
    2011: 34,
    2012: 34,
    2013: 34,
    2014: 34,
    2015: 34,
    2016: 34,
    2017: 34,
    2018: 34,
    2019: 34,
    2020: 22,  # bubble season
    2021: 32,  # COVID-shortened follow-up season
    2022: 36,
    2023: 40,
    2024: 40,
    2025: 44,
    2026: 44,
}

# WNBA Commissioner's Cup championship games. basketball-reference does NOT
# include the Cup final in our scraped data (it's treated as an exhibition),
# so it's added as a real game row. Like the NBA Cup on DUNCAN, the Cup final
# is a genuine on-court result that COUNTS for the ratings (signal) but is
# EXCLUDED from regular-season W-L standings. It also feeds the Cup champion /
# runner-up badge (derived from the game result in assemble_final - no separate
# honors lookup). Each final comes from ESPN, which labels the game
# (cup_finals.py, kept in cup_finals.json); ESPN's home team is the designated
# host (takes HCA), except at a neutral site (the 2021 final, in Phoenix).
# Filled in at the start of each run.
CUP_FINALS = {}

# Neutral-site games (neutral_sites.py: ESPN's flag outside the home team's state, and the 2020 bubble);
# ESPN's names, filled in at the start of each run
NEUTRAL_GAMES = set()


def neutral_flags(df):
    """1 for a neutral-site game: one in NEUTRAL_GAMES (same day, same home and away team), or any 2020 game."""
    out = (df['season'] == neutral_sites.BUBBLE_SEASON).astype(int)
    for date, home, away in NEUTRAL_GAMES:
        d = pd.Timestamp(date)
        here = df['season'] == d.year
        known = set(df.loc[here, 'home_team_name']) | set(df.loc[here, 'visitor_team_name'])
        h, a = cup_finals.canon(home, known), cup_finals.canon(away, known)
        out[(df['date_game'] == d) & (df['home_team_name'] == h) & (df['visitor_team_name'] == a)] = 1
    return out


def cup_finals_df(df):
    """Commissioner's Cup finals as game rows (CUP_FINALS), marked is_cup_final=1
    so downstream code can include them in ratings but exclude them from
    standings / records / bracket detection. A final the scrape already has
    (same day, same teams) isn't added again."""
    rows = []
    for y, g in CUP_FINALS.items():
        if not g:
            continue
        season = int(y)
        here = df['season'] == season
        known = set(df.loc[here, 'home_team_name']) | set(df.loc[here, 'visitor_team_name'])
        h, a = cup_finals.canon(g['home'], known), cup_finals.canon(g['away'], known)
        d = pd.Timestamp(g['date'])
        if ((df['date_game'] == d) & df['home_team_name'].isin([h, a]) & df['visitor_team_name'].isin([h, a])).any():
            continue
        rows.append({'season': season, 'date_game': d, 'visitor_team_name': a, 'visitor_pts': g['away_pts'],
                     'home_team_name': h, 'home_pts': g['home_pts'], 'is_cup_final': 1,
                     'is_neutral': int(bool(g.get('neutral')))})
    return pd.DataFrame(rows, columns=['season', 'date_game', 'visitor_team_name', 'visitor_pts',
                                       'home_team_name', 'home_pts', 'is_cup_final', 'is_neutral'])

# =========================================================
# SCRAPING
# =========================================================

def scrape_games(min_season, max_season, existing_df):
    """
    Scrape any seasons not already fully captured in existing_df.
    Returns a combined DataFrame of all games (old + new), saved to loaded_wnba_games.csv.
    """
    max_season_completed = max(existing_df['Season']) - 1  # latest season may be partial
    min_season_completed = min(existing_df['Season'])

    print(f"Already have complete data for seasons {min_season_completed}–{max_season_completed}")
    print(f"Checking for new data through season {max_season}")

    new_frames = []
    for year in range(min_season, max_season + 1):
        if min_season_completed <= year <= max_season_completed:
            continue
        url = f'https://www.basketball-reference.com/wnba/years/{year}_games.html'
        try:
            df = pd.read_html(url)[0]
        except HTTPError as e:
            if e.code == 403:
                # Same company/Cloudflare setup as pro-football-reference,
                # which started serving a bot challenge instead of real pages
                # in Aug 2026 - the cron kept running green for weeks before
                # anyone noticed. Fail loud instead so a GH Actions failure
                # email catches it immediately.
                raise RuntimeError(
                    f"basketball-reference blocked the scraper (403) fetching {url}"
                ) from e
            print(f"{year} - not found, skipping.")
            continue
        except Exception:
            print(f"{year} - not found, skipping.")
            continue
        df['Season'] = year
        new_frames.append(df)
        print(f"{year} - scraped!")

    print("Successfully scraped!")

    combined = pd.concat([existing_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    combined.sort_values('Season', inplace=True)
    # Dedup by game-identity (date + teams), preferring the row with a
    # completed-game score over the scheduled-placeholder row. Mirrors
    # the DUNCAN fix - each cron re-scrapes the in-progress season; the
    # scheduled placeholder rows (NaN PTS) get filled in when the game
    # completes, so plain drop_duplicates leaves both versions in place.
    combined['_sort_pts'] = pd.to_numeric(combined['PTS.1'], errors='coerce')
    combined = combined.sort_values('_sort_pts', na_position='first', kind='mergesort')
    combined = combined.drop_duplicates(
        subset=['Date', 'Home/Neutral', 'Visitor/Neutral'], keep='last'
    ).drop(columns='_sort_pts').sort_values('Season').reset_index(drop=True)
    combined.to_csv('loaded_wnba_games.csv', index=False)
    return combined


# =========================================================
# GAME DATA PREPARATION
# =========================================================

def prepare_game_data(raw_df):
    """
    Clean and enrich the raw games DataFrame with margins, win flags,
    adjusted scores, date IDs, and result strings.
    """
    df = raw_df.copy()

    # Remove playoff separator rows and standardize column names
    df = df[df['Date'] != 'Playoffs']
    df.rename(columns={
        'Season':          'season',
        'Date':            'date_game',
        'Visitor/Neutral': 'visitor_team_name',
        'PTS':             'visitor_pts',
        'Home/Neutral':    'home_team_name',
        'PTS.1':           'home_pts',
    }, inplace=True)

    df = df[['season', 'date_game', 'visitor_team_name', 'visitor_pts', 'home_team_name', 'home_pts']].copy()

    df['visitor_pts'] = pd.to_numeric(df['visitor_pts'])
    df['home_pts'] = pd.to_numeric(df['home_pts'])

    # Drop incomplete (unplayed/scheduled) rows before date parsing.
    df = df.dropna(subset=['visitor_pts', 'home_pts'])

    # Date parsing
    df['date_game'] = pd.to_datetime(df['date_game'], format='%a, %b %d, %Y')
    df['is_cup_final'] = 0
    df['is_neutral'] = neutral_flags(df)   # basketball-reference gives no WNBA sites (neutral_sites.py)

    # Add Commissioner's Cup finals (absent from the bball-ref scrape).
    # They ride through the same margin/win/id derivation below; is_cup_final
    # keeps them out of standings/records/brackets while the ratings solver
    # still sees them. Re-injected fresh each run, so no dup accumulates.
    df = pd.concat([df, cup_finals_df(df)], ignore_index=True)

    # Margin of victory (raw points). HCA and the margin transform are
    # applied inside the solver, not here, so downstream consumers see
    # the unmodified game record.
    df['visitor_margin'] = df['visitor_pts'] - df['home_pts']
    df['home_margin'] = -df['visitor_margin']

    # Win flags
    df['visitor_win'] = np.where(df['visitor_margin'] > 0, 1, 0)
    df['home_win'] = 1 - df['visitor_win']

    # Sorting and dedup
    df.sort_values('date_game', inplace=True)
    df.drop_duplicates(keep="first", inplace=True)

    # Date and game IDs
    df['grouped_date_id'] = df.groupby(['date_game']).ngroup() + 1
    df['unique_game_id'] = df.groupby(df.columns.tolist(), sort=False).ngroup() + 1

    # Result strings
    df['home_pts'] = df['home_pts'].astype(int)
    df['visitor_pts'] = df['visitor_pts'].astype(int)
    df['home_wl'] = np.where(df['home_win'] == 1, "W", "L")
    df['visitor_wl'] = np.where(df['visitor_win'] == 1, "W", "L")
    df['home_result'] = (
        df['home_wl'] + " " + df['home_pts'].map(str) + "-" + df['visitor_pts'].map(str)
        + " vs. " + df['visitor_team_name']
    )
    df['visitor_result'] = (
        df['visitor_wl'] + " " + df['visitor_pts'].map(str) + "-" + df['home_pts'].map(str)
        + " @ " + df['home_team_name']
    )

    df.to_csv('all_wnba_games.csv', index=False)
    print("CSV of WNBA games is ready!")
    return df


# =========================================================
# FAKERONJAN WLS RATINGS - homebrew weighted least squares solver
# =========================================================

def _apply_margin_transform(margin, transform, cap):
    """Sign-preserving transform applied to (raw_margin - hca)."""
    m = np.asarray(margin, dtype=float)
    if transform == "raw":
        return m
    if transform == "sqrt":
        return np.sign(m) * np.sqrt(np.abs(m))
    if transform == "cap":
        return np.clip(m, -cap, cap)
    if transform == "log":
        return np.sign(m) * np.log1p(np.abs(m))
    if transform == "tanh":
        return cap * np.tanh(m / cap)
    raise ValueError(f"Unknown MARGIN_TRANSFORM: {transform}")


# Mock games (2026-12, the fleet's shortened-season damping): every team-rating solve adds
# RIDGE_LAM mock games per team against an average opponent at a 0 margin, so a team keeps about
# E / (E + RIDGE_LAM) of its rating, E = its recency-weighted games in the window. RIDGE_LAM is 20% of a
# median team's full regular season of evidence in this window (E_full = 15.76 weighted games): a full season
# barely moves, a short one (or the first weeks of a season) is pulled toward average in proportion.
RIDGE_LAM = 3.152


def _with_mock_games(X, y, w, n_cols):
    """Append RIDGE_LAM-weighted rows pulling the first n_cols columns (team ratings) toward 0."""
    R = np.zeros((n_cols, X.shape[1]))
    R[np.arange(n_cols), np.arange(n_cols)] = 1.0
    return np.vstack([X, R]), np.concatenate([y, np.zeros(n_cols)]), np.concatenate([w, np.full(n_cols, RIDGE_LAM)])


def _neutral_mask(df):
    if 'is_neutral' not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df['is_neutral'].fillna(0).to_numpy().astype(bool)


def _solve_wls_od(window_df, hca, weighting_mode, hca_off_share=0.5):
    """
    Solve for team OFFENSIVE + DEFENSIVE WLS ratings.

    Each game contributes 2 rows:
      home_O - visitor_D = home_pts - mu - hca * off_share
      visitor_O - home_D = visitor_pts - mu + hca * def_share

    Where mu = league mean points / team / game across the window. For
    WNBA this lands around 80 (vs ~113 in NBA); it's computed from the
    window data, no era-aware constants needed. O and D are centered on
    zero so a team's Offense rating reads as "+5 means scores ~5 PPG
    above league average" and Defense as "+3 means allows ~3 fewer PPG
    than league average."

    hca_off_share allocates the home-court advantage between offense
    (h_off) and defense (h_def). 0.5 = 50/50 split.

    Parameter vector layout: [O_1..O_n, D_1..D_n]. Two zero-sum constraint
    rows pin both vectors. A team's net contribution to point margin is
    rating_team = O_team + D_team; the home-vs-visitor margin then satisfies
    margin = (home_rating - visitor_rating) + HCA, matching the single-rating
    solver's interpretation.

    No half-equation cap here (MARGIN_CAP operates on net margin in the
    main solver; the calibration delta downstream re-anchors O + D = Rating
    so the cap effectively carries through).
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    home_pts    = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    weights     = window_df["date_weight"].to_numpy(dtype=float)
    home_names    = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    hca_g = np.where(_neutral_mask(window_df), 0.0, hca)   # neutral site: no home edge

    mu = (home_pts.sum() + visitor_pts.sum()) / (2 * n_games)
    h_off_share = float(hca_off_share)
    h_def_share = 1.0 - h_off_share

    # 2 rows per game + 2 zero-sum constraint rows
    X = np.zeros((2 * n_games + 2, 2 * n_teams))
    y = np.zeros(2 * n_games + 2)
    w = np.zeros(2 * n_games + 2)

    for i in range(n_games):
        h_idx = team_idx[home_names[i]]
        v_idx = team_idx[visitor_names[i]]
        # home_O - visitor_D = home_pts - mu - hca*h_off_share
        X[2*i,     h_idx]            = 1.0
        X[2*i,     n_teams + v_idx]  = -1.0
        y_home = home_pts[i] - mu - hca_g[i] * h_off_share
        # visitor_O - home_D = visitor_pts - mu + hca*h_def_share
        X[2*i + 1, v_idx]            = 1.0
        X[2*i + 1, n_teams + h_idx]  = -1.0
        y_vis  = visitor_pts[i] - mu + hca_g[i] * h_def_share

        if weighting_mode == "wls":
            y[2*i]     = y_home
            y[2*i + 1] = y_vis
            w[2*i]     = weights[i]
            w[2*i + 1] = weights[i]
        elif weighting_mode == "margin_scale":
            y[2*i]     = y_home * weights[i]
            y[2*i + 1] = y_vis  * weights[i]
            w[2*i]     = 1.0
            w[2*i + 1] = 1.0
        else:
            raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # Zero-sum on O
    X[-2, :n_teams] = 1.0
    y[-2] = 0.0
    w[-2] = 1.0e8
    # Zero-sum on D
    X[-1, n_teams:] = 1.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, 2 * n_teams)

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    sol, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({
        "name":     teams,
        "rating_o": sol[:n_teams],
        "rating_d": sol[n_teams:],
    })
    return out


def _solve_wls(window_df, hca, weighting_mode, margin_transform, margin_cap):
    """
    Solve for team fakeronjan WLS ratings on a single rolling window.

    Builds X (n_games × n_teams) with +1 for home, -1 for visitor, y from
    the transformed HCA-adjusted home margin, and W from the recency
    weights. Solves min sum_i w_i * (X_i r - y_i)^2 with a zero-sum
    constraint enforced as an extra high-weight row.

    WLS via row-scaling: multiplying both X and y by sqrt(w_i) turns the
    weighted problem into an ordinary lstsq.
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    X = np.zeros((n_games + 1, n_teams))
    y = np.zeros(n_games + 1)
    w = np.zeros(n_games + 1)

    home_pts = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    weights = window_df["date_weight"].to_numpy(dtype=float)
    home_names = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    raw_margin = home_pts - visitor_pts - np.where(_neutral_mask(window_df), 0.0, hca)
    transformed = _apply_margin_transform(raw_margin, margin_transform, margin_cap)

    for i in range(n_games):
        X[i, team_idx[home_names[i]]] = 1.0
        X[i, team_idx[visitor_names[i]]] = -1.0

    if weighting_mode == "wls":
        y[:n_games] = transformed
        w[:n_games] = weights
    elif weighting_mode == "margin_scale":
        y[:n_games] = transformed * weights
        w[:n_games] = 1.0
    else:
        raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # Zero-sum constraint via high-weight extra row.
    X[-1, :] = 1.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, n_teams)

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    r, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({"name": teams, "rating": r})
    out["rank"] = out["rating"].rank(ascending=False, method="min").astype(int)
    return out


def _window_for_season(season):
    """Fixed window (2026-12): WINDOW_MULTIPLIER x 44 games = 66 game-days in every season, like the rest
    of the fleet (a window that shrinks with short seasons inflated tiny-sample ratings; DUNCAN's lesson).
    The season argument stays so callers don't change."""
    return int(round(44 * WINDOW_MULTIPLIER))


# First publishable game-day: 1997's own old window (28 games x 1.5 = 42 game-days). 1997 has only 62
# game-days, fewer than the 66-day window, so ratings start before the window fills (Ronjan's call,
# 2026-12-11) instead of skipping the league's first season.
_MIN_WINDOW = int(round(REGULAR_SEASON_GAMES[MIN_SEASON] * WINDOW_MULTIPLIER))


def compute_ratings(master_df, existing_ratings_df):
    """
    Compute daily fakeronjan WLS power ratings using a season-aware rolling window
    (WINDOW_MULTIPLIER × games-per-team-this-season). Skips dates already
    present in existing_ratings_df. Re-processes the most recent
    RECOMPUTE_TAIL_DAYS ranking_ids each run to absorb late-arriving data.
    """
    max_date_id = max(master_df['grouped_date_id'])
    min_date_id = _MIN_WINDOW
    all_ids = sorted(existing_ratings_df['ranking_id'].unique())
    if len(all_ids) > RECOMPUTE_TAIL_DAYS:
        tail_threshold = all_ids[-RECOMPUTE_TAIL_DAYS]
        n_dropped = int((existing_ratings_df['ranking_id'] >= tail_threshold).sum())
        existing_ratings_df = existing_ratings_df[existing_ratings_df['ranking_id'] < tail_threshold].copy()
        print(f"  Re-processing tail {RECOMPUTE_TAIL_DAYS} game-days "
              f"({n_dropped:,} rows dropped from ratings cache for late-arriving-data refresh)")
    max_ranked = int(max(existing_ratings_df['ranking_id'])) if len(existing_ratings_df) else -1
    min_ranked = int(min(existing_ratings_df['ranking_id'])) if len(existing_ratings_df) else -1

    print("Running WNBA ratings for new data...")
    new_frames = []

    # Determine each ranking_id's season once up front so window sizing is fast.
    rid_to_season = (
        master_df.sort_values('grouped_date_id')
                 .drop_duplicates('grouped_date_id', keep='last')
                 .set_index('grouped_date_id')['season']
                 .to_dict()
    )

    for i in range(min_date_id, max_date_id + 1):
        if min_ranked <= i <= max_ranked:
            continue

        # Season of this ranking_id determines window size. For game-days
        # without a game (rare), fall back to the most recent earlier season.
        season_for_window = rid_to_season.get(i)
        if season_for_window is None:
            prior_ids = [k for k in rid_to_season if k < i]
            season_for_window = rid_to_season[max(prior_ids)] if prior_ids else MIN_SEASON
        window_size = _window_for_season(season_for_window)

        # Publish from game-day _MIN_WINDOW on (see above): 1997 starts before
        # the 66-day window fills; every later season has a full window.
        if i < _MIN_WINDOW:
            continue

        window = master_df[
            (master_df['grouped_date_id'] >= i - (window_size - 1)) &
            (master_df['grouped_date_id'] <= i)
        ].copy()

        window['date_weight'] = (window['grouped_date_id'] - i + window_size) / window_size

        current_date = window['date_game'].max()
        season = window['season'].max()
        print(current_date)

        ranked = _solve_wls(
            window,
            hca=HOME_COURT_ADJUSTMENT,
            weighting_mode=WEIGHTING_MODE,
            margin_transform=MARGIN_TRANSFORM,
            margin_cap=MARGIN_CAP,
        )
        ranked_od = _solve_wls_od(
            window,
            hca=HOME_COURT_ADJUSTMENT,
            weighting_mode=WEIGHTING_MODE,
        )
        ranked = ranked.merge(ranked_od, on='name', how='left')
        # Calibrate so O + D = Rating exactly. Shift each team's (O_raw, D_raw)
        # by the same per-team delta. Shape of the split (O - D, the offensive
        # vs defensive lean) is preserved; only the absolute level is anchored
        # to the main rating, which carries through the main solver's
        # MARGIN_CAP / centering implicitly.
        delta = (ranked['rating'] - ranked['rating_o'] - ranked['rating_d']) / 2.0
        ranked['rating_o'] = ranked['rating_o'] + delta
        ranked['rating_d'] = ranked['rating_d'] + delta
        ranked['rank_o'] = ranked['rating_o'].rank(ascending=False, method='min').astype(int)
        ranked['rank_d'] = ranked['rating_d'].rank(ascending=False, method='min').astype(int)
        ranked['ranking_date'] = current_date
        ranked['ranking_id'] = i
        ranked['season'] = season
        new_frames.append(ranked)

    ratings_df = pd.concat([existing_ratings_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    ratings_df.sort_values(['ranking_id', 'name'], inplace=True)
    ratings_df.drop_duplicates(keep="first", inplace=True)
    ratings_df['ranking_date'] = pd.to_datetime(ratings_df['ranking_date']).dt.date

    ratings_df.to_csv('wnba_ratings.csv', index=False)
    print("CSV of power rankings is ready!")
    return ratings_df


# =========================================================
# STANDINGS
# =========================================================

def _make_pivot(df, value_col, index_col, new_value_name, aggfunc=np.sum):
    """Helper: pivot, fillna, reset index, and standardize column names."""
    pivot = pd.pivot_table(df, values=value_col, index=[index_col], aggfunc=aggfunc)
    return (
        pivot.fillna(0)
             .reset_index()
             .rename(columns={value_col: new_value_name, index_col: 'name'})
    )


def compute_standings(master_df, existing_standings_df):
    """
    Compute cumulative season standings for each day in master_df.
    Skips dates already present in existing_standings_df.
    """
    # Commissioner's Cup finals count for ratings but NOT for W-L standings
    # (WNBA rule; mirrors DUNCAN's NBA Cup). Drop them from the games feeding
    # records - grouped_date_id numbering is untouched, so ranking_ids still
    # line up with the ratings side and the merge in assemble_final holds.
    standings_cols = ['season', 'date_game', 'grouped_date_id', 'visitor_team_name', 'visitor_win', 'home_team_name', 'home_win']
    if 'is_cup_final' in master_df.columns:
        game_df = master_df[master_df['is_cup_final'] != 1][standings_cols]
    else:
        game_df = master_df[standings_cols]
    max_date_id = max(master_df['grouped_date_id'])
    # Standings are cumulative - no window to fill, so we start from the first game-day.
    min_date_id = int(master_df['grouped_date_id'].min())
    all_ids = sorted(existing_standings_df['ranking_id'].unique())
    if len(all_ids) > RECOMPUTE_TAIL_DAYS:
        tail_threshold = all_ids[-RECOMPUTE_TAIL_DAYS]
        n_dropped = int((existing_standings_df['ranking_id'] >= tail_threshold).sum())
        existing_standings_df = existing_standings_df[existing_standings_df['ranking_id'] < tail_threshold].copy()
        print(f"  Re-processing tail {RECOMPUTE_TAIL_DAYS} game-days "
              f"({n_dropped:,} rows dropped from standings cache for late-arriving-data refresh)")
    max_ranked = int(max(existing_standings_df['ranking_id'])) if len(existing_standings_df) else -1
    min_ranked = int(min(existing_standings_df['ranking_id'])) if len(existing_standings_df) else -1

    print("Producing standings...")
    new_frames = []

    for i in range(min_date_id, max_date_id + 1):
        if min_ranked <= i <= max_ranked:
            continue

        season_slice = game_df[game_df['grouped_date_id'] <= i]
        season = season_slice['season'].max()
        season_slice = season_slice[season_slice['season'] == season]
        ranking_date = season_slice['date_game'].max()
        print(ranking_date)

        vw = _make_pivot(season_slice, 'visitor_win', 'visitor_team_name', 'visitor_wins')
        vg = _make_pivot(season_slice, 'visitor_win', 'visitor_team_name', 'visitor_games', aggfunc='count')
        hw = _make_pivot(season_slice, 'home_win',    'home_team_name',    'home_wins')
        hg = _make_pivot(season_slice, 'home_win',    'home_team_name',    'home_games',    aggfunc='count')

        merged = (
            vw.merge(vg, on='name', how='outer')
              .merge(hw, on='name', how='outer')
              .merge(hg, on='name', how='outer')
              .fillna(0)
        )

        merged['wins']   = (merged['visitor_wins'] + merged['home_wins']).astype(int)
        merged['losses'] = (merged['visitor_games'] + merged['home_games'] - merged['wins']).astype(int)
        merged['record'] = merged['wins'].map(str) + "-" + merged['losses'].map(str)
        merged = merged[['name', 'wins', 'losses', 'record']]

        merged['ranking_id']   = i
        merged['ranking_date'] = ranking_date
        merged['season']       = season
        new_frames.append(merged)

    standings_df = pd.concat([existing_standings_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    standings_df.sort_values(['ranking_id', 'name'], inplace=True)
    standings_df.drop_duplicates(keep="first", inplace=True)
    standings_df['ranking_date'] = pd.to_datetime(standings_df['ranking_date']).dt.date

    standings_df.to_csv('daily_standings.csv', index=False)
    print("CSV of standings is ready!")
    return standings_df


# =========================================================
# FINAL ASSEMBLY
# =========================================================

def _get_regular_season_end_date(master_df, season):
    """
    Estimate the last date of the regular season for a given season using
    Option B: find the last date where every active team has played at or
    under the expected regular season game count.
    Falls back to SHORTENED_SEASON_OVERRIDES for bubble/shortened years.
    """
    threshold = REGULAR_SEASON_GAMES.get(season, 34)  # 34 as fallback for any unlisted season
    season_games = master_df[master_df['season'] == season].copy()

    # Build cumulative game count per team per date
    home = season_games[['date_game', 'home_team_name']].rename(columns={'home_team_name': 'team'})
    away = season_games[['date_game', 'visitor_team_name']].rename(columns={'visitor_team_name': 'team'})
    all_games = pd.concat([home, away]).sort_values('date_game')
    all_games['team_game_num'] = all_games.groupby('team').cumcount() + 1

    # Last date where no team has exceeded the threshold
    within_rs = all_games[all_games['team_game_num'] <= threshold]
    if within_rs.empty:
        return None
    return within_rs['date_game'].max()


def assemble_final(master_df, ratings_df, standings_df):
    """Merge ratings and standings, add flags and last-game context."""
    print("Final step - merging WNBA ratings and standings...")

    # Cup finals feed ratings only. Every consumer in this function - the
    # regular-season-end detection, the playoff bracket walk, and the
    # last-game display - runs off the cup-excluded view so those games stay
    # invisible to standings/records/brackets. The ratings solver already
    # captured them upstream; the Cup badge below reads the flagged rows.
    rs_master = master_df[master_df['is_cup_final'] != 1] if 'is_cup_final' in master_df.columns else master_df

    final_df = pd.merge(ratings_df, standings_df, how='left', on=['ranking_id', 'name'])
    final_df.rename(columns={'ranking_date_x': 'date', 'season_x': 'season'}, inplace=True)
    final_df['season'] = final_df['season'].astype(int)
    final_df['record'] = final_df['record'].fillna("0-0")

    # Flag the most recent date overall
    latest_date_id = final_df['ranking_id'].max()
    final_df['current_date'] = (final_df['ranking_id'] == latest_date_id).astype(int)

    final_df['name_season'] = final_df['name'] + " - " + final_df['season'].map(str)

    # -------------------------------------------------------------------------
    # season_flag: 0 = regular season, 1 = last day of regular season,
    #              2 = last day of postseason
    # -------------------------------------------------------------------------
    final_df['season_flag'] = 0

    # Detect Finals champion + runner-up via bracket walk over post-RS
    # games. For each playoff matchup (a sorted team pair), the H2H winner
    # is the team with more wins; in-progress matchups (tied H2H) are
    # skipped. A team is "still in" if their LATEST matchup was a win.
    # When exactly one team is still in, they're the champion, and their
    # latest opponent is the runner-up. Format-agnostic - handles WNBA's
    # 1997 BO1, BO3 era, BO5 era, BO7 era, single-elim play-in rounds, and
    # variable bracket depths uniformly. No date cushion: the structure of
    # the bracket distinguishes a CF/semis clinch (2+ teams still in) from
    # the Finals clinch (exactly 1 team still in).
    def detect_finals_champion(season_games, rs_end_date, clinch_threshold):
        if rs_end_date is None:
            return None, None
        pg = season_games[pd.to_datetime(season_games['date_game']) > pd.Timestamp(rs_end_date)].copy()
        if pg.empty:
            return None, None
        pg['date_game'] = pd.to_datetime(pg['date_game'])
        pg['_matchup'] = pg.apply(
            lambda r: tuple(sorted([r['home_team_name'], r['visitor_team_name']])),
            axis=1
        )
        # Split each matchup into consecutive series (gap > 10 days = new
        # series). Harmless for normal WNBA seasons; defensive against any
        # round-robin-style postseason format that could pair same teams
        # in separate stages.
        team_history = {}
        for matchup, mg in pg.groupby('_matchup'):
            a, b = matchup
            mg_sorted = mg.sort_values('date_game').reset_index(drop=True)
            current_idx = [0]
            for i in range(1, len(mg_sorted)):
                gap = (mg_sorted.loc[i, 'date_game'] - mg_sorted.loc[i-1, 'date_game']).days
                if gap > 10:
                    _process_series(mg_sorted.iloc[current_idx], a, b, team_history, clinch_threshold)
                    current_idx = [i]
                else:
                    current_idx.append(i)
            _process_series(mg_sorted.iloc[current_idx], a, b, team_history, clinch_threshold)
        still_in = []
        for team, hist in team_history.items():
            hist.sort(key=lambda x: x[0])
            if hist[-1][1]:
                still_in.append((team, hist))
        if len(still_in) != 1:
            return None, None
        champion, hist = still_in[0]
        _, _, runner_up = hist[-1]
        return champion, runner_up

    # WNBA Finals clinch threshold has moved over the years:
    #   1997        BO1 (1 win)
    #   1998-2004   BO3 (2 wins)
    #   2005-2024   BO5 (3 wins)
    #   2025+       BO7 (4 wins)
    # Until the winner of a matchup has reached this count the series is
    # in progress; without this gate a 1-0 lead in a live Finals series
    # would falsely crown the Game 1 winner (the same bug that bit DUNCAN
    # mid-2026 Finals). We apply the Finals threshold to ALL matchups in
    # the season; earlier rounds with shorter formats may go unrecorded,
    # but the "still in" check only depends on a team's LATEST matchup,
    # which for the champion is always the Finals - so champion + runner-
    # up detection still resolves correctly.
    def _wnba_finals_clinch(season):
        y = int(season)
        if y < 1998: return 1
        if y < 2005: return 2
        if y < 2025: return 3
        return 4

    def _process_series(series_df, a, b, team_history, clinch_threshold):
        a_wins = (((series_df['home_team_name'] == a) & (series_df['home_win'] == 1)) |
                  ((series_df['visitor_team_name'] == a) & (series_df['home_win'] == 0))).sum()
        b_wins = len(series_df) - a_wins
        if a_wins >= clinch_threshold and a_wins > b_wins:
            winner, loser = a, b
        elif b_wins >= clinch_threshold and b_wins > a_wins:
            winner, loser = b, a
        else:
            return
        last_date = series_df['date_game'].max()
        team_history.setdefault(winner, []).append((last_date, True, loser))
        team_history.setdefault(loser, []).append((last_date, False, winner))

    _finals_results = {}  # season -> (champion, runner_up)
    for season in final_df['season'].unique():
        season_games = rs_master[rs_master['season'] == season]
        if season_games.empty:
            continue
        rs_end = _get_regular_season_end_date(rs_master, season)
        champ, ru = detect_finals_champion(season_games, rs_end, _wnba_finals_clinch(season))
        if champ is not None:
            _finals_results[season] = (champ, ru)

    def season_is_fully_complete(season):
        return season in _finals_results

    # Regular season is "done" once EVERY team has played the threshold count.
    # (Using the max let the first team to finish its slate flag the whole
    # season's RS as over while others still had games left, which nulled
    # every team's title odds on that snapshot.)
    regular_season_complete = set()
    for season in final_df['season'].unique():
        sg = rs_master[rs_master['season'] == season]
        if sg.empty:
            continue
        home = sg[['home_team_name']].rename(columns={'home_team_name': 'team'})
        away = sg[['visitor_team_name']].rename(columns={'visitor_team_name': 'team'})
        all_g = pd.concat([home, away])
        threshold = REGULAR_SEASON_GAMES.get(season, 34)
        if all_g.groupby('team').size().min() >= threshold:
            regular_season_complete.add(season)

    # Last day of postseason - only for fully complete seasons
    season_max_id = final_df.groupby('season')['ranking_id'].transform('max')
    is_completed = final_df['season'].apply(season_is_fully_complete)
    final_df['season_flag'] = np.where(
        (final_df['ranking_id'] == season_max_id) & is_completed,
        2,
        0
    )

    # Last day of regular season - only for seasons where regular season has actually ended
    for season in final_df['season'].unique():
        if season not in regular_season_complete:
            continue
        rs_end_date = _get_regular_season_end_date(rs_master, season)
        if rs_end_date is None:
            continue
        rs_end_str = str(rs_end_date.date()) if hasattr(rs_end_date, 'date') else str(rs_end_date)
        match = final_df[(final_df['season'] == season) & (final_df['date'].astype(str) == rs_end_str)]
        if match.empty:
            continue
        rs_end_ranking_id = match['ranking_id'].max()
        final_df['season_flag'] = np.where(
            (final_df['season'] == season) &
            (final_df['ranking_id'] == rs_end_ranking_id) &
            (final_df['season_flag'] != 2),
            1,
            final_df['season_flag']
        )

    # -------------------------------------------------------------------------
    # Champion & runner-up: assign from the _finals_results dict computed
    # earlier alongside season_is_fully_complete (same event-based detection).
    # -------------------------------------------------------------------------
    final_df['champ'] = 0
    final_df['runnerup'] = 0
    for season, (champion, runner_up) in _finals_results.items():
        champ_season = f"{champion} - {season}"
        runnerup_season = f"{runner_up} - {season}"
        final_df['champ'] = np.where(final_df['name_season'] == champ_season, 1, final_df['champ'])
        final_df['runnerup'] = np.where(final_df['name_season'] == runnerup_season, 1, final_df['runnerup'])

    # Combined status column: 0 = neither, 1 = runner-up, 2 = champion
    final_df['finals_status'] = final_df['runnerup'] + 2 * final_df['champ']

    # -------------------------------------------------------------------------
    # WNBA Commissioner's Cup champion & runner-up (since 2021)
    # -------------------------------------------------------------------------
    # Derived from the injected Cup final games (is_cup_final == 1): the
    # winning side is champion, the other runner-up. Single source of truth -
    # the same game row that feeds ratings also drives the badge.
    final_df['cup_champ']    = 0
    final_df['cup_runnerup'] = 0
    if 'is_cup_final' in master_df.columns:
        for _, game in master_df[master_df['is_cup_final'] == 1].iterrows():
            if game['home_win'] == 1:
                champion, runner_up = game['home_team_name'], game['visitor_team_name']
            else:
                champion, runner_up = game['visitor_team_name'], game['home_team_name']
            champ_ns    = f"{champion} - {game['season']}"
            runnerup_ns = f"{runner_up} - {game['season']}"
            final_df['cup_champ']    = np.where(final_df['name_season'] == champ_ns,    1, final_df['cup_champ'])
            final_df['cup_runnerup'] = np.where(final_df['name_season'] == runnerup_ns, 1, final_df['cup_runnerup'])

    # 0 = neither, 1 = cup runner-up, 2 = cup champion
    final_df['cup_status'] = final_df['cup_runnerup'] + 2 * final_df['cup_champ']

    # -------------------------------------------------------------------------
    # Last game result
    # -------------------------------------------------------------------------
    final_df['date_str'] = final_df['date'].astype(str)

    # The Last Game display INCLUDES the Cup final (a real played game) even
    # though it never touched the W-L record - so it reads off the full
    # master_df, not the cup-excluded rs_master. is_cup_final rides along so
    # the frontend can tag it "Cup Final" in the Last Game column.
    lastgameh = (
        master_df[['date_game', 'home_team_name', 'home_result', 'visitor_team_name', 'is_cup_final']]
        .rename(columns={'home_team_name': 'name', 'date_game': 'date_str', 'is_cup_final': 'h_cup'})
        .assign(date_str=lambda d: d['date_str'].astype(str))
    )
    lastgamev = (
        master_df[['date_game', 'visitor_team_name', 'visitor_result', 'home_team_name', 'is_cup_final']]
        .rename(columns={'visitor_team_name': 'name', 'date_game': 'date_str', 'is_cup_final': 'v_cup'})
        .assign(date_str=lambda d: d['date_str'].astype(str))
    )

    final_df = final_df.merge(lastgameh, how='left', on=['date_str', 'name'])
    final_df = final_df.merge(lastgamev, how='left', on=['date_str', 'name'])

    for col in ['home_result', 'visitor_result', 'home_team_name', 'visitor_team_name']:
        final_df[col] = final_df[col].fillna("")

    final_df['last_game_result'] = (final_df['home_result'] + final_df['visitor_result'])
    final_df['opponent'] = final_df['home_team_name'] + final_df['visitor_team_name']
    # 1 iff the displayed Last Game is a Cup final (only one side matches per day).
    final_df['last_game_is_cup'] = (
        final_df['h_cup'].fillna(0) + final_df['v_cup'].fillna(0)
    ).clip(upper=1).astype(int)

    final_df = final_df[[
        'ranking_id', 'date', 'season', 'name', 'rating', 'rank',
        'rating_o', 'rank_o', 'rating_d', 'rank_d',
        'record', 'current_date', 'season_flag', 'name_season',
        'champ', 'runnerup', 'finals_status',
        'cup_champ', 'cup_runnerup', 'cup_status',
        'last_game_result', 'last_game_is_cup', 'opponent'
    ]]

    final_df.to_csv('wnba_ratings_with_standings.csv', index=False)
    print("CSV of everything is ready!")
    return final_df


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    max_season = datetime.now().year + 1

    # 1. Scrape
    existing_games = pd.read_csv("loaded_wnba_games.csv")
    raw_df = scrape_games(MIN_SEASON, max_season, existing_games)

    # 2. Prepare game data (Commissioner's Cup finals first: cup_finals.py finds each from ESPN's label)
    cups, new_cups = cup_finals.update('wnba')
    CUP_FINALS.update(cups)
    NEUTRAL_GAMES.update(neutral_sites.update())
    master_df = prepare_game_data(raw_df)
    # A newly found final adds a game day (renumbering the days after it) and changes its teams'
    # records: every cached day from it on is recomputed (ratings and standings)
    redo_from = min((cups[str(y)]['date'] for y in new_cups), default=None)

    # 3. Ratings
    existing_ratings = pd.read_csv("wnba_ratings.csv")
    if redo_from and len(existing_ratings):
        existing_ratings = existing_ratings[existing_ratings['ranking_date'].astype(str) < redo_from]
    ratings_df = compute_ratings(master_df, existing_ratings)

    # 4. Standings
    existing_standings = pd.read_csv("daily_standings.csv")
    if redo_from and len(existing_standings):
        existing_standings = existing_standings[existing_standings['ranking_date'].astype(str) < redo_from]
    standings_df = compute_standings(master_df, existing_standings)

    # 5. Final merge
    assemble_final(master_df, ratings_df, standings_df)
