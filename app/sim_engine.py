"""Campaign simulator engine.

Shared by the notebook and the Streamlit app. Everything it needs is read from two files
exported at the end of Stage 6: engine_params.json and baseline_with_units.csv.

Per customer and week (Stage 4 + the coupon-user fix of Stage 5):
    p1     = min(1, p0 * (1 + K * R * a * (exp(beta * d) - 1)))   average with the campaign
    q      = min(1, P_MEAN * R)                                   chance the customer uses the coupon
    p_user = min(1, p0 + (p1 - p0) / q)                           purchase rate of coupon users
    profit = q * ((p_user - p0) * V * margin - p_user * V * d)    only coupon users get the discount
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TYPES = ['TypeA', 'TypeB', 'TypeC']
DISC_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

# Ad audience (read by Claude from the image) -> customer segments
AUDIENCE_TO_SEGMENTS = {
    'price_sensitive': [2],        # Discount seekers
    'families_with_kids': [3],     # Loyal high spenders: most households with kids
    'health_conscious': [0],       # Regular full-price: highest Nutrition / Produce affinity
    'high_income': [0],            # Regular full-price: highest income
    'general': [0, 1, 2, 3],
}

# ASSUMPTIONS (no data on ad design): multipliers on the NEW purchases the campaign creates.
AD_EFFECTS = {
    'audience_match': 1.10,        # ad speaks to this segment
    'audience_mismatch': 0.90,     # ad speaks to another segment
    'has_people': 1.05,
    'clarity': {'low': 0.90, 'medium': 1.00, 'high': 1.05},
}

# Uncertainty ranges used for the success probability (same ranges as the Stage 6 sensitivity)
UNCERTAINTY = {'beta': (0.7, 1.3), 'd0': (0.15, 0.35), 'r': (0.8, 1.2)}


@dataclass
class Engine:
    names: dict
    share: pd.Series
    p_mean: float
    beta: pd.Series
    k: pd.Series
    did: pd.Series
    ref: int
    seg_r: pd.Series
    r_tab: dict
    disc_max: float
    margin: float
    base: pd.DataFrame          # index: (SEGMENT, COMMODITY_DESC)

    def commodities(self, all_segments=True):
        """Product categories with a reliable baseline (in every segment by default), most bought first."""
        rel = self.base[self.base['RELIABLE']].reset_index()
        g = rel.groupby('COMMODITY_DESC').agg(n=('SEGMENT', 'nunique'), w=('BUY_WEEKS', 'sum'))
        if all_segments:
            g = g[g['n'] == len(self.names)]
        return g.sort_values('w', ascending=False).index.tolist()


def load_engine(folder):
    folder = Path(folder)
    p = json.loads((folder / 'engine_params.json').read_text(encoding='utf-8'))
    ser = lambda d: pd.Series({int(k): float(v) for k, v in d.items()}).sort_index()
    base = pd.read_csv(folder / 'baseline_with_units.csv')
    base = base.set_index(['SEGMENT', 'COMMODITY_DESC']).sort_index()
    r_tab = {(int(k.split('|')[0]), k.split('|')[1]): float(v) for k, v in p['R_TAB'].items()}
    return Engine(names={int(k): v for k, v in p['SEGMENT_NAMES'].items()},
                  share=ser(p['SEG_SHARE']), p_mean=float(p['P_MEAN']), beta=ser(p['BETA']),
                  k=ser(p['K']), did=ser(p['DID']), ref=int(p['REF']), seg_r=ser(p['SEG_R']),
                  r_tab=r_tab, disc_max=float(p['DISC_MAX']), margin=float(p['MARGIN']), base=base)


def ad_multiplier(ad, seg):
    """Assumed effect of the ad design on one segment (1.0 = no effect)."""
    if not ad:
        return 1.0
    m = 1.0
    audience = ad.get('target_audience', 'general')
    if audience != 'general' and audience in AUDIENCE_TO_SEGMENTS:
        m *= AD_EFFECTS['audience_match'] if seg in AUDIENCE_TO_SEGMENTS[audience] else AD_EFFECTS['audience_mismatch']
    if ad.get('has_people'):
        m *= AD_EFFECTS['has_people']
    m *= AD_EFFECTS['clarity'].get(ad.get('text_clarity', 'medium'), 1.0)
    return m


def _k_draws(eng, seg, beta_mult, d0):
    """K recomputed for each uncertainty draw, so it stays calibrated to the Stage 3 lift."""
    def ratio(s):
        return eng.did[s] / (eng.seg_r[s] * (np.exp(eng.beta[s] * beta_mult * d0) - 1))
    return np.clip(ratio(seg) / ratio(eng.ref), 0, 1)


def _per_customer(eng, seg, comm, disc, ctype, weeks, margin, beta, k, r_mult, ad_mult):
    """Expected results for ONE customer of a segment over the campaign (works on arrays of draws)."""
    b = eng.base.loc[(seg, comm)]
    p0, value = b['P_WEEK'], b['GROSS_PER_BUY']
    r = eng.r_tab.get((seg, ctype), eng.seg_r[seg]) * r_mult
    p1 = np.minimum(1.0, p0 * (1 + k * r * ad_mult * (np.exp(beta * disc) - 1)))
    q = np.minimum(1.0, eng.p_mean * r)
    p_user = np.minimum(1.0, p0 + (p1 - p0) / q)
    conv0 = 1 - (1 - p0) ** weeks
    return {
        'profit': weeks * q * ((p_user - p0) * value * margin - p_user * value * disc),
        'revenue': weeks * q * ((p_user - p0) * value - p_user * value * disc),
        'extra_units': weeks * q * (p_user - p0) * b['UNITS_PER_BUY'],
        'conv0': conv0,
        'conv1': q * (1 - (1 - p_user) ** weeks) + (1 - q) * conv0,
        'coupon_users': q,
        'reliable': bool(b['RELIABLE']),
    }


def evaluate(eng, comm, disc, ctype, segments, margin=None, weeks=4, n_customers=10_000,
             ad=None, n_draws=2000, seed=0):
    """Expected extra profit of a campaign and the probability that it makes money."""
    margin = eng.margin if margin is None else margin
    segs = [s for s in segments if (s, comm) in eng.base.index]
    skipped = [s for s in segments if s not in segs]
    if not segs:
        raise ValueError(f'No baseline for {comm} in the chosen segments')
    w = eng.share[segs] / eng.share[segs].sum()

    rng = np.random.default_rng(seed)
    beta_mult = rng.uniform(*UNCERTAINTY['beta'], n_draws)
    d0 = rng.uniform(*UNCERTAINTY['d0'], n_draws)
    r_mult = rng.uniform(*UNCERTAINTY['r'], n_draws)

    total_draws = np.zeros(n_draws)
    rows, notes = [], []
    for s in segs:
        n_s = n_customers * w[s]
        am = ad_multiplier(ad, s)
        point = _per_customer(eng, s, comm, disc, ctype, weeks, margin,
                              eng.beta[s], eng.k[s], 1.0, am)
        ad_draw = rng.uniform(min(1.0, am), max(1.0, am), n_draws)   # the ad effect itself is uncertain
        draws = _per_customer(eng, s, comm, disc, ctype, weeks, margin, eng.beta[s] * beta_mult,
                              _k_draws(eng, s, beta_mult, d0), r_mult, ad_draw)['profit'] * n_s
        total_draws += draws
        rows.append({'SEGMENT': eng.names[s], 'CUSTOMERS': round(n_s),
                     'COUPON_USERS_%': 100 * point['coupon_users'],
                     'BUY_WITHOUT_%': 100 * point['conv0'], 'BUY_WITH_%': 100 * point['conv1'],
                     'EXTRA_UNITS': point['extra_units'] * n_s,
                     'EXTRA_REVENUE': point['revenue'] * n_s,
                     'EXTRA_PROFIT': point['profit'] * n_s,
                     'SUCCESS_%': 100 * (draws > 0).mean(),
                     'AD_EFFECT': am})
        if not point['reliable']:
            notes.append(f"{eng.names[s]}: baseline from few observations")

    if disc > eng.disc_max:
        notes.append(f'Discount above {eng.disc_max:.0%}: outside the data, the result is a guess')
    if 1 in segs:
        notes.append('Occasional / lapsing: result not reliable (noisy Stage 3 lift, K capped at 1)')
    if skipped:
        notes.append('No baseline for: ' + ', '.join(eng.names[s] for s in skipped))

    table = pd.DataFrame(rows)
    return {
        'success_pct': 100 * (total_draws > 0).mean(),
        'expected_profit': table['EXTRA_PROFIT'].sum(),
        'profit_p5': np.percentile(total_draws, 5),
        'profit_p95': np.percentile(total_draws, 95),
        'extra_revenue': table['EXTRA_REVENUE'].sum(),
        'extra_units': table['EXTRA_UNITS'].sum(),
        'by_segment': table,
        'notes': notes,
        'setup': {'commodity': comm, 'discount': disc, 'type': ctype, 'segments': segs,
                  'margin': margin, 'weeks': weeks, 'n_customers': n_customers},
    }


def discount_curve(eng, comm, ctype, segments, **kw):
    """Success % and expected profit for every discount in the grid."""
    rows = []
    for d in DISC_GRID:
        r = evaluate(eng, comm, d, ctype, segments, n_draws=500, **kw)
        rows.append({'DISCOUNT_%': round(100 * d), 'SUCCESS_%': r['success_pct'],
                     'EXPECTED_PROFIT': r['expected_profit']})
    return pd.DataFrame(rows)


def suggest(eng, comm, disc, ctype, segments, top=4, **kw):
    """Changes that raise the expected profit, tested in the simulator.

    Returns the best single change of each kind (discount / target / campaign type) and the best
    combination, keeping only those that beat the current setup.
    """
    targets = {'All customers': [0, 1, 2, 3], **{eng.names[s]: [s] for s in sorted(eng.names)}}
    current = evaluate(eng, comm, disc, ctype, segments, n_draws=500, **kw)
    cur_target = next((n for n, s in targets.items() if sorted(s) == sorted(segments)), 'Custom')

    cands = []
    for tname, segs in targets.items():
        if tname == 'Occasional / lapsing' or not any((s, comm) in eng.base.index for s in segs):
            continue                      # unreliable segment: never recommended
        for t in TYPES:
            for d in DISC_GRID:
                if d > eng.disc_max:
                    continue
                r = evaluate(eng, comm, d, t, segs, n_draws=500, **kw)
                changed = [k for k, a, b in [('discount', d, disc), ('target', tname, cur_target),
                                             ('type', t, ctype)] if a != b]
                cands.append({'changed': changed, 'discount': d, 'target': tname, 'type': t,
                              'success_pct': r['success_pct'], 'expected_profit': r['expected_profit']})
    cands = pd.DataFrame(cands)
    better = cands[(cands['expected_profit'] > current['expected_profit'] + 1e-9) & (cands['changed'].str.len() > 0)]
    if (better['expected_profit'] > 0).any():
        better = better[better['expected_profit'] > 0]     # only changes that actually make money

    picks = []
    for kind in ['discount', 'target', 'type']:
        one = better[better['changed'].apply(lambda c: c == [kind])]
        if len(one):
            picks.append(one.loc[one['expected_profit'].idxmax()])
    if len(better):
        picks.append(better.loc[better['expected_profit'].idxmax()])

    out, seen = [], set()
    for p in picks:
        key = (p['discount'], p['target'], p['type'])
        if key in seen:
            continue
        seen.add(key)
        what = []
        if 'discount' in p['changed']:
            what.append(f"discount {disc:.0%} -> {p['discount']:.0%}")
        if 'target' in p['changed']:
            what.append(f"target {cur_target} -> {p['target']}")
        if 'type' in p['changed']:
            what.append(f"campaign type {ctype} -> {p['type']}")
        out.append({'CHANGE': ' + '.join(what), 'SUCCESS_%': p['success_pct'],
                    'EXPECTED_PROFIT': p['expected_profit'],
                    'GAIN_VS_NOW': p['expected_profit'] - current['expected_profit'],
                    # the new setup, field by field (for the explanation; not shown in the table)
                    'NEW_DISCOUNT': p['discount'], 'NEW_TARGET': p['target'], 'NEW_TYPE': p['type'],
                    'CURRENT_TARGET': cur_target})
    return pd.DataFrame(out).head(top), current


SUGGESTION_COLUMNS = ['CHANGE', 'SUCCESS_%', 'EXPECTED_PROFIT', 'GAIN_VS_NOW']   # what the app table shows
