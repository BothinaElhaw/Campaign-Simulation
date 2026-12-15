"""AI-Powered Marketing Campaign Simulator - Streamlit app.

Run:  streamlit run app.py
Needs a data folder (env SIM_DATA, default ./data) with engine_params.json and baseline_with_units.csv.
Reading the ad image is optional and uses whichever is available:
  1. a free model on this computer through Ollama   (ollama pull qwen3-vl:4b-instruct)
  2. Claude, if ANTHROPIC_API_KEY is set (env var or .streamlit/secrets.toml)
  3. nothing: the ad details are filled by hand.
"""
import base64
import os

import streamlit as st

import ad_reader
from sim_engine import (AUDIENCE_TO_SEGMENTS, SUGGESTION_COLUMNS, TYPES, discount_curve, evaluate,
                        load_engine, suggest)

DATA_DIR = os.environ.get('SIM_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
st.set_page_config(page_title='Campaign Simulator', page_icon='📊', layout='wide')

AI_LABELS = {'local': 'Local model on this computer (free)', 'claude': 'Claude API', 'none': 'No AI: fill it by hand'}
AUDIENCE_LABELS = {'price_sensitive': 'Bargain hunters', 'families_with_kids': 'Families with kids',
                   'health_conscious': 'Health-conscious people', 'high_income': 'High income / premium buyers',
                   'general': 'Everyone (no clear group)'}
TONE_LABELS = {'price_deal': 'price deal', 'family': 'family', 'health': 'health', 'premium': 'premium',
               'other': 'other'}
AD_DEFAULTS = {'ad_audience': 'general', 'ad_people': False, 'ad_clarity': 'medium'}


def usd(x):
    # '\$': Streamlit reads text between two '$' signs as a math formula
    return f"{'-' if x < 0 else ''}\\${abs(x):,.0f}"


@st.cache_resource
def get_engine():
    return load_engine(DATA_DIR)


@st.cache_resource
def get_client():
    key = os.environ.get('ANTHROPIC_API_KEY')
    if not key:
        try:
            key = st.secrets['ANTHROPIC_API_KEY']
        except Exception:
            return None
    try:
        import anthropic
    except ImportError:
        return None
    return anthropic.Anthropic(api_key=key)


@st.cache_data(ttl=30, show_spinner=False)
def get_local_models():
    return ad_reader.local_models()


eng = get_engine()
client = get_client()
seg_ids = sorted(eng.names)
COMMS = eng.commodities(all_segments=False)

st.title('📊 Marketing Campaign Simulator')
st.caption('Real purchase data (Dunnhumby, 2,500 households) → customer segments → response & discount models '
           '→ thousands of virtual customers → will this campaign make money?')

# ---------------- sidebar: store assumptions + AI helper ----------------
with st.sidebar:
    st.header('Store settings')
    margin = st.slider('Gross margin on the product (%)', 5, 60, int(round(100 * eng.margin)), 5) / 100
    weeks = st.slider('Campaign length (weeks)', 1, 12, 4)
    n_customers = st.number_input('Customers who receive the campaign', 1_000, 1_000_000, 10_000, 1_000)
    st.caption('Margin is an assumption (not in the data). Rule of thumb from the simulator: '
               'a discount bigger than the margin always loses money.')
    st.divider()
    st.header('AI helper')
    local_ok = ad_reader.has_model(get_local_models(), ad_reader.LOCAL_VISION_MODEL)
    options = (['local'] if local_ok else []) + (['claude'] if client is not None else []) + ['none']
    ai = st.radio('Read the ad with', options, format_func=AI_LABELS.get)
    if ai == 'local':
        st.caption(f'`{ad_reader.LOCAL_VISION_MODEL}` through Ollama: no internet, no key. The first read takes '
                   '1–2 minutes while the model loads, then about 5 seconds.')
        if st.button('⚡ Load the model now'):
            with st.spinner('Loading the model...'):
                try:
                    ad_reader.warm_up()
                    st.success('Ready.')
                except Exception as e:
                    st.error(f'Could not load it: {e}')
    if not local_ok:
        st.caption(f'Free option: install Ollama (ollama.com), run `ollama pull {ad_reader.LOCAL_VISION_MODEL}`, '
                   'then refresh this page.')

# ---------------- 1) the ad ----------------
st.subheader('1. Upload the ad (optional)')
c1, c2 = st.columns([1, 2])
with c1:
    up = st.file_uploader('Ad image', type=['png', 'jpg', 'jpeg', 'webp'])
    if up is not None:
        # embedded in the page: st.image goes through Streamlit's /media route, which breaks with
        # some Streamlit + Starlette version combinations (Streamlit 1.57 + Starlette 1.10 here)
        b64 = base64.b64encode(up.getvalue()).decode()
        st.html(f"<img src='data:{up.type};base64,{b64}' alt='uploaded ad' "
                f"style='width:100%;border-radius:8px'>")

# a different image (or no image) -> forget the previous reading
sig = (up.name, up.size) if up is not None else None
if st.session_state.get('ad_sig') != sig:
    st.session_state['ad_sig'] = sig
    st.session_state.pop('ad_read', None)
    st.session_state.update(AD_DEFAULTS)
for k, v in AD_DEFAULTS.items():
    st.session_state.setdefault(k, v)

with c2:
    if up is None:
        st.info('Upload an ad image and the AI will read its product, discount and audience for you. '
                'Or skip this and fill section 2 by hand.')
    else:
        if ai != 'none' and st.button('🔍 Read the ad', type='primary'):
            media = {'jpg': 'image/jpeg', 'jpeg': 'image/jpeg'}.get(up.name.rsplit('.', 1)[-1].lower(), up.type)
            msg = ('Reading the ad on this computer... (the first time takes 1–2 minutes while the model loads)'
                   if ai == 'local' else 'Reading the ad with Claude...')
            read = None
            with st.spinner(msg):
                try:
                    read = ad_reader.read_ad(up.getvalue(), media, COMMS, backend=ai, client=client)
                except Exception as e:
                    st.error(f'Could not read the ad ({e}). Please fill the details by hand.')
            if read:
                st.session_state['ad_read'] = read
                # pre-fill every box the user can then check and fix
                if read['commodity_in_data']:
                    st.session_state['commodity'] = read['commodity']
                st.session_state['disc'] = int(min(60, max(0, round(read['discount_pct'] / 5) * 5)))
                st.session_state['targets'] = [eng.names[s] for s in AUDIENCE_TO_SEGMENTS[read['target_audience']]]
                st.session_state['ad_audience'] = read['target_audience']
                st.session_state['ad_people'] = bool(read['has_people'])
                st.session_state['ad_clarity'] = read['text_clarity']

        read = st.session_state.get('ad_read')
        if read:
            st.markdown(f"**The AI read:** “{read['headline']}” · product: **{read['product']}** · "
                        f"discount: **{read['discount_pct']:.0f}%** · style: **{TONE_LABELS[read['tone']]}**")
            st.caption('It filled in the boxes below and in section 2 (product category, discount, target segments). '
                       '**Check each one and fix anything wrong before you run.**')
            if not read['commodity_in_data']:
                st.warning(f"'{read['commodity']}' is not a category in the data. Pick the closest one in section 2.")
            if read['discount_pct'] > 60 or read['discount_pct'] % 5:
                st.warning(f"The ad shows {read['discount_pct']:.0f}%; the slider was set to the nearest step "
                           f"({st.session_state['disc']}%).")
        elif ai == 'none':
            st.caption('No AI selected: fill the ad details below by hand.')

        st.markdown('**Ad details** (used only for the ad-design effect)')
        a1, a2, a3 = st.columns([2, 2, 1])
        a1.selectbox('Who the ad speaks to', ad_reader.AUDIENCES, format_func=AUDIENCE_LABELS.get, key='ad_audience')
        a2.selectbox('How clear the offer is', ad_reader.CLARITY, format_func=str.capitalize, key='ad_clarity')
        a3.checkbox('Shows people', key='ad_people')

ad = ({'target_audience': st.session_state['ad_audience'], 'has_people': st.session_state['ad_people'],
       'text_clarity': st.session_state['ad_clarity']} if up is not None else None)

# ---------------- 2) campaign settings ----------------
st.subheader('2. Campaign settings')
st.session_state.setdefault('disc', 10)
st.session_state.setdefault('targets', [eng.names[s] for s in seg_ids])
c1, c2, c3, c4 = st.columns(4)
commodity = c1.selectbox('Product category', COMMS, key='commodity')
disc = c2.slider('Discount (%)', 0, 60, step=5, key='disc') / 100
ctype = c3.selectbox('Campaign type', TYPES, format_func=lambda t: {
    'TypeA': 'TypeA - personalised coupons', 'TypeB': 'TypeB - same coupons for all',
    'TypeC': 'TypeC - same coupons for all'}[t])
targets = c4.multiselect('Target segments', [eng.names[s] for s in seg_ids], key='targets')
use_ad = st.checkbox('Include the ad-design effect (assumption: about ±5–10% on the new purchases)',
                     value=ad is not None, disabled=ad is None)
segments = [s for s in seg_ids if eng.names[s] in targets]

# ---------------- 3) run ----------------
if st.button('▶ Run simulation', type='primary', disabled=not segments):
    kw = dict(margin=margin, weeks=weeks, n_customers=int(n_customers), ad=ad if use_ad else None)
    with st.spinner('Simulating customers and testing alternatives...'):
        res = evaluate(eng, commodity, disc, ctype, segments, **kw)
        sugg, _ = suggest(eng, commodity, disc, ctype, segments, **kw)
        curve = discount_curve(eng, commodity, ctype, segments, **kw)
    st.session_state['run'] = {'res': res, 'sugg': sugg, 'curve': curve, 'ad': kw['ad']}
    st.session_state.pop('explanation', None)

run = st.session_state.get('run')
if run:
    res, sugg, curve = run['res'], run['sugg'], run['curve']
    st.subheader('3. Result')
    s = res['success_pct']
    verdict = ('✅ Likely to make money' if s >= 70 else '⚠️ Uncertain' if s >= 40 else '❌ Likely to lose money')
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Chance of success', f'{s:.0f}%')
    m2.metric('Chance of failure', f'{100 - s:.0f}%')
    m3.metric('Expected extra profit', usd(res['expected_profit']))
    m4.metric('Range (5% – 95%)', f"{usd(res['profit_p5'])} … {usd(res['profit_p95'])}")
    st.markdown(f'### {verdict}')
    st.caption('Success = the campaign brings more extra profit than it costs in discounts. The chance is the share '
               'of 2,000 runs, each with a different plausible value of the uncertain inputs '
               '(discount effect ±30%, past-campaign discount 15–35%, responsiveness ±20%, ad effect).')
    for n in res['notes']:
        st.warning(n)

    st.markdown('**By segment**')
    st.dataframe(res['by_segment'].round(1), hide_index=True, width='stretch')

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('**Chance of success by discount**')
        st.bar_chart(curve.set_index('DISCOUNT_%')['SUCCESS_%'])
    with c2:
        st.markdown('**Expected extra profit by discount ($)**')
        st.line_chart(curve.set_index('DISCOUNT_%')['EXPECTED_PROFIT'])

    st.subheader('4. Suggestions (each one tested in the simulator)')
    if len(sugg):
        st.dataframe(sugg[SUGGESTION_COLUMNS].round(1), hide_index=True, width='stretch')
    else:
        st.success('No tested change beats the current setup.')

    writer = 'claude' if ai == 'claude' else 'none'
    if st.button('💬 Explain in plain words' + (' (Claude)' if writer == 'claude' else '')):
        summary = {'setup': res['setup'], 'success_pct': round(s, 1),
                   'expected_extra_profit': round(res['expected_profit'], 1),
                   'profit_range_5_95': [round(res['profit_p5'], 1), round(res['profit_p95'], 1)],
                   'by_segment': res['by_segment'].round(1).to_dict('records'),
                   'ad_details': run['ad'], 'warnings': res['notes'],
                   'tested_suggestions': sugg.round(3).to_dict('records')}
        try:
            with st.spinner('Writing...'):
                st.session_state['explanation'] = (ad_reader.explain(summary, writer, client), writer)
        except Exception as e:
            st.error(f'Could not write the explanation: {e}')
    if st.session_state.get('explanation'):
        text, who = st.session_state['explanation']
        st.markdown('<style>.st-key-explanation{direction:rtl;text-align:right}</style>', unsafe_allow_html=True)
        with st.container(key='explanation', border=True):
            st.markdown(text.replace('$', '\\$'))       # amounts, not math formulas
        st.caption('Written by Claude from the simulator numbers above.' if who == 'claude' else
                   'Built from a fixed template using only the simulator numbers above (no AI, nothing invented).')

st.divider()
st.caption('Assumptions: margin (sidebar); ad-design effects (±5–10%); discount cost applies only to coupon users; '
           'one product only (no basket effect, no printing/mailing cost). Real-data parts: segments, response model, '
           'discount elasticity, baseline purchases, cannibalization factor K.')
