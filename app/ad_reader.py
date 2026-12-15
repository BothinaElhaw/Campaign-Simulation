"""Read an ad image into structured fields, and explain simulator results in plain words.

Backends (the app picks what is available):
  'local'  : a free model on this computer through Ollama (https://ollama.com), no internet or key needed.
             Images: qwen3-vl:4b-instruct   ->  ollama pull qwen3-vl:4b-instruct
  'claude' : Claude API (needs ANTHROPIC_API_KEY).
  'none'   : no AI. The user fills the ad details by hand.
The plain-words explanation is written by Claude when chosen, otherwise by a fixed template
(small local models invented numbers and currencies when we tried them).
"""
import base64
import io
import json
import os
import urllib.request

# ---------------- settings ----------------
CLAUDE_MODEL = 'claude-opus-5-5'
FALLBACK = dict(betas=['server-side-fallback-2026-07-01'], fallbacks='default')
OLLAMA_HOST = os.environ.get('OLLAMA_HOST', 'http://localhost:11434').rstrip('/')
LOCAL_VISION_MODEL = os.environ.get('SIM_VISION_MODEL', 'qwen3-vl:4b-instruct')
KEEP_ALIVE = '30m'                     # keep the model in memory during a demo

TONES = ['price_deal', 'family', 'health', 'premium', 'other']
AUDIENCES = ['price_sensitive', 'families_with_kids', 'health_conscious', 'high_income', 'general']
CLARITY = ['low', 'medium', 'high']

AD_SCHEMA = {
    'type': 'object',
    'properties': {
        'headline':        {'type': 'string'},
        'product':         {'type': 'string'},
        'commodity':       {'type': 'string'},
        'discount_pct':    {'type': 'number'},
        'tone':            {'type': 'string', 'enum': TONES},
        'has_people':      {'type': 'boolean'},
        'target_audience': {'type': 'string', 'enum': AUDIENCES},
        'text_clarity':    {'type': 'string', 'enum': CLARITY},
    },
    'required': ['headline', 'product', 'commodity', 'discount_pct', 'tone',
                 'has_people', 'target_audience', 'text_clarity'],
    'additionalProperties': False,
}

# The definitions matter: without them the small local model mixed up tone / audience on 3 of 4 test ads.
READ_PROMPT = """You are reading a supermarket advertisement image. Extract:
- headline: the main headline text, exactly as written.
- product: the advertised product, in a few words.
- commodity: the product category. Choose EXACTLY one name from the list below, copied character for character.
- discount_pct: the percentage discount shown, as a number from 0 to 100 (0 if no discount is shown).
- tone: the main style of the ad.
- has_people: true if the ad shows people or human figures (including drawings or emoji).
- target_audience: who the ad is mainly speaking to.
- text_clarity: how easy the offer is to read at a glance.

Definitions:
- tone: price_deal = big discount, sale, mega deal, stock up; family = family or kids moments;
  health = sugar-free, low calories, natural; premium = luxury, craft, reserve, exclusive, limited; other = none of these.
- target_audience: price_sensitive = bargain hunters (sale, mega deal, stock up); families_with_kids = families;
  health_conscious = people avoiding sugar or calories; high_income = luxury or premium buyers; general = no clear group.
- Any cola or fizzy drink, including sugar-free cola, is SOFT DRINKS.

Category list:
"""


def _read_prompt(commodities):
    return READ_PROMPT + '\n'.join(commodities)


def _clean(ad, commodities):
    """Match the category to the data (ignoring case/spaces) and keep the discount in 0-100."""
    lookup = {c.strip().upper(): c for c in commodities}
    ad['commodity'] = lookup.get(str(ad.get('commodity', '')).strip().upper(), str(ad.get('commodity', '')))
    ad['commodity_in_data'] = ad['commodity'] in commodities
    ad['discount_pct'] = float(min(100.0, max(0.0, float(ad.get('discount_pct') or 0))))
    return ad


# ---------------- local model (Ollama) ----------------
def _ollama(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(OLLAMA_HOST + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def local_models():
    """Models installed in Ollama, or [] if Ollama is not running."""
    try:
        return [m['name'] for m in _ollama('/api/tags', timeout=2)['models']]
    except Exception:
        return []


def has_model(models, name):
    return name in models or f'{name}:latest' in models


def warm_up(model=LOCAL_VISION_MODEL):
    """Load the model into memory now (the first load takes ~1-2 minutes, later calls a few seconds)."""
    _ollama('/api/generate', {'model': model, 'keep_alive': KEEP_ALIVE})


def _png_if_webp(image_bytes):
    if image_bytes[:4] == b'RIFF' and image_bytes[8:12] == b'WEBP':
        from PIL import Image
        buf = io.BytesIO()
        Image.open(io.BytesIO(image_bytes)).convert('RGB').save(buf, format='PNG')
        return buf.getvalue()
    return image_bytes


def read_ad_local(image_bytes, commodities, model=LOCAL_VISION_MODEL):
    out = _ollama('/api/chat', {
        'model': model, 'stream': False, 'format': AD_SCHEMA, 'keep_alive': KEEP_ALIVE,
        'options': {'temperature': 0},
        'messages': [{'role': 'user', 'content': _read_prompt(commodities),
                      'images': [base64.b64encode(_png_if_webp(image_bytes)).decode()]}],
    })
    return _clean(json.loads(out['message']['content']), commodities)


# ---------------- Claude API ----------------
def _claude_text(resp):
    if resp.stop_reason == 'refusal':
        raise RuntimeError('The model declined this request.')
    return next(b.text for b in resp.content if b.type == 'text')


def read_ad_claude(client, image_bytes, media_type, commodities):
    resp = client.beta.messages.create(
        model=CLAUDE_MODEL, max_tokens=16000, **FALLBACK,
        output_config={'format': {'type': 'json_schema', 'schema': AD_SCHEMA}},
        messages=[{'role': 'user', 'content': [
            {'type': 'image', 'source': {'type': 'base64', 'media_type': media_type,
                                         'data': base64.standard_b64encode(image_bytes).decode()}},
            {'type': 'text', 'text': _read_prompt(commodities)},
        ]}],
    )
    return _clean(json.loads(_claude_text(resp)), commodities)


def read_ad(image_bytes, media_type, commodities, backend='local', client=None):
    """Image -> dict: headline, product, commodity (+ commodity_in_data), discount_pct, tone,
    has_people, target_audience, text_clarity."""
    if backend == 'claude':
        return read_ad_claude(client, image_bytes, media_type, commodities)
    return read_ad_local(image_bytes, commodities)


# ---------------- explanation ----------------
def _explain_prompt(summary, language):
    return (f"You are helping a supermarket marketing team read a campaign simulation. "
            f"Write a short explanation in {language} (Egyptian dialect if Arabic) for a non-technical manager: "
            f"will the campaign make money, how sure we are, which customers drive the result, and what the "
            f"tested suggestions would change. Use ONLY the numbers below, do not invent new ones, and do not "
            f"suggest changes that are not in the suggestions list. 120-180 words.\n\n"
            f"{json.dumps(summary, ensure_ascii=False, default=float, indent=1)}")


def explain_claude(client, summary, language='Arabic'):
    resp = client.beta.messages.create(
        model=CLAUDE_MODEL, max_tokens=16000, **FALLBACK,
        messages=[{'role': 'user', 'content': _explain_prompt(summary, language)}],
    )
    return _claude_text(resp)


def _amount(x):
    """'مكسب 68$' / 'خسارة 467$' (no minus sign: it jumps around in right-to-left text)."""
    return f'مكسب {x:,.0f}$' if x >= 0 else f'خسارة {abs(x):,.0f}$'


def explain_template(summary):
    """Fixed-template explanation in Egyptian Arabic: no AI, so it can never invent a number."""
    s = summary['success_pct']
    lo, hi = summary['profit_range_5_95']
    cfg = summary['setup']
    head = ('✅ الحملة غالبًا هتكسب.' if s >= 70 else
            '⚠️ الحملة مش مضمونة: ممكن تكسب وممكن تخسر.' if s >= 40 else
            '❌ الحملة غالبًا هتخسر.')
    lines = [
        f"**{head}**",
        f"- جربنا الحملة 2,000 مرة بافتراضات مختلفة شوية، **كسبت في {s:.0f}% منهم وخسرت في {100 - s:.0f}%**.",
        f"- النتيجة المتوقعة: **{_amount(summary['expected_extra_profit'])}** على {cfg['n_customers']:,} عميل "
        f"في {cfg['weeks']} أسابيع (وفي أغلب الحالات بين {_amount(lo)} و{_amount(hi)}).",
    ]
    segs = summary.get('by_segment') or []
    if len(segs) > 1:
        best = max(segs, key=lambda r: r['EXTRA_PROFIT'])
        worst = min(segs, key=lambda r: r['EXTRA_PROFIT'])
        if best['EXTRA_PROFIT'] > 0:
            lines.append(f"- أكتر شريحة بتكسّب: **{best['SEGMENT']}** ({_amount(best['EXTRA_PROFIT'])}).")
        if worst['EXTRA_PROFIT'] < 0:
            lines.append(f"- أكتر شريحة بتخسّر: **{worst['SEGMENT']}** ({_amount(worst['EXTRA_PROFIT'])}).")
    if cfg['discount'] > cfg['margin']:
        lines.append(f"- الخصم ({cfg['discount']:.0%}) أكبر من هامش الربح ({cfg['margin']:.0%})، "
                     f"وده لوحده كفاية إن الحملة تخسر.")
    sugg = summary.get('tested_suggestions') or []
    if sugg:
        top = max(sugg, key=lambda r: r['EXPECTED_PROFIT'])
        todo = []
        if round(top['NEW_DISCOUNT'], 4) != round(cfg['discount'], 4):
            todo.append(f"الخصم يبقى {top['NEW_DISCOUNT']:.0%} بدل {cfg['discount']:.0%}")
        if top['NEW_TARGET'] != top['CURRENT_TARGET']:
            todo.append(f"الحملة تروح لـ {top['NEW_TARGET']} بدل {top['CURRENT_TARGET']}")
        if top['NEW_TYPE'] != cfg['type']:
            todo.append(f"نوع الحملة يبقى {top['NEW_TYPE']} بدل {cfg['type']}")
        lines.append(f"- **أحسن تعديل جربناه:** {'، و'.join(todo)}. "
                     f"ساعتها النتيجة تبقى **{_amount(top['EXPECTED_PROFIT'])}** ونسبة النجاح {top['SUCCESS_%']:.0f}%.")
    else:
        lines.append('- مفيش تعديل جربناه أحسن من الإعداد الحالي.')
    n = len(summary.get('warnings') or [])
    if n:
        lines.append('- فيه تنبيه مكتوب فوق النتيجة، لازم يتقري قبل القرار.' if n == 1 else
                     f'- فيه {n} تنبيهات مكتوبة فوق النتيجة، لازم تتقري قبل القرار.')
    return '\n'.join(lines)


def explain(summary, backend='none', client=None, language='Arabic'):
    """Claude writes it if chosen; otherwise the fixed template (small local models invented numbers in tests)."""
    if backend == 'claude':
        return explain_claude(client, summary, language)
    return explain_template(summary)
