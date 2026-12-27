"""Rebuild current.json, the chart inputs and the README's Maya chart from the CSVs: python3 -B report.py"""
import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROUNDS = list(csv.DictReader((HERE / 'rounds.csv').open()))
PREFILL = list(csv.DictReader((HERE / 'prefill.csv').open()))
STALL = ('w135', '6', 'think6+code5+think7')  # waited 12 s for the Engram SSD


def pooled(window, users, name='', stall=False, prompts=None, full=False):
    """Tokens/s per user and ms per round, over every round at least two users share (full: all of them)."""
    rows = [r for r in ROUNDS if r['window'] == window and int(r['users']) == users and r['group'].startswith(name)
            and (stall or (r['window'], r['pass'], r['group']) != STALL)
            and (prompts is None or r['group'] in prompts) and (not full or r['active'] == r['users'])]
    n, tokens, ms = (sum(float(r[k]) for r in rows) for k in ('rounds', 'generated', 'ms_total'))
    return {'tok_s': round(1000 * tokens / ms, 2), 'ms_round': round(ms / n, 1), 'tok_round': round(tokens / n, 2)}


def prefill(window, workload):
    rows = [r for r in PREFILL if r['window'] == window and r['workload'] == workload]
    new, ms = (sum(int(r[k]) for r in rows) for k in ('new_tokens', 'read_ms'))
    return {'tok_s': round(1000 * new / ms, 1), 'first_token_s': round(median(int(r['first_token_ms']) for r in rows) / 1000, 2),
            'prompts': len(rows)}


def maya_chart(dark, decode, cold):
    ink, muted, grid, maya, accent, blue = (
        ('#f0f4fa', '#adbacb', '#303b4b', '#8799b0', '#6b95ff', '#85aaff') if dark else
        ('#101828', '#526278', '#e1e7ef', '#96a6ba', '#2f6bff', '#2057d4')
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="304" viewBox="0 0 680 304" role="img">',
        '<title>Maya 1.2.17 and Voltaseek on two Tesla V100s, December 2026</title>',
        f'<desc>Single-user decode (code), 20.4–22.7 and {decode:.1f} tokens/s. '
        f'Cold prefill, 171 and {cold:,.0f} tokens/s. Each panel starts at zero.</desc>',
        '<g font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
    ]

    def text(x, y, label, size, color, weight=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{label}</text>')

    def bar(y, value, scale, color):
        out.append(f'<rect x="116" y="{y}" width="{value * scale:.2f}" height="18" rx="4" fill="{color}"/>')

    # The Dec 15 window in docs/HISTORY.md reported a range for solo decode.
    for top, title, step, low, high, rate, label in [
        (0, 'Single-user decode (code)', 25, 20.4, 22.7, decode, f'{decode:.1f}'),
        (160, 'Cold prefill', 600, 171, 171, cold, f'{cold:,.0f}'),
    ]:
        if max(rate, high) > step * 4:
            raise ValueError(f'Increase the axis limit for {title}')
        scale = 106 / step
        text(0, top + 23, title, 21, ink, 650)
        text(678, top + 23, 'tokens/s', 16, muted, anchor='end')
        for i in range(5):
            x = 116 + 106 * i
            out.append(f'<path d="M{x} {top+40}v72" stroke="{grid}"/>')
            text(x, top + 133, f'{i*step:,}', 15, muted, anchor='middle')
        text(0, top + 64, 'Maya', 18, muted, 500)
        text(0, top + 100, 'Voltaseek', 18, ink, 600)
        bar(top + 49, high, scale, maya)
        if low != high:
            x = 116 + low * scale
            out.append(f'<path d="M{x:.2f} {top+48}v20" stroke="{ink}" stroke-width="2"/>')
        bar(top + 85, rate, scale, accent)
        text(678, top + 65, f'{low}–{high}' if low != high else str(low), 19, muted, 500, 'end')
        text(678, top + 102, label, 23, blue, 700, 'end')
    out.extend(['</g>', '</svg>'])
    return '\n'.join(out) + '\n'


def write(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    now = {
        'solo_code': pooled('w135', 1, 'code'), 'solo_reasoning': pooled('w135', 1, 'think'),
        'two': pooled('w135', 2), 'three': pooled('w135', 3),
        'three_with_stall': pooled('w135', 3, stall=True), 'three_all_active': pooled('w135', 3, full=True),
        'prefill_13k': prefill('w135', '13k'), 'prefill_7k': prefill('w135', '7k'), 'prefill_short': prefill('w135', 'short'),
    }
    before = {
        'solo_code': pooled('w123', 1, 'code'), 'solo_reasoning': pooled('w123', 1, 'think'),
        'solo_code_same_prompts': pooled('w123', 1, prompts=('code0', 'code5')),
        'solo_reasoning_same_prompts': pooled('w123', 1, prompts=('think0', 'think5')),
        'two': pooled('w123', 2), 'three': pooled('w123', 3), 'three_all_active': pooled('w123', 3, full=True),
        'prefill_13k': prefill('w123', '13k'),
    }
    write('current.json', {'w135_production': now, 'w123_wave8': before})
    arms = {'before': 'Wave 8 (3a81da3, Dec 25)', 'after': 'Production (d64bc02, Dec 26)', 'lower_is_better': False,
            'kind': '2x V100', 'unit': ' tok/s'}
    write('comparison.json', {'title': 'Decode speed, Dec 25 to Dec 26', 'subtitle': 'Tokens/s per user · separate test windows',
                              'decimals': 1, **arms, 'rows': [
        [label, before[key]['tok_s'], now[key]['tok_s']] for label, key in
        [('Solo code', 'solo_code'), ('Solo reasoning', 'solo_reasoning'), ('Two users, each', 'two'), ('Three users, each', 'three')]]})
    write('prefill.json', {'title': 'Reading a new 13.3K prompt', 'subtitle': 'Prompt tokens/s · separate test windows',
                           'decimals': 0, **arms, 'rows': [['Cold prefill', before['prefill_13k']['tok_s'], now['prefill_13k']['tok_s']]]})
    for theme in ('light', 'dark'):
        (HERE / f'maya-{theme}.svg').write_text(maya_chart(theme == 'dark', now['solo_code']['tok_s'], now['prefill_13k']['tok_s']))
