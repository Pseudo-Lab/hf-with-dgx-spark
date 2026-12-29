"""Recompute paired prefill results from the published records. Python 3.10+."""
import json
import math
import re
from pathlib import Path
from statistics import median

def check(condition, reason):
    if not condition:
        raise ValueError(reason)

def audit(directory):
    rows = [json.loads(line) for line in (directory/'results.jsonl').read_text().splitlines()]
    summary = json.loads((directory/'summary.json').read_text())
    lengths = (512, 2048, 8192)
    modes = ('fla', 'atlas', 'atlas', 'fla')
    revisions = {'atlas': '7f064fcd95d78738918f1f52894699e6566249c3',
                 'fla': '14c59d36abbf3a0762d10ea79f0d796bbfc436e2'}
    check(len(rows) == 12 and len(summary) == 3, 'incomplete experiment')
    for i, r in enumerate(rows):
        n, order = lengths[i % 3], i // 3
        check(r['model'] == 'Qwen/Qwen3.6-27B' and r['revision'] == '1cda14dd71a3f47115850eb790f416f165da1cb5','model')
        check(r['gpu'] == 'NVIDIA GB10' and r['versions'] == rows[0]['versions'], 'environment')
        check((r['run_order'],r['mode'],r['input_tokens']) == (order+1,modes[order],n),'protocol')
        check(r['kernel_revision'] == revisions[r['mode']] and r['calls'] == 48, 'dispatch')
        check(r['seed']==1+n and re.fullmatch('[0-9a-f]{64}',r['input_hash']), 'seed or digest')
        check(len(r['times_ms'])==5 and all(math.isfinite(x) and x>0 for x in r['times_ms']),'timings')
        c = r['cache_check']
        check(c == rows[order*3]['cache_check'] and (c['layers'],c['decode_steps'],c['seq_len'])==(48,8,520),'cache')
    for n, s in zip(lengths,summary):
        subset = [r for r in rows if r['input_tokens']==n]
        check(s['input_tokens']==n and len({r['input_hash'] for r in subset})==1,'input mismatch')
        f,a,b,h = [median(r['times_ms']) for r in subset]
        expected = [(a+b)/2,(f+h)/2,100*(1-(f+h)/(a+b)),100*(1-f/a),100*(1-h/b)]
        observed = [s['atlas_ms'],s['fla_ms'],s['reduction_pct'],*s['pairs']]
        check(len(s['checks'])==2 and all(math.isclose(x,y,rel_tol=1e-10) for x,y in zip(observed,expected,strict=True)), 'summary')
        print(n, 'Atlas %.3f ms, FLA %.3f ms, reduction %.2f%%, pairs %.2f%% / %.2f%%' % tuple(expected))
    for label, records in [('prefill',[c for s in summary for c in s['checks']]),('cache',[r['cache_check'] for r in rows[::3]])]:
        check(all(type(x['top1_same']) is bool and x['max_abs']>=0 and math.isfinite(x['kl']) for x in records),'checks')
        print(label, 'top1 agreement', sum(x['top1_same'] for x in records), '/', len(records))
    return rows,summary

if __name__ == '__main__':
    audit(Path(__file__).resolve().parent)
