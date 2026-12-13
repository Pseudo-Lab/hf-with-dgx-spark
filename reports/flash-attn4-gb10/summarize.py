"""Rebuild the Markdown result tables with Python 3.9+ and the standard library."""
import csv
from collections import Counter, defaultdict
from math import exp, log, sqrt
from pathlib import Path
from statistics import mean, median, stdev

MODES = ('eager', 'default', 'reduce-overhead', 'max-autotune')
TILES = ('64x32', '64x64', '64x128', '128x32', '128x64', '128x128')


def read(name):
    with Path(__file__).with_name(name).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def group(row):
    d = int(row['D'])
    if d != int(row['Dv']):
        return 'asymmetric'
    if d > 192:
        return 'capacity'
    if row['mask'] == 'causal':
        if 72 <= d <= 128:
            return 'causal 72-128'
        if 144 <= d <= 192:
            return 'causal 144-192'
    elif d >= 152:
        return 'dense 152-192'
    elif (d <= 64 and row['B'] == '1' and row['Hq'] == row['Hkv']
          and int(row['Q']) <= 64 and 512 <= int(row['KV']) <= 4096):
        return 'short Q'
    return 'other'


def ratio_text(values, best=False):
    if not values:
        return 'n/a'
    wins = values.count(1) if best else sum(x < 1 for x in values)
    return f'{wins}/{len(values)} · {median(values):.3f} · {max(values):.3f}'


def display_group(value):
    return {'short Q': '짧은 Q', 'capacity': '용량 한도',
            'short-q': '짧은 Q', 'short-q-control': '짧은 Q 경계 대조',
            'd136-causal': 'D136 causal', 'dense-152-192': 'D152–192 dense'}.get(
                value, value.replace('adjacent-causal', '인접 causal D').replace(
                    'adjacent-dense', '인접 dense D'))


def sweep():
    cases = defaultdict(dict)
    counts = Counter()
    for r in read('sweep.csv'):
        key = (r['split'], group(r), r['mode'], r['id'])
        arm = r['method']
        assert arm not in cases[key]
        cases[key][arm] = float(r['mean_us']) if r['status'] == 'ok' else None
        if arm in TILES:
            counts[r['status']] += 1
    assert len(cases) == 630 * 4 and all(set(x) == set(TILES) | {'hf', 'dao'} for x in cases.values())
    print('# GB10 순전파 측정 결과\n')
    print('전체 입력과 실행 모드에서 고정 타일을 시험한 결과입니다.\n')
    print(' · '.join(f'{n:,} {dict(capacity="한도 초과", compile="컴파일 실패", cuda="CUDA 오류", ok="성공")[state]}' for state, n in sorted(counts.items())))
    print('\n## 6개 타일 비교\n')
    print('각 비교 항목은 후보가 앞선 입력 수/비교 가능한 입력 수 · 비율의 중앙값 · 최대 비율 순서입니다. '
          '비율은 각 입력의 후보 평균 시간을 기준 평균 시간으로 나눈 값입니다. '
          '낮을수록 빠르며 양쪽이 성공한 입력만 집계합니다. 최속 횟수는 아래 타일 순서를 따릅니다.\n')
    print('후보 타일은 짧은 Q에서 64×128이며 나머지 그룹에서는 64×64입니다. '
          '고정 기준은 같은 HF 커널에서 HF 기본 타일을 강제한 결과입니다. '
          'HF와 Dao는 각 공개 구현입니다. 최속 대비 열의 횟수는 후보가 실행에 성공한 고정 타일 중 가장 빠른 값과 같은 경우를 셉니다.\n')
    print('최속 횟수의 타일 순서는 ' + ', '.join(TILES) + '입니다. 마지막 열은 고정 기준 대비 후보 비율이 가장 높은 입력 ID입니다.\n')
    print('| 구분 | 입력 그룹 | 실행 모드 | 입력 수 | 타일별 최속 횟수 | 고정 기준 대비 | HF 대비 | Dao 대비 | 최속 대비 | 최악 입력 ID |')
    print('|---|---|---|---:|---|---|---|---|---|---|')
    for split in ('discovery', 'holdout'):
        for g in ('short Q', 'causal 72-128', 'causal 144-192', 'dense 152-192', 'capacity'):
            cand, ref = ('64x128', '128x128') if g == 'short Q' else ('64x64', '128x64')
            for mode in MODES:
                inputs = {k[3]:v for k,v in cases.items() if k[:3] == (split,g,mode)}
                if not inputs:
                    continue
                wins = Counter()
                ratios = defaultdict(dict)
                for ident, times in inputs.items():
                    valid = {t:times[t] for t in TILES if times[t]}
                    if valid:
                        wins[min(valid, key=valid.get)] += 1
                    if times[cand]:
                        for arm in (ref, 'hf', 'dao', 'best'):
                            value = min(valid.values()) if arm == 'best' else times[arm]
                            if value:
                                ratios[arm][ident] = times[cand] / value
                ranks = ' / '.join(str(wins[t]) for t in TILES)
                cells = ' | '.join(ratio_text(list(ratios[t].values()), t == 'best') for t in (ref, 'hf', 'dao', 'best'))
                worst = max(ratios[ref], key=ratios[ref].get, default='n/a')
                print(f'| {"탐색" if split == "discovery" else "검증"} | {display_group(g)} | {mode} | {len(inputs)} | {ranks} | {cells} | {worst} |')


    print('\n## KV 타일 폭 비교\n')
    print('이 탐색 비교는 최초 실험의 탐색 입력과 검증 입력을 함께 집계합니다. '
          '후속 검증은 포함하지 않습니다. 비율은 64×32의 시간을 분자로 사용합니다.\n')
    print('| 입력 그룹 | 실행 모드 | 64×64 대비 | 128×64 대비 |')
    print('|---|---|---|---|')
    for g in ('causal 72-128', 'causal 144-192', 'dense 152-192', 'capacity'):
        for mode in MODES:
            pairs = [t for k,t in cases.items() if k[1:3] == (g,mode) and t['64x32']]
            cells = [ratio_text([t['64x32']/t[ref] for t in pairs if t[ref]]) for ref in ('64x64','128x64')]
            print(f'| {display_group(g)} | {mode} | {cells[0]} | {cells[1]} |')


def followup():
    cases = defaultdict(lambda: defaultdict(dict))
    for r in read('followup.csv'):
        family = r['family']
        if family.startswith('adjacent'):
            family += ' ' + r['D']
        seeds = cases[family,r['mode'],r['id']][r['method']]
        assert r['seed'] not in seeds
        seeds[r['seed']] = mean(float(r[f'us{i}']) for i in range(1,6)) if r['status']=='ok' else None
    assert len(cases) == 44 * 4
    print('\n## 후속 검증\n')
    print('각 입력은 짝지은 seed별 평균 5개를 사용합니다. 신뢰구간 횟수는 '
          '로그 비율의 양측 95% Student t 신뢰구간 상한이 1 미만인 입력 수입니다. 마지막 열은 평균 비율이 가장 높은 고정 타일 비교 입력과 짝지은 신뢰구간입니다.\n')
    print('| 입력 그룹 | 실행 모드 | 입력 수 | 고정 기준 대비 | HF 대비 | Dao 대비 | 고정 기준 대비 신뢰구간 상한 < 1 | 최악 입력 ID와 신뢰구간 |')
    print('|---|---|---:|---|---|---|---:|---|')
    for g in sorted({k[0] for k in cases}):
        cand, ref = ('64x128', '128x128') if g.startswith('short-q') else ('64x64', '128x64')
        for mode in MODES:
            inputs = {k[2]:v for k,v in cases.items() if k[:2] == (g,mode)}
            ratios = defaultdict(dict)
            intervals = {}
            for ident, methods in inputs.items():
                a = methods[cand]
                for arm in (ref, 'hf', 'dao'):
                    b = methods[arm]
                    assert len(a) == 5 and a.keys() == b.keys()
                    if not all(a.values()) or not all(b.values()):
                        continue
                    ratios[arm][ident] = mean(a.values()) / mean(b.values())
                    if arm == ref:
                        logs = [log(a[k]/b[k]) for k in a]
                        half = 2.776445 * stdev(logs) / sqrt(5)
                        intervals[ident] = (exp(mean(logs)-half), exp(mean(logs)+half))
            cells = ' | '.join(ratio_text(list(ratios[t].values())) for t in (ref, 'hf', 'dao'))
            worst = max(ratios[ref], key=ratios[ref].get)
            lo, hi = intervals[worst]
            n = sum(high < 1 for low,high in intervals.values())
            print(f'| {display_group(g)} | {mode} | {len(inputs)} | {cells} | {n}/{len(intervals)} | {worst} [{lo:.3f}, {hi:.3f}] |')


if __name__ == '__main__':
    sweep()
    followup()
