"""Frozen MMLU-Pro classifiers on external choices. See README for scope."""
import hashlib
import json
import os
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
SIMULATIONS = 10_000


def read(name, spec):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (name + '.pq')
    if not path.exists():
        tmp = path.with_suffix('.part')
        subprocess.run(['curl', '-fsSL', '--retry', '2', '--max-time', '180',
                        spec['url'], '-o', str(tmp)], check=True)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != spec['sha256']:
            raise ValueError(f'{name}: downloaded file failed verification')
        os.replace(tmp, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
        raise ValueError(f'{name}: cache checksum mismatch')
    if spec['url'].endswith('.jsonl'):
        return pd.read_json(path, lines=True)
    return pd.read_parquet(path)


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def keyed(choices, key):
    labels = list(choices['label'])
    assert len(labels) == len(set(labels)) == len(choices['text'])
    return choices['text'], labels.index(key)


def unpack(name, r):
    """Return prompt for duplicate filtering, option strings, and zero-based key."""
    if name.startswith('BB-'):
        s = r.multiple_choice_scores
        if len(s) < 2 or sorted(s) != [0] * (len(s) - 1) + [1]:
            return None
        assert len(s) == len(r.multiple_choice_targets)
        return r.inputs, r.multiple_choice_targets, int(np.argmax(s))
    if name == 'SciQ':
        return r.question, [r.correct_answer, r.distractor1, r.distractor2, r.distractor3], 0
    if name in ('QASC', 'QuaRTz'):
        return r.question, *keyed(r.choices, r.answerKey)
    if name == 'COPA':
        return r.premise + ' ' + r.question, [r.choice1, r.choice2], int(r.label)
    if name == 'SWAG':
        return r.startphrase, [r.ending0, r.ending1, r.ending2, r.ending3], int(r.label)
    if name == 'HellaSwag':
        return r.ctx, r.endings, int(r.label)
    if name == 'WinoGrande':
        return r.sentence, [r.option1, r.option2], int(r.answer) - 1
    if name == 'RACE':
        return r.article + ' ' + r.question, r.options, 'ABCD'.index(r.answer)
    if name == 'Belebele':
        opts = [r.mc_answer1, r.mc_answer2, r.mc_answer3, r.mc_answer4]
        return r.flores_passage + ' ' + r.question, opts, int(r.correct_answer_num) - 1
    if name == 'MedMCQA':
        if r.choice_type != 'single':
            return None
        return r.question, [r.opa, r.opb, r.opc, r.opd], int(r.cop)
    if name == 'MedQA':
        opts = {a['key']: a['value'] for a in r.options}
        assert len(opts) == len(r.options) and opts[r.answer_idx] == r.answer
        return r.question, list(opts.values()), list(opts).index(r.answer_idx)
    if name == 'AQuA':
        assert all(v.strip().startswith(chr(65+i)+')') for i,v in enumerate(r.options))
        return r.question, [v.strip()[2:] for v in r.options], 'ABCDE'.index(r.correct)
    if name == 'TruthfulQA':
        t = r.mc1_targets
        assert sum(t['labels']) == 1
        return r.question, t['choices'], list(t['labels']).index(1)
    raise ValueError(name)


def augment(a):
    centered = a - a.mean(axis=0)
    return np.c_[a, centered, abs(centered), a == a.max(0), a == a.min(0)]


def formatting(s):
    chars = [c for c in s if not c.isspace()]
    n = max(1, len(chars))
    return [sum(c.isdigit() for c in chars)/n, sum(c.isupper() for c in chars)/n,
            sum(not c.isalnum() for c in chars)/n, sum(ord(c)>127 for c in chars)/n,
            s.endswith('.'), s.endswith('?'), s.endswith('!'),
            any(unicodedata.category(c)=='Cf' for c in chars)]


def features(questions):
    lengths, formats = [], []
    for options in questions:
        o = [normalize(s) for s in options]
        lengths.append(augment(np.array([[len(s), len(s.split())] for s in o], float)))
        formats.append(augment(np.array([formatting(s) for s in o], float)))
    l, f = np.vstack(lengths), np.vstack(formats)
    return {'length': l, 'format': f, 'joint': np.c_[l, f]}


def train(d):
    stems = d.question.map(lambda q: normalize(q).casefold())
    unique = d[~stems.duplicated(keep=False)]
    assert len(unique) == 11284
    sizes = unique.options.str.len().to_numpy()
    gold = unique.answer_index.to_numpy(dtype=int)
    assert ((gold >= 0) & (gold < sizes)).all()
    y = np.zeros(sizes.sum(), dtype=bool)
    y[np.r_[0, sizes.cumsum()[:-1]] + gold] = True
    models = {}
    for k, x in features(unique.options).items():
        clf = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                             early_stopping=False, random_state=42)
        models[k] = clf.fit(x, y)
    return models, set(stems)


def evaluate(values, n, keys):
    starts = np.r_[0, n.cumsum()[:-1]]
    winners = values == np.repeat(np.maximum.reduceat(values, starts), n)
    ties = np.add.reduceat(winners, starts)
    return winners[starts + keys]/ties, ties


def null_band(n, ties, seed):
    # With t tied winners among k options, a random key earns 1/t with probability t/k.
    rng = np.random.default_rng(seed)
    sims = np.zeros(SIMULATIONS)
    for (k, t), count in sorted(Counter(zip(n, ties)).items()):
        sims += rng.binomial(count, t/k, SIMULATIONS)/t
    return np.quantile(sims / len(n), [.025, .975])


def score(name, rows, models):
    options = [r[1] for r in rows]
    keys = np.array([r[2] for r in rows])
    n = np.array(list(map(len, options)))
    x = features(options)
    methods = {'longest': x['length'][:, 0], 'shortest': -x['length'][:, 0]}
    for key, model in models.items():
        methods[key] = model.predict_proba(x[key])[:, 1]
    result = dict(dataset=name, n=len(rows), chance=np.mean(1/n))
    bands = []
    for k, values in methods.items():
        credits, ties = evaluate(values, n, keys)
        result[k] = credits.mean()
        seed = int.from_bytes(hashlib.sha256((name+'/'+k).encode()).digest()[:8], 'big')
        lo, hi = null_band(n, ties, seed)
        bands.append(dict(dataset=name, method=k, observed=credits.mean(), null_lo=lo,
                          null_hi=hi, tied_items=int((ties > 1).sum())))
    return result, bands


def prepare(specs, blocked):
    groups, exclusions, prompts = {}, {}, Counter()
    for name, spec in specs.items():
        if name == 'MMLU':
            continue
        data = read(name, spec)
        c = Counter(raw=len(data))
        group = []
        for record in data.itertuples():
            row = unpack(name, record)
            if row is None:
                c['not_single'] += 1
                continue
            q, o, g = row
            assert 0 <= g < len(o)
            if not 2 <= len(o) <= 10:
                c['arity'] += 1
                continue
            if not all(isinstance(v, str) and normalize(v) for v in o):
                c['empty'] += 1
                continue
            if len(set(map(normalize, o))) != len(o):
                c['duplicate_options'] += 1
                continue
            stem = normalize(q).casefold()
            if not stem or stem in blocked:
                c['blocked'] += 1
                continue
            prompts[stem] += 1
            group.append((stem, o, g))
        groups[name], exclusions[name] = group, c
    for name, group in groups.items():
        retained = [r for r in group if prompts[r[0]] == 1]
        exclusions[name].update(duplicate_prompts=len(group)-len(retained), retained=len(retained))
        groups[name] = retained
    return groups, pd.DataFrame(exclusions).T.fillna(0).astype(int).rename_axis('dataset')


def main():
    specs = json.loads((ROOT/'sources.json').read_text())
    models, stems = train(read('MMLU', specs['MMLU']))
    groups, counts = prepare(specs, stems)
    counts.to_csv(ROOT/'counts.csv')
    scores, bands = [], []
    for name, rows in groups.items():
        if len(rows) >= 50:
            result, controls = score(name, rows, models)
            scores.append(result)
            bands.extend(controls)
    for file, data in [('scores', scores), ('controls', bands)]:
        pd.DataFrame(data).to_csv(ROOT/(file+'.csv'), index=False, float_format='%.9f')
    print(len(scores), 'configurations,', sum(r['n'] for r in scores), 'items')


if __name__ == '__main__':
    main()
