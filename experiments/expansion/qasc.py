"""Exploratory follow-up. The median hypothesis came from validation extremes."""
import json
import numpy as np
import pandas as pd
from audit import ROOT, normalize, read, keyed


def analyze():
    specs = json.loads((ROOT/'sources.json').read_text())
    specs.update(json.loads((ROOT/'followup.json').read_text()))
    rows = []
    for split in ('QASC', 'QASCtrain'):
        for r in read(split, specs[split]).itertuples():
            choices, gold = keyed(r.choices, r.answerKey)
            choices = [normalize(s) for s in choices]
            assert len(choices) == 8
            if not all(choices) or len(set(choices)) != 8:
                continue
            lengths = np.array(list(map(len, choices)))
            row = dict(split=split, stem=normalize(r.question).casefold())
            for name, value in [('shortest', lengths), ('longest', -lengths),
                                ('median', abs(lengths-np.median(lengths)))]:
                winners = value == value.min()
                row[name] = winners[gold]/winners.sum()
            rows.append(row)
    frame = pd.DataFrame(rows)
    unique = frame[~frame.stem.duplicated(keep=False)]
    rng = np.random.default_rng(971)
    result = []
    for name, group in [*unique.groupby('split'), *((n+'-all',t) for n,t in frame.groupby('split'))]:
        v = group['median'].to_numpy()
        samples = np.concatenate([rng.choice(v,(100,len(v))).mean(1) for _ in range(100)])
        lo,hi = np.quantile(samples,[.025,.975])
        result.append(dict(split=name, n=len(group), chance=1/8, shortest=group.shortest.mean(),
                           longest=group.longest.mean(), nearest_median=v.mean(), lo=lo, hi=hi))
    return pd.DataFrame(result)


if __name__ == '__main__':
    result = analyze()
    result.to_csv(ROOT/'qasc.csv',index=False,float_format='%.9f')
    print(result.to_string(index=False))
