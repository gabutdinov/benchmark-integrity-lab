import re, unicodedata as ud
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn import __version__ as skversion
import json
frames=[]
for name in json.load(open('urls.json')):
 d=pd.read_parquet(name+'.pq').rename(columns={'question_stem':'question'})
 if name!='MMLU':
  d['options']=d.choices.map(lambda x:x['text'])
  d['answer_index']=[list(x['label']).index(a) for x,a in zip(d.choices,d.answerKey)]
  assert all(len(x['label'])==len(set(x['label']))==len(x['text']) for x in d.choices)
 d['dataset']=name
 d['row']=np.arange(len(d))
 frames.append(d[['dataset','row','question','options','answer_index']])
D=pd.concat(frames,ignore_index=True)
D['stem']=D.question.map(lambda s:' '.join(ud.normalize('NFC',s).casefold().split()))
D=D[~D.stem.duplicated(keep=False)].reset_index(drop=True)
N=D.options.str.len().to_numpy(); off=np.r_[0,N.cumsum()]; G=D.answer_index.to_numpy(dtype=int); gold=off[:-1]+G
assert all((0<=G)&(G<N))
L=[];F=[]
def aug(f):
 r=f-f.mean(0);return np.c_[f,r,abs(r),f==f.max(0),f==f.min(0)]
for opts in D.options:
 o=[' '.join(ud.normalize('NFC',s).split()) for s in opts]
 l=np.array([[len(s),len(s.split())] for s in o],float)
 fs=[]
 for s in o:
  chars=[c for c in s if not c.isspace()];m=max(1,len(chars));
  fs.append([sum(c.isdigit() for c in chars)/m,sum(c.isupper() for c in chars)/m,sum(not c.isalnum() for c in chars)/m,sum(ord(c)>127 for c in chars)/m,s.endswith('.'),s.endswith('?'),s.endswith('!'),any(ud.category(c)=='Cf' for c in chars)])
 L.extend(aug(l));F.extend(aug(np.array(fs,float)))
L=np.array(L); F=np.array(F); B=np.c_[L,F]; y=np.zeros(off[-1],bool); y[gold]=True
def score(p,gold=gold):
 maxima=np.maximum.reduceat(p,off[:-1]);winner=p==np.repeat(maxima,N);ties=np.add.reduceat(winner,off[:-1]);return winner[gold]/ties
train=np.repeat(D.dataset.eq('MMLU').to_numpy(),N)
assert D.dataset.eq('MMLU').sum()==11284
print(D.dataset.value_counts(),flush=True)
out=D[['dataset','row']].copy()
out['chance']=1/N
out['longest']=score(L[:,0])
for name,x in [('length',L),('format',F),('joint',B)]:
 m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=42).fit(x[train],y[train])
 out[name]=score(m.predict_proba(x)[:,1])
out=out[out.dataset!='MMLU']
out.to_csv('credits.csv',index=False)
rng=np.random.default_rng(27)
def summary(t):
 v=t.drop(columns=['row','dataset']).mean().to_dict()
 for col in ['length','chance','longest']:
  a=(t.joint-t[col]).to_numpy()
  z=np.concatenate([rng.choice(a,(100,len(a))).mean(axis=1) for _ in range(100)])
  v[col+'_delta']=a.mean()
  v[col+'_lo'],v[col+'_hi']=np.quantile(z,[.025,.975])
 return {'n':len(t),**v}
r=pd.DataFrame({k:summary(t) for k,t in [*out.groupby('dataset'),('pooled',out)]}).T
r.to_csv('results.csv')
print(r.round(4).to_string())
