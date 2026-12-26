"""Run with Python, numpy, scipy, pandas, pyarrow, scikit-learn. Optional argument: local Parquet."""
import sys, re, unicodedata, hashlib
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import norm
url='https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet'
d=pd.read_parquet(sys.argv[1] if len(sys.argv)>1 else url)
assert len(d)==12032 and all(ord(a)-65==j and 0<=j<len(o) for a,j,o in zip(d.answer,d.answer_index,d.options))
n=d.options.str.len().to_numpy()
p=1/n
print('random',p.mean(),'positions',pd.crosstab(n,d.answer))
# Assign identical question stems to the same fold. No question text used for prediction.
test=np.array([int(hashlib.sha256(' '.join(q.lower().split()).encode()).hexdigest(),16)%3==0 for q in d.question])
X=[]; y=[]; checks=[]
for o,j in zip(d.options,d.answer_index):
 f=np.array([[len(s),len(s.split()),sum(c.isdigit() for c in s),sum(c.isupper() for c in s),sum(not c.isalnum() and not c.isspace() for c in s),sum(ord(c)>127 for c in s),s.endswith('.'),s!=s.lstrip(),s!=s.rstrip(),bool(re.search(r'\s\s',s)),any(unicodedata.category(c)=='Cf' for c in s)] for s in o],float)
 r=f-f.mean(0)
 X.extend(np.c_[f,r,abs(r),f==f.max(0),f==f.min(0)])
 y.extend(np.arange(len(o))==j)
 checks.append([*f[:,7:].sum(0),len(set(o))<len(o),list(o).count(o[j])>1])
print('leading trailing repeated_whitespace format duplicate gold_duplicate',np.sum(checks,0))
X=np.array(X); y=np.array(y); m=np.repeat(test,n)
model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=42).fit(X[~m],y[~m])
pred=model.predict_proba(X)[:,1]
def score(v):
 # Uniform tie breaking, evaluated in expectation
 a=np.maximum.reduceat(v,np.r_[0,n.cumsum()[:-1]])
 w=(v==np.repeat(a,n))
 t=np.add.reduceat(w.astype(int),np.r_[0,n.cumsum()[:-1]])
 return w[y]/t,1/t/n-p**2
for name,v in [('long',X[:,0]),('short',-X[:,0]),('closest_mean',-X[:,22]),('format',pred)]:
 s,var=score(v)
 for k,b in [('train',~test),('holdout',test),('ten',test&(n==10))]:
  z=(s[b]-p[b]).sum()/np.sqrt(var[b].sum())
  print(name,k,b.sum(),s[b].mean(),p[b].mean(),z, norm.sf(z))
 if name=='format':
  print(pd.DataFrame({'category':d.category,'score':s,'chance':p})[test].groupby('category').agg({'score':['size','mean'],'chance':'mean'}))
for name,v in [('longest',X[:,0]),('format',pred)]:
 s,_=score(v)
 print(name,'holdout lift 95% question bootstrap',np.percentile(np.random.default_rng(17).choice((s-p)[test],(2000,test.sum())).mean(1),[2.5,97.5]))
 if name=='longest':print('full longest',s.mean())
for col in [8,9]:
 b=np.add.reduceat(X[:,col],np.r_[0,n.cumsum()[:-1]])==1
 print('one marked',col,b.sum(),X[y,col][b].sum(),p[b].sum())
clean=np.array([all(s==s.strip() and not re.search(r'\s\s',s) for s in o) for o in d.options])
b=test&clean
print('clean holdout',b.sum(),s[b].mean(),p[b].mean())
marks=np.add.reduceat(X[:,8],np.r_[0,n.cumsum()[:-1]])
print('trailing counts',pd.crosstab(marks,X[y,8]))
one=marks==1
print('unique by source',pd.crosstab(d.src.str.startswith('scibench')[one],X[y,8][one]))
print('fallback random',np.where(one,X[y,8],p).mean())
excluded=d.src.str.lower().isin(['stemez-biology','stemez-psychology']).to_numpy()
print('excluded STEM count',excluded.sum())
b=test&clean&~excluded&~d.src.str.startswith('scibench').to_numpy()
long=score(X[:,0])[0]
print('restricted n, chance, longest, format',b.sum(),p[b].mean(),long[b].mean(),s[b].mean())
print('restricted paired lift CI',np.percentile(np.random.default_rng(17).choice((s-long)[b],(2000,b.sum())).mean(1),[2.5,97.5]))
print('Unique trailing question IDs:',*d.question_id[one])
