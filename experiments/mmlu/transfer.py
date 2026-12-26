import re, unicodedata as ud
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn import __version__ as skversion
D=pd.read_parquet('test.parquet')
assert len(D)==12032
D['stem']=D.question.map(lambda s:' '.join(ud.normalize('NFC',s).casefold().split()))
D=D[~D.stem.duplicated(keep=False)].reset_index(drop=True)
D['family']=D.src.str.split('-').str[0].str.lower()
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
rng=np.random.default_rng(42); ys=np.zeros_like(y);ys[off[:-1]+np.array([rng.integers(n) for n in N])]=True
perms=[rng.permutation(n) for n in N]
perm=np.concatenate([off[k]+p for k,p in enumerate(perms)])
newgold=off[:-1]+np.array([np.where(p==g)[0][0] for p,g in zip(perms,G)])
def score(p,gold=gold):
 maxima=np.maximum.reduceat(p,off[:-1]);winner=p==np.repeat(maxima,N);ties=np.add.reduceat(winner,off[:-1]);return winner[gold]/ties
base=score(L[:,0]); result=[]
print('versions',pd.__version__,np.__version__,skversion,'retained',len(D),'excluded',12032-len(D),flush=True)
for fam in sorted(D.family.unique()):
 held=D.family.eq(fam).to_numpy();train=~np.repeat(held,N)
 scores={'chance':1/N,'longest':base}
 for name,x,target in [('length',L,y),('format',F,y),('joint',B,y),('shuffled_gold',F,ys)]:
  m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=42).fit(x[train],target[train]);p=m.predict_proba(x)[:,1];s=score(p);p2=m.predict_proba(x[perm])[:,1];assert np.allclose(s,score(p2,newgold));scores[name]=s
 row={'family':fam,'n':int(held.sum()),**{k:float(v[held].mean()) for k,v in scores.items()}};result.append(row);print(row,flush=True)
 print('credits', {k:float(v[held].sum()) for k,v in scores.items()},flush=True)
R=pd.DataFrame(result);R['format_vs_length']=R.format-R.length;R['joint_vs_length']=R.joint-R.length; print(R.to_string(index=False));print('MACRO',R.select_dtypes('number').drop(columns='n').mean().to_dict());R.to_csv('transfer-results.csv',index=False)
