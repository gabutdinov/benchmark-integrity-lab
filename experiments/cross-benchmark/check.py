import pandas as pd,numpy as np,json,subprocess,pathlib,unicodedata as ud
def norm(s):return ' '.join(ud.normalize('NFC',s).split())
frames=[]
for split in ['test','validation','train']:
 path=('OpenBook' if split=='test' else split)+'.pq'
 url=json.load(open('urls.json'))['OpenBook'].replace('/test-',f'/{split}-')
 if not pathlib.Path(path).exists():subprocess.run(['curl','-fsSL','--retry','2',url,'-o',path],check=True)
 d=pd.read_parquet(path);d['split']=split;frames.append(d)
d=pd.concat(frames,ignore_index=True)
d=d[~d.question_stem.map(lambda q:norm(q).casefold()).duplicated(keep=False)]
rng=np.random.default_rng(2)
rows=[]
for name,t in d.groupby('split'):
 vals=[]
 for c,a in zip(t.choices,t.answerKey):
  l=np.array([len(norm(x)) for x in c['text']])
  assert len(l)==4
  w=l==max(l)
  vals.append(w[list(c['label']).index(a)]/w.sum())
 b=np.concatenate([rng.choice(vals,(100,len(vals))).mean(1) for _ in range(100)])
 rows.append([name,len(vals),np.mean(vals),*np.quantile(b,[.025,.975])])
r=pd.DataFrame(rows,columns=['split','n','longest','lo','hi']);print(r);r.to_csv('openbook.csv',index=False)
