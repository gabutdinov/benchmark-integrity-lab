import json,subprocess,pathlib,concurrent.futures
def fetch(pair):
 k,url=pair
 if not pathlib.Path(k+'.pq').exists():
  subprocess.run(['curl','-fsSL','--retry','2',url,'-o',k+'.pq'],check=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 list(pool.map(fetch,json.load(open('urls.json')).items()))
