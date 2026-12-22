from pathlib import Path
import sys,json,csv
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import normalize
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from research_experiments import METHODS,corr,fit_pc,remove
from test5 import clean_tokens,load_vectors
OUT=ROOT/'research/results'
p=pd.read_csv(OUT/'sts_test_predictions.csv')
parents={}
def find(a):
    parents.setdefault(a,a)
    if parents[a]!=a:parents[a]=find(parents[a])
    return parents[a]
def union(a,b):
    x,y=find(a),find(b)
    if x!=y:parents[x]=y
for row in p.itertuples():union(row.sentence1,row.sentence2)
groups={}
for i,row in enumerate(p.itertuples()):groups.setdefault(find(row.sentence1),[]).append(i)
g=[np.array(v) for v in groups.values()]
gold=p.score.to_numpy();names=METHODS+['Dev-selected'];pred=p[names].to_numpy()
rng=np.random.default_rng(20261019+98);B=3000;boot=np.empty((B,len(names),2))
for b in range(B):
    ix=np.concatenate([g[j] for j in rng.integers(len(g),size=len(g))]);y=gold[ix];yr=rankdata(y)
    for j in range(len(names)):
        x=pred[ix,j];boot[b,j,0]=np.corrcoef(y,x)[0,1];boot[b,j,1]=np.corrcoef(yr,rankdata(x))[0,1]
metrics=[]
for j,name in enumerate(names):
    z={'method':name,**corr(gold,pred[:,j])}
    for k,m in enumerate(['pearson','spearman']):z[m+'_lo'],z[m+'_hi']=np.quantile(boot[:,j,k],[.025,.975])
    metrics.append(z)
pd.DataFrame(metrics).to_csv(OUT/'sts_cluster_metrics.csv',index=False)
delta=[]
for a,b in [('Full SIF','Average'),('Full SIF','Average+PC'),('Full SIF','SIF Weighted'),('Average+PC','Average'),('SIF Weighted','Average')]:
    i,j=names.index(a),names.index(b)
    for k,m in enumerate(['pearson','spearman']):
        lo,hi=np.quantile(boot[:,i,k]-boot[:,j,k],[.025,.975]);delta.append({'comparison':a+' minus '+b,'metric':m,'estimate':corr(gold,pred[:,i])[m]-corr(gold,pred[:,j])[m],'lo':lo,'hi':hi})
interaction={}
for k,m in enumerate(['pearson','spearman']):
    values=boot[:,3,k]-boot[:,2,k]-boot[:,1,k]+boot[:,0,k]
    interaction[m]={'estimate':corr(gold,pred[:,3])[m]-corr(gold,pred[:,2])[m]-corr(gold,pred[:,1])[m]+corr(gold,pred[:,0])[m],'ci95':np.quantile(values,[.025,.975]).tolist()}
pd.DataFrame(delta).to_csv(OUT/'paired_cluster_differences.csv',index=False)
with (ROOT/'research/stsbenchmark.tsv').open(encoding='utf-8',newline='') as f:allrows=list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
train=set(s for row in allrows if row['split']=='train' for s in [row['sentence1'],row['sentence2']])
unseen=np.array([a not in train and b not in train for a,b in zip(p.sentence1,p.sentence2)])
rows=[]
for name in METHODS:rows.append({'method':name,'n':int(sum(unseen)),**corr(gold[unseen],p[name].to_numpy()[unseen])})
pd.DataFrame(rows).to_csv(OUT/'unseen_sentence_subset.csv',index=False)
summary={'bootstrap_unit':'connected component of test sentence-pair graph; paired resampling across methods','components':len(g),'largest_component_pairs':max(map(len,g)),'replicates':B,'interaction':interaction,'strict_unseen_test_pairs':int(sum(unseen))}
(OUT/'cluster_bootstrap_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(pd.DataFrame(metrics).to_string(index=False));print(pd.DataFrame(delta).to_string(index=False));print(json.dumps(summary,indent=2));print(pd.DataFrame(rows).to_string(index=False))
