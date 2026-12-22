"""Additional, leakage-controlled experiments for the paper-style report.

python research_experiments.py
All primary experiments use fixed GloVe-6B-50d and author enwiki frequencies.
STS train sentences fit projection; dev selects configuration; test is evaluation.
"""
from pathlib import Path
import csv,json,collections,hashlib,platform,sys,time
import numpy as np,pandas as pd
from scipy.stats import pearsonr,spearmanr,rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.metrics import accuracy_score,f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from test5 import clean_tokens,load_vectors,sha

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'research/results';OUT.mkdir(parents=True,exist_ok=True)
SEED=20261019
GRID_A=[1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2]
GRID_K=[0,1,2,3]
N_BOOT=3000
METHODS=['Average','Average+PC','SIF Weighted','Full SIF']
COLORS=['#8a98a4','#5a7591','#c28b47','#167e85']
def dump(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def read_sts():
    with (ROOT/'research/stsbenchmark.tsv').open(encoding='utf-8',newline='') as f:
        df=pd.DataFrame(list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)))
    df['score']=df.score.astype(float)
    assert df.split.value_counts().to_dict()=={'train':5749,'dev':1500,'test':1379}
    assert df.score.between(0,5).all()
    return df
def fit_pc(x,k=1):
    return TruncatedSVD(n_components=k,n_iter=7,random_state=0).fit(x).components_ if k else np.empty((0,x.shape[1]))
def remove(x,pc):return x-(x@pc.T)@pc if len(pc) else x.copy()
def similarities(x,ia,ib):
    z=normalize(x);return np.einsum('ij,ij->i',z[ia],z[ib])
def corr(y,p):return {'pearson':float(pearsonr(y,p).statistic),'spearman':float(spearmanr(y,p).statistic)}
def bootstrap(gold,predictions):
    # Re-rank within every resample: resampling full-sample ranks is not exact.
    rng=np.random.default_rng(SEED+41);n=len(gold);names=list(predictions)
    b=np.empty((N_BOOT,len(names),2))
    for t in range(N_BOOT):
        ix=rng.integers(n,size=n);y=gold[ix];yr=rankdata(y)
        for j,name in enumerate(names):
            x=predictions[name][ix];b[t,j,0]=np.corrcoef(y,x)[0,1];b[t,j,1]=np.corrcoef(yr,rankdata(x))[0,1]
    cis={}
    for j,name in enumerate(names):
        cis[name]={metric:np.quantile(b[:,j,q],[.025,.975]).tolist() for q,metric in enumerate(['pearson','spearman'])}
    deltas={}
    for left,right in [('Full SIF','Average'),('Full SIF','SIF Weighted'),('Full SIF','Average+PC'),('SIF Weighted','Average'),('Average+PC','Average')]:
        i,j=names.index(left),names.index(right)
        deltas[left+' minus '+right]={metric:{'estimate':corr(gold,predictions[left])[metric]-corr(gold,predictions[right])[metric],'ci95':np.quantile(b[:,i,q]-b[:,j,q],[.025,.975]).tolist()} for q,metric in enumerate(['pearson','spearman'])}
    return cis,deltas
def main():
    begin=time.perf_counter();sts=read_sts();yelp=pd.read_csv(ROOT/'data/yelp_5000.csv')
    # Deduplicate train sentences only for fitting the projection, preserving
    # official row pairs for evaluation and their sample frequency.
    train_text=list(dict.fromkeys(sts.loc[sts.split=='train','sentence1'].tolist()+sts.loc[sts.split=='train','sentence2'].tolist()))
    all_text=list(dict.fromkeys(sts.sentence1.tolist()+sts.sentence2.tolist()))
    tok=[clean_tokens(t) for t in all_text];ytok=[clean_tokens(t) for t in yelp.text]
    vocab=set(w for ss in tok+ytok for w in ss)
    words,we,_=load_vectors(ROOT/'resources/glove.6B.50d.txt',vocab)
    index={s:i for i,s in enumerate(all_text)};train_ix=np.array([index[s] for s in train_text])
    seq=[[words[w] for w in t if w in words] for t in tok]
    yseq=[[words[w] for w in t if w in words] for t in ytok]
    assert min(map(len,seq+yseq))>0
    freq={}
    for line in (ROOT/'SIF_mini_demo/auxiliary_data/enwiki_vocab_min200.txt').read_text(encoding='utf-8').splitlines():
        p=line.split()
        if len(p)==2:freq[p[0]]=float(p[1])
    total=sum(freq.values());freq={w:v/total for w,v in freq.items()}
    def embed(sequences,a=None,p=freq,normalizer='count'):
        wt=np.array([1. if a is None else a/(a+p[w]) if w in p else 1. for w in words],dtype=np.float32).astype(np.float64)
        return np.array([(we[s]*wt[s,None]).sum(axis=0)/(len(s) if normalizer=='count' else wt[s].sum()) for s in sequences])
    avg=embed(seq);weighted=embed(seq,1e-3)
    avgpc=fit_pc(avg[train_ix]);wpc=fit_pc(weighted[train_ix])
    mats={'Average':avg,'Average+PC':remove(avg,avgpc),'SIF Weighted':weighted,'Full SIF':remove(weighted,wpc)}
    records=[];predictions={};split_arrays={}
    for split in ['dev','test']:
        ss=sts[sts.split==split];ia=np.array([index[s] for s in ss.sentence1]);ib=np.array([index[s] for s in ss.sentence2]);gold=ss.score.to_numpy();split_arrays[split]=(ia,ib,gold)
        for name,x in mats.items():
            pred=similarities(x,ia,ib);predictions[(split,name)]=pred;records.append({'split':split,'method':name,'n':len(gold),**corr(gold,pred)})
    devrows=[]
    for a in GRID_A:
        x=embed(seq,a);pc=fit_pc(x[train_ix],max(GRID_K))
        for k in GRID_K:
            z=remove(x,pc[:k]);ia,ib,gold=split_arrays['dev'];pred=similarities(z,ia,ib)
            devrows.append({'a':a,'k':k,**corr(gold,pred)})
    best=max(devrows,key=lambda r:r['spearman'])
    bx=embed(seq,best['a']);bpc=fit_pc(bx[train_ix],best['k']);bx=remove(bx,bpc)
    ia,ib,gold=split_arrays['test'];bp=similarities(bx,ia,ib)
    records.append({'split':'test','method':'Dev-selected','n':len(gold),**corr(gold,bp)})
    pd.DataFrame(devrows).to_csv(OUT/'sensitivity_dev.csv',index=False)
    testpred={name:predictions[('test',name)] for name in METHODS};testpred['Dev-selected']=bp
    cis,deltas=bootstrap(gold,testpred)
    result=pd.DataFrame(records)
    for metric in ['pearson','spearman']:
        for i,row in result[result.split=='test'].iterrows():
            result.loc[i,metric+'_lo'],result.loc[i,metric+'_hi']=cis[row['method']][metric]
    result.to_csv(OUT/'sts_metrics.csv',index=False)
    predframe=sts[sts.split=='test'].copy().reset_index(drop=True)
    for name,v in testpred.items():predframe[name]=v
    predframe.to_csv(OUT/'sts_test_predictions.csv',index=False,encoding='utf-8-sig')
    genre=[]
    for g in predframe.genre.unique():
        select=predframe.genre==g
        for name in METHODS:genre.append({'genre':g,'method':name,'n':int(sum(select)),**corr(gold[select],testpred[name][select])})
    pd.DataFrame(genre).to_csv(OUT/'sts_by_genre.csv',index=False)
    # Secondary protocol checks; all tested variants declared and reported.
    variant=[]
    for title,xx in [('sum_weights',embed(seq,1e-3,normalizer='weights'))]:
        pp=fit_pc(xx[train_ix]);pred=similarities(remove(xx,pp),ia,ib)
        variant.append({'variant':title,**corr(gold,pred)})
    centered=weighted[train_ix]-weighted[train_ix].mean(axis=0)
    wrongpc=fit_pc(centered)
    variant.append({'variant':'centered_direction',**corr(gold,similarities(remove(weighted,wrongpc),ia,ib))})
    ycounts=collections.Counter(w for i in ytok for w in i);nt=sum(ycounts.values());yfreq={w:c/nt for w,c in ycounts.items()}
    yy=embed(seq,1e-3,p=yfreq)
    variant.append({'variant':'Yelp_background',**corr(gold,similarities(remove(yy,fit_pc(yy[train_ix])),ia,ib))})
    pd.DataFrame(variant).to_csv(OUT/'protocol_checks.csv',index=False)
    # Yelp geometry in the assignment's batch setting. Add the missing 2x2 cell.
    ya=np.load(ROOT/'outputs/average.npy');yw=np.load(ROOT/'outputs/sif_weighted.npy');yf=np.load(ROOT/'outputs/full_sif.npy')
    assert np.allclose(embed(yseq,1e-3),yw,rtol=1e-6,atol=1e-8)
    ym={'Average':ya,'Average+PC':remove(ya,fit_pc(ya)),'SIF Weighted':yw,'Full SIF':yf}
    rng=np.random.default_rng(SEED+7);pairidx=rng.integers(0,5000,(20000,2));pairidx=pairidx[pairidx[:,0]!=pairidx[:,1]]
    geometry=[];randcos={}
    for name,x in ym.items():
        c=similarities(x,pairidx[:,0],pairidx[:,1]);randcos[name]=c
        ev=np.linalg.svd(x-x.mean(axis=0),compute_uv=False)**2
        un=np.linalg.svd(x,compute_uv=False)**2
        geometry.append({'method':name,'mean_random_cos':float(c.mean()),'std_random_cos':float(c.std()),'p05':float(np.quantile(c,.05)),'p95':float(np.quantile(c,.95)),'uncentered_top_energy':float(un[0]/un.sum()),'effective_rank_participation':float(ev.sum()**2/np.square(ev).sum())})
    pd.DataFrame(geometry).to_csv(OUT/'yelp_geometry.csv',index=False)
    pairdf=pd.read_csv(ROOT/'outputs/similarity_pairs.csv');yid={s:i for i,s in enumerate(yelp.review_id)}
    pu=fit_pc(yw)[0];pairdiag=[]
    for p in pairdf.to_dict('records'):
        i,j=yid[p['a']],yid[p['b']];x,y=yw[i],yw[j];dot=float(x@y);shared=float((x@pu)*(y@pu))
        pairdiag.append({'pair':p['pair'],'weighted_dot':dot,'removed_dot':shared,'residual_dot':dot-shared,'energy_a':float((x@pu)**2/(x@x)),'energy_b':float((y@pu)**2/(y@y)),'Average+PC':float(similarities(ym['Average+PC'],np.array([i]),np.array([j]))[0])})
    pd.DataFrame(pairdiag).to_csv(OUT/'pair_projection_diagnostics.csv',index=False)
    # Identical fixed 80/20 partitions and classifier; projection fit on training
    # reviews only. No evaluation labels used for choosing hyperparameters.
    probe=[];target=yelp.label.to_numpy()
    for seed in [11,22,33,44,55]:
        tr,te=next(StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(ya,target))
        local={'Average':ya,'Average+PC':remove(ya,fit_pc(ya[tr])),'SIF Weighted':yw,'Full SIF':remove(yw,fit_pc(yw[tr]))}
        pd.DataFrame({'review_id':yelp.review_id,'partition':np.where(np.isin(np.arange(5000),tr),'train','test')}).to_csv(OUT/f'probe_split_{seed}.csv',index=False)
        for name,x in local.items():
            clf=LogisticRegression(C=1.0,max_iter=2000,solver='lbfgs');xx=normalize(x);clf.fit(xx[tr],target[tr]);pred=clf.predict(xx[te])
            probe.append({'seed':seed,'method':name,'n_train':len(tr),'n_test':len(te),'accuracy':float(accuracy_score(target[te],pred)),'macro_f1':float(f1_score(target[te],pred,average='macro'))})
    probedf=pd.DataFrame(probe);probedf.to_csv(OUT/'yelp_probe.csv',index=False)
    # Figure system: publication-style labels in English, Chinese captions in report.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
    fig,axes=plt.subplots(1,2,figsize=(10.8,3.8),layout='constrained')
    for name,col in zip(METHODS,COLORS):
        rr=result[(result.split=='test')&(result.method==name)].iloc[0]
        j=METHODS.index(name)
        axes[0].errorbar(rr.spearman,j,xerr=np.array([[rr.spearman-rr.spearman_lo],[rr.spearman_hi-rr.spearman]]),fmt='o',color=col,capsize=3)
    axes[0].set_yticks(range(4),METHODS);axes[0].invert_yaxis();axes[0].set(xlabel='Spearman correlation (95% paired bootstrap CI)',title='(a) STS Benchmark test: n = 1,379');axes[0].grid(axis='x',alpha=.18)
    grid=pd.DataFrame(devrows).pivot(index='k',columns='a',values='spearman')
    im=axes[1].imshow(grid.to_numpy(),aspect='auto',cmap='YlGnBu',vmin=.3,vmax=.75)
    for i in range(4):
        for j in range(7):axes[1].text(j,i,f'{grid.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if grid.iloc[i,j]>.60 else 'black')
    axes[1].set_xticks(range(7),['1e-5','3e-5','1e-4','3e-4','1e-3','3e-3','1e-2'],rotation=40);axes[1].set_yticks(range(4),GRID_K);axes[1].set(xlabel='Smoothing parameter a',ylabel='Removed directions k',title='(b) Development set only: n = 1,500');fig.colorbar(im,ax=axes[1],label='Spearman correlation',shrink=.85)
    fig.savefig(OUT/'fig_sts_ablation_sensitivity.png',dpi=300);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.3,3.5),layout='constrained')
    for name,col in zip(METHODS,COLORS):axes[0].hist(randcos[name],bins=np.linspace(-1,1,65),histtype='step',density=True,lw=1.7,label=name,color=col)
    axes[0].set(xlabel='Cosine similarity',ylabel='Probability density',title='(a) Same 19,996 random review pairs');axes[0].legend(frameon=False,fontsize=8);axes[0].grid(alpha=.12)
    for name,col in zip(['Average','SIF Weighted','Full SIF'],[COLORS[0],COLORS[2],COLORS[3]]):
        x=ym[name];sv=np.linalg.svd(x,compute_uv=False)**2;axes[1].plot(np.arange(1,11),sv[:10]/sv.sum(),'o-',ms=3,lw=1.3,label=name,color=col)
    axes[1].set(xlabel='Uncentered singular direction',ylabel='Fraction of squared singular values',title='(b) Spectral concentration');axes[1].set_xticks([1,3,5,7,9]);axes[1].legend(frameon=False,fontsize=8);axes[1].grid(alpha=.12)
    # Label count from actual generated pairs, not an assumed count.
    axes[0].set_title(f'(a) Same {len(pairidx):,} random review pairs')
    fig.savefig(OUT/'fig_yelp_geometry.png',dpi=300);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.3,3.5),layout='constrained')
    for ax,name in zip(axes,['Average','Full SIF']):
        ax.hexbin(gold,testpred[name],gridsize=26,mincnt=1,cmap='YlGnBu');ax.set(xlabel='Human similarity score (0 to 5)',ylabel='Cosine similarity',title=f'{name}: Spearman = {corr(gold,testpred[name])["spearman"]:.3f}');ax.grid(alpha=.12)
    fig.savefig(OUT/'fig_sts_score_geometry.png',dpi=300);plt.close(fig)
    # Preserve individual probe scores; variation is over overlapping splits,
    # so mean +/- SD is descriptive, not five independent dataset replications.
    summary={'fixed_a':.001,'fixed_k':1,'dev_grid':{'a':GRID_A,'k':GRID_K},'dev_selected':best,'test_selected':corr(gold,bp),'bootstrap_replicates':N_BOOT,'bootstrap_unit':'sentence pair; percentile CI conditional on fixed embeddings/projection; sentence overlap can induce dependence','paired_differences':deltas,'train_unique_sentences':len(train_text),'all_unique_sentences':len(all_text),'sts_token_coverage':sum(map(len,seq))/sum(map(len,tok)),'yelp_pair_count':len(pairidx),'train_test_sentence_overlap':len(set(train_text)&set(sts.loc[sts.split=='test','sentence1'].tolist()+sts.loc[sts.split=='test','sentence2'].tolist())),'probe_summary':probedf.groupby('method')[['accuracy','macro_f1']].agg(['mean','std']).to_dict(),'sts_sha256':sha(ROOT/'research/stsbenchmark.tsv'),'yelp_sha256':sha(ROOT/'data/yelp_5000.csv'),'elapsed_seconds':time.perf_counter()-begin}
    # Serialize the multi-index aggregation explicitly for portable JSON.
    summary['probe_summary']={name:{m:{'mean':float(probedf[probedf.method==name][m].mean()),'std':float(probedf[probedf.method==name][m].std(ddof=1))} for m in ['accuracy','macro_f1']} for name in METHODS}
    dump('research_summary.json',summary);print(result.to_string(index=False));print(json.dumps(summary,ensure_ascii=False,indent=2))
    import runpy
    runpy.run_path(str(ROOT/'cluster_inference.py'),run_name='__main__')
    runpy.run_path(str(ROOT/'make_research_figures.py'),run_name='__main__')
if __name__=='__main__':main()
