"""Yelp 5,000 review embeddings: author SIF reproduction and controlled comparison.

Run: python test5.py --prepare-only (first time to freeze sample)
     python test5.py                (all results; uses data/pairs.json)
     python test5.py --input path.csv (replace sample with experiment 4 data;
        requires text and label columns, labels 0/1; remove/reselect pairs first)
Resources are documented in README.md. No sentiment labels enter embeddings.
"""
from pathlib import Path
import argparse, collections, contextlib, difflib, hashlib, html, io, json
import os, platform, re, runpy, shutil, sys, time, traceback
import numpy as np
import pandas as pd
import scipy, sklearn
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
SEED=20261019
A=1e-3
METHODS=['Average','SIF Weighted','Full SIF']
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def clean_tokens(text):
    # Preserve negation and stopwords: SIF, rather than deletion, downweights them.
    text=re.sub(r'\\u([0-9a-fA-F]{4})',lambda m:chr(int(m.group(1),16)),str(text))
    text=html.unescape(text).replace('\\n',' ').replace('\\r',' ')
    text=re.sub(r'<[^>]+>',' ',text).lower().replace('’',"'")
    text=re.sub(r'https?://\S+|www\.\S+',' ',text)
    text=re.sub(r"n't\b",' not',text)
    return re.findall(r"[a-z]+(?:'[a-z]+)?",text)
def prepare_sample(inp=None):
    dest=ROOT/'data/yelp_5000.csv';dest.parent.mkdir(exist_ok=True)
    if inp:
        df=pd.read_csv(inp);assert {'text','label'}<=set(df)
        assert len(df)==5000 and set(df.label)<=set([0,1])
        df=df[['text','label']].copy();df['source_row']=np.arange(len(df))+1
        origin=str(Path(inp).resolve())
    elif dest.exists(): return pd.read_csv(dest)
    else:
        raw=pd.read_csv(ROOT/'resources/test.csv',header=None,names=['original_label','text'])
        raw['source_row']=np.arange(len(raw))+1
        raw=raw.dropna(subset=['text']).drop_duplicates('text')
        from langid.langid import LanguageIdentifier, model
        identifier=LanguageIdentifier.from_modelstring(model,norm_probs=True)
        rng=np.random.default_rng(SEED);picked=[];screened=collections.Counter()
        for c in [1,2]:
            current=[]
            for i in rng.permutation(raw.index[raw.original_label==c]):
                txt=re.sub(r'\\u([0-9a-fA-F]{4})',lambda m:chr(int(m.group(1),16)),raw.loc[i,'text']).replace('\\n',' ')
                lang,prob=identifier.classify(txt);screened[lang]+=1
                if lang=='en' and prob>=.90 and len(clean_tokens(txt))>=3:current.append(i)
                if len(current)==2500:break
            assert len(current)==2500
            picked.extend(current)
        indexes=np.array(picked)
        rng.shuffle(indexes);df=raw.loc[indexes].copy().reset_index(drop=True)
        df['label']=df.original_label-1
        origin='Yelp Review Polarity public test.csv; fast.ai S3 archive; langid English confidence >=0.90; NOT experiment 4 sample'
        dump(ROOT/'data/language_screen.json',{'screened_counts':dict(screened),'filter':'langid=en, normalized probability>=0.90, >=3 cleaned tokens','note':'Automatic language identification can be imperfect.'})
    df.insert(0,'review_id',[f'Y{i:04d}' for i in range(1,len(df)+1)])
    df['token_count']=[len(clean_tokens(x)) for x in df.text]
    df.to_csv(dest,index=False,encoding='utf-8-sig')
    dump(ROOT/'data/sample_manifest.json',{'seed':SEED,'n':len(df),'label_counts':df.label.value_counts().to_dict(),'source':origin,'sample_sha256':sha(dest),'source_csv_sha256':sha(ROOT/'resources/test.csv') if not inp else sha(inp)})
    return df
def compat():
    src=ROOT/'SIF_mini_demo';dest=ROOT/'SIF_python3';patch=[]
    for p in src.rglob('*'):
        if not p.is_file() or '.git' in p.parts:continue
        rel=p.relative_to(src);q=dest/rel;q.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix=='.py':
            s=p.read_text(encoding='utf-8');t=s.replace('xrange(','range(').replace('.iteritems()', '.items()')
            t=t.replace("open(textfile,'r')","open(textfile,'r',encoding='utf-8')").replace('open(weightfile)',"open(weightfile,encoding='utf-8')")
            if rel.as_posix()=='examples/sif_embedding.py':t=t.replace('../data/glove.840B.300d.txt','../../resources/glove.6B.50d.txt')
            q.write_text(t,encoding='utf-8')
            if t!=s:patch.extend(difflib.unified_diff(s.splitlines(True),t.splitlines(True),fromfile='original/'+str(rel),tofile='python3/'+str(rel)))
        else:shutil.copyfile(p,q)
    (ROOT/'outputs/compatibility.patch').write_text(''.join(patch),encoding='utf-8')
    return dest
def load_vectors(path,vocab):
    words={};vectors=[];lines=0
    with open(path,encoding='utf-8') as f:
        for line in f:
            lines+=1;w,_,values=line.partition(' ')
            if w in vocab:
                v=np.fromstring(values,sep=' ',dtype=np.float64)
                if v.size!=50:raise ValueError(w)
                words[w]=len(vectors);vectors.append(v)
    return words,np.array(vectors),lines
def cosine(x,y):
    den=np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/den) if den>0 else float('nan')
def main():
    p=argparse.ArgumentParser();p.add_argument('--input');p.add_argument('--prepare-only',action='store_true');p.add_argument('--research',action='store_true');p.add_argument('--research-only',action='store_true');args=p.parse_args()
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    if args.research_only:
        import research_experiments
        research_experiments.main()
        return
    df=prepare_sample(args.input)
    if args.prepare_only: print('Sample frozen:',len(df),df.label.value_counts().to_dict());return
    cp=compat();sys.path.insert(0,str(cp/'src'))
    import data_io, SIF_embedding, params
    tokens=[clean_tokens(t) for t in df.text]
    sentences=['this is an example sentence','this is another sentence that is slightly longer','the quick brown fox jumps over the lazy dog']
    vocab=set(w for t in tokens for w in t)|set(' '.join(sentences).split())
    start=time.perf_counter();words,We,total_vocab=load_vectors(ROOT/'resources/glove.6B.50d.txt',vocab)
    load_seconds=time.perf_counter()-start
    # Reproduce author's Python 2 failure independently of resource path.
    original_log=io.StringIO()
    with contextlib.redirect_stdout(original_log),contextlib.redirect_stderr(original_log):
        try:
            namespace={};exec((ROOT/'SIF_mini_demo/src/SIF_embedding.py').read_text(),namespace)
            namespace['get_weighted_average'](np.ones((1,50)),np.array([[0]]),np.ones((1,1)))
        except Exception:traceback.print_exc()
    (out/'original_python3_failure.txt').write_text(original_log.getvalue(),encoding='utf-8')
    # Execute actual author example, with same sentences and algorithm, using 50d GloVe.
    cwd=os.getcwd();os.chdir(cp/'examples')
    try: demo=runpy.run_path('sif_embedding.py')
    finally:os.chdir(cwd)
    demo_info={'sentences':sentences,'shape':list(demo['embedding'].shape),'first8':demo['embedding'][:,:8].tolist(),'cosine_first_two':float(demo['score'])}
    np.save(out/'author_demo_embeddings.npy',demo['embedding']);dump(out/'author_demo.json',demo_info)
    print('AUTHOR DEMO',json.dumps(demo_info,ensure_ascii=False))
    weights=data_io.getWordWeight(str(ROOT/'SIF_mini_demo/auxiliary_data/enwiki_vocab_min200.txt'),A)
    sequences=[[words[w] for w in t if w in words] for t in tokens]
    valid_counts=np.array([len(x) for x in sequences]);assert (valid_counts>0).all()
    # OOV policy differs only in input preparation: drop OOV consistently across all methods.
    x,mask=data_io.prepare_data(sequences);w=data_io.seq2weight(x,mask,data_io.getWeight(words,weights))
    timing={}
    t=time.perf_counter();avg=np.array([We[s].mean(axis=0) for s in sequences]);timing['Average']=time.perf_counter()-t
    t=time.perf_counter();weighted=SIF_embedding.get_weighted_average(We,x,w);timing['SIF Weighted']=time.perf_counter()-t
    t=time.perf_counter();full=SIF_embedding.remove_pc(weighted,1);timing['Full SIF extra removal']=time.perf_counter()-t
    pc=SIF_embedding.compute_pc(weighted,1)
    par=params.params();par.rmpc=1
    reference=SIF_embedding.SIF_embedding(We,x,w,par)
    assert np.allclose(full,reference,rtol=1e-10,atol=1e-12)
    residual=float(np.max(np.abs(full@pc.T)))
    assert residual<1e-9
    # Direct weighted-sum audit proves normalization is token count, not sum of weights.
    wvec=np.array([weights.get(v,1.) for v in words])
    for i in [0,1,2,100,4999]:
        expected=(We[sequences[i]]*wvec[sequences[i],None]).sum(axis=0)/len(sequences[i])
        assert np.allclose(weighted[i],expected,rtol=1e-6,atol=1e-8)
    matrices=dict(zip(METHODS,[avg,weighted,full]))
    for name,v in matrices.items():
        assert v.shape==(5000,50) and np.isfinite(v).all()
        np.save(out/(name.lower().replace(' ','_')+'.npy'),v)
    np.save(out/'sif_first_direction.npy',pc)
    first=[]
    for i in range(5):
        for name,v in matrices.items():first.append({'review_id':df.review_id[i],'method':name,'dim':50,**{f'v{j+1}':float(v[i,j]) for j in range(8)}})
    pd.DataFrame(first).to_csv(out/'first5_vectors.csv',index=False,encoding='utf-8-sig')
    pairs=json.loads((ROOT/'data/pairs.json').read_text(encoding='utf-8'))
    index={v:i for i,v in enumerate(df.review_id)};rows=[]
    for j,pair in enumerate(pairs,1):
        i,k=index[pair['a']],index[pair['b']]
        row={'pair':f'P{j:02d}',**pair,'source_row_a':int(df.source_row[i]),'source_row_b':int(df.source_row[k]),'label_a':int(df.label[i]),'label_b':int(df.label[k]),'text_a':df.text[i],'text_b':df.text[k]}
        for name,v in matrices.items():row[name]=cosine(v[i],v[k])
        rows.append(row)
    pairdf=pd.DataFrame(rows);pairdf.to_csv(out/'similarity_pairs.csv',index=False,encoding='utf-8-sig');dump(out/'similarity_pairs.json',rows)
    print(pairdf[['pair','a','b','relation',*METHODS]].to_string(index=False))
    # Same 200 review IDs in both PCA panels; fit centered PCA separately.
    rng=np.random.default_rng(SEED);vis=np.concatenate([rng.choice(np.flatnonzero(df.label.to_numpy()==c),100,replace=False) for c in [0,1]])
    rng.shuffle(vis);visstats={};plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    coords={};fig,axs=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for ax,name in zip(axs,['Average','Full SIF']):
        model=PCA(n_components=2,svd_solver='full');xy=model.fit_transform(matrices[name][vis]);coords[name]=xy
        visstats[name]={'explained_variance_ratio':model.explained_variance_ratio_.tolist(),'sum':float(model.explained_variance_ratio_.sum())}
        for lab,color,marker in [(0,'#bb5b46','o'),(1,'#24799e','^')]:
            sel=df.label.to_numpy()[vis]==lab;ax.scatter(xy[sel,0],xy[sel,1],s=26,c=color,marker=marker,alpha=.72,label=('Negative' if lab==0 else 'Positive'),edgecolors='white',linewidths=.3)
        ax.set(title=name,xlabel=f'PC1 ({model.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({model.explained_variance_ratio_[1]:.1%})');ax.legend(frameon=False);ax.grid(alpha=.15)
    fig.savefig(out/'pca_comparison.png',dpi=240);plt.close(fig)
    for name in ['Average','Full SIF']:
        fig,ax=plt.subplots(figsize=(6.8,4.6),layout='constrained');xy=coords[name];r=visstats[name]['explained_variance_ratio']
        for lab,color,marker in [(0,'#bb5b46','o'),(1,'#24799e','^')]:
            sel=df.label.to_numpy()[vis]==lab;ax.scatter(xy[sel,0],xy[sel,1],s=32,c=color,marker=marker,alpha=.75,label=('Negative (n=100)' if lab==0 else 'Positive (n=100)'),edgecolors='white',linewidths=.35)
        ax.set(title=f'{name}: centered PCA on the same 200 reviews',xlabel=f'PC1 ({r[0]:.1%})',ylabel=f'PC2 ({r[1]:.1%})');ax.legend(frameon=False);ax.grid(alpha=.15)
        fig.savefig(out/('pca_'+name.lower().replace(' ','_')+'.png'),dpi=240);plt.close(fig)
    pd.DataFrame({'review_id':df.review_id.iloc[vis].to_numpy(),'label':df.label.iloc[vis].to_numpy(),'average_pc1':coords['Average'][:,0],'average_pc2':coords['Average'][:,1],'sif_pc1':coords['Full SIF'][:,0],'sif_pc2':coords['Full SIF'][:,1]}).to_csv(out/'pca_coordinates.csv',index=False,encoding='utf-8-sig')
    # Random review pairs describe anisotropy, without treating them as gold negatives.
    ij=rng.integers(0,len(df),size=(2000,2));ij=ij[ij[:,0]!=ij[:,1]]
    anis={name:float(np.mean([cosine(v[i],v[j]) for i,j in ij])) for name,v in matrices.items()}
    report={'seed':SEED,'a':A,'rmpc':1,'shape':{k:list(v.shape) for k,v in matrices.items()},'python':sys.version,'platform':platform.platform(),'versions':{m.__name__:m.__version__ for m in [np,pd,scipy,sklearn,matplotlib]},'token_total':sum(map(len,tokens)),'tokens_in_vocabulary':int(sum(valid_counts)),'token_coverage':float(sum(valid_counts)/sum(map(len,tokens))),'unique_tokens':len(set(w for t in tokens for w in t)),'loaded_vocab':len(words),'glove_total_vocab':total_vocab,'length_mean':float(np.mean(list(map(len,tokens)))),'length_max':max(map(len,tokens)),'zero_valid_reviews':int(sum(valid_counts==0)),'pca':visstats,'random_pair_count':len(ij),'random_pair_mean_cosine':anis,'pc_energy_ratio':float(np.linalg.norm(weighted@pc.T)**2/np.linalg.norm(weighted)**2),'max_pc_residual':residual,'author_api_max_abs_error':float(np.max(np.abs(full-reference))),'timing_seconds':timing,'load_vectors_seconds':load_seconds,'data_sha256':sha(ROOT/'data/yelp_5000.csv'),'glove_sha256':sha(ROOT/'resources/glove.6B.50d.txt'),'frequency_sha256':sha(ROOT/'SIF_mini_demo/auxiliary_data/enwiki_vocab_min200.txt'),'author_commit':(ROOT/'resources/author_commit.txt').read_text()}
    dump(out/'run_summary.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))
    (out/'requirements-lock.txt').write_text('\n'.join(f'{k if k!="sklearn" else "scikit-learn"}=={v}' for k,v in report['versions'].items()),encoding='utf-8')
    if args.research:
        import research_experiments
        research_experiments.main()
if __name__=='__main__':main()
