"""Domain-disjoint, leakage-aware evaluation. Runs entirely offline."""
import argparse, csv, hashlib, json, platform, time
from collections import Counter
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score)
from framework import (ThreatIndicator, host_name, normalized_url, registered_domain, PSL_BACKEND,
                       URLAnalyzer, DomainAnalyzer, PassiveOSINTAnalyzer, CorrelationEngine,
                       procedural_extract, METADATA)

SEED = 2027


def read_data(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader=csv.DictReader(f)
        if not {"url","label","source"}.issubset(reader.fieldnames or []):
            raise ValueError("Required columns: url,label,source")
        by_key={}; conflicts=set(); audit=Counter()
        for raw in reader:
            audit["input_rows"]+=1
            label={"0":0,"1":1,"phish":1,"phishing":1,"benign":0,"legitimate":0}.get(raw.get("label","").strip().lower())
            if label is None or not raw.get("source","").strip():
                audit["invalid_label_or_source"]+=1; continue
            try:
                url=raw["url"].strip(); key=normalized_url(url); domain=registered_domain(host_name(url))
            except (ValueError, UnicodeError):
                audit["invalid_url"]+=1; continue
            row={"url":url,"label":label,"source":raw["source"],"domain":domain,
                 "key":key,"split":raw.get("source_split","").strip().lower(),"raw":raw}
            previous=by_key.get(key)
            if previous:
                audit["duplicate_rows"]+=1
                if previous["label"]!=label: conflicts.add(key)
                if row["split"]=="test" and previous["split"]!="test": by_key[key]=row
            else: by_key[key]=row
        for k in conflicts: by_key.pop(k,None)
        audit["conflicting_unique_urls_removed"]=len(conflicts)
        rows=list(by_key.values())
        audit["usable_unique_urls"]=len(rows)
        return rows,dict(audit)


def choose_folds(rows, seed):
    y=np.array([r["label"] for r in rows]); groups=np.array([r["domain"] for r in rows])
    if min(len(set(groups[y==c])) for c in [0,1]) < 5:
        raise ValueError("Need at least five distinct registered-domain groups per class.")
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    folds=[test.tolist() for _,test in splitter.split(np.zeros(len(y)),y,groups)]
    return [[rows[i] for i in fold] for fold in folds]


def split_data(rows, seed):
    audit={}
    official=any(r["split"]=="test" for r in rows)
    if official:
        if any(r["split"] not in {"train","test"} for r in rows):
            raise ValueError("When source_split contains test, all rows must be train or test.")
        test=[r for r in rows if r["split"]=="test"]
        test_domains={r["domain"] for r in test}
        candidates=[r for r in rows if r["split"]=="train"]
        pool=[r for r in candidates if r["domain"] not in test_domains]
        audit["official_train_rows_removed_for_test_domain_overlap"]=len(candidates)-len(pool)
        folds=choose_folds(pool,seed)
        validation=folds[0]; train=[r for fold in folds[1:] for r in fold]
        audit["strategy"]="preserve official test; grouped validation within decontaminated train"
    else:
        if any(r["split"] not in {"","train"} for r in rows):
            raise ValueError("source_split must be blank, train or test")
        folds=choose_folds(rows,seed); test=folds[0]; validation=folds[1]
        train=[r for fold in folds[2:] for r in fold]
        audit["strategy"]="grouped five-fold partition (60/20/20 approximate; not temporal)"
    groups=[{r["domain"] for r in x} for x in (train,validation,test)]
    assert not any(groups[i]&groups[j] for i in range(3) for j in range(i))
    stats={}
    for name,split in zip(("train","validation","test"),(train,validation,test)):
        labels=Counter(r["label"] for r in split)
        if len(labels)!=2: raise ValueError(f"{name}: both classes required")
        stats[name]={"n":len(split),"phish":labels[1],"benign":labels[0],
                     "domains":len({r["domain"] for r in split}),
                     "sources":dict(Counter(r["source"] for r in split))}
    audit["partitions"]=stats
    return train,validation,test,audit


def metrics(y, probabilities, threshold):
    p=(probabilities>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),
                recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),
                fpr=fp/max(1,fp+tn),fnr=fn/max(1,fn+tp),roc_auc=roc_auc_score(y,probabilities),
                average_precision=average_precision_score(y,probabilities),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def cluster_bootstrap(y, probs, threshold, groups, iterations, seed):
    rng=np.random.default_rng(seed)
    clusters={}
    for i, group in enumerate(groups): clusters.setdefault(group,[]).append(i)
    ids=list(clusters); f1s=[]; fprs=[]
    for _ in range(iterations):
        drawn=rng.integers(0,len(ids),len(ids))
        ix=np.array([i for d in drawn for i in clusters[ids[d]]],dtype=int)
        if len(set(y[ix]))<2: continue
        p=(probs[ix]>=threshold).astype(int)
        tn,fp,fn,tp=confusion_matrix(y[ix],p,labels=[0,1]).ravel()
        f1s.append(2*tp/max(1,2*tp+fp+fn)); fprs.append(fp/max(1,fp+tn))
    return {"valid_replicates":len(f1s),
            "f1_ci95":np.quantile(f1s,[.025,.975]).tolist() if f1s else None,
            "fpr_ci95":np.quantile(fprs,[.025,.975]).tolist() if fprs else None}


def indicators(rows):
    return [ThreatIndicator(r["url"],r["source"],r["raw"]) for r in rows]


def threshold_from_validation(y,p):
    # Fixed grid/criterion selected before inspecting test.
    grid=np.linspace(.05,.95,91)
    return float(max(grid,key=lambda t:(f1_score(y,p>=t,zero_division=0),-abs(t-.5),-t)))


def run(args):
    rows,load_audit=read_data(args.input)
    train,val,test,split_audit=split_data(rows,args.seed)
    itr,iva,ite=map(indicators,(train,val,test))
    ytr,yva,yte=[np.array([r["label"] for r in x]) for x in (train,val,test)]
    configs={"M1_URL":[URLAnalyzer()], "M2_domain":[DomainAnalyzer()],
             "M3_combined_lexical":[URLAnalyzer(),DomainAnalyzer()]}
    if args.include_passive:
        # Refuse if no actual usable snapshot data in any split.
        for name,items in zip(("train","validation","test"),(itr,iva,ite)):
            coverage=sum(any(not PassiveOSINTAnalyzer().analyze(i)[m+"_missing"] for m in METADATA) for i in items)
            if not coverage: raise ValueError(f"No time-valid passive data in {name}; omit --include-passive.")
            split_audit["partitions"][name]["passive_coverage"]=coverage/len(items)
        configs["M4_with_passive_OSINT"]=[URLAnalyzer(),DomainAnalyzer(),PassiveOSINTAnalyzer()]
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    results=[]; boot={}; predictions=[]
    for name,analyzers in configs.items():
        engine=CorrelationEngine(analyzers)
        train_features=[engine.analyze(i) for i in itr]
        val_features=[engine.analyze(i) for i in iva]
        t0=time.perf_counter()
        test_features=[engine.analyze(i) for i in ite]
        feature_ms=(time.perf_counter()-t0)*1000/len(ite)
        model=make_pipeline(DictVectorizer(sparse=False),StandardScaler(),
                            LogisticRegression(max_iter=2000,random_state=args.seed))
        model.fit(train_features,ytr)
        threshold=threshold_from_validation(yva,model.predict_proba(val_features)[:,1])
        t0=time.perf_counter()
        p=model.predict_proba(test_features)[:,1]
        predict_ms=(time.perf_counter()-t0)*1000/len(ite)
        result={"model":name,"threshold":threshold,**metrics(yte,p,threshold),
                "feature_ms_per_row":feature_ms,"predict_ms_per_row":predict_ms}
        results.append(result)
        boot[name]=cluster_bootstrap(yte,p,threshold,[r["domain"] for r in test],args.bootstrap,args.seed)
        for i,(prob,row) in enumerate(zip(p,test)):
            # No raw URL, query values, domains or identifiers in shared output.
            predictions.append({"row":i,"model":name,"label":row["label"],
                                "probability":float(prob),"prediction":int(prob>=threshold)})
        print(name, "F1=",round(result["f1"],4),"FPR=",round(result["fpr"],4))
    engine=CorrelationEngine(configs["M3_combined_lexical"])
    assert all(engine.analyze(i)==procedural_extract(i) for i in ite), "OOP/procedural output mismatch"
    timings={"oop":[],"procedural":[]}
    for repeat in range(7):
        for label,fn in ([("oop",engine.analyze),("procedural",procedural_extract)] if repeat%2==0 else
                         [("procedural",procedural_extract),("oop",engine.analyze)]):
            t0=time.perf_counter()
            for i in ite: fn(i)
            timings[label].append((time.perf_counter()-t0)*1000/len(ite))
    audit={"seed":args.seed,"input_sha256":hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
           "python":platform.python_version(),"platform":platform.platform(),"sklearn":sklearn.__version__,
           "psl_backend":PSL_BACKEND,"load":load_audit,"split":split_audit,
           "note":"No URL fetched; no target/source/date/label used as model features.",
           "bootstrap":boot,"equivalence":{"test_rows":len(ite),"identical":True,
           "milliseconds_per_row_repeated_warm_cache":timings}}
    for fname,records in [("metrics.csv",results),("predictions.csv",predictions)]:
        with open(output/fname,"w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (output/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print("Completed. Review metrics.csv and audit.json. No scientific result is final until data audit.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True);p.add_argument("--output",default="results/main")
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--bootstrap",type=int,default=500)
    p.add_argument("--include-passive",action="store_true")
    run(p.parse_args())
