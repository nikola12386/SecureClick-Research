"""SCRF phase 2: fixed chronological test, cross-dataset transfer, archival DNS ablation.
All operations local; aggregate outputs only. Earlier experiment files are never changed.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse, csv, hashlib, json, platform
from datetime import datetime
from statistics import median
from time import perf_counter
import random
import numpy as np
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
import framework, experiment
from framework import (ThreatIndicator, URLAnalyzer, DomainAnalyzer, CorrelationEngine,
                       normalized_url, host_name, registered_domain, procedural_extract)
from phase2_collect import digest, TEST_MONTHS, LIMITS, REPO, REVISION, stratum, write_json, PARQUET_SHA256, PROTOCOL, AMENDMENT
from phase2_analyzers import (ArchivedTTLAnalyzer, ArchivedIPCountAnalyzer,
    ArchivedDNSAvailabilityAnalyzer, archive_functional, make_archive_oop)

SEED=2031
M1="M1_URL"; M2="M2_domain"; M3="M3_combined_lexical"
M4="M4_archived_DNS"; MC="M4_missingness_only"
CONFIGS={
    M1:[URLAnalyzer()], M2:[DomainAnalyzer()], M3:[URLAnalyzer(),DomainAnalyzer()],
    M4:[URLAnalyzer(),DomainAnalyzer(),ArchivedTTLAnalyzer(),ArchivedIPCountAnalyzer()],
    MC:[URLAnalyzer(),DomainAnalyzer(),ArchivedDNSAvailabilityAnalyzer()],
}
METRICS=("accuracy","precision","recall","f1","fpr")
PARTS=("train","validation","test")

def read_sample(path, manifest):
    if manifest["csv_sha256"] != digest(path) or manifest["dataset"] != REPO or manifest["declared_revision"] != REVISION:
        raise RuntimeError("Sample does not match fixed provenance.")
    audit=Counter(); groups=defaultdict(list); observed=Counter()
    with path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            audit["raw_rows"]+=1
            c=int(row["label"]); part=stratum(row["month"])
            if c not in (0,1) or part is None or part!=row["phase2_partition"] or row["source"]!=REPO:
                raise RuntimeError("Unexpected label/stratum.")
            dt=datetime.fromisoformat(row["first_seen"])
            if row["month"]!=dt.strftime("%Y-%m"):
                raise RuntimeError("Date mismatch.")
            observed[f"{part}:{c}"]+=1
            try:
                u=row["url"].strip(); key=normalized_url(u); d=registered_domain(host_name(u))
            except (ValueError,UnicodeError):
                audit["invalid_url"]+=1; continue
            # Labels, dates, source fields will not enter model features.
            groups[key].append({"url":u,"label":c,"source":REPO,"domain":d,
                "key":key,"month":row["month"],"part":part,"first_seen":row["first_seen"],
                "raw":{"archived_ip_count":row["archived_ip_count"],"archived_ttl":row["archived_ttl"]}})
    if dict(observed)!=manifest["selected_before_url_audit"]:
        raise RuntimeError("Sample counts do not match manifest.")
    rows=[]
    for entries in groups.values():
        if len({r["label"] for r in entries})>1:
            audit["conflicting_url_rows_removed"]+=len(entries); continue
        # Keep earliest observed representative. Prevent later duplicate being
        # used in a later test cohort, rather than letting test membership win.
        rows.append(min(entries,key=lambda r:r["first_seen"]))
        audit["same_label_duplicate_rows_removed"]+=len(entries)-1
    audit["usable_unique_urls"]=len(rows)
    return rows,dict(audit)

def by_class(rows):
    c=Counter(r["label"] for r in rows)
    return {"n":len(rows),"benign":c[0],"phishing":c[1],
            "registered_domains":len({r["domain"] for r in rows}),
            "min_month":min((r["month"] for r in rows),default=None),
            "max_month":max((r["month"] for r in rows),default=None)}

def partition(rows, original_domains, minimums=(500,300,150)):
    # Conservative cross-corpus exclusion: even original held-out domains are
    # excluded from all phase 2 samples. Domain overlap only, not proof of
    # independent upstream feeds or campaigns.
    external=[r for r in rows if r["domain"] not in original_domains]
    # Chronological novelty: later partitions exclude domains observed in any
    # earlier sampled period (even rows not subsequently used).
    train=[r for r in external if r["part"]=="train"]
    val_candidates=[r for r in external if r["part"]=="validation"]
    te_candidates=[r for r in external if r["part"] in TEST_MONTHS]
    train_domains={r["domain"] for r in train}
    val=[r for r in val_candidates if r["domain"] not in train_domains]
    previous_domains=train_domains|{r["domain"] for r in val_candidates}
    test=[r for r in te_candidates if r["domain"] not in previous_domains]
    # Test months may share domains, so use cluster bootstrap over domains.
    part=[train,val,test]
    ds=[{r["domain"] for r in x} for x in part]
    assert all(not(ds[i]&ds[j]) for i in range(3) for j in range(i))
    monthly={m:by_class([r for r in test if r["month"]==m]) for m in TEST_MONTHS}
    stats={"original_domain_rows_removed":len(rows)-len(external),
           "validation_rows_removed_earlier_domains":len(val_candidates)-len(val),
           "test_rows_removed_earlier_domains":len(te_candidates)-len(test),
           "partitions":{n:by_class(x) for n,x in zip(PARTS,part)},"test_months":monthly}
    for n,x,limit in zip(PARTS[:2],part[:2],minimums[:2]):
        c=Counter(r["label"] for r in x)
        if min(c[0],c[1])<limit: raise RuntimeError(f"{n}: insufficient audited rows per class ({dict(c)}).")
    for m,x in monthly.items():
        if min(x["benign"],x["phishing"])<minimums[2]:
            raise RuntimeError(f"{m}: insufficient audited rows per class: {x}. Report, do not skip month.")
    return train,val,test,stats

def features(rows, config):
    engine=CorrelationEngine(config)
    return [engine.analyze(ThreatIndicator(r["url"],"local",r["raw"])) for r in rows]

def y(rows): return np.asarray([r["label"] for r in rows],dtype=int)

def fit(train, val, config, seed):
    model=make_pipeline(DictVectorizer(sparse=False),StandardScaler(),
                        LogisticRegression(max_iter=2000,random_state=seed))
    model.fit(features(train,config),y(train))
    pv=model.predict_proba(features(val,config))[:,1]
    threshold=experiment.threshold_from_validation(y(val),pv)
    # Secondary operating point: maximize validation recall under FPR<=1%.
    fpr,tpr,t=roc_curve(y(val),pv,drop_intermediate=False)
    ix=np.flatnonzero(fpr<=0.01)
    # Conservative tie-break: lower validation FPR, then higher threshold.
    pick=max(ix,key=lambda i:(tpr[i],-fpr[i],t[i]))
    op=float(t[pick])
    if not np.isfinite(op): op=float(np.nextafter(1.0,2.0))  # no alerts
    return model,threshold,op,{"validation_fpr":float(fpr[pick]),"validation_recall":float(tpr[pick])}

def model_metrics(labels, probs, threshold):
    return {k:float(v) if k not in ("tn","fp","fn","tp") else int(v)
            for k,v in experiment.metrics(labels,probs,threshold).items()}

def csv_write(path, rows):
    if not rows: raise RuntimeError("No rows to write.")
    fields=list(rows[0])
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader();w.writerows(rows)

def cm_stats(counts):
    tn,fp,fn,tp=np.moveaxis(np.asarray(counts,dtype=float),-1,0)
    def div(a,b): return np.divide(a,b,out=np.zeros_like(a),where=b!=0)
    return np.stack([div(tn+tp,tn+fp+fn+tp),div(tp,tp+fp),
                     div(tp,tp+fn),div(2*tp,2*tp+fp+fn),div(fp,fp+tn)],axis=-1)

def paired(ytest, preds, domains, comparisons, iterations=5000, seed=2032):
    _, group=np.unique(domains,return_inverse=True)
    n=int(group.max())+1
    counts={name:np.bincount(4*group+2*ytest+pred,minlength=4*n).reshape(n,4)
            for name,pred in preds.items()}
    obs={k:cm_stats(a.sum(axis=0)) for k,a in counts.items()}
    samples={p:[] for p in comparisons}; ref=next(iter(counts))
    rng=np.random.default_rng(seed)
    # Fixed group resamples, common to all methods. Fast multinomial weights
    # avoid allocating a 5000 x n_groups array.
    probs=np.full(n,1/n)
    for s in range(0,iterations,64):
        weights=rng.multinomial(n,probs,size=min(64,iterations-s))
        summed={k:weights@a for k,a in counts.items()}
        c=summed[ref]; valid=(c[:,0]+c[:,1]>0)&(c[:,2]+c[:,3]>0)
        stat={k:cm_stats(a[valid]) for k,a in summed.items()}
        for a,b in comparisons: samples[(a,b)].append(stat[a]-stat[b])
    out=[]
    for a,b in comparisons:
        delta=(obs[a]-obs[b])*100; boot=np.concatenate(samples[(a,b)])*100
        if len(boot)<100: raise RuntimeError("Too few valid bootstrap replicates")
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for i,m in enumerate(METRICS):
            out.append({"comparison":f"{a} minus {b}","metric":m,
                        "difference_pp":float(delta[i]),"ci95_low_pp":float(lo[i]),
                        "ci95_high_pp":float(hi[i]),"valid_replicates":len(boot)})
    return out

def evaluate_models(train,val,test,names,seed,study,original_metrics=None,original_test=None):
    res=[]; monthly=[]; operational=[]; predictions={}; complete=[]
    yt=y(test)
    for name in names:
        model,t,op,op_val=fit(train,val,CONFIGS[name],seed)
        if original_metrics is not None:
            orig=original_metrics[name]
            if abs(t-float(orig["threshold"]))>1e-12:
                raise RuntimeError(f"Original threshold mismatch for {name}.")
            po=model.predict_proba(features(original_test,CONFIGS[name]))[:,1]
            check=model_metrics(y(original_test),po,t)
            if any(abs(check[k]-float(orig[k]))>1e-7 for k in ("tn","fp","fn","tp","roc_auc","average_precision")):
                raise RuntimeError(f"Original metrics mismatch for {name}; use exact original venv.")
        p=model.predict_proba(features(test,CONFIGS[name]))[:,1]
        predictions[name]=(p>=t).astype(int)
        if study=="B_chronological_archive":
            ix=np.asarray([not ArchivedTTLAnalyzer().analyze(ThreatIndicator(r["url"],"local",r["raw"]))["dns_ttl_missing"] for r in test])
            if min(np.bincount(yt[ix],minlength=2))>=50:
                complete.append({"study":study,"model":name,"n":int(ix.sum()),"threshold":t,**model_metrics(yt[ix],p[ix],t)})
        entry={"study":study,"model":name,"threshold":t,**model_metrics(yt,p,t)}
        res.append(entry)
        for m in TEST_MONTHS:
            ix=np.asarray([r["month"]==m for r in test])
            monthly.append({"study":study,"model":name,"month":m,"n":int(ix.sum()),
                            "threshold":t,**model_metrics(yt[ix],p[ix],t)})
        operational.append({"study":study,"model":name,"validation_FPR_cap":.01,
                            "threshold":op,**op_val,**model_metrics(yt,p,op)})
        print(study,name,"F1=",round(entry["f1"],4),"FPR=",round(entry["fpr"],4),flush=True)
    return res,monthly,operational,predictions,complete

def architecture_check(test):
    original=CorrelationEngine(CONFIGS[M3]).analyze
    extended=make_archive_oop()
    count=0
    items=[ThreatIndicator(r["url"],"local",r["raw"]) for r in test]
    hashes_before={Path(m.__file__).name:digest(m.__file__) for m in (framework,experiment)}
    for ind in items:
        before=original(ind); after=extended(ind)
        assert before==procedural_extract(ind)
        assert after==archive_functional(ind)
        assert len(before)==21 and len(after)==25
        assert all(after[k]==v for k,v in before.items())
        count+=1
    rng=random.Random(2033); timings=defaultdict(list)
    funcs={"oop_base":original,"functional_base":procedural_extract,
           "oop_dns":extended,"functional_dns":archive_functional}
    for _ in range(10):
        order=list(funcs); rng.shuffle(order)
        for name in order:
            t=perf_counter()
            for item in items: funcs[name](item)
            timings[name].append(1000*(perf_counter()-t)/len(items))
    hashes_after={Path(m.__file__).name:digest(m.__file__) for m in (framework,experiment)}
    assert hashes_after==hashes_before
    return {"test_rows":count,"baseline_identical":count,"extended_identical":count,
            "base_features_preserved":count,"baseline_features":21,"extended_features":25,
            "new_modules":["ArchivedTTLAnalyzer","ArchivedIPCountAnalyzer"],
            "core_sha256_before":hashes_before,"core_sha256_after":hashes_after,
            "timing_ms_per_url":dict(timings),"median_ms_per_url":{k:median(v) for k,v in timings.items()},
            "note":"Offline Python feature extraction, warm cache, no acquisition latency. Neither implementation requires modifying old core; no general OOP superiority claim."}

def coverage(rows):
    counts={}
    engines=[ArchivedTTLAnalyzer(),ArchivedIPCountAnalyzer()]
    for c in (0,1):
        subset=[r for r in rows if r["label"]==c]; ttl=ip=both=0
        for r in subset:
            i=ThreatIndicator(r["url"],"local",r["raw"])
            t=not engines[0].analyze(i)["dns_ttl_missing"]
            a=not engines[1].analyze(i)["dns_ip_count_missing"]
            ttl+=t; ip+=a; both+=t and a
        counts[str(c)]={"n":len(subset),"ttl_available":ttl,"ip_count_available":ip,"both_available":both}
    return counts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,default=Path("data/phreshphish_sample.csv"))
    p.add_argument("--original-results",type=Path,default=Path("results/main"))
    p.add_argument("--external",type=Path,default=Path("data/deepurlbench_phase2.csv"))
    p.add_argument("--output",type=Path,default=Path("results/phase2"))
    p.add_argument("--bootstrap",type=int,default=5000)
    a=p.parse_args()
    if a.bootstrap<100: p.error("At least 100 replicates.")
    if a.output.exists(): p.error("Output directory already exists. Use another output path to preserve results.")
    audit=json.loads((a.original_results/"audit.json").read_text(encoding="utf-8"))
    if digest(a.original)!=audit["input_sha256"] or sklearn.__version__!=audit["sklearn"] or framework.PSL_BACKEND!=audit["psl_backend"]:
        raise RuntimeError("Original dataset/environment mismatch. Reuse exact original venv.")
    original_rows,_=experiment.read_data(a.original)
    original_train,original_val,original_test,original_split=experiment.split_data(original_rows,audit["seed"])
    if original_split["partitions"]!=audit["split"]["partitions"]:
        raise RuntimeError("Original partitions mismatch.")
    with (a.original_results/"metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        orig_metrics={r["model"]:r for r in csv.DictReader(f)}
    manifest=json.loads(a.external.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    expected={f"{part}:{c}":n for part,n in LIMITS.items() for c in (0,1)}
    if (manifest.get("protocol")!=PROTOCOL or manifest.get("protocol_amendment")!=AMENDMENT
            or manifest.get("source_parquet_sha256")!=PARQUET_SHA256
            or manifest.get("selected_before_url_audit")!=expected):
        raise RuntimeError("Unexpected source checksum or sampling quota in manifest.")
    rows,data_audit=read_sample(a.external,manifest)
    tr,va,te,stats=partition(rows,{r["domain"] for r in original_rows})
    print("Audited partitions:",stats["partitions"],flush=True)
    cov={k:coverage(x) for k,x in zip(PARTS,[tr,va,te])}
    # Minimum coverage per class/partition: otherwise do not create a numeric
    # DNS model whose only apparent gain is missingness. 50 valid rows fixed.
    for part,c in cov.items():
        if any(min(v["ttl_available"],v["ip_count_available"])<50 for v in c.values()):
            raise RuntimeError(f"Insufficient numeric archive coverage for {part}: {c}")
    common=[M1,M2,M3]
    A=evaluate_models(original_train,original_val,te,common,audit["seed"],
                      "A_cross_dataset_fixed_phresh",orig_metrics,original_test)
    B=evaluate_models(tr,va,te,[M1,M2,M3,M4,MC],SEED,"B_chronological_archive")
    # Explicit separation: DNS columns have no per-record capture timestamp.
    # B M1-M3 is lexical chronological; B M4/control is retrospective only.
    comparisons=paired(y(te),A[3],[r["domain"] for r in te],[(M3,M1),(M3,M2)],a.bootstrap)
    for r in comparisons:r["study"]="A_cross_dataset_fixed_phresh"
    bcomp=paired(y(te),B[3],[r["domain"] for r in te],
                 [(M3,M1),(M3,M2),(M4,M3),(M4,MC),(MC,M3)],a.bootstrap)
    for r in bcomp:r["study"]="B_chronological_archive"
    architecture=architecture_check(te)
    a.output.mkdir(parents=True,exist_ok=False)
    csv_write(a.output/"metrics.csv",A[0]+B[0])
    csv_write(a.output/"monthly_metrics.csv",A[1]+B[1])
    csv_write(a.output/"validation_1pct_FPR_operating_point.csv",A[2]+B[2])
    csv_write(a.output/"paired_bootstrap.csv",comparisons+bcomp)
    if B[4]: csv_write(a.output/"complete_dns_sensitivity.csv",B[4])
    write_json(a.output/"audit.json",{
      "protocol":PROTOCOL,"protocol_amendment":AMENDMENT, "original_sha256":digest(a.original),
      "external_sha256":digest(a.external),"original_audit_sha256":digest(a.original_results/"audit.json"),
      "original_metrics_sha256":digest(a.original_results/"metrics.csv"),
      "manifest":manifest,"data_audit":data_audit,"partition_audit":stats,"dns_coverage_by_label":cov,
      "python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__,
      "psl_backend":framework.PSL_BACKEND,"seed":SEED,"bootstrap_seed":2032,"bootstrap_iterations":a.bootstrap,
      "audit_note":"No test threshold tuning; original models refit using original learning protocol and original test metrics checked. No shared registered domains with original sample in external sample. External source is different but upstream overlap cannot be excluded. Test September and October 2022 omitted because the raw-count audit found respectively one and zero benign URLs; the test moved to four months without examining model performance. Dates first appeared on VirusTotal, not first compromise. Labels finalized retrospectively. A is cross-dataset transfer from later corpus to older one, not prospective. B lexical is first-seen chronological; archived DNS values have no capture timestamp and may postdate first_seen. M4 and missingness control are exploratory, not leakage-safe timing evidence. Balanced sampling before audit, not prevalence. Bootstrap individual CIs unadjusted, conditional on sample and fitted models.",
      "architecture":architecture,
    })
    print("Done:",a.output,"; share only aggregate CSV/JSON outputs, not input URLs.")

if __name__=="__main__":
    main()
