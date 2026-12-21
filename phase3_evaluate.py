"""Post-review extension: fixed source-only training, nonlinear baselines, reverse
transfer, and two validation-selected operating points. No live network requests.
Run next to the existing framework.py and phase2_evaluate.py.
"""
import os
# Keep BLAS threads bounded during paired bootstrap; RF uses a small fixed pool.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import argparse, csv, json, platform, sys, zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import experiment as e
import framework as f
import phase2_evaluate as p
from phase2_collect import digest

PROTOCOL = "SCRF phase3 post-review fixed-v1"
P, A, B, C = "P_phresh_within", "A_phresh_to_deep", "B_deep_chronological", "C_deep_to_phresh"
FAMILIES = ("LR", "RF", "HGB")
LEX = (p.M1, p.M2, p.M3)
DNS = (*LEX, p.M4, p.MC)
FPR_CAP = .01
EXPECTED_P = "902bf622503749eaba578d65a2f5a8551554ea1e3bccf039972942e4a76ef731"
EXPECTED_D = "ec325ff0557bedd712d627b2bbfe9b855d1c1b3fbf65c59146565a4913de8032"

def classifier(family, seed):
    if family == "LR":
        return make_pipeline(DictVectorizer(sparse=False), StandardScaler(),
                             LogisticRegression(max_iter=2000, random_state=seed))
    if family == "RF":
        return make_pipeline(DictVectorizer(sparse=False),
                             RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                min_samples_leaf=2, random_state=seed, n_jobs=4))
    if family == "HGB":
        return make_pipeline(DictVectorizer(sparse=False),
                             HistGradientBoostingClassifier(max_iter=200, learning_rate=.08,
                                max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.,
                                early_stopping=False, random_state=seed))
    raise ValueError(family)

def thresholds(labels, probs):
    t = e.threshold_from_validation(labels, probs)
    fpr, tpr, ts = roc_curve(labels, probs, drop_intermediate=False)
    ix = max(np.flatnonzero(fpr <= FPR_CAP), key=lambda i:(tpr[i], -fpr[i], ts[i]))
    op = float(ts[ix]) if np.isfinite(ts[ix]) else float(np.nextafter(1.,2.))
    return {"val_F1":float(t), "val_FPR_1pct":op}

def jsonread(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_metrics(path, study=None):
    with path.open(encoding="utf-8-sig",newline="") as h:
        return {(r.get("study",study),r["model"]):r for r in csv.DictReader(h)}

def audit_inputs(args):
    pa, da = jsonread(args.original_results/"audit.json"), jsonread(args.deep_results/"audit.json")
    pm, dm = jsonread(args.original.with_suffix(".manifest.json")), jsonread(args.external.with_suffix(".manifest.json"))
    assert digest(args.original)==pa["input_sha256"]==pm["csv_sha256"]==EXPECTED_P, "PhreshPhish checksum mismatch"
    assert digest(args.external)==da["external_sha256"]==dm["csv_sha256"]==EXPECTED_D, "DeepURLBench checksum mismatch"
    assert da["original_sha256"]==EXPECTED_P and da["manifest"]==dm, "Previous manifest mismatch"
    assert pa["sklearn"]==da["sklearn"]==sklearn.__version__, "Use original .venv"
    assert pa["psl_backend"]==da["psl_backend"]==f.PSL_BACKEND
    # The two core hashes were captured during the original experiment.
    for module in (f,e):
        name=Path(module.__file__).name
        assert digest(module.__file__)==da["architecture"]["core_sha256_after"][name], f"Core changed: {name}; retain original artifact and inspect the difference first."
    assert digest(args.original_results/"metrics.csv")==da["original_metrics_sha256"]
    assert digest(args.original_results/"audit.json")==da["original_audit_sha256"]
    original, orig_load=e.read_data(args.original)
    pt,pv,pe,ps=e.split_data(original,pa["seed"])
    assert orig_load==pa["load"] and ps==pa["split"], "Phresh partition audit mismatch"
    external, dl=p.read_sample(args.external,dm)
    dt,dv,de,ds=p.partition(external,{r["domain"] for r in original})
    assert dl==da["data_audit"] and ds==da["partition_audit"], "Deep partition audit mismatch"
    assert not {r["domain"] for r in original}&{r["domain"] for r in dt+dv+de}, "Corpus overlap"
    legacy=read_metrics(args.original_results/"metrics.csv",P)
    names={"A_cross_dataset_fixed_phresh":A,"B_chronological_archive":B}
    legacy.update({(names[s],m):r for (s,m),r in read_metrics(args.deep_results/"metrics.csv").items()})
    old_op={(names[s],m):r for (s,m),r in read_metrics(args.deep_results/"validation_1pct_FPR_operating_point.csv").items()}
    audit={"protocol":PROTOCOL,"phresh_sha256":EXPECTED_P,"deep_sha256":EXPECTED_D,
        "phresh_manifest":pm,"deep_manifest":dm,"phresh_load":orig_load,"deep_load":dl,
        "phresh_split":ps,"deep_split":ds,"previous_seed_phresh":pa["seed"],"previous_seed_deep":da["seed"],
        "dns_coverage":{name:p.coverage(rows) for name,rows in zip(p.PARTS,(dt,dv,de))},
        "core_sha256":{Path(m.__file__).name:digest(m.__file__) for m in (f,e,p)}}
    return (pt,pv,pe),(dt,dv,de),audit,legacy,old_op

def check_legacy(record, old):
    # Threshold equality and exact confusion counts, with numerical tolerance for ranking metrics.
    for key in ("threshold","tn","fp","fn","tp","roc_auc","average_precision"):
        if abs(float(record[key])-float(old[key]))>1e-7:
            raise RuntimeError(f"Previous LR result mismatch: {record['study']} {record['feature_set']} {record['operating_point']} {key}")

def paired_intervals(y, domains, pred, pairs, iterations, seed):
    # Cluster-level confusion counts. Same domain resampling weights for every
    # classifier on this test set and operating point, no row-wise independence assumption.
    _,g=np.unique(domains,return_inverse=True)
    g=g.reshape(-1)
    n=int(g.max())+1
    keys=list(pred)
    matrix=np.concatenate([np.bincount(4*g+2*y+pred[k],minlength=4*n).reshape(n,4) for k in keys],axis=1).astype(float)
    index={k:i for i,k in enumerate(keys)}
    obs=p.cm_stats(matrix.sum(axis=0).reshape(-1,4))
    rng=np.random.default_rng(seed)
    prob=np.full(n,1/n)
    draws={pair:[] for pair in pairs}
    for offset in range(0,iterations,64):
        weights=rng.multinomial(n,prob,size=min(64,iterations-offset)).astype(float)
        counts=(weights@matrix).reshape(-1,len(keys),4)
        ref=counts[:,0,:]
        valid=(ref[:,0]+ref[:,1]>0)&(ref[:,2]+ref[:,3]>0)
        stats=p.cm_stats(counts[valid])
        for a,b in pairs:
            draws[(a,b)].append(stats[:,index[a],:]-stats[:,index[b],:])
    out=[]
    for a,b in pairs:
        boot=np.concatenate(draws[(a,b)],axis=0)*100
        if len(boot)<100: raise RuntimeError("Insufficient valid cluster replicates")
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        delta=(obs[index[a]]-obs[index[b]])*100
        for j,m in enumerate(p.METRICS):
            out.append(dict(model_a=a,model_b=b,metric=m,difference_pp=float(delta[j]),
                            ci95_low_pp=float(lo[j]),ci95_high_pp=float(hi[j]),valid_replicates=len(boot)))
    return out

def run(ptuple,dtuple,seeds=(2027,2031),iterations=5000,legacy=None,old_op=None):
    pt,pv,pe=ptuple; dt,dv,de=dtuple
    cohorts={"P_train":pt,"P_val":pv,"P_test":pe,"D_train":dt,"D_val":dv,"D_test":de}
    ys={name:p.y(rows) for name,rows in cohorts.items()}
    # Feature extraction is cached once per partition/configuration; same features for all models.
    features={}
    for name,rows in cohorts.items():
        for config in (DNS if name.startswith("D") else LEX):
            features[(name,config)]=p.features(rows,p.CONFIGS[config])
    records=[]; monthly=[]; complete=[]; bootstrap=[]; pred={}
    tests={P:"P_test",A:"D_test",B:"D_test",C:"P_test"}
    complete_ix=np.asarray([not p.ArchivedTTLAnalyzer().analyze(f.ThreatIndicator(r["url"],"local",r["raw"]))["dns_ttl_missing"]
                         and not p.ArchivedIPCountAnalyzer().analyze(f.ThreatIndicator(r["url"],"local",r["raw"]))["dns_ip_count_missing"] for r in de],dtype=bool)
    for source,configs,targets,seed in [("P",LEX,(P,A),seeds[0]),("D",DNS,(B,C),seeds[1])]:
        for config in configs:
            for family in FAMILIES:
                model=classifier(family,seed)
                train=source+"_train"; val=source+"_val"
                model.fit(features[(train,config)],ys[train])
                vprob=model.predict_proba(features[(val,config)])[:,1]
                ts=thresholds(ys[val],vprob)
                settings=json.dumps({k:v for k,v in model.steps[-1][1].get_params().items()},default=str,sort_keys=True)
                for scenario in targets:
                    if scenario==C and config not in LEX: continue
                    tn=tests[scenario]; yy=ys[tn]
                    prob=model.predict_proba(features[(tn,config)])[:,1]
                    for op,threshold in ts.items():
                        vm=p.model_metrics(ys[val],vprob,threshold)
                        tm=p.model_metrics(yy,prob,threshold)
                        assert op!="val_FPR_1pct" or vm["fpr"]<=FPR_CAP+1e-12
                        record=dict(study=scenario,classifier=family,feature_set=config,operating_point=op,
                                    train_n=len(ys[train]),validation_n=len(ys[val]),test_n=len(yy),threshold=threshold,
                                    validation_fpr=vm["fpr"],validation_recall=vm["recall"],validation_f1=vm["f1"],
                                    **tm,parameters=settings)
                        records.append(record)
                        name=f"{family}:{config}"
                        pred.setdefault((scenario,op),{})[name]=(prob>=threshold).astype(int)
                        if legacy and family=="LR":
                            if op=="val_F1" and (scenario,config) in legacy:
                                check_legacy(record,legacy[(scenario,config)])
                            if old_op and op=="val_FPR_1pct" and (scenario,config) in old_op:
                                check_legacy(record,old_op[(scenario,config)])
                        if scenario in (A,B):
                            for month in p.TEST_MONTHS:
                                ix=np.asarray([r["month"]==month for r in de])
                                if len(np.unique(yy[ix]))==2:
                                    monthly.append(dict(study=scenario,classifier=family,feature_set=config,operating_point=op,
                                        month=month,n=int(ix.sum()),threshold=threshold,**p.model_metrics(yy[ix],prob[ix],threshold)))
                        if scenario==B and len(np.unique(yy[complete_ix]))==2:
                            complete.append(dict(study=scenario,classifier=family,feature_set=config,operating_point=op,
                                n=int(complete_ix.sum()),threshold=threshold,**p.model_metrics(yy[complete_ix],prob[complete_ix],threshold)))
                    print(f"{scenario} {family} {config}: F1={p.model_metrics(yy,prob,ts['val_F1'])['f1']:.4f}",flush=True)
    assert len(records)==84
    # Comparisons chosen before the extension runs, conditional on reused held-out samples.
    for (scenario,op),pp in pred.items():
        pairs=[(f"{family}:{p.M3}",f"LR:{p.M3}") for family in ("RF","HGB")]
        if scenario==B:
            for family in FAMILIES:
                pairs.extend([(f"{family}:{p.M4}",f"{family}:{p.M3}"),(f"{family}:{p.M4}",f"{family}:{p.MC}"),
                              (f"{family}:{p.MC}",f"{family}:{p.M3}")])
        test=tests[scenario]
        needed={k for pair in pairs for k in pair}
        pp={k:v for k,v in pp.items() if k in needed}
        print("Paired domain bootstrap:",scenario,op,flush=True)
        rows=paired_intervals(ys[test],[r["domain"] for r in cohorts[test]],pp,pairs,iterations,2034)
        bootstrap.extend([dict(study=scenario,operating_point=op,**r) for r in rows])
    return records,monthly,complete,bootstrap

def summary(records, audit, paired):
    out=["SCRF phase 3 — aggregate results", "Actual environment: "+audit["python"]+"; scikit-learn "+audit["sklearn"],
         "All thresholds selected on source validation; paired intervals exploratory (previously inspected holdouts).",
         "P=Phresh within; A=Phresh to Deep; B=Deep chronological; C=Deep to Phresh.",
         "At the 1% validation cap, observed test FPR is NOT guaranteed <=1%.",
         "", "Combined lexical model (M3):",
         "study                  class  F1%    FPR%   Recall%  low-FPR test FPR%  low-FPR recall%"]
    ix={(r["study"],r["classifier"],r["feature_set"],r["operating_point"]):r for r in records}
    for study in (P,A,B,C):
        for family in FAMILIES:
            a,b=[ix[(study,family,p.M3,o)] for o in ("val_F1","val_FPR_1pct")]
            out.append(f"{study:24} {family:4} {100*a['f1']:6.2f} {100*a['fpr']:6.2f} {100*a['recall']:8.2f} {100*b['fpr']:12.2f} {100*b['recall']:16.2f}")
    out.extend(["","Archived DNS (B only; retrospective, snapshot dates unavailable)",
                "class / model                 F1%      FPR%    low-FPR test FPR%    low-FPR recall%"])
    for family in FAMILIES:
        for model in (p.M3,p.M4,p.MC):
            a,b=[ix[(B,family,model,o)] for o in ("val_F1","val_FPR_1pct")]
            out.append(f"{family:4} {model:26} {100*a['f1']:6.2f} {100*a['fpr']:8.2f} {100*b['fpr']:14.2f} {100*b['recall']:17.2f}")
    out.extend(["","Selected paired F1 effects (percentage points, 95% CI):"])
    for r in paired:
        if r["metric"]=="f1" and r["operating_point"]=="val_F1":
            out.append(f"{r['study']} {r['model_a']} minus {r['model_b']}: {r['difference_pp']:+.2f} [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]")
    return "\n".join(out)+"\n"

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--original",type=Path,default=Path("data/phreshphish_sample.csv"))
    q.add_argument("--external",type=Path,default=Path("data/deepurlbench_phase2.csv"))
    q.add_argument("--original-results",type=Path,default=Path("results/main"))
    q.add_argument("--deep-results",type=Path,default=Path("results/phase2"))
    q.add_argument("--output",type=Path,default=Path("results/phase3"))
    q.add_argument("--bootstrap",type=int,default=5000)
    args=q.parse_args()
    if args.bootstrap<100: q.error("At least 100 replicates.")
    if args.output.exists(): q.error("Output exists; use another path rather than overwrite evidence.")
    pt,dt,audit,legacy,old_op=audit_inputs(args)
    audit.update(python=platform.python_version(),python_full=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,
                 platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),cpu_count=os.cpu_count(),
                 psl_backend=f.PSL_BACKEND,bootstrap_seed=2034,bootstrap_iterations=args.bootstrap,
                 protocol_note="Post-review exploratory extension on reused test sets; no test-driven threshold or hyperparameter optimization. A/C are source transfers, not an isolated time effect. B lexical is chronological by first_seen. DNS is retrospective and may contain post-observation information.",
                 source_sha256={name:digest(Path(__file__).parent/name) for name in
                     ("phase3_evaluate.py","framework.py","experiment.py","phase2_evaluate.py","phase2_analyzers.py","phase2_collect.py")})
    print("Dataset checks and partition verification passed. Python:",audit["python"],"scikit-learn:",audit["sklearn"],flush=True)
    records,monthly,complete,paired=run(pt,dt,(audit["previous_seed_phresh"],audit["previous_seed_deep"]),
                                       args.bootstrap,legacy,old_op)
    # Only write the final results after all previous LR reproduction checks pass.
    args.output.mkdir(parents=True,exist_ok=False)
    p.csv_write(args.output/"metrics.csv",records)
    p.csv_write(args.output/"monthly_metrics.csv",monthly)
    p.csv_write(args.output/"complete_dns_sensitivity.csv",complete)
    p.csv_write(args.output/"paired_bootstrap.csv",paired)
    # pip show / freeze from the same interpreter, not a different system Python.
    # Only selected package metadata and package name/version pairs: no private paths, local install URLs or tokens.
    import importlib.metadata as im
    installed=sorted({(d.metadata.get("Name") or "unknown",d.version) for d in im.distributions()})
    env=f"Python: {sys.version}\n"+"\n".join(f"{n}=={v}" for n,v in installed)+"\n"
    (args.output/"environment.txt").write_text(env,encoding="utf-8")
    audit["original_lr_reproduction"]="All prior P/A/B max-F1 and A/B low-FPR LR confusion counts, thresholds and ranking metrics verified."
    p.write_json(args.output/"audit.json",audit)
    (args.output/"paper_summary.txt").write_text(summary(records,audit,paired),encoding="utf-8")
    files=["metrics.csv","monthly_metrics.csv","complete_dns_sensitivity.csv","paired_bootstrap.csv","environment.txt","audit.json","paper_summary.txt"]
    report=args.output/"IT2027_Phase3_Results.zip"
    with zipfile.ZipFile(report,"w",zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(args.output/name,arcname=name)
    print(summary(records,audit,paired))
    print("Upload only:",report,flush=True)

if __name__=="__main__":
    main()
