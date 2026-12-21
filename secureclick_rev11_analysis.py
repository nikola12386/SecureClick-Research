"""Offline Rev11 sensitivity and paired F1 audit.

Run beside the original phase3_evaluate.py, phase2_evaluate.py,
secureclick_final_extension.py and original project files, in the original venv.

By default NO model is fitted. Existing score cache can be supplied with
--scores-cache. If unavailable, explicitly authorize only fixed, necessary
source-training fits with --refit-missing. No test-based tuning; the
highest observed lexical F1 comparator is descriptive and chosen post hoc.
No network access or URL visits. Only aggregate results go in the upload ZIP.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
import zipfile
from pathlib import Path
from collections import defaultdict

METRICS_SHA = "a4fd1470c991ee515c1f3bb1167cb7894e3d4c46e6b18399911c02f191e32fb4"
BOOT_SEED, CAP_SEED, N_BOOT = 2034, 2035, 5000
CAPS = (1, 5, 10)
CHAR = "CHAR_TFIDF_3_5"

def require(x, msg):
    if not x:
        raise RuntimeError(msg)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def read_entry(path, name):
    if path.is_dir():
        return (path / name).read_bytes()
    with zipfile.ZipFile(path) as z:
        return z.read(name)

def write_csv(path, rows):
    require(bool(rows), f"Empty output {path}")
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def write_json(path, x):
    with path.open("x", encoding="utf-8") as f:
        json.dump(x, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

def sig(rows):
    # Identity check on exact original order, labels, and registered domains.
    # Only a digest of local identifiers is exported.
    h=hashlib.sha256()
    for r in rows:
        h.update(json.dumps([r["url"],r["domain"]], ensure_ascii=False,
                            separators=(",",":")).encode("utf-8")+b"\n")
    return h.hexdigest()

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--original",type=Path,default=Path("data/phreshphish_sample.csv"))
    q.add_argument("--external",type=Path,default=Path("data/deepurlbench_phase2.csv"))
    q.add_argument("--original-results",type=Path,default=Path("results/main"))
    q.add_argument("--deep-results",type=Path,default=Path("results/phase2"))
    q.add_argument("--reference",type=Path,default=Path("results/phase3"))
    q.add_argument("--extension",type=Path,default=Path("results/final_extension"),
                   help="Exact approved final extension folder or IT2027_Final_Audit_Results.zip")
    q.add_argument("--output",type=Path,default=Path("results/rev11_analysis"))
    q.add_argument("--scores-cache",type=Path,
                   help="Existing exact-aligned NPZ made by this script; no pickled data")
    q.add_argument("--refit-missing",action="store_true",
                   help="Explicitly allow only missing fixed original source fits")
    args=q.parse_args()
    require(not args.output.exists(),"Output already exists; choose a new output folder")
    import secureclick_final_extension as ext
    archive=ext.read_reference(args.reference)
    _,prior,_,continuation=ext.approved_replay(args.extension,archive)
    b=read_entry(args.extension,"all_metrics_with_ap.csv")
    require(digest(b)==METRICS_SHA,"Final extension metrics differ from reviewed archive")
    rows=list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
    by={(r["study"],r["classifier"],r["feature_set"],r["operating_point"]):r for r in rows}
    require(len(by)==100,"Unexpected or duplicate metrics")
    audit=json.loads(archive["audit.json"])
    root=Path(__file__).resolve().parent
    for n,h in audit["source_sha256"].items():
        require(ext.sha(root/n)==h,"Original source differs: "+n)
    require(ext.sha(args.original)==audit["phresh_sha256"] and ext.sha(args.external)==audit["deep_sha256"],
            "Input CSV checksum mismatch")
    import phase3_evaluate as original
    import phase2_evaluate as p
    import framework as f
    import numpy as np
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    require(platform.python_version()==audit["python"] and sklearn.__version__==audit["sklearn"]
            and np.__version__==audit["numpy"] and f.PSL_BACKEND==audit["psl_backend"],
            "Original Python/scikit-learn/NumPy/PSL environment required")
    pt,dt,a,_,_=original.audit_inputs(args)
    for k in ("phresh_sha256","deep_sha256","phresh_manifest","deep_manifest","phresh_load","deep_load",
              "phresh_split","deep_split","previous_seed_phresh","previous_seed_deep","dns_coverage"):
        require(a[k]==audit[k],f"Original audit mismatch: {k}")
    require(prior["partitions"]=={"PhreshPhish":a["phresh_split"],"DeepURLBench":a["deep_split"]},
            "Original partition audit mismatch")
    ptr,pv,pe=pt; dtr,dv,de=dt
    sources={"P":(ptr,pv,a["previous_seed_phresh"]), "D":(dtr,dv,a["previous_seed_deep"])}
    studies=(original.P,original.A,original.B,original.C)
    source={original.P:"P",original.A:"P",original.B:"D",original.C:"D"}
    targets={original.P:pe,original.A:de,original.B:de,original.C:pe}
    fs=(p.M1,p.M2,p.M3)
    comp={}
    for s in studies:
        candidates=[r for r in rows if r["study"]==s and r["operating_point"]=="val_F1"
                    and r["feature_set"] in fs]
        require(len(candidates)==9,"Missing lexical candidates")
        best=max(candidates,key=lambda r:float(r["f1"]))
        comp[s]=[("RF/M3",("RF",p.M3)),("HGB/M3",("HGB",p.M3)),
                 ("observed_best_lexical",(best["classifier"],best["feature_set"]))]
    needs=defaultdict(set)
    for s in studies:
        for _,k in comp[s]+[("char",("LR",CHAR))]:
            needs[(source[s],*k)].add(s)
    needs[("D","HGB",p.M4)].add(original.B)
    # Cache has one validation score array per fixed source fit, and target
    # arrays only where required. Key ordering is stable and verified.
    def vkey(src,cl,feat): return f"{src}__{cl}__{feat}__validation"
    def tkey(src,cl,feat,study): return f"{src}__{cl}__{feat}__{study}__test"
    expected={}
    for (src,cl,feat),ss in needs.items():
        expected[vkey(src,cl,feat)]=sources[src][1]
        for s in sorted(ss): expected[tkey(src,cl,feat,s)]=targets[s]
    identity={k:{"n":len(rs),"ordered_cohort_sha256":sig(rs),
                 "labels_sha256":digest(np.asarray(p.y(rs),dtype=np.int8).tobytes())}
              for k,rs in sorted(expected.items())}
    cache_meta={"protocol":"SecureClick_Rev11_scores_v1","reference_metrics_sha256":METRICS_SHA,
                "source_sha256":audit["source_sha256"],"identities":identity}
    scores={}
    if args.scores_cache:
        with np.load(args.scores_cache,allow_pickle=False) as saved:
            require(json.loads(str(saved["metadata"].item()))==cache_meta,"Score cache cohort/code identity mismatch")
            for k in saved.files:
                if k=="metadata": continue
                require(k in expected,"Unknown score cache key")
                scores[k]=np.array(saved[k],dtype=float,copy=True)
    def valid_score(k,values):
        require(values.shape==(len(expected[k]),) and np.isfinite(values).all()
                and ((values>=0)&(values<=1)).all(),"Invalid score array: "+k)
    for k,v in scores.items(): valid_score(k,v)
    missing=set(expected)-set(scores)
    if missing and not args.refit_missing:
        raise RuntimeError("Necessary scores not available in a validated aligned cache. "
                           "No models fitted. Re-run with --refit-missing if original predictions were not retained.")
    trained=[]
    feat_cache={}
    def model_input(rs,feat):
        if feat==CHAR: return [r["url"] for r in rs]
        k=(id(rs),feat)
        if k not in feat_cache: feat_cache[k]=p.features(rs,p.CONFIGS[feat])
        return feat_cache[k]
    for (src,cl,feat),ss in sorted(needs.items()):
        train,val,seed=sources[src]
        keys=[vkey(src,cl,feat)]+[tkey(src,cl,feat,s) for s in sorted(ss)]
        if all(k in scores for k in keys): continue
        # Need a full fixed source fit only where at least one needed score
        # array was not retained. Do not mix two fits for the same model.
        print(f"Required fixed source fit: {src} {cl}/{feat}",flush=True)
        if feat==CHAR:
            m=make_pipeline(TfidfVectorizer(**ext.NGRAM_SETTINGS),
                            LogisticRegression(max_iter=2000,random_state=seed))
        else: m=original.classifier(cl,seed)
        m.fit(model_input(train,feat),p.y(train))
        if feat==CHAR:
            lr=m.steps[-1][1]
            require(int(np.max(lr.n_iter_))<lr.max_iter,"Character baseline did not converge")
        for k in keys:
            rs=expected[k]
            scores[k]=np.asarray(m.predict_proba(model_input(rs,feat))[:,1],dtype=float)
            valid_score(k,scores[k])
        trained.append(f"{src}:{cl}:{feat}")
        del m
    # Every recovered fixed fit must match the frozen reference results before
    # any additional inference. Thresholds are NOT selected on test.
    checks=0
    for (src,cl,feat),ss in sorted(needs.items()):
        vp=scores[vkey(src,cl,feat)]
        vy=np.asarray(p.y(sources[src][1]),dtype=int)
        thresholds=original.thresholds(vy,vp)
        for s in sorted(ss):
            tp=scores[tkey(src,cl,feat,s)]
            ty=np.asarray(p.y(targets[s]),dtype=int)
            for op,t in thresholds.items():
                r=by[(s,cl,feat,op)]
                require(math.isclose(t,float(r["threshold"]),rel_tol=1e-10,abs_tol=1e-11),
                        f"Frozen validation threshold mismatch: {s} {cl} {feat} {op}")
                vm=p.model_metrics(vy,vp,t); tm=p.model_metrics(ty,tp,t)
                for k in ("tn","fp","fn","tp"):
                    require(int(tm[k])==int(r[k]),f"Confusion mismatch: {s} {cl} {feat} {op} {k}")
                for k in ("f1","fpr","recall","roc_auc","average_precision"):
                    require(f"{100*float(tm[k]):.2f}"==f"{100*float(r[k]):.2f}",
                            f"Published number mismatch: {s} {cl} {feat} {op} {k}")
                for k in ("f1","fpr","recall"):
                    require(math.isclose(vm[k],float(r["validation_"+k]),rel_tol=1e-10,abs_tol=1e-11),
                            f"Validation mismatch: {s} {cl} {feat} {op} {k}")
                checks+=1
    print("Fixed results match archived thresholds, counts and displayed metrics.",flush=True)
    # Reference original AP, not just replay, for EVERY matched row in the
    # original archived aggregates. This verifies published precision.
    ap_rows=0; ap_max=0.; mismatches=[]
    for name in ("metrics.csv","monthly_metrics.csv","complete_dns_sensitivity.csv"):
        old=ext.csv_read(archive[name])
        new=ext.csv_read(read_entry(args.extension,"reproduced_"+name))
        keys=ext.KEYS[name]
        oldidx={tuple(r[k] for k in keys):r for r in old}
        require(set(oldidx)=={tuple(r[k] for k in keys) for r in new},"AP row keys mismatch")
        for r in new:
            key=tuple(r[k] for k in keys); x=float(r["average_precision"]); y=float(oldidx[key]["average_precision"])
            ap_rows+=1; ap_max=max(ap_max,abs(x-y)*100)
            if f"{100*x:.2f}"!=f"{100*y:.2f}": mismatches.append([name,*key,x,y])
    require(not mismatches,"Displayed AP mismatch: "+repr(mismatches))
    # Original paired bootstrap, same resampling rule and seed, primary F1
    # operating point. Observed-best comparison is conditional and post hoc.
    paired=[]
    for s in studies:
        src=source[s]; yy=np.asarray(p.y(targets[s]),dtype=int)
        predictions={}
        for cl,feat in sorted({("LR",CHAR),*(k for _,k in comp[s])}):
            frozen=float(by[(s,cl,feat,"val_F1")]["threshold"])
            predictions[f"{cl}:{feat}"]=(scores[tkey(src,cl,feat,s)]>=frozen).astype(int)
        cname=f"LR:{CHAR}"
        pairs=list(dict.fromkeys((cname,f"{cl}:{feat}") for _,(cl,feat) in comp[s]))
        boot=original.paired_intervals(yy,[r["domain"] for r in targets[s]],
                                       predictions,pairs,N_BOOT,BOOT_SEED)
        index={(r["model_a"],r["model_b"]):r for r in boot if r["metric"]=="f1"}
        for role,(cl,feat) in comp[s]:
            row=index[(cname,f"{cl}:{feat}")]
            paired.append({"study":s,"comparator_role":role,"comparator":f"{cl}:{feat}",
                           "f1_ngram_pct":100*float(by[(s,"LR",CHAR,"val_F1")]["f1"]),
                           "f1_comparator_pct":100*float(by[(s,cl,feat,"val_F1")]["f1"]),
                           "difference_pp":float(row["difference_pp"]),
                           "ci95_low_pp":float(row["ci95_low_pp"]),"ci95_high_pp":float(row["ci95_high_pp"]),
                           "valid_replicates":int(row["valid_replicates"]),
                           "post_hoc_best_comparator":role=="observed_best_lexical"})
    # Prespecified cap sweep. Keep ALL validation phishing URLs. For each
    # benign domain draw one random ordering and use nested prefixes of 1,5,10.
    # No test record is removed; only the validation selected threshold changes.
    vy=np.asarray(p.y(dv),dtype=int); ty=np.asarray(p.y(de),dtype=int)
    vp=scores[vkey("D","HGB",p.M4)]
    tp=scores[tkey("D","HGB",p.M4,original.B)]
    pos=np.flatnonzero(vy==1); neg=np.flatnonzero(vy==0)
    require(len(neg)==2620 and len(pos)==2824,"Unexpected validation class counts")
    blockers=neg[vp[neg]>float(vp[pos].max())]
    require(len(blockers)==44 and len({dv[i]["domain"] for i in blockers})==1
            and math.isclose(float(vp[pos].max()),.9964129161510411,rel_tol=1e-12,abs_tol=1e-12),
            "Blocking domain diagnostic mismatch")
    groups=defaultdict(list)
    for i in neg: groups[dv[i]["domain"]].append(int(i))
    rng=np.random.default_rng(CAP_SEED)
    ordering={domain:rng.permutation(groups[domain]) for domain in sorted(groups)}
    cap_rows=[]
    flags={}
    for cap in (None,*CAPS):
        keep_neg=neg if cap is None else np.concatenate([v[:cap] for v in ordering.values()])
        ix=np.sort(np.concatenate((pos,keep_neg)))
        t=original.thresholds(vy[ix],vp[ix])["val_FPR_1pct"]
        vm=p.model_metrics(vy[ix],vp[ix],t)
        tm=p.model_metrics(ty,tp,t)
        full_val=p.model_metrics(vy,vp,t)
        require(vm["fpr"]<=original.FPR_CAP+1e-12,"Capped validation FPR violated")
        cap_rows.append({"benign_urls_per_domain_cap":"uncapped" if cap is None else cap,
                         "seed":CAP_SEED,"n_val_benign":len(keep_neg),"n_val_phishing":len(pos),
                         "n_val_benign_domains":len(groups),"blockers_retained":int(np.isin(blockers,keep_neg).sum()),
                         "threshold":float(t),"validation_recall":float(vm["recall"]),
                         "validation_fpr":float(vm["fpr"]),"validation_tp":int(vm["tp"]),
                         "validation_fp":int(vm["fp"]),"uncapped_validation_fpr":float(full_val["fpr"]),
                         "n_test_benign":int((ty==0).sum()),"n_test_phishing":int((ty==1).sum()),
                         "test_recall":float(tm["recall"]),"test_fpr":float(tm["fpr"]),
                         "test_tp":int(tm["tp"]),"test_fp":int(tm["fp"])})
    # Archive has no category or provider evidence; raw domain strings and
    # lexical intuition are not sufficient evidence of hosting/CDN/shortener.
    domain_report={"n_blocking_urls":len(blockers),"distinct_registered_domains":1,
                   "raw_field_names":sorted({k for i in blockers for k in dv[i]["raw"]}),
                   "domain_type":"not reliably identifiable from available archived metadata",
                   "method":"Offline archived fields only; no DNS, HTTP or other network queries.",
                   "no_raw_domain_disclosure":True}
    args.output.mkdir(parents=True)
    # Keep the exact local score cache for future reanalysis; it is NOT zipped.
    np.savez_compressed(args.output/"rev11_scores_local.npz",
                        metadata=np.array(json.dumps(cache_meta,sort_keys=True)),**scores)
    write_csv(args.output/"rev11_ngram_paired_f1.csv",paired)
    write_csv(args.output/"rev11_domain_caps.csv",cap_rows)
    write_json(args.output/"rev11_domain_type.json",domain_report)
    write_json(args.output/"rev11_verification.json",{
        "status":"PASS","scope":"Exploratory on original inspected test cohorts",
        "bootstrap_seed":BOOT_SEED,"bootstrap_iterations":N_BOOT,
        "cap_seed":CAP_SEED,"caps":[1,5,10],"test_unchanged":True,
        "fixed_refits":trained,"fixed_reference_rows_verified":checks,"full_ap_rows_checked":ap_rows,
        "max_ap_display_audit_difference_pp":ap_max,"displayed_ap_mismatches":mismatches,
        "published_strict_gate_status":continuation["original_strict_reproduction_status"],
        "comparator_selected_post_hoc":True,"source_and_cohort_checks_pass":True,
        "no_network_requests":True,"reference_metrics_sha256":METRICS_SHA})
    files=["rev11_ngram_paired_f1.csv","rev11_domain_caps.csv","rev11_domain_type.json","rev11_verification.json"]
    with zipfile.ZipFile(args.output/"IT2027_Rev11_Analysis_Results.zip","x",zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(args.output/n,n)
    print("SUCCESS. Upload only:",args.output/"IT2027_Rev11_Analysis_Results.zip",flush=True)

if __name__=="__main__":
    try: main()
    except (RuntimeError,AssertionError,FileNotFoundError,ImportError,KeyError,ValueError) as exc:
        print("STOP:",str(exc),file=sys.stderr,flush=True)
        sys.exit(1)
