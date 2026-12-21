"""Read-only, offline distribution audit. No model fitting, thresholds, or URL visits.
Run in the original project directory with the original .venv.
Only aggregate counts and feature summaries are exported.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

AUDIT_SHA = "651513fff7b53f6f39ee396aa22047b8c5fa0ca701bbb4b41300212d2edd1f02"
def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--original", type=Path, default=Path("data/phreshphish_sample.csv"))
    q.add_argument("--external", type=Path, default=Path("data/deepurlbench_phase2.csv"))
    q.add_argument("--original-results", type=Path, default=Path("results/main"))
    q.add_argument("--deep-results", type=Path, default=Path("results/phase2"))
    q.add_argument("--reference", type=Path, default=Path("results/phase3/audit.json"))
    q.add_argument("--output", type=Path, default=Path("results/rev13_diagnostic"))
    args = q.parse_args()
    require(not args.output.exists(), "Output exists; use a different --output")
    ref_bytes = args.reference.read_bytes()
    require(sha(ref_bytes) == AUDIT_SHA, "Phase3 audit hash mismatch")
    ref = json.loads(ref_bytes)
    for name, expected in ref["source_sha256"].items():
        require(sha(Path(name).read_bytes()) == expected, "Original code changed: " + name)
    import numpy as np
    from sklearn.metrics import roc_auc_score
    import phase3_evaluate as old
    import phase2_evaluate as p
    import experiment as e
    import platform
    import sklearn
    import framework as f
    require(platform.python_version() == ref["python"] and np.__version__ == ref["numpy"]
            and sklearn.__version__ == ref["sklearn"] and f.PSL_BACKEND == ref["psl_backend"],
            "Use original .venv and packaged PSL")
    pt, dt, audit, _, _ = old.audit_inputs(args)
    for key in ("phresh_sha256","deep_sha256","phresh_manifest","deep_manifest","phresh_load",
                "deep_load","phresh_split","deep_split","previous_seed_phresh",
                "previous_seed_deep","dns_coverage"):
        require(audit[key] == ref[key], "Partition audit mismatch: " + key)

    external, load = p.read_sample(args.external, audit["deep_manifest"])
    original, pload = e.read_data(args.original)
    require(load == audit["deep_load"] and pload == audit["phresh_load"], "Source load mismatch")
    months = ("2022-11","2022-12","2023-01","2023-02")
    before = [r for r in external if r["month"] in months]
    after = dt[2]
    require(len(before) == 12000 and len(after) == 8745, "Test size mismatch")
    require({r["url"] for r in after} <= {r["url"] for r in before}, "Test membership mismatch")
    def label(rows):
        return np.asarray(p.y(rows), dtype=int)
    def stats(rows, stage, month, corpus):
        counts=[]
        labels=label(rows)
        for c, cls in ((None, "all"), (0, "benign"), (1, "phishing")):
            subset=rows if c is None else [r for r,y in zip(rows,labels) if y==c]
            d=Counter(r["domain"] for r in subset)
            a=np.asarray(list(d.values()), dtype=float)
            require(len(a)>0, "Empty domain stratum")
            counts.append(dict(corpus=corpus,stage=stage,month=month,cls=cls,
                n=len(subset),domains=len(d),singleton_domains=int((a==1).sum()),
                multi_url_domains=int((a>1).sum()),median_urls_per_domain=float(np.median(a)),
                q95_urls_per_domain=float(np.quantile(a,.95)),max_urls_per_domain=int(a.max()),
                largest_domain_share=float(a.max()/len(subset))))
        return counts
    results=[]
    for stage, rows in (("pre_filter",before),("retained",after)):
        results += stats(rows,stage,"all_test_months","DeepURLBench")
        for month in months:
            ss=[r for r in rows if r["month"]==month]
            yy=label(ss)
            if stage=="pre_filter":
                require((yy==0).sum()==(yy==1).sum()==1500,"Monthly input mismatch")
            else:
                st=ref["deep_split"]["test_months"][month]
                require(int((yy==0).sum())==st["benign"] and int((yy==1).sum())==st["phishing"]
                    and len({r["domain"] for r in ss})==st["registered_domains"],"Monthly audit mismatch")
            results += stats(ss,stage,month,"DeepURLBench")
    require(sum(r["n"] for r in results if r["stage"]=="retained" and r["month"]=="all_test_months" and r["cls"]=="all")==8745,"Total mismatch")
    # Phresh has no verified comparable observation month in this sample.
    pd=[r for r in original if r["split"]=="train"]
    results += stats(pd,"pre_filter","development","PhreshPhish")
    results += stats(pt[0]+pt[1],"retained","development","PhreshPhish")
    results += stats(pt[2],"retained","test","PhreshPhish")
    # Compare the nine exact original M2 host features class-conditionally.
    # KS is a descriptive ECDF distance, NOT a significance test. Univariate
    # AUC uses raw feature direction identically in both cohorts; no fitting.
    source, target = dt[1], pt[2]
    ys, yt=label(source),label(target)
    xs=list(p.features(source,p.CONFIGS[p.M2]))
    xt=list(p.features(target,p.CONFIGS[p.M2]))
    keys=sorted(xs[0])
    require(len(keys)==9 and all(set(x)==set(keys) for x in xs+xt),"M2 schema mismatch")
    def ks(a,b):
        grid=np.unique(np.concatenate((a,b)))
        return float(np.max(np.abs(np.searchsorted(np.sort(a),grid,side="right")/len(a)
                      -np.searchsorted(np.sort(b),grid,side="right")/len(b))))
    def summ(a,prefix):
        return {prefix+"_n":len(a), **{prefix+"_"+k:float(v) for k,v in zip(
            ("min","q1","median","q3","max"),np.quantile(a,[0,.25,.5,.75,1]))},
            prefix+"_mean":float(a.mean())}
    shifts=[]
    for feat in keys:
        a=np.asarray([r[feat] for r in xs],float)
        b=np.asarray([r[feat] for r in xt],float)
        require(np.isfinite(a).all() and np.isfinite(b).all(),"Nonfinite M2 feature")
        sa,ta=float(roc_auc_score(ys,a)),float(roc_auc_score(yt,b))
        for c,cls in ((0,"benign"),(1,"phishing")):
            aa=a[ys==c]; bb=b[yt==c]
            shifts.append(dict(feature=feat,cls=cls,ks_distance=ks(aa,bb),
                raw_feature_auc_deep_validation=sa,raw_feature_auc_phresh_test=ta,
                **summ(aa,"deep_val"),**summ(bb,"phresh_test")))
    args.output.mkdir(parents=True)
    write_csv(args.output/"domain_distribution.csv",results)
    write_csv(args.output/"host_feature_shift.csv",shifts)
    (args.output/"verification.json").write_text(json.dumps({
        "audit_sha256":AUDIT_SHA,"input_hashes_verified":True,"partition_audits_verified":True,
        "refits":0,"threshold_changes":0,"network_requests":0,
        "interpretation":"Exploratory descriptive analysis of fixed inspected cohorts; no causal inference.",
        "source_host_shift":"DeepURLBench validation","target_host_shift":"PhreshPhish test"
    },indent=2),encoding="utf-8")
    z=args.output/"IT2027_Rev13_Diagnostic_Results.zip"
    with ZipFile(z,"x",ZIP_DEFLATED) as out:
        for name in ("domain_distribution.csv","host_feature_shift.csv","verification.json"):
            out.write(args.output/name,name)
    print("Verified aggregate-only diagnostics:",z)
if __name__=="__main__":
    main()
