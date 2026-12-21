"""Read-only exploratory host-feature audit on the exact Rev14/Rev15 cohorts.
No model fitting, threshold selection, network requests, or raw URLs in outputs.
Run from the original project directory using the original .venv.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile, ZIP_DEFLATED

AUDIT_SHA = "651513fff7b53f6f39ee396aa22047b8c5fa0ca701bbb4b41300212d2edd1f02"
FEATURES = ("host_digit_fraction", "host_entropy")
SCHEMA = {"host_length", "host_entropy", "host_digit_fraction", "host_hyphens",
          "host_label_count", "registered_domain_length", "subdomain_length",
          "has_punycode", "ip_literal"}
LEGACY = {
    "Deep_validation": {"host_digit_fraction": 0.9320336321172934,
                        "host_entropy": 0.9208734294920314},
    "Phresh_test": {"host_digit_fraction": 0.60199575,
                    "host_entropy": 0.738583625},
}
CAPS = (1, 5, 10)
TOP_K = (1, 5, 10, 20)
CAP_SEED = 2036
LABELS = {"0": 0, "1": 1, "benign": 0, "legitimate": 0,
          "phishing": 1, "phish": 1}

class AuditError(RuntimeError):
    pass

def require(ok, message):
    if not ok:
        raise AuditError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def auc_pairs(labels, scores):
    """Independent Mann–Whitney AUC, high score means phishing, half credit for ties."""
    pairs = sorted(zip(scores, labels), key=lambda p: p[0])
    positives, negatives = sum(labels), len(labels)-sum(labels)
    require(positives > 0 and negatives > 0, "AUC requires both classes")
    benign_below = wins_twice = 0
    for _, group in itertools.groupby(pairs, key=lambda p: p[0]):
        group = list(group)
        pos = sum(y for _, y in group)
        neg = len(group)-pos
        wins_twice += 2*pos*benign_below + pos*neg
        benign_below += neg
    return wins_twice/(2*positives*negatives)

def direct_scores(url):
    h = urlsplit(url).hostname
    require(h is not None, "Missing hostname")
    h = h.rstrip(".").lower().encode("idna").decode("ascii")
    return {
        "host_digit_fraction": sum(ch.isdigit() for ch in h)/max(1,len(h)),
        "host_entropy": -math.fsum((n/len(h))*math.log2(n/len(h))
                                  for n in Counter(h).values()) if h else 0.0,
    }

def concentration(rows, labels):
    result = {}
    for name, cls in (("all", None), ("phishing", 1), ("benign", 0)):
        counts = Counter(r["domain"] for r,y in zip(rows,labels) if cls is None or y==cls)
        sizes = sorted(counts.values(), reverse=True); total = sum(sizes)
        require(total > 0, "Empty concentration stratum")
        result[name] = {"urls": total, "domains": len(counts),
                        "largest_domain_urls": sizes[0],
                        "unique_domains_with_one_url": sum(n==1 for n in sizes),
                        "top_k": {str(k):{"urls":sum(sizes[:k]),
                                         "share":sum(sizes[:k])/total}
                                  for k in TOP_K}}
    return result

def nested_caps(rows, labels, cap):
    """Cap total URLs/domain across classes, label-blind deterministic hash order."""
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["domain"]].append(i)
    chosen = []
    for group in groups.values():
        rank = lambda i: (sha(f"{CAP_SEED}|{rows[i]['url']}".encode("utf-8")), rows[i]["url"])
        chosen.extend(sorted(group,key=rank)[:cap])
    chosen.sort()
    require(max(Counter(rows[i]["domain"] for i in chosen).values())<=cap, "Cap failure")
    return chosen

def read_raw(path, framework):
    by = {}; columns = None; labels = Counter()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rd = csv.DictReader(handle)
        columns = rd.fieldnames
        require(columns is not None and {"url","label"} <= set(columns), "Input URL/label columns absent")
        for raw in rd:
            label = LABELS.get(str(raw["label"]).strip().lower())
            require(label is not None, "Unrecognized raw CSV binary class label")
            url = raw["url"].strip()
            key = framework.normalized_url(url)
            require(key not in by, "Duplicate canonical URL in original audited CSV")
            by[key] = (label, raw)
            labels[str(raw["label"]).strip().lower()] += 1
    return by, columns, dict(labels)

def audit(args, report):
    report["stage"]="hash checks"
    ref_bytes=args.reference.read_bytes()
    require(sha(ref_bytes)==AUDIT_SHA, "Phase3 audit SHA mismatch")
    ref=json.loads(ref_bytes)
    for name,expected in ref["source_sha256"].items():
        require(digest_file(Path(name))==expected,"Original code changed: "+name)
    require(digest_file(args.original)==ref["phresh_sha256"],"Phresh CSV SHA mismatch")
    require(digest_file(args.external)==ref["deep_sha256"],"Deep CSV SHA mismatch")
    report["source_hashes_verified"]=True
    report["input_hashes_verified"]=True
    import numpy as np
    from sklearn.metrics import roc_auc_score
    import sklearn
    import framework as f
    import phase2_evaluate as p
    import phase3_evaluate as old
    require(platform.python_version()==ref["python"] and np.__version__==ref["numpy"]
            and sklearn.__version__==ref["sklearn"] and f.PSL_BACKEND==ref["psl_backend"],
            "Use original .venv and packaged PSL")
    report["stage"]="reproduce exact original memberships"
    pt,dt,replayed,_,_=old.audit_inputs(args)
    for key in ("phresh_sha256","deep_sha256","phresh_manifest","deep_manifest","phresh_load",
                "deep_load","phresh_split","deep_split","previous_seed_phresh",
                "previous_seed_deep","dns_coverage"):
        require(replayed[key]==ref[key],"Partition audit mismatch: "+key)
    report["partition_audits_verified"]=True
    report["stage"]="independent raw CSV labels and overlap audit"
    rawp,pcols,plabels=read_raw(args.original,f)
    rawd,dcols,dlabels=read_raw(args.external,f)
    report["csv_columns"]={"Phresh":pcols,"Deep":dcols}
    report["raw_csv_label_counts"]={"Phresh":plabels,"Deep":dlabels}
    cohorts = {**{"Phresh_"+n:rows for n,rows in zip(("train","validation","test"),pt)},
               **{"Deep_"+n:rows for n,rows in zip(("train","validation","test"),dt)}}
    domains={}; canonical={}; ys={}; audit_counts={}
    for name,rows in cohorts.items():
        is_d=name.startswith("Deep")
        part=name.split("_",1)[1]
        y=np.asarray(p.y(rows))
        require(y.ndim==1 and len(y)==len(rows) and set(y.tolist())=={0,1},
                "Unexpected binary labels: "+name)
        y=[int(v) for v in y]
        rawdict=rawd if is_d else rawp
        keys=[]; dom=[]
        for r,label in zip(rows,y):
            key=f.normalized_url(r["url"]); keys.append(key)
            d=f.registered_domain(f.host_name(r["url"]));dom.append(d)
            require(r["domain"]==d,"Registered-domain mismatch: "+name)
            require(key in rawdict,"Partition URL missing from original CSV: "+name)
            original_label,raw=rawdict[key]
            require(original_label==label and int(r["label"])==label,
                    "CSV versus analysis label mismatch: "+name)
            require(raw["url"].strip()==r["url"],"Raw URL mismatch: "+name)
            if not is_d:
                require(raw["source_split"].strip().lower()==("test" if part=="test" else "train"),
                        "Phresh official split violation: "+name)
            else:
                # Reconcile observed month with original metadata where timestamp available.
                month=r["month"]
                dates=[str(raw[k]).strip() for k in ("first_seen","month") if k in raw and raw[k]]
                require(dates and all(v[:7]==month for v in dates),
                        "Cannot verify original Deep observation month: "+name)
        require(len(set(keys))==len(keys),"Canonical URL duplication within "+name)
        record=ref["deep_split" if is_d else "phresh_split"]["partitions"][part]
        require(len(rows)==record["n"] and sum(y)==record["phishing" if is_d else "phish"]
                and len(rows)-sum(y)==record["benign"]
                and len(set(dom))==record["registered_domains" if is_d else "domains"],
                "Independent split counts mismatch: "+name)
        if is_d:
            monthset=sorted({r["month"] for r in rows})
            require(monthset[0]==record["min_month"] and monthset[-1]==record["max_month"],
                    "Deep chronology mismatch: "+name)
        domains[name]=set(dom); canonical[name]=set(keys); ys[name]=y
        audit_counts[name]={"n":len(y),"phishing":sum(y),"benign":len(y)-sum(y),
                            "domains":len(domains[name])}
    report["cohort_counts"]=audit_counts
    overlap=[]
    for a,b in itertools.combinations(cohorts,2):
        overlap.append({"a":a,"b":b,"common_domains":len(domains[a]&domains[b]),
                        "common_canonical_urls":len(canonical[a]&canonical[b])})
    report["partition_pairs"]=overlap
    require(all(x["common_domains"]==x["common_canonical_urls"]==0 for x in overlap),
            "Domain or URL overlap across original analysis partitions")
    require(max(r["month"] for r in dt[0])<min(r["month"] for r in dt[1])
            and max(r["month"] for r in dt[1])<min(r["month"] for r in dt[2]),
            "Deep chronology violates train/validation/test order")
    report["raw_labels_and_partitions_verified"]=True
    report["stage"]="raw feature extraction and AUC"
    results={}; score_cache={}; mismatches=[]
    for name in ("Deep_train","Deep_validation","Deep_test","Phresh_test"):
        rows=cohorts[name]; y=ys[name]
        x=list(p.features(rows,p.CONFIGS[p.M2]))
        require(len(x)==len(y) and all(set(r)==SCHEMA for r in x),
                "M2 columns/order cardinality mismatch: "+name)
        expected=[direct_scores(r["url"]) for r in rows]
        result={};scores={}
        for feat in FEATURES:
            sc=[float(r[feat]) for r in x]
            require(all(math.isfinite(z) for z in sc),"Nonfinite raw scores: "+name+" "+feat)
            diff=max(abs(a-b[feat]) for a,b in zip(sc,expected))
            require(diff<=1e-12,"Independent hostname formula or ordering mismatch: "+name+" "+feat)
            a=float(roc_auc_score(y,sc)); b=auc_pairs(y,sc)
            require(abs(a-b)<=1e-12,"Independent pairwise AUC mismatch: "+name+" "+feat)
            result[feat]={"auc":a,"independent_pairwise_auc":b,
                          "max_formula_abs_difference":diff}
            if name in LEGACY:
                before=LEGACY[name][feat]
                result[feat]["rev13_auc"]=before
                if abs(a-before)>1e-12:
                    mismatches.append({"cohort":name,"feature":feat,
                                       "old_auc":before,"new_auc":a})
            scores[feat]=sc
        results[name]=result;score_cache[name]=scores
    report["raw_auc"]=results
    report["legacy_discrepancies"]=mismatches
    require(not mismatches,"Previously reported raw-feature AUC disagrees")
    report["stage"]="Deep validation domain multiplicity"
    name="Deep_validation"; rows=cohorts[name]; y=ys[name]
    report["deep_validation_domain_concentration"]=concentration(rows,y)
    caps={}
    for cap in CAPS:
        ix=nested_caps(rows,y,cap); yy=[y[i] for i in ix]
        rec={"n":len(ix),"phishing":sum(yy),"benign":len(ix)-sum(yy),
             "domains":len({rows[i]["domain"] for i in ix}),
             "auc":{}}
        for feat in FEATURES:
            ss=[score_cache[name][feat][i] for i in ix]
            if 0<sum(yy)<len(yy):
                a=float(roc_auc_score(yy,ss))
                require(abs(a-auc_pairs(yy,ss))<=1e-12,"Independent capped AUC mismatch")
                rec["auc"][feat]=a
            else:
                rec["auc"][feat]=None
        caps[str(cap)]=rec
    report["deep_validation_capped_auc"]=caps
    report["stage"]="complete"
    report["status"]="PASS"
    report["limitations"]=[
        "Checks original frozen local CSV labels and source code hashes, not independent upstream ground truth.",
        "No URL/domain overlap across retained partitions does not rule out campaign, source or labeling artifacts.",
        "Lexical host-only AUC and capped validation AUC are exploratory on already inspected cohorts.",
        "Domain cap is applied jointly to both classes and is not a model or a threshold intervention.",
    ]

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--original",type=Path,default=Path("data/phreshphish_sample.csv"))
    q.add_argument("--external",type=Path,default=Path("data/deepurlbench_phase2.csv"))
    q.add_argument("--original-results",type=Path,default=Path("results/main"))
    q.add_argument("--deep-results",type=Path,default=Path("results/phase2"))
    q.add_argument("--reference",type=Path,default=Path("results/phase3/audit.json"))
    q.add_argument("--output",type=Path,default=Path("results/rev16_host_audit"))
    args=q.parse_args()
    require(not args.output.exists(),"Output exists; choose a fresh --output")
    report={"status":"FAIL","audit_sha256":AUDIT_SHA,
            "score_direction":"raw feature values, higher score => phishing (1); never flipped",
            "cap_definition":"joint cap of total URLs per registered domain; both classes; label-blind hash priority",
            "cap_seed":CAP_SEED,"model_fits":0,"threshold_changes":0,"network_requests":0}
    try:
        audit(args, report)
    except Exception as err:
        report["error_type"]=type(err).__name__
        # All own require() errors are plain non-identifying diagnostic strings.
        # Do not export third-party exception payloads that may include raw URLs.
        report["error"]=str(err) if isinstance(err,AuditError) else "Check failed; see stage and local terminal for details."
        print("STOP:",type(err).__name__,"during",report.get("stage"))
        if isinstance(err,(RuntimeError,AssertionError)):
            print(str(err))
    args.output.mkdir(parents=True)
    path=args.output/"host_audit_results.json"
    with path.open("x",encoding="utf-8") as h:
        json.dump(report,h,indent=2,allow_nan=False)
        h.write("\n")
    z=args.output/"IT2027_Rev16_Host_Audit_Results.zip"
    with ZipFile(z,"x",ZIP_DEFLATED) as h:
        h.write(path,path.name)
    print("Audit result:",report["status"],z)
    if report["status"]=="PASS":
        for name,rec in report["raw_auc"].items():
            print(name,{f:round(v["auc"],6) for f,v in rec.items()})
        for cap,rec in report["deep_validation_capped_auc"].items():
            print("Cap",cap,"n",rec["n"],"AUC",rec["auc"])
    else:
        raise SystemExit(1)

if __name__=="__main__":
    main()
