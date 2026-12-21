"""Create a reproducible bounded sample of public benchmark metadata.
No URLs are visited; no HTML is saved. Requires network and requirements-download.txt."""
import argparse, csv, json, random, hashlib
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from datasets import load_dataset
from huggingface_hub import HfApi

DATASET="phreshphish/phreshphish"
COLS=["sha256","url","label","date"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",default="data/phreshphish_sample.csv")
    p.add_argument("--train-per-class",type=int,default=3000)
    p.add_argument("--test-per-class",type=int,default=2000)
    p.add_argument("--max-scan-per-split",type=int,default=40000)
    p.add_argument("--revision",default="main",help="Use manifest commit for reproduction.")
    p.add_argument("--seed",type=int,default=2027)
    a=p.parse_args()
    if min(a.train_per_class,a.test_per_class,a.max_scan_per_split)<1:
        p.error("Positive sizes required.")
    info=HfApi().dataset_info(DATASET,revision=a.revision)
    revision=info.sha
    if not revision: raise RuntimeError("Could not resolve immutable dataset revision")
    print("Pinned dataset revision:",revision,flush=True)
    rows=[]; counts={}
    for split,quota in [("train",a.train_per_class),("test",a.test_per_class)]:
        # Projection requests only metadata columns from the Parquet-backed dataset.
        # If remote loading/configuration fails, stop rather than download HTML.
        ds=load_dataset(DATASET,revision=revision,split=split,streaming=True,columns=COLS)
        rng=random.Random(a.seed+(split=="test"))
        reservoir={0:[],1:[]}; seen=Counter(); total=0
        for row in ds.take(a.max_scan_per_split):
            total+=1
            y={"phish":1,"benign":0}.get(str(row.get("label","")).lower())
            if y is not None and str(row.get("url","")).startswith(("https://","http://")):
                seen[y]+=1
                item={"url":row["url"],"label":y,"source":DATASET,
                      "source_split":split,"collection_date":str(row.get("date","")),
                      "sample_id":str(row.get("sha256",""))}
                pool=reservoir[y]
                if len(pool)<quota: pool.append(item)
                else:
                    j=rng.randrange(seen[y])
                    if j<quota: pool[j]=item
            if total%2000==0: print(split, total, "scanned;",dict(seen), flush=True)
        if any(len(v)<quota for v in reservoir.values()):
            raise RuntimeError(f"Not enough eligible rows for {split}: {seen}; increase --max-scan-per-split or lower quotas before running experiments.")
        for pool in reservoir.values(): rows.extend(pool)
        counts[split]={"scanned":total,"eligible":dict(seen),"selected":2*quota}
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    manifest={"dataset":DATASET,"commit":revision,"collected_at":datetime.now(timezone.utc).isoformat(),
              "seed":a.seed,"sampling":"per-class reservoir within bounded source prefix; balanced, not real prevalence",
              "max_scan_per_split":a.max_scan_per_split,"counts":counts,
              "csv_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),
              "warning":"Data contains URL strings; keep local. Review upstream terms before redistributing."}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Saved",out,"and provenance manifest")
if __name__=="__main__":
    main()
