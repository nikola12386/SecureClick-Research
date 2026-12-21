"""Build a deterministic binary subset of DeepURLBench (local Parquet only).
No URL visits, DNS lookups, or external enrichment. Download only published dataset.
"""
from pathlib import Path
import argparse, csv, hashlib, json, heapq, platform, ipaddress
from datetime import datetime, timezone
from collections import Counter
import numpy as np

REPO = "DeepInstinct/DeepURLBench"
REVISION = "945f24e377db6a605e6a43a18e479451d9c1e61d"
FILENAME = "urls_with_dns.parquet"
PARQUET_SHA256 = "de344c0b7000483cca57fcbeb11a727dafe40fa670220e17567f008c5b120ff7"
SEED = 2030
# Amendment 2026-12-21 after raw class-count audit, before any phase 2 fitting.
# September had one benign URL; October had zero. Keep test size fixed using
# the four remaining consecutive months with sufficient records in both classes.
PROTOCOL = "SCRF phase2 fixed-v2"
TEST_MONTHS = ("2022-11","2022-12","2023-01","2023-02")
LIMITS = {"train":6000, "validation":3000, **{m:1500 for m in TEST_MONTHS}}
AMENDMENT = {
    "previous_protocol": "SCRF phase2 fixed-v1",
    "date": "2026-12-21",
    "reason": "Availability check only, before model fitting/evaluation. September and October 2022 cannot support binary evaluation.",
    "raw_month_class_counts_user_audit": {
        "2022-09":{"benign":1,"phishing":132986},
        "2022-10":{"benign":0,"phishing":99197},
        "2022-11":{"benign":422740,"phishing":66796},
        "2022-12":{"benign":413382,"phishing":68004},
        "2023-01":{"benign":425724,"phishing":58370},
        "2023-02":{"benign":264709,"phishing":44200},
    },
    "source_total_rows": 18001121,
    "old_test_design": "6 months x 1000 per class",
    "new_test_design": "4 months x 1500 per class; unchanged total 12000",
    "train_validation_unchanged": True,
}
LABELS = {"benign":0, "phishing":1, "phish":1}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def stratum(month):
    if "2020-01" <= month <= "2022-05":
        return "train"
    if "2022-06" <= month <= "2022-08":
        return "validation"
    return month if month in TEST_MONTHS else None


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def distinct_dns_ips(ips):
    """Count valid non-unspecified addresses, including zero-padded IPv4."""
    if not isinstance(ips,list):
        return None
    valid=set()
    for raw in ips:
        if not isinstance(raw,str):
            continue
        raw=raw.strip()
        try:
            bits=raw.split(".")
            if len(bits)==4 and all(b.isascii() and b.isdigit() for b in bits):
                raw=".".join(str(int(b)) for b in bits)
            addr=ipaddress.ip_address(raw)
            if not addr.is_unspecified:
                valid.add(str(addr))
        except ValueError:
            continue
    return len(valid)


def sample(parquet, out):
    import pyarrow.parquet as pq
    import pyarrow
    from collections import defaultdict

    source_hash = digest(parquet)
    if source_hash != PARQUET_SHA256:
        raise RuntimeError("Parquet SHA-256 differs from the published pinned file.")
    pf = pq.ParquetFile(parquet)
    if pf.metadata.num_rows != AMENDMENT["source_total_rows"]:
        raise RuntimeError("Row count differs from availability audit.")
    needed = ["url","first_seen","TTL","label","ip_address"]
    if not set(needed).issubset(pf.schema_arrow.names):
        raise RuntimeError("Unexpected schema; report column names, do not change protocol.")
    # A bounded random-priority reservoir gives an equal-probability sample of
    # eligible raw records per class/period over the entire file, not its prefix.
    rng = np.random.default_rng(SEED)
    heap = defaultdict(list)
    counts = Counter()
    labels = Counter()
    total = 0
    for batch in pf.iter_batches(batch_size=65536, columns=needed):
        lab = np.asarray(batch.column(batch.schema.get_field_index("label")).to_pylist(),dtype=object)
        dates = batch.column(batch.schema.get_field_index("first_seen")).to_numpy(zero_copy_only=False)
        # The source has a timestamp without timezone. Use its recorded month,
        # not a fabricated UTC instant.
        month = dates.astype("datetime64[M]").astype(str)
        y = np.full(len(lab),-1,dtype=np.int8)
        for label, val in Counter(lab.tolist()).items():
            labels[str(label)] += int(val)
        for key, val in LABELS.items():
            y[lab == key] = val
        strata = {"train":(month >= "2020-01") & (month <= "2022-05"),
                  "validation":(month >= "2022-06") & (month <= "2022-08"),
                  **{m:month==m for m in TEST_MONTHS}}
        for part, mask in strata.items():
            for c in (0,1):
                ix=np.flatnonzero(mask & (y==c))
                counts[(part,c)] += len(ix)
                if not len(ix):
                    continue
                # Select at most k best candidates within batch, then retain global top k.
                quota=LIMITS[part]
                priority=rng.random(len(ix))
                best=np.argpartition(priority,-quota)[-quota:] if len(ix)>quota else np.arange(len(ix))
                selected_heap=heap[(part,c)]
                for j in best:
                    i=int(ix[j]); rank=float(priority[j]); line=total+i
                    if len(selected_heap)>=quota and rank<=selected_heap[0][0]:
                        continue
                    raw = {name:batch.column(batch.schema.get_field_index(name))[i].as_py()
                           for name in ("url","TTL","ip_address")}
                    u=raw["url"]
                    if not isinstance(u,str):
                        u=""
                    # Copy only count, not IP addresses. Missing/empty is not a
                    # measured zero DNS response: dataset documents default padding.
                    ips=raw["ip_address"]
                    n_ips=distinct_dns_ips(ips)
                    ttl=raw["TTL"]
                    row={"url":u,"label":c,"source":REPO,"first_seen":str(dates[i]),
                         "month":str(month[i]),"phase2_partition":part,
                         "archived_ttl":"" if ttl is None else ttl,
                         "archived_ip_count":"" if n_ips is None else n_ips}
                    entry=(rank,line,row)
                    if len(selected_heap)<quota:
                        heapq.heappush(selected_heap,entry)
                    else:
                        heapq.heapreplace(selected_heap,entry)
        total+=batch.num_rows
        if total//2000000 != (total-batch.num_rows)//2000000:
            print(f"Read {total:,} rows",flush=True)
    for month in TEST_MONTHS:
        expected = AMENDMENT["raw_month_class_counts_user_audit"][month]
        if counts[(month,0)] != expected["benign"] or counts[(month,1)] != expected["phishing"]:
            raise RuntimeError(f"Month {month} raw class counts differ from recorded availability audit.")
    selected={}
    for part in LIMITS:
        for c in (0,1):
            k=(part,c)
            if len(heap[k]) < LIMITS[part]:
                raise RuntimeError(f"Insufficient raw records in {part}, class {c}: {len(heap[k])}; report this before altering protocol.")
            selected[f"{part}:{c}"]=len(heap[k])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8",newline="") as f:
        fields=["url","label","source","first_seen","month","phase2_partition","archived_ttl","archived_ip_count"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for part in LIMITS:
            for c in (0,1):
                for _,_,row in sorted(heap[(part,c)],key=lambda x:x[1]):
                    w.writerow(row)
    manifest={"protocol":PROTOCOL,"protocol_amendment":AMENDMENT,"dataset":REPO,"declared_revision":REVISION,"source_parquet_sha256":source_hash,
              "csv_sha256":digest(out),"download_file":FILENAME,"created_utc":datetime.now(timezone.utc).isoformat(),
              "seed":SEED,"raw_rows_scanned":total,"raw_labels":dict(labels),
              "eligible_before_url_audit":{f"{p}:{c}":int(n) for (p,c),n in counts.items()},
              "selected_before_url_audit":selected,"windows":LIMITS,"sample_note":"Uniform random priority per raw-record class and time stratum; not natural prevalence. Deduplication and grouping performed later.",
              "dns_note":"Archived DNS values have no per-record capture timestamp; first_seen dates refer to URL observation. Not contemporaneous evidence.",
              "python":platform.python_version(),"numpy":np.__version__,"pyarrow":pyarrow.__version__}
    write_json(out.with_suffix(".manifest.json"),manifest)
    print(f"Saved {sum(selected.values()):,} raw rows; manifest: {out.with_suffix('.manifest.json')}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet",type=Path,help="Optional local file from the fixed revision.")
    p.add_argument("--output",type=Path,default=Path("data/deepurlbench_phase2.csv"))
    a=p.parse_args()
    if a.output.exists() or a.output.with_suffix(".manifest.json").exists():
        p.error("Output exists. Preserve existing files; use a new path instead of overwriting.")
    if a.parquet is None:
        from huggingface_hub import hf_hub_download
        print("Downloading pinned DeepURLBench DNS Parquet (about 943 MB); no URL visits.",flush=True)
        a.parquet=Path(hf_hub_download(repo_id=REPO,repo_type="dataset",filename=FILENAME,revision=REVISION))
    sample(a.parquet,a.output)

if __name__=="__main__":
    main()
