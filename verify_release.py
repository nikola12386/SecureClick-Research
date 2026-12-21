"""Read-only verification of frozen release files and optional local samples."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def expect(path, digest):
    if not path.is_file() or sha(path) != digest:
        raise SystemExit(f"FAIL: Missing file or hash mismatch: {path}")
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples",action="store_true",help="Check original ignored sample CSVs and manifest objects")
    args=ap.parse_args()
    hashes=json.loads((ROOT/"release_sha256.json").read_text(encoding="utf-8"))
    for path,digest in hashes.items():
        expect(ROOT/path,digest)
    audit=json.loads((ROOT/"reference/phase3/audit.json").read_text(encoding="utf-8"))
    for path,digest in audit["source_sha256"].items():
        expect(ROOT/path,digest)
    pa=ROOT/"reference/legacy/main/audit.json"
    dm=json.loads((ROOT/"reference/legacy/phase2/audit.json").read_text(encoding="utf-8"))
    expect(pa,dm["original_audit_sha256"])
    expect(ROOT/"reference/legacy/main/metrics.csv",dm["original_metrics_sha256"])
    if args.samples:
        for stem,hkey,mkey in (("phreshphish_sample","phresh_sha256","phresh_manifest"),("deepurlbench_phase2","deep_sha256","deep_manifest")):
            expect(ROOT/"data"/(stem+".csv"),audit[hkey])
            path=ROOT/"data"/(stem+".manifest.json")
            if not path.is_file() or json.loads(path.read_text(encoding="utf-8-sig"))!=audit[mkey]:
                raise SystemExit(f"FAIL: Original manifest mismatch: {path}")
    print(f"PASS: {len(hashes)} release files and all six original scientific source hashes verified.")
    if args.samples:
        print("PASS: Both frozen local samples and manifests match.")
if __name__=="__main__":
    main()
