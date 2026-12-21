"""One authorized replay of the original DeepURLBench HGB/M4 fit.
Run in SecureClick_Research_IT2027 with the original .venv and original files.
The original combined CSVs are read only to check hashes and reconstruct the
original domain-disjoint partitions. ONLY the original training records are
fitted and ONLY validation records are scored. The test partition is discarded
before feature extraction. No test predictions, test evaluation, tuning, or
additional classifier fits are made.

Reproduces and checks the original validation diagnostic against the saved JSON.
Retains all existing JSON keys/values, adds the non-blocking benign summary,
and saves all 2,620 anonymous benign validation records for later reuse.
Never overwrites existing files. Stdout contains only the requested new group.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_replayed(actual, expected, path):
    """Exact counts/strings and ordered rows; tiny floating tolerance only."""
    if isinstance(actual, dict):
        require(isinstance(expected, dict) and set(actual) == set(expected), f'Archived keys differ: {path}')
        for k, v in actual.items():
            check_replayed(v, expected[k], f'{path}.{k}')
    elif isinstance(actual, list):
        require(isinstance(expected, list) and len(actual) == len(expected), f'Archived length differs: {path}')
        for i, (v, e) in enumerate(zip(actual, expected)):
            check_replayed(v, e, f'{path}[{i}]')
    elif isinstance(actual, float):
        require(isinstance(expected, (int, float)) and math.isfinite(actual) and math.isfinite(expected)
                and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), f'Archived value differs: {path}')
    else:
        require(actual == expected, f'Archived value differs: {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--audit', type=Path, default=Path('results/phase3/audit.json'))
    ap.add_argument('--phresh', type=Path, default=Path('data/phreshphish_sample.csv'))
    ap.add_argument('--deep', type=Path, default=Path('data/deepurlbench_phase2.csv'))
    ap.add_argument('--original-json', type=Path, default=Path('hgb_m4_validation_diagnostic.json'))
    ap.add_argument('--output', type=Path, default=Path('hgb_m4_validation_diagnostic_updated.json'))
    ap.add_argument('--cache', type=Path, default=Path('hgb_m4_benign_validation_records.json'))
    args = ap.parse_args()
    paths = [args.original_json.resolve(), args.output.resolve(), args.cache.resolve()]
    require(len(set(paths)) == 3, 'Select three distinct input and output paths')
    require(args.original_json.is_file(), 'Missing original hgb_m4_validation_diagnostic.json')
    require(not args.output.exists(), f'Output already exists: {args.output}. Choose another path; no fit performed.')
    require(not args.cache.exists(), f'Validation cache already exists: {args.cache}. Reuse it with the cache-only diagnostic; no fit performed.')
    archived = json.loads(args.original_json.read_text(encoding='utf-8-sig'))
    require(archived.get('validation_counts') == {'benign': 2620, 'phishing': 2824}, 'Archived validation counts mismatch')
    require(archived.get('all_blocking_benign', {}).get('n') == 44, 'Archived blocker count mismatch')
    require('remaining_benign_after_all_blocking' not in archived, 'The requested summary is already present in the source JSON; no fit performed.')
    import phase3_evaluate as original
    import experiment as e
    import framework as f
    import phase2_evaluate as p
    import numpy as np
    import sklearn
    audit = json.loads(args.audit.read_text(encoding='utf-8-sig'))
    root = Path(original.__file__).resolve().parent
    require(sklearn.__version__ == audit['sklearn'], 'Use the original .venv: scikit-learn mismatch')
    require(np.__version__ == audit['numpy'], 'Use the original .venv: NumPy mismatch')
    require(f.PSL_BACKEND == audit['psl_backend'], 'Public suffix list backend mismatch')
    for name, expected in audit['source_sha256'].items():
        require(sha(root / name) == expected, f'Original code mismatch: {name}')
    require(sha(args.phresh) == audit['phresh_sha256'], 'Original PhreshPhish CSV mismatch')
    require(sha(args.deep) == audit['deep_sha256'], 'Original DeepURLBench CSV mismatch')
    # PhreshPhish records are used exclusively for the original domain exclusions.
    phresh, pload = e.read_data(args.phresh)
    require(pload == audit['phresh_load'], 'PhreshPhish audit mismatch')
    deep, dload = p.read_sample(args.deep, audit['deep_manifest'])
    require(dload == audit['deep_load'], 'DeepURLBench load audit mismatch')
    train, val, unused_test, split = p.partition(deep, {r['domain'] for r in phresh})
    require(split['partitions']['train'] == audit['deep_split']['partitions']['train'], 'Train split mismatch')
    require(split['partitions']['validation'] == audit['deep_split']['partitions']['validation'], 'Validation split mismatch')
    del unused_test, deep, phresh
    yt = np.asarray(p.y(train), dtype=int)
    yv = np.asarray(p.y(val), dtype=int)
    require((int((yv==0).sum()),int((yv==1).sum())) == (2620,2824), 'Unexpected validation class counts')
    cfg = p.CONFIGS[p.M4]
    ft = p.features(train, cfg)
    fv = list(p.features(val, cfg))
    model = original.classifier('HGB', audit['previous_seed_deep'])
    model.fit(ft, yt)
    scores = model.predict_proba(fv)[:,1]
    thresholds = original.thresholds(yv, scores)
    primary = p.model_metrics(yv, scores, thresholds['val_F1'])
    low = p.model_metrics(yv, scores, thresholds['val_FPR_1pct'])
    require(thresholds['val_F1'] == .12 and abs(primary['fpr'] - 0.2633587786259542) < 1e-12 and abs(primary['recall'] - 0.9440509915014165) < 1e-12, 'Original validation F1 operating point not reproduced')
    require(thresholds['val_FPR_1pct'] > 1 and low['recall'] == 0 and low['fpr'] == 0, 'Original constrained operating point not reproduced')
    benign = np.flatnonzero(yv == 0)
    phishing = np.flatnonzero(yv == 1)
    ordered = benign[np.argsort(-scores[benign], kind='stable')]
    max_phish = float(np.max(scores[phishing]))
    blockers = ordered[scores[ordered] >= max_phish]
    remaining = ordered[scores[ordered] < max_phish]
    require(len(blockers) == 44 and len(remaining) == 2576, 'Replayed partition differs from archived blocker count')
    require(len(blockers) + len(remaining) == 2620, 'Validation benign partition mismatch')
    require(math.isclose(max_phish, float(archived['max_phishing_score']), rel_tol=1e-12, abs_tol=1e-12), 'The top phishing score differs from the original diagnostic')
    # Use the exact analyzer outputs, including original missing flags, instead
    # of reparsing the source CSV or acquiring contemporary DNS data.
    def decode(index):
        row = val[index]
        indicator = f.ThreatIndicator(row['url'], 'local', row['raw'])
        info_t = p.ArchivedTTLAnalyzer().analyze(indicator)
        info_i = p.ArchivedIPCountAnalyzer().analyze(indicator)
        def get(info, missing_key):
            keys = [k for k in info if k != missing_key]
            require(len(keys) == 1 and missing_key in info, f'Unexpected analyzer output keys: {list(info)}')
            k = keys[0]
            require(k in fv[index] and missing_key in fv[index], f'Feature does not match model: {k}')
            require(float(fv[index][k]) == float(info[k]) and float(fv[index][missing_key]) == float(info[missing_key]), 'Analyzer differs from the features passed to HGB')
            return None if bool(info[missing_key]) else float(math.expm1(float(info[k])))
        ttl = get(info_t, 'dns_ttl_missing')
        ip = get(info_i, 'dns_ip_count_missing')
        if ip is not None:
            require(abs(ip - round(ip)) < 1e-6 and ip >= 1-1e-6, 'Decoded IP count not a positive integer')
            ip = int(round(ip))
        if ttl is not None:
            require(ttl > 0, 'Decoded TTL not positive')
            ttl = round(ttl, 6)
        return {'score':float(scores[index]), 'ttl_seconds':ttl, 'distinct_valid_ip_count':ip}
    decoded = [decode(i) for i in range(len(val))]
    require(sum(decoded[i]['ttl_seconds'] is not None for i in benign)==2619, 'Benign TTL coverage mismatch')
    require(sum(decoded[i]['distinct_valid_ip_count'] is not None for i in benign)==2620, 'Benign IP count coverage mismatch')
    require(all(decoded[i]['ttl_seconds'] is not None and decoded[i]['distinct_valid_ip_count'] is not None for i in phishing), 'Phishing DNS coverage mismatch')
    def group(indices):
        records = [decoded[i] for i in indices]
        def summarize(key):
            vals = [r[key] for r in records if r[key] is not None]
            if not vals:
                return {'available':0,'missing':len(records)}
            q=np.quantile(vals,[0,.25,.5,.75,1])
            return dict(available=len(vals),missing=len(records)-len(vals), minimum=float(q[0]),q1=float(q[1]),median=float(q[2]),q3=float(q[3]),maximum=float(q[4]))
        return {'n':len(records), 'ttl_seconds':summarize('ttl_seconds'), 'distinct_valid_ip_count':summarize('distinct_valid_ip_count'), 'score':summarize('score')}
    reproduced = {
        'scope':'Original DeepURLBench training and validation only; no test features or predictions',
        'source_sha256':audit['source_sha256'], 'deep_sha256':audit['deep_sha256'], 'sklearn':sklearn.__version__, 'numpy':np.__version__,
        'validation_counts':{'benign':len(benign),'phishing':len(phishing)},
        'original_validation_metrics_reproduced':True,
        'cap':.01,'max_false_positives':26,'max_phishing_score':max_phish,
        'benign_strictly_above_top_phishing':int((scores[benign]>max_phish).sum()),
        'benign_equal_to_top_phishing':int((scores[benign]==max_phish).sum()),
        'top27_benign':group(ordered[:27]),'all_blocking_benign':group(blockers),
        'remaining_benign_after_top27':group(ordered[27:]),'all_benign':group(benign),'all_phishing':group(phishing),
        'top27_anonymous_rows':[decoded[i] for i in ordered[:27]],
        'all_blocking_benign_anonymous_rows':[decoded[i] for i in blockers],
        'note':'TTL seconds and valid IP count reconstructed by expm1 from the documented M4 log(1+x) features; missing values excluded from quantiles. Ties use stable original validation row order for descriptive top-27; all blockers includes every tie with the first phishing score.'}
    # Verify each field emitted by the original diagnostic, including anonymous
    # row-level blockers, using the same ordering and quantile definition.
    for key, value in reproduced.items():
        require(key in archived, f'Archived JSON missing {key}')
        check_replayed(value, archived[key], key)
    result = dict(archived)
    result['remaining_benign_after_all_blocking'] = group(remaining)
    require(result['all_blocking_benign']['n'] + result['remaining_benign_after_all_blocking']['n'] == 2620,
            'Expected 44 + 2576 = 2620')
    assert result['all_blocking_benign']['n'] + result['remaining_benign_after_all_blocking']['n'] == 2620
    require(all(result[k] == v for k, v in archived.items()), 'An original JSON value changed')
    # The cache has no URLs, hostnames, IP identities, or test records. Its order
    # is original validation order, compatible with the cache-only diagnostic.
    cache = {'all_benign_anonymous_rows': [decoded[i] for i in benign]}
    # Commit the cache first so the single replay need never be repeated if the
    # summary write is interrupted. Both files are created exclusively.
    with args.cache.open('x', encoding='utf-8') as out:
        json.dump(cache, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write('\n')
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write('\n')
    print(json.dumps({'remaining_benign_after_all_blocking': result['remaining_benign_after_all_blocking']}, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
