"""Extend the existing validation diagnostic from CACHED benign validation scores only.

This program never imports a model, fits a classifier, opens corpus partitions,
loads test data, or requests DNS. It keeps every existing JSON value intact.
A complete 2,620-row benign validation cache is REQUIRED: quantiles cannot be
recovered exactly from the original summary JSON or the 44 saved blocker rows.

Cache schema: JSON list of records, or {"all_benign_anonymous_rows": [...]};
each record has score, ttl_seconds (number or null), distinct_valid_ip_count
(number or null). The input must contain ONLY the original DeepURLBench benign
validation records, in their original validation order. An equivalent CSV with
these same columns is also accepted. No training or test data may be supplied.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

KEYS = ('ttl_seconds', 'distinct_valid_ip_count', 'score')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize(row):
    if 'split' in row:
        require(str(row['split']).lower() in ('validation', 'val'), 'Non-validation row in cache')
    if 'label' in row:
        require(str(row['label']).lower() in ('0', 'benign'), 'Non-benign row in cache')
    out = {}
    for k in KEYS:
        require(k in row, f'Missing column {k}')
        v = row[k]
        if v is None or v == '':
            require(k != 'score', 'Missing score')
            out[k] = None
        else:
            v = float(v)
            require(math.isfinite(v), f'Nonfinite {k}')
            require(0 <= v <= 1 if k == 'score' else v > 0, f'Invalid {k}')
            if k == 'distinct_valid_ip_count':
                require(v.is_integer(), 'IP count must be an integer')
                v = int(v)
            out[k] = v
    return out


def read_cached_rows(path):
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
    else:
        obj = json.loads(path.read_text(encoding='utf-8-sig'))
        rows = obj.get('all_benign_anonymous_rows') if isinstance(obj, dict) else obj
    require(isinstance(rows, list) and len(rows) == 2620,
            'Need all 2,620 original BENIGN VALIDATION rows (not summary statistics or 44 saved blocker rows).')
    return [normalize(row) for row in rows]


def summarize(records):
    result = {'n': len(records)}
    for key in KEYS:
        vals = [r[key] for r in records if r[key] is not None]
        s = {'available': len(vals), 'missing': len(records) - len(vals)}
        if vals:
            q = np.quantile(vals, [0, .25, .5, .75, 1])
            s.update(zip(('minimum', 'q1', 'median', 'q3', 'maximum'), map(float, q)))
        result[key] = s
    return result


def check_summary(actual, expected, name):
    require(actual['n'] == expected['n'], f'{name}: n differs from archived JSON')
    for key in KEYS:
        require(actual[key].keys() == expected[key].keys(), f'{name}.{key}: summary fields differ')
        for metric, v in expected[key].items():
            require(math.isclose(actual[key][metric], v, rel_tol=1e-12, abs_tol=1e-12),
                    f'{name}.{key}.{metric}: differs from archived diagnostic')


def multiset(records):
    return Counter(tuple(r[k] for k in KEYS) for r in records)


def extend(original, rows):
    require(original['validation_counts'] == {'benign': 2620, 'phishing': 2824}, 'Unexpected validation counts')
    require(original['all_blocking_benign']['n'] == 44, 'Unexpected blocker count')
    require(len(rows) == 2620, 'Unexpected benign cache length')
    check_summary(summarize(rows), original['all_benign'], 'all_benign')
    ordered = sorted(rows, key=lambda r: -r['score'])  # stable, as in the original script
    check_summary(summarize(ordered[:27]), original['top27_benign'], 'top27_benign')
    check_summary(summarize(ordered[27:]), original['remaining_benign_after_top27'], 'remaining_benign_after_top27')
    max_phish = float(original['max_phishing_score'])
    blockers = [r for r in rows if r['score'] >= max_phish]
    remaining = [r for r in rows if r['score'] < max_phish]
    check_summary(summarize(blockers), original['all_blocking_benign'], 'all_blocking_benign')
    old_blockers = [normalize(r) for r in original['all_blocking_benign_anonymous_rows']]
    require(multiset(blockers) == multiset(old_blockers), 'Cached blocker rows differ from archived blocker rows')
    require(sum(r['score'] > max_phish for r in rows) == original['benign_strictly_above_top_phishing'], 'Strict blocker count mismatch')
    require(sum(r['score'] == max_phish for r in rows) == original['benign_equal_to_top_phishing'], 'Tied blocker count mismatch')
    require(len(blockers) == 44 and len(remaining) == 2576, 'Expected exactly 44 blockers and 2,576 non-blockers')
    require(len(blockers) + len(remaining) == 2620, 'Benign partition does not sum to 2,620')
    result = dict(original)
    new_group = summarize(remaining)
    if 'remaining_benign_after_all_blocking' in original:
        check_summary(new_group, original['remaining_benign_after_all_blocking'], 'existing non-blocker group')
    result['remaining_benign_after_all_blocking'] = new_group
    require(result['all_blocking_benign']['n'] + result['remaining_benign_after_all_blocking']['n'] == 2620,
            'Output partition mismatch')
    require(all(result[k] == v for k, v in original.items()), 'An original JSON value changed')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--original-json', type=Path, default=Path('hgb_m4_validation_diagnostic.json'))
    ap.add_argument('--benign-validation-records', type=Path, required=True,
                    help='Complete original benign validation-only score/DNS cache (JSON or CSV)')
    ap.add_argument('--output', type=Path, default=Path('hgb_m4_validation_diagnostic_updated.json'))
    args = ap.parse_args()
    require(args.output.resolve() not in (args.original_json.resolve(), args.benign_validation_records.resolve()),
            'Output must be a new file; preserve original input files')
    original = json.loads(args.original_json.read_text(encoding='utf-8-sig'))
    result = extend(original, read_cached_rows(args.benign_validation_records))
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, ensure_ascii=False)
        out.write('\n')
    assert result['all_blocking_benign']['n'] + result['remaining_benign_after_all_blocking']['n'] == 2620
    print(json.dumps({'remaining_benign_after_all_blocking': result['remaining_benign_after_all_blocking']}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
