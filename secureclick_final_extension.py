"""Final SecureClick exploratory extension after author-approved reproduction review.

Does NOT rerun the full original experiment. Requires the exact replay archive
reviewed previously: the strict floating-point AP gate failed, but every
published Table I-IV value, confusion count, and paired-bootstrap value was
reproduced. Preserves the original FAIL report and all original replay bytes.
Verifies original source/data hashes, environment and memberships again, fits
only two fixed character n-gram LR models and one validation-only HGB/M4
diagnostic, and evaluates constant-score baselines without a fit. Offline.
No URL/domain/IP identities are exported. No seed study or publication.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import numbers
from collections import Counter
from pathlib import Path
import sys
import zipfile

# Immutable hashes of the original Phase 3 archive received by the reviewer.
REFERENCE_HASHES = {
    'audit.json': '651513fff7b53f6f39ee396aa22047b8c5fa0ca701bbb4b41300212d2edd1f02',
    'metrics.csv': '1523c07c2456fff5ce5ed3533b69125a88464a2811ce0098ba5409977106b374',
    'monthly_metrics.csv': '231c6720b27fe44754825a923c91642340e78ce8bee3fcf95f1b00d190bc33e1',
    'complete_dns_sensitivity.csv': 'e4b4e53013eaaa7b1dfae75c56e12aa4d74701581cc3ca4a36ea4ceb328fcf7e',
    'paired_bootstrap.csv': '6092f8ed331ed74907089c86242e4e7bccc91ba93080c096f7cc627e1deeadcd',
}

# Immutable, author-approved replay archive. No other failed replay is eligible.
APPROVED_REPLAY_HASHES = {'reproduction_report.json': 'b7cc109ded4dc76ba6bc9728df58cf4f8afbd4089eccddd1ade2f815b8c2f174', 'reproduced_metrics.csv': '2dadc5011c8dcaa2292b100223b41bb62e2eeb30b0a2959ffd9ff29ceb152d39', 'reproduced_monthly_metrics.csv': 'dfe1a20843a27fc16ce3478dc6e064b7c234bd84ee04a7b33d1afc869563c728', 'reproduced_complete_dns_sensitivity.csv': '30c53484d22943797bbf9e2c6c6e1ae03113fafa0c2fccb783b1cb4bb8aaf724', 'reproduced_paired_bootstrap.csv': '6092f8ed331ed74907089c86242e4e7bccc91ba93080c096f7cc627e1deeadcd'}

KEYS = {
    'metrics.csv': ('study', 'classifier', 'feature_set', 'operating_point'),
    'monthly_metrics.csv': ('study', 'classifier', 'feature_set', 'operating_point', 'month'),
    'complete_dns_sensitivity.csv': ('study', 'classifier', 'feature_set', 'operating_point'),
    'paired_bootstrap.csv': ('study', 'operating_point', 'model_a', 'model_b', 'metric'),
}
INTEGER_FIELDS = set('train_n validation_n test_n n tn fp fn tp valid_replicates'.split())
# These are scientific settings, not chosen on the reused test sets.
NGRAM_SETTINGS = dict(analyzer='char', ngram_range=(3,5), lowercase=False,
                      min_df=1, sublinear_tf=False, norm='l2')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_reference(path):
    result = {}
    for name, expected in REFERENCE_HASHES.items():
        if path.is_dir():
            data = (path / name).read_bytes()
        else:
            with zipfile.ZipFile(path) as z:
                data = z.read(name)
        require(hashlib.sha256(data).hexdigest() == expected,
                f'Original reference archive mismatch: {name}. Stop; do not use a different run.')
        result[name] = data
    return result


def csv_read(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def csv_write(path, rows):
    require(bool(rows), f'Cannot write empty results: {path}')
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def compare_rows(name, replay, archived):
    """All cells checked. Only ranking metrics use the original 1e-7 tolerance.

    AUC/AP must additionally agree at two published percentage decimals.
    All other original comparison rules remain unchanged. Report all numeric
    deviations, including accepted ones, before deciding whether to proceed.
    """
    keys = KEYS[name]
    def indexed(rows):
        out = {}
        for r in rows:
            key = tuple(str(r[k]) for k in keys)
            require(key not in out, f'Duplicate result key: {name} {key}')
            out[key] = r
        return out
    a, b = indexed(replay), indexed(archived)
    require(a.keys() == b.keys(), f'Result rows differ in {name}')
    checks = 0
    differences, failures = [], []
    for key, actual in a.items():
        old = b[key]
        require(actual.keys() == old.keys(), f'Result columns differ in {name}: {key}')
        for k, v in actual.items():
            expected = old[k]
            if k in INTEGER_FIELDS:
                ok = int(v) == int(expected) and float(v) == int(v)
            elif k == 'parameters':
                ok = json.loads(v) == json.loads(expected)
            elif isinstance(v, numbers.Real) and not isinstance(v, bool):
                x, y = float(v), float(expected)
                if k in ('roc_auc','average_precision'):
                    ok = (math.isclose(x,y,rel_tol=0,abs_tol=1e-7)
                          and f'{100*x:.2f}' == f'{100*y:.2f}')
                elif k == 'threshold' and y > 1:
                    ok = x == y  # preserve the explicit no-alert sentinel
                else:
                    ok = math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-11)
                if x != y:
                    differences.append({'key':list(key),'field':k,'replay':str(v),
                                        'original':expected,'absolute_difference':abs(x-y),
                                        'accepted':bool(ok)})
            else:
                ok = str(v) == expected
            if not ok:
                failures.append({'key':list(key),'field':k,'replay':str(v),'original':expected})
            checks += 1
    return {'rows':len(a), 'cells_checked':checks,
            'status':'FAIL' if failures else 'PASS',
            'numeric_differences':differences,'failures':failures}


def csv_typed(data, name):
    """Round-trip stored results to the numeric types used by phase3.run."""
    keys=set(KEYS[name])
    out=[]
    for r in csv_read(data):
        row={}
        for k,v in r.items():
            if k in keys or k=='parameters':
                row[k]=v
            elif k in INTEGER_FIELDS:
                row[k]=int(v)
            else:
                row[k]=float(v)
        out.append(row)
    return out


def approved_replay(path, archive):
    raw={}
    for name,expected in APPROVED_REPLAY_HASHES.items():
        if path.is_dir():
            content=(path/name).read_bytes()
        else:
            with zipfile.ZipFile(path) as z:
                content=z.read(name)
        require(hashlib.sha256(content).hexdigest()==expected,
                f'Not the exact previously reviewed reproduction: {name}')
        raw[name]=content
    report=json.loads(raw['reproduction_report.json'])
    require(report['status']=='FAIL','Expected historical strict gate failure record')
    replay={n:csv_typed(raw['reproduced_'+n],n) for n in KEYS}
    independent={n:compare_rows(n,rows,csv_read(archive[n])) for n,rows in replay.items()}
    require(independent==report['comparisons'],'Stored reproduction report does not describe replay bytes')
    failures=[(n,x) for n,rep in independent.items() for x in rep['failures']]
    require(len(failures)==8 and all(x['field']=='average_precision' for n,x in failures),
            'Failure scope differs from previously reviewed AP-only deviations')
    counts=Counter()
    max_ranking=0.0
    for n,rep in independent.items():
        for diff in rep['numeric_differences']:
            field=diff['field']
            counts[field]+=1
            if field in ('average_precision','roc_auc'):
                x,y=float(diff['replay']),float(diff['original'])
                require(f'{100*x:.2f}'==f'{100*y:.2f}', 'Published ranking precision differs')
                max_ranking=max(max_ranking,diff['absolute_difference'])
            else:
                require(field=='threshold' and diff['accepted'],'Non-ranking mismatch')
    # No tolerance is changed: the historical strict gate remains FAIL.
    # The author explicitly approved continuing because all manuscript values
    # match and the deviations are documented, for this EXACT replay only.
    continuation={'status':'AUTHOR_APPROVED_CONTINUATION',
                  'original_strict_reproduction_status':'FAIL',
                  'strict_failure_fields':dict(Counter(x['field'] for _,x in failures)),
                  'ap_display_agreement':True,'auc_display_agreement':True,
                  'total_cells_checked':sum(v['cells_checked'] for v in independent.values()),
                  'differences_by_field':dict(counts),
                  'maximum_ranking_absolute_difference':max_ranking,
                  'maximum_ranking_difference_pp':100*max_ranking,
                  'reason':'All published Table I-IV values were independently checked against the manuscript; exact specified replay bytes approved after review. Do not claim bitwise or strict-tolerance reproduction.',
                  'approved_replay_sha256':APPROVED_REPLAY_HASHES}
    return raw,report,replay,continuation


def anonymized_group(values):
    """Exact equality groups; never include raw identities in the report."""
    clean = [str(x).strip() for x in values if x is not None and str(x).strip().lower() not in ('','none','nan','null','unknown','n/a')]
    return {'available':len(clean), 'missing':len(values)-len(clean),
            'distinct_values':len(set(clean)),
            'group_sizes_descending':sorted(Counter(clean).values(),reverse=True)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--original',type=Path,default=Path('data/phreshphish_sample.csv'))
    ap.add_argument('--external',type=Path,default=Path('data/deepurlbench_phase2.csv'))
    ap.add_argument('--original-results',type=Path,default=Path('results/main'))
    ap.add_argument('--deep-results',type=Path,default=Path('results/phase2'))
    ap.add_argument('--reference',type=Path,default=Path('results/phase3'),
                    help='Original Phase 3 result folder or exact original IT2027_Phase3_Results.zip')
    ap.add_argument('--replay',type=Path,default=Path('results/final_audit/IT2027_Reproduction_Failure.zip'),
                    help='Exact reviewed replay ZIP (or its unmodified output directory)')
    ap.add_argument('--output',type=Path,default=Path('results/final_extension'))
    args=ap.parse_args()
    require(not args.output.exists(),f'Output already exists: {args.output}. Use a new --output path.')
    require(args.reference.exists(),f'Missing reference: {args.reference}')
    archive=read_reference(args.reference)
    require(args.replay.exists(),f'Missing reviewed replay: {args.replay}')
    raw_replay,prior,replay,continuation=approved_replay(args.replay,archive)
    old_audit=json.loads(archive['audit.json'])
    root=Path(__file__).resolve().parent
    # Refuse altered code or missing inputs before importing experiment modules.
    missing=[]
    required=[args.original,args.external,args.original.with_suffix('.manifest.json'),
              args.external.with_suffix('.manifest.json'),
              args.original_results/'audit.json',args.original_results/'metrics.csv',
              args.deep_results/'audit.json',args.deep_results/'metrics.csv',
              args.deep_results/'validation_1pct_FPR_operating_point.csv']
    required += [root/n for n in old_audit['source_sha256']]
    for path in required:
        if not path.is_file(): missing.append(str(path))
    require(not missing,'Missing original inputs:\n'+'\n'.join(missing))
    for name, expected in old_audit['source_sha256'].items():
        require(sha(root/name)==expected,f'Original source checksum mismatch: {name}')
    require(sha(args.original)==old_audit['phresh_sha256'],'PhreshPhish input checksum mismatch')
    require(sha(args.external)==old_audit['deep_sha256'],'DeepURLBench input checksum mismatch')

    # The original module sets thread limits before importing numpy/sklearn.
    import phase3_evaluate as original
    import phase2_evaluate as p
    import framework as f
    import numpy as np
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    import platform

    require(platform.python_version()==old_audit['python'],'Use the original Python .venv (version mismatch)')
    require(sklearn.__version__==old_audit['sklearn'],'Use the original scikit-learn .venv')
    require(np.__version__==old_audit['numpy'],'Use the original NumPy .venv')
    require(f.PSL_BACKEND==old_audit['psl_backend'],'PSL backend mismatch')
    pt,dt,audit,legacy,old_op=original.audit_inputs(args)
    for k in ('phresh_sha256','deep_sha256','phresh_manifest','deep_manifest','phresh_load','deep_load','phresh_split','deep_split','previous_seed_phresh','previous_seed_deep','dns_coverage'):
        require(audit[k]==old_audit[k],f'Original audit mismatch: {k}')
    require(prior['partitions']=={'PhreshPhish':audit['phresh_split'],'DeepURLBench':audit['deep_split']},
            'Original replay partition audit differs from current reconstruction')
    require(prior['source_sha256']==old_audit['source_sha256'] and
            prior['phresh_sha256']==audit['phresh_sha256'] and prior['deep_sha256']==audit['deep_sha256'],
            'Original replay identity mismatch')
    print('Source, data and cohort verification PASS. Exact reviewed replay verified; original strict AP failure retained.',flush=True)
    seeds=(audit['previous_seed_phresh'],audit['previous_seed_deep'])
    # Retain replayed results and all reference full-precision values.
    rec=replay['metrics.csv']
    args.output.mkdir(parents=True,exist_ok=False)
    for n,content in raw_replay.items():
        with (args.output/n).open('xb') as h:
            h.write(content)
    json_write(args.output/'continuation_report.json',continuation)
    print('Skipping full original experiment: approved replay already available.',flush=True)

    ptr,pv,pe=pt; dtr,dv,de=dt
    # Audit of the blocker mechanism uses DeepURLBench TRAIN + VALIDATION only.
    print('Reproducing DeepURLBench HGB/M4 validation-only diagnostic.',flush=True)
    m=original.classifier('HGB',seeds[1])
    m.fit(p.features(dtr,p.CONFIGS[p.M4]),p.y(dtr))
    vprob=m.predict_proba(p.features(dv,p.CONFIGS[p.M4]))[:,1]
    yv=np.asarray(p.y(dv),dtype=int)
    ben=np.flatnonzero(yv==0); ph=np.flatnonzero(yv==1)
    require(len(ben)==2620 and len(ph)==2824,'Deep validation counts changed')
    top=float(np.max(vprob[ph]))
    ids=ben[vprob[ben]>=top]
    require(len(ids)==44 and int(np.sum(vprob[ben]>top))==44 and
            math.isclose(top,.9964129161510411,abs_tol=1e-12,rel_tol=1e-12) and
            math.isclose(float(vprob[ids].min()),.9967673502192801,abs_tol=1e-12,rel_tol=1e-12) and
            math.isclose(float(vprob[ids].max()),.9977479221797332,abs_tol=1e-12,rel_tol=1e-12),
            'HGB/M4 diagnostic does not reproduce the previously verified result')
    blocked=[dv[i] for i in ids]
    source_info={'row_source':anonymized_group([r.get('source') for r in blocked])}
    raw_headers=sorted({k for r in blocked for k in r['raw']})
    source_names={'source','sources','source_id','source_name','data_source','origin','feed','feed_name','feed_id','collection_source','dataset','dataset_source','upstream_source'}
    provider_names={'provider','provider_name','hosting_provider','hosting','dns_provider','network_provider','ip_provider','ip_asn','asn','as_number','as_name','as_org','asn_org','ip_org','organization','org','registrar','isp','ip_organization','autonomous_system','autonomous_system_number'}
    sources={}; providers={}
    for k in raw_headers:
        norm=k.lower().replace('-','_').replace(' ','_')
        if norm in source_names:
            sources[k]=anonymized_group([r['raw'].get(k) for r in blocked])
        if norm in provider_names:
            providers[k]=anonymized_group([r['raw'].get(k) for r in blocked])
    diagnostic=dict(scope='DeepURLBench validation only; no network or historical provider inference',
                    n_blockers=len(ids),validation_benign=len(ben),validation_phishing=len(ph),
                    max_phishing_score=top,maximum_blocking_score=float(vprob[ids].max()),
                    minimum_blocking_score=float(vprob[ids].min()),
                    registered_domains=anonymized_group([r['domain'] for r in blocked]),
                    row_source_metadata=source_info['row_source'],
                    row_source_is_declared_dataset_id=all(str(r.get('source','')).strip()==str(audit['deep_manifest']['dataset']) for r in blocked),
                    archived_source_fields=sources,
                    archived_provider_fields=providers,raw_field_names=raw_headers,
                    note='Grouping uses exact nonmissing metadata strings. Dataset-level source labels do not establish a common upstream feed/host/provider. No raw URLs, domains, IP identities, or source-field values are exported. No live DNS/ASN queries.',
                    provider_status='Archived provider-like field(s) available; interpret field semantics before asserting a common provider.' if any(v['available'] for v in providers.values()) else 'No populated explicit provider field identified; provider identity cannot be established from this archive.')
    json_write(args.output/'blocking_benign_domains.json',diagnostic)
    del m
    # Two prespecified character TF-IDF fits, trained solely on source-training URLs.
    # Keep raw URL case, exactly as stored in the original row['url'] input.
    print('Running fixed character 3-5 gram TF-IDF + LR and constant-score baseline.',flush=True)
    targets={original.P:pe,original.A:de,original.B:de,original.C:pe}
    sources=[(ptr,pv,(original.P,original.A),seeds[0]),(dtr,dv,(original.B,original.C),seeds[1])]
    new=[]
    def emit(study, cl, fs, train, val, valprob, test, testprob, settings):
        yy, vv = p.y(test),p.y(val)
        ts=original.thresholds(vv,valprob)
        for op, threshold in ts.items():
            vm=p.model_metrics(vv,valprob,threshold)
            tm=p.model_metrics(yy,testprob,threshold)
            require(op!='val_FPR_1pct' or vm['fpr']<=original.FPR_CAP+1e-12,'Validation FPR cap violated')
            new.append(dict(study=study,classifier=cl,feature_set=fs,operating_point=op,
                            train_n=len(train),validation_n=len(val),test_n=len(test),threshold=threshold,
                            validation_fpr=vm['fpr'],validation_recall=vm['recall'],validation_f1=vm['f1'],
                            **tm,parameters=json.dumps(settings,sort_keys=True,default=str)))
    for train,val,scenarios,seed in sources:
        clf=make_pipeline(TfidfVectorizer(**NGRAM_SETTINGS),
                          LogisticRegression(max_iter=2000,random_state=seed))
        text=lambda rows:[r['url'] for r in rows]
        clf.fit(text(train),p.y(train))
        # A non-converged baseline must not silently masquerade as a final fit.
        lr=clf.steps[-1][1]
        require(int(np.max(lr.n_iter_))<lr.max_iter,'Character LR reached max_iter; report this, do not tune based on test.')
        ngval=clf.predict_proba(text(val))[:,1]
        settings={'tfidf':NGRAM_SETTINGS,'lr':lr.get_params(),'vocabulary_size':len(clf.steps[0][1].vocabulary_)}
        for study in scenarios:
            test=targets[study]
            emit(study,'LR','CHAR_TFIDF_3_5',train,val,ngval,test,clf.predict_proba(text(test))[:,1],settings)
            emit(study,'CONSTANT','ALWAYS_PHISHING',train,val,np.ones(len(val)),test,np.ones(len(test)),{'constant_score':1.0,'fit_required':False})
            print('Additional baseline complete:',study,flush=True)
    require(len(new)==16,'Expected two baselines x four scenarios x two operating points')
    csv_write(args.output/'new_baseline_metrics.csv',new)
    # Report AP beside AUC for every old and new model, plus actual target prevalence.
    prevalence={s:float(np.mean(p.y(rows))) for s,rows in targets.items()}
    baselines={r['study']:r['f1'] for r in new if r['feature_set']=='ALWAYS_PHISHING' and r['operating_point']=='val_F1'}
    combined=[]
    for r in rec+new:
        primary=r['operating_point']=='val_F1'
        diff=(r['f1']-baselines[r['study']])*100 if primary else None
        combined.append(dict(**r,positive_prevalence=prevalence[r['study']],
                             empirical_scope='exploratory: reused test cohort',
                             primary_f1_minus_always_phishing_pp=diff,
                             below_trivial_primary_f1=(diff<-1e-10) if primary else None))
    csv_write(args.output/'all_metrics_with_ap.csv',combined)
    below=[dict(study=r['study'],classifier=r['classifier'],feature_set=r['feature_set'],
                f1=r['f1'],always_phishing_f1=baselines[r['study']],
                difference_pp=r['primary_f1_minus_always_phishing_pp'])
           for r in combined if r['below_trivial_primary_f1']]
    json_write(args.output/'extension_summary.json',
               {'status':'PASS','scope':'Exploratory extension on original reused test cohorts. No test-driven fitting, feature selection, hyperparameter or threshold tuning.',
                'positive_prevalence':prevalence,'always_phishing_primary_f1':baselines,'below_always_phishing_primary_f1':below,
                'char_tfidf_settings':NGRAM_SETTINGS,'new_baseline_rows':len(new),
                'diagnostic':diagnostic,'reproduction_review':continuation,'additional_seed_study':'Not executed; separate protocol and approval required.'})
    files=['reproduction_report.json','continuation_report.json',*('reproduced_'+n for n in KEYS),
           'blocking_benign_domains.json','new_baseline_metrics.csv','all_metrics_with_ap.csv','extension_summary.json']
    reportzip=args.output/'IT2027_Final_Audit_Results.zip'
    with zipfile.ZipFile(reportzip,'x',zipfile.ZIP_DEFLATED) as z:
        for n in files: z.write(args.output/n,n)
    print('SUCCESS. Upload only:',reportzip,flush=True)

if __name__=='__main__':
    try:
        main()
    except (RuntimeError,AssertionError,FileNotFoundError,ImportError,KeyError,ValueError) as exc:
        print('STOP:',str(exc),file=sys.stderr,flush=True)
        sys.exit(1)
