"""Q3 §6. Run from Experiment with python -m TLFD.q3_ablation --help.

fit TRAIN CAL OUT [--pairs fixed_hard_pairs.csv] [--confidence Q2_CUTOFF]
test OFFICIAL OUT/model.json NEW_OUT --allow-official-val
OUT/model.json locks the full suite before official feature export.
Use separate directories per classifier and seed. summary.csv uses fractions.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .common import config, new_directory, sha256, write_json
from .detectors import fit_detector, predict_detector
from .features import select_columns
from .metrics import TABLE_COLUMNS, TABLE_KEYS, failure_metrics, risk_coverage
from .taxonomy import Taxonomy
from .workflow import cache_identity, load_cache, require_model, validate_source


VARIANTS = ('global', 'global_taxonomy', 'global_prototype', 'full')


def taxonomy(source):
    if source.get('synthetic'):
        return Taxonomy.from_mapping({
            f'{i:05}_Plantae_P_C_O_F_G{i//2}_s{i}': i for i in range(6)})
    return Taxonomy.from_mapping(source['mapping'])


def members(path, tax):
    if not path:
        return []
    ids = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            a, b = (int(row[f'class_{k}_index']) for k in 'ab')
            if a == b or min(a, b) < 0 or max(a, b) >= len(tax.names):
                raise ValueError('Invalid Q2 pair')
            for k, i in zip('ab', (a, b)):
                if row.get(f'class_{k}_name', tax.names[i]) != tax.names[i]:
                    raise ValueError('Q2 class mapping mismatch')
                ids.add(i)
    if not ids:
        raise ValueError('Empty Q2 pair list')
    return sorted(ids)


def cutoff(y, scores):
    errors = np.sort(scores[y == 1])
    return float(errors[-int(np.ceil(.9 * len(errors)))])


def confidence(x, schema):
    margin = x[:, schema['names'].index('logit_margin')].astype(float)
    return 1 / (1 + np.exp(-margin))


def summarize(y, scores, genus, hard, high, threshold, budget):
    result = failure_metrics(y, scores)
    coverage, risk = risk_coverage(y, scores)
    alarm = scores >= threshold
    # Review at most floor(budget*N), breaking ties by sample key (sorted upstream).
    review = np.zeros(len(y), bool)
    review[np.argsort(-scores, kind='stable')[:int(len(y)*budget)]] = True
    result.update(n=len(y), error_rate=y.mean(), accuracy=1-y.mean(),
                  e_aurc=float((risk-risk_coverage(y, y)[1]).mean()),
                  augrc=float(np.mean(coverage*risk)-y.mean()/(2*len(y))),
                  review_at_90=float((scores >= cutoff(y, scores)).mean()),
                  frozen_recall=float(alarm[y == 1].mean()), frozen_review=float(alarm.mean()),
                  budget_review=float(review.mean()))
    for name, mask in [('same_genus', genus), ('hard_pair', hard)]:
        labels = y[mask]
        result[name+'_errors'] = int(labels.sum())
        result[name+'_correct'] = int(len(labels)-labels.sum())
        result[name+'_auroc'] = (float(roc_auc_score(labels, scores[mask]))
                                 if len(np.unique(labels)) == 2 else None)
    for name, mask in [('high', high), ('high_same_genus', high & genus)]:
        positive = mask & (y == 1)
        result[name+'_errors'] = int(positive.sum())
        result[name+'_recall'] = float(review[positive].mean()) if positive.any() else None
    return result


def report(out, lock, x, y, rows, split):
    source = lock['cache_identity']['provenance']
    tax = taxonomy(source)
    order = sorted(range(len(rows)), key=lambda i: rows[i]['sample_key'])
    rows = [rows[i] for i in order]
    x, y = x[order], y[order]
    truth = np.array([r['target'] for r in rows])
    pred = np.array([r['prediction'] for r in rows])
    g = tax.genus[truth]
    genus = (g == tax.genus[pred]) & (np.bincount(tax.genus)[g] > 1)
    hard = np.isin(truth, lock['pair_members'])
    high = confidence(x, lock['cache_identity']['schema']) >= lock['confidence']
    table, predictions = [], {}
    for model in lock['suite']:
        name = model['variant']
        scores = predict_detector(model, x[:, model['columns']])
        predictions[name] = scores
        metrics = summarize(y, scores, genus, hard, high, model['threshold'], lock['budget'])
        table.append(dict(split=split, group=source['group'], synthetic=source.get('synthetic', False),
                          classifier_seed=source['classifier_seed'], detector_seed=model['seed'],
                          variant=name, parameters=model['trainable_parameters'], **metrics))
    with (out/'summary.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with (out/'metrics_x100.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['group','variant', *TABLE_COLUMNS, 'accuracy *100','error_rate *100'])
        for row in table:
            writer.writerow([row['group'],row['variant'], *[100*row[k] for k in TABLE_KEYS],
                             100*row['accuracy'],100*row['error_rate']])
    with (out/'scores.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_key','target','prediction','error','same_genus_cohort',
                         'hard_pair_cohort','high_confidence', *predictions])
        writer.writerows(zip((r['sample_key'] for r in rows), truth, pred, y,
                             genus, hard, high, *predictions.values()))


def fit(args):
    train, x, y, rows = load_cache(args.train, 'detector_train')
    cal, v, labels, records = load_cache(args.cal, 'detector_calibration')
    source = train['provenance']
    if cache_identity(train) != cache_identity(cal):
        raise ValueError('Need matching C or D caches')
    cfg = config(args.config) if getattr(args,'config',None) else {}
    validate_source(train,cfg or None)
    settings = cfg.get('detectors',{}).get('logistic',{'c_grid':[.1,1.,10.]})
    if not train['prototype_manifest_sha256']:
        raise ValueError('Need prototype provenance')
    if {r['sample_key'] for r in rows}.intersection(r['sample_key'] for r in records):
        raise ValueError('Train/calibration overlap')
    if not 0 < args.budget <= 1 or (args.confidence is not None and not 0 <= args.confidence <= 1):
        raise ValueError('Invalid review budget or confidence')
    ids = members(args.pairs, taxonomy(source))
    select, threshold = train_test_split(np.arange(len(labels)), test_size=.5,
                                         stratify=labels, random_state=42)
    if len(np.unique(labels[threshold])) != 2:
        raise ValueError('Insufficient calibration samples')
    high = args.confidence
    if high is None:
        high = float(np.quantile(confidence(v[threshold], train['schema']), .9))
    suite = []
    for name in VARIANTS:
        cols, features = select_columns(train['schema']['names'], name)
        model = fit_detector('logistic', x[:, cols], y, v[select][:, cols], labels[select],
                             settings, args.seed)
        scores = predict_detector(model, v[threshold][:, cols])
        model.update(variant=name, columns=cols, feature_names=features,
                     threshold=cutoff(labels[threshold], scores))
        suite.append(model)
    lock = dict(suite[-1], kind='tlfd_locked_detector', group=source['group'],
                detector='logistic', suite=suite, cache_identity=cache_identity(train),
                training_settings=settings, classifier_frozen=True,
                confidence=high, confidence_source='Q2' if args.confidence is not None else 'threshold_p90',
                budget=args.budget, pair_members=ids, pairs_sha256=sha256(args.pairs) if ids else None,
                train_sha256=sha256(args.train/'manifest.json'), cal_sha256=sha256(args.cal/'manifest.json'),
                threshold_indices=threshold.tolist(), official_val_used=False)
    out = new_directory(args.out)
    write_json(out/'model.json', lock)
    report(out, lock, v[threshold], labels[threshold], [records[i] for i in threshold],
           'calibration_threshold_only')


def test(args):
    lock = require_model(args.model)
    if 'suite' not in lock:
        raise ValueError('Expected a locked ablation suite')
    if not lock['pair_members'] and not lock['cache_identity']['provenance'].get('synthetic'):
        raise ValueError('Freeze Q2 --pairs during fit before formal testing')
    meta, x, y, rows = load_cache(args.official, 'official_val')
    if cache_identity(meta) != lock['cache_identity'] or meta['locked_model_sha256'] != sha256(args.model):
        raise ValueError('Official cache must be exported against this suite lock')
    out = new_directory(args.out)
    report(out, lock, x, y, rows, 'official_val')
    write_json(out/'evaluation.json', dict(group=lock['group'],model=sha256(args.model),
               cache=sha256(args.official/'manifest.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    dev = sub.add_parser('fit')
    for key in ('train','cal','out'):
        dev.add_argument(key, type=Path)
    dev.add_argument('--pairs', type=Path, help='Q2 fixed_hard_pairs.csv (required for real final test)')
    dev.add_argument('--config', type=Path, help='Check classifier identity and use its logistic search grid')
    dev.add_argument('--confidence', type=float, help='Q2 sigmoid margin cutoff, default calibration P90')
    dev.add_argument('--budget', type=float, default=.1)
    dev.add_argument('--seed', type=int, default=42)
    dev.set_defaults(run=fit)
    final = sub.add_parser('test')
    for key in ('official','model','out'):
        final.add_argument(key, type=Path)
    final.add_argument('--allow-official-val', action='store_true', required=True)
    final.set_defaults(run=test)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
