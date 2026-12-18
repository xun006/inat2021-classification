"""Error-positive metrics, all four table values multiplied by 100."""
from __future__ import annotations
import csv
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from .common import write_json, output_path

TABLE_COLUMNS = ('AUROC ↑ *100', 'FPR@95TPR ↓ *100', 'Error AUPRC ↑ *100', 'AURC ↓ *100')
TABLE_KEYS = ('auroc', 'fpr_at_95_tpr', 'error_auprc', 'aurc')


def risk_coverage(errors, scores):
    order = np.argsort(scores, kind='stable')  # accept low error risk first
    e, s = errors[order].astype(float), scores[order]
    ends = np.r_[np.flatnonzero(np.diff(s))+1, len(s)]
    risks = np.empty(len(s), dtype=float)
    start, prev = 0, 0.0
    for end in ends:
        total = e[start:end].sum()
        within = np.arange(1, end-start+1)
        risks[start:end] = (prev+within*total/(end-start))/np.arange(start+1, end+1)
        start, prev = end, prev+total
    return np.arange(1, len(s)+1)/len(s), risks


def failure_metrics(errors, scores):
    e, s = np.asarray(errors), np.asarray(scores, dtype=float)
    if e.ndim != 1 or s.shape != e.shape or set(np.unique(e)) != {0, 1}:
        raise ValueError('Four metrics require matching 1D arrays with both correct(0) and error(1)')
    if not np.isfinite(s).all():
        raise ValueError('Nonfinite risk scores')
    fpr, tpr, _ = roc_curve(e, s, drop_intermediate=False)
    _, risks = risk_coverage(e, s)
    return dict(auroc=float(roc_auc_score(e, s)),
                fpr_at_95_tpr=float(np.interp(.95, tpr, fpr)),
                error_auprc=float(average_precision_score(e, s)), aurc=float(risks.mean()))


def report(directory, errors, scores, method, rows=None, extra=None):
    from pathlib import Path
    directory = Path(directory)
    raw = failure_metrics(errors, scores)
    values = [raw[k]*100 for k in TABLE_KEYS]
    write_json(directory/'metrics.json', {
        'method': method, 'raw_0_1': raw,
        'table_x100': dict(zip(TABLE_COLUMNS, values)),
        'samples': len(errors), 'errors': int(np.sum(errors)),
        'error_prevalence': float(np.mean(errors)), 'accuracy': float(1-np.mean(errors)),
        'positive_class': 'misclassification', 'higher_score': 'more likely error',
        'fpr_definition': 'fraction of correct samples flagged at 95% error recall; ROC interpolation',
        'error_auprc_definition': 'non-interpolated average precision',
        'aurc_definition': 'mean selective risk over coverages 1/N..1; expected random order within ties',
        'extra': extra or {}})
    with output_path(directory/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['method',*TABLE_COLUMNS]); w.writerow([method,*values])
    output_path(directory/'metrics.md').write_text(
        '| method | '+' | '.join(TABLE_COLUMNS)+' |\n|---|---:|---:|---:|---:|\n| '+method+' | '+
        ' | '.join(f'{v:.4f}' for v in values)+' |\n',encoding='utf-8')
    coverage, risk = risk_coverage(np.asarray(errors), np.asarray(scores))
    with output_path(directory/'risk_coverage.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['coverage','risk']); w.writerows(zip(coverage,risk))
    if rows is not None:
        with output_path(directory/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['sample_key','target','prediction','error','tlfd_error_risk'])
            w.writerows((r['sample_key'],r['target'],r['prediction'],int(e),float(s))
                        for r,e,s in zip(rows,errors,scores))
    return dict(zip(TABLE_COLUMNS,values))
