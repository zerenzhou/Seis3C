#!/usr/bin/env python3
"""Build the revised manuscript tables directly from stored result files.

Every number in the generated tables is read from results/SEIS-E1, SEIS-E2,
SEIS-E3, SEIS-EFFICIENCY and SEIS-REV; nothing is typed by hand. Spreads are
sample standard deviations (ddof=1) over the three event-group splits
(R2-1c). Where several training seeds exist for a split, the split value is
the mean over seeds and the within-split (between-run) SD is reported
separately (R2-1a). Missing results render as "n/a" or as a red PENDING marker
so that incomplete tables are visible.

Outputs (LaTeX table environments) go to paper/v2/tables/:
  e1_main.tex          Table 1  E1 clean adaptation
  design_contrasts.tex Table 2  paired design comparisons (token vs pooled vs Seis3C)
  e2_main.tex          Table 3  E2 robustness (Sundial detail + backbones)
  shortcut.tex         Table 4  metadata-only floor and held-out splits
  ablation.tex         Table 5  ablation and model footprint
  si_e3.tex            Table S  E3 cross-corpus transfer

Example:
    .venv/bin/python scripts/build_revision_tables.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
REV = RES / 'SEIS-REV'
SPLITS = (42, 123, 2024)
EXTRA_SEEDS = (1001, 1002)
SUB = {'sundial': 'mvp', 'chronos2': 'chronos2', 'mantis_v2': 'mantis_v2'}
NAME = {'sundial': 'Sundial', 'chronos2': 'Chronos-2', 'mantis_v2': 'Mantis-v2'}
PENDING = r'\pending{run}'
FAILURE_F1 = 0.65  # Miss.-Z Macro-F1 below this marks a failed robust run
# (setting, backbone, method) combinations that are queued but not finished.
# Contrasts involving an unfinished, unqueued method are omitted instead.
QUEUED = {
    ('E1 polarity', 'chronos2', 'token_concat_matched'),
    ('E2 robust avg.', 'chronos2', 'token_concat_matched_robust'),
    ('E2 robust avg.', 'mantis_v2', 'token_concat_matched_robust'),
    ('Held-out source regions', 'chronos2', 'seis3c'),
    ('Held-out source regions', 'chronos2', 'concat_matched'),
}


# ----------------------------------------------------------------- loading

def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def metric(record: dict, key: str) -> float:
    clean = record.get('test_clean') or {}
    e2 = record.get('test_e2') or {}
    missing = e2.get('missing') or {}
    if not missing and 'missing_components' in e2:  # reference-encoder layout
        missing = e2['missing_components']['by_condition']
        e2 = {**e2, 'summary': {**e2['summary'], **{k: v for k, v in e2['missing_components'].items()
                                                     if k.startswith('missing_1h')}}}
    rotated = e2.get('rotated_h') or {}
    if 'mean_macro_f1_nonzero' in rotated:
        rotated = {'nonzero_mean_macro_f1': rotated['mean_macro_f1_nonzero']}
    if key == 'f1':
        return float(clean['macro_f1'])
    if key == 'auroc':
        return float(clean['macro_auroc'])
    if key == 'roth':
        return float(rotated['nonzero_mean_macro_f1'])
    if key == 'm1h':
        return float(e2['summary']['missing_1h_mean_macro_f1'])
    if key in ('drop_z', 'z_only'):
        return float(missing[key]['macro_f1'])
    if key == 'missing_mean':
        return float(np.mean([e2['summary']['missing_1h_mean_macro_f1'],
                              missing['drop_z']['macro_f1'], missing['z_only']['macro_f1']]))
    if key == 'robust':
        return float(e2['summary']['f1_robust'])
    if key == 'drop':
        return float(e2['summary']['average_absolute_drop'])
    if key == 'worst':
        return float(e2['summary']['worst_condition_macro_f1'])
    if key == 'src_auroc':
        return float(record['source_test']['macro_auroc'])
    if key == 'tgt_auroc':
        return float(record['target_test']['macro_auroc'])
    if key == 'tgt_f1':
        return float(record['target_test']['macro_f1'])
    if key == 'transfer_drop':
        return float(record['source_test']['macro_auroc'] - record['target_test']['macro_auroc'])
    raise KeyError(key)


_COMPLETE = None


def _complete_value(path: Path, key: str) -> float | None:
    """E2 metric recomputed on complete three-component records (see
    scripts/analyze_e2_complete_records.py); keys use the prefix 'c:'."""
    global _COMPLETE
    if _COMPLETE is None:
        table = pd.read_csv(REV / 'analysis' / 'e2_complete_records.csv')
        _COMPLETE = {row['result']: row for _, row in table.iterrows()}
    row = _COMPLETE.get(str(path.relative_to(ROOT)))
    if row is None:
        return None
    name = {'f1': 'clean', 'missing_mean': 'missing_mean'}.get(key, key)
    return float(row[name])


def _value(path: Path, key: str) -> float | None:
    if key.startswith('c:'):
        return _complete_value(path, key[2:]) if path.exists() else None
    record = _load(path)
    return None if record is None else metric(record, key)


def runs(roots: list[Path], method: str, split: int, key: str, seeds: bool = True) -> dict[int, float]:
    """Return {train_seed: value} for one method and split across result roots."""
    out = {}
    for root in roots:
        value = _value(root / 'per_split' / f'{method}__seed{split}.json', key)
        if value is not None and split not in out:
            out[split] = value
        if seeds:
            for seed in EXTRA_SEEDS:
                value = _value(root / 'per_split' / f'{method}__seed{split}__init{seed}.json', key)
                if value is not None and seed not in out:
                    out[seed] = value
    return out


def split_values(roots, method, key, seeds=False) -> np.ndarray | None:
    """Per-split values (mean over available train seeds when seeds=True)."""
    values = []
    for split in SPLITS:
        r = runs(roots, method, split, key, seeds=seeds)
        if not r:
            return None
        values.append(np.mean(list(r.values())))
    return np.asarray(values)


# -------------------------------------------------------------- formatting

def fmt(values, digits=4, bold=False) -> str:
    if values is None:
        return 'n/a'
    values = np.asarray(values, dtype=float)
    mean, sd = values.mean(), values.std(ddof=1)
    body = f'{mean:.{digits}f} \\pm {sd:.{digits}f}'
    return f'$\\mathbf{{{body}}}$' if bold else f'${body}$'


def fmt_stack(values, digits=4, bold=False) -> str:
    if values is None:
        return 'n/a'
    values = np.asarray(values, dtype=float)
    mean, sd = f'{values.mean():.{digits}f}', f'\\pm {values.std(ddof=1):.{digits}f}'
    if bold:
        mean, sd = f'\\mathbf{{{mean}}}', f'\\mathbf{{{sd}}}'
    return f'\\shortstack{{${mean}$\\\\${sd}$}}'


def signed(x: float, digits=4) -> str:
    return f'{x:+.{digits}f}'.replace('-', '$-$').replace('+', '$+$')


def bold_max(cells: dict, lower_is_better=False) -> set:
    """Keys of the best mean among non-missing cells."""
    means = {k: np.mean(v) for k, v in cells.items() if v is not None}
    if not means:
        return set()
    target = min(means.values()) if lower_is_better else max(means.values())
    return {k for k, m in means.items() if round(m, 4) == round(target, 4)}


def params(roots, method) -> str:
    for root in roots:
        record = _load(root / 'per_split' / f'{method}__seed42.json')
        if record and record.get('n_trainable') is not None:
            return f"{int(record['n_trainable']):,}"
        if record and record.get('probe_path') and Path(record['probe_path']).exists():
            import joblib  # frozen-linear reference: logistic-regression head size
            clf = joblib.load(record['probe_path'])['clf']
            return f'{int(clf.coef_.size + clf.intercept_.size):,}'
    return 'n/a'


# ------------------------------------------------------------------ tables

def e1_roots(task, backbone):
    return [RES / 'SEIS-E1' / 'pnw' / task / SUB[backbone],
            REV / 'E1-token-concat' / task / backbone,
            REV / 'E1-token-z-only' / task / backbone]


E1_ROWS = [
    ('z_only', 'Z-only'),
    ('concat', 'Pooled concat, linear'),
    ('zh_norm', 'ZH-Norm'),
    ('native_multivariate', 'Native multivariate, linear'),
    ('native_multivariate_matched', 'Native multivariate + matched MLP'),
    ('concat_matched', 'Pooled concat + matched MLP'),
    ('token_z_only_matched', 'Token, Z only + matched MLP'),
    ('token_concat_matched', 'Token concat + matched MLP'),
    ('seis3c', '\\method'),
]
REFS = [('seislm', 'SeisLM'), ('seisclip', 'SeisCLIP'), ('seismollm', 'SeisMoLLM'),
        ('seist', 'SeisT'), ('xresnet_sup', 'XResNet1D-Sup')]


def table_e1() -> str:
    cols = [('event_type', 'f1'), ('event_type', 'auroc'), ('polarity', 'f1'), ('classification', 'f1')]
    blocks = []
    cells_by_col = {c: {} for c in cols}
    layout = []
    for backbone in ('sundial', 'chronos2', 'mantis_v2'):
        rows = []
        for method, label in E1_ROWS:
            if method.startswith('native') and backbone != 'chronos2':
                continue
            vals = [split_values(e1_roots(t, backbone), method, k) for t, k in cols]
            if all(v is None for v in vals):
                continue
            for c, v in zip(cols, vals):
                cells_by_col[c][(backbone, method)] = v
            rows.append((method, label, vals, params(e1_roots('event_type', backbone), method)))
        layout.append((NAME[backbone], backbone, rows))
    ref_rows = []
    for method, label in REFS:
        vals = []
        for t, k in cols:
            roots = [RES / 'SEIS-E1' / 'references' / t, RES / 'SEIS-E1' / 'pnw' / t / 'mvp']
            vals.append(split_values(roots, method, k))
        for c, v in zip(cols, vals):
            cells_by_col[c][('ref', method)] = v
        p = params([RES / 'SEIS-E1' / 'references' / 'event_type', RES / 'SEIS-E1' / 'pnw' / 'event_type' / 'mvp'], method)
        ref_rows.append((method, label, vals, p))
    layout.append(('References', 'ref', ref_rows))
    best = {c: bold_max(cells_by_col[c]) for c in cols}

    lines = []
    for group, key, rows in layout:
        lines.append(f'    \\multirow{{{len(rows)}}}{{*}}{{{group}}}')
        for method, label, vals, p in rows:
            cells = [fmt(v, bold=(key, method) in best[c]) for c, v in zip(cols, vals)]
            if method.startswith('token') and vals[2] is None:
                cells[2] = 'n/a'
            if method.startswith('token'):
                cells[3] = 'n/a'
            lines.append(f'      & {label} & ' + ' & '.join(cells) + f' & {p} \\\\')
        lines.append('    \\addlinespace')
    body = '\n'.join(lines[:-1])
    return rf'''\begin{{table}}[!htbp]
  \centering
  \caption{{Clean single-data-set adaptation on PNW (E1). Entries are mean $\pm$
  sample standard deviation over the three event-group splits (one training run
  per split). Earthquake/explosion and three-class test sets keep the natural
  class prevalence (8.5\% explosions); polarity uses decidable analyst P
  polarities. All TSFM rows keep the backbone frozen; matched-MLP and token
  rows have trainable parameter counts matched to \method within $<0.1\%$.
  Bold marks the highest mean in each column. Paired differences are given in
  Table~\ref{{tab:design-contrasts}}.}}
  \label{{tab:e1-main}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.6pt}}
  \renewcommand{{\arraystretch}}{{1.03}}
  \begin{{adjustbox}}{{max width=\textwidth}}
  \begin{{tabular}}{{@{{}}L{{0.11\linewidth}}L{{0.27\linewidth}}ccccr@{{}}}}
    \toprule
    Backbone & Adaptation &
    \shortstack{{Eq./expl.\\Macro-F1}} &
    \shortstack{{Eq./expl.\\AUROC}} &
    \shortstack{{Polarity\\Macro-F1}} &
    \shortstack{{Three-class\\Macro-F1}} &
    \shortstack{{Trainable\\parameters}} \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
  \end{{adjustbox}}
\end{{table}}
'''


def contrast_row(label_setting, backbone, cand, ref, roots_c, roots_r, key, seeds=True):
    """Paired contrast with split-level and run-level spread."""
    split_diffs, run_diffs, n_runs = [], [], []
    for split in SPLITS:
        rc = runs(roots_c, cand, split, key, seeds=seeds)
        rr = runs(roots_r, ref, split, key, seeds=seeds)
        common = sorted(set(rc) & set(rr))
        if not common:
            return None
        diffs = [rc[s] - rr[s] for s in common]
        run_diffs.append(diffs)
        n_runs.append(len(common))
        split_diffs.append(float(np.mean(diffs)))
    split_diffs = np.asarray(split_diffs)
    within = [np.std(d, ddof=1) for d in run_diffs if len(d) > 1]
    flat = [x for d in run_diffs for x in d]
    return {
        'setting': label_setting, 'backbone': backbone, 'cand': cand, 'ref': ref,
        'mean': float(split_diffs.mean()), 'split_sd': float(split_diffs.std(ddof=1)),
        'min': float(split_diffs.min()), 'max': float(split_diffs.max()),
        'run_sd': float(np.sqrt(np.mean(np.square(within)))) if within else None,
        'n_pos': int(sum(x > 0 for x in flat)), 'n': len(flat),
        'runs_per_split': '/'.join(str(n) for n in n_runs),
    }


def contrast_specs():
    seeds_e1 = lambda b: REV / 'E1-train-seeds' / 'event_type' / b  # noqa: E731
    specs = []
    for task, setting in (('event_type', 'E1 eq./expl.'), ('polarity', 'E1 polarity')):
        for b in ('sundial', 'chronos2', 'mantis_v2'):
            roots = e1_roots(task, b) + ([seeds_e1(b)] if task == 'event_type' else [])
            specs.append((setting, b, roots, 'f1', 'token_concat_matched', 'concat_matched', 'seis3c'))
    for b in ('sundial', 'chronos2', 'mantis_v2'):
        roots = e1_roots('event_type', b) + [seeds_e1(b)]
        specs.append(('E1 eq./expl., complete 3C', b, roots, 'c:f1', 'token_concat_matched', 'concat_matched', 'seis3c'))
    e2 = lambda b: [RES / 'SEIS-E2' / 'pnw' / 'event_type' / SUB[b], REV / 'E2-token-concat' / 'event_type' / b,  # noqa: E731
                    REV / 'E2-train-seeds' / 'event_type' / b]
    for b in ('sundial', 'chronos2', 'mantis_v2'):
        specs.append(('E2 robust avg.', b, e2(b), 'c:robust', 'token_concat_matched_robust',
                      'concat_matched_robust', 'seis3c_robust'))
    for unit, setting in (('station', 'Held-out stations'), ('source-block', 'Held-out source regions')):
        for b in ('sundial', 'chronos2'):
            roots = [REV / f'E1-{unit}-split' / 'event_type' / b]
            specs.append((setting, b, roots, 'f1', 'token_concat_matched', 'concat_matched', 'seis3c'))
    return specs


def table_contrasts() -> tuple[str, pd.DataFrame]:
    rows = []
    for setting, b, roots, key, tok, pooled, s3c in contrast_specs():
        for cand, ref, name in ((tok, pooled, 'Token $-$ pooled'),
                                (tok, 'token_z_only_matched', 'Token $-$ token, Z only'),
                                (s3c, tok, '\\method $-$ token'),
                                (s3c, pooled, '\\method $-$ pooled')):
            row = contrast_row(setting, b, cand, ref, roots, roots, key)
            if row is None:
                missing = [m for m in (cand, ref) if split_values(roots, m, key) is None]
                if all((setting, b, m) in QUEUED for m in missing):
                    rows.append({'setting': setting, 'backbone': b, 'contrast': name, 'pending': True})
                continue
            row['contrast'] = name
            rows.append(row)
    frame = pd.DataFrame(rows)
    lines, last = [], None
    for _, r in frame.iterrows():
        group = (r['setting'], r['backbone'])
        lead = f"{r['setting']} & {NAME[r['backbone']]}" if group != last else ' & '
        if last is not None and group != last:
            lines.append('    \\addlinespace[1pt]')
        last = group
        if r.get('pending') is True:
            lines.append(f"    {lead} & {r['contrast']} & \\multicolumn{{5}}{{c}}{{{PENDING}}} \\\\")
            continue
        run_sd = 'n/a' if r['run_sd'] is None or np.isnan(r['run_sd']) else f"{r['run_sd']:.4f}"
        lines.append(
            f"    {lead} & {r['contrast']} & {signed(r['mean'])} & {r['split_sd']:.4f} & "
            f"[{signed(r['min'])}, {signed(r['max'])}] & {run_sd} & {int(r['n_pos'])}/{int(r['n'])} \\\\")
    body = '\n'.join(lines)
    table = rf'''\begin{{table}}[!htbp]
  \centering
  \caption{{Paired comparisons of the three ways to combine component
  representations at matched trainable capacity. $\Delta$ is the candidate
  minus the reference for Macro-F1 (robust-average Macro-F1 for E2), paired
  within each event-group split and training seed. Split values average the
  available training seeds; Split SD and Range describe the three split
  values; Run SD is the root-mean-square within-split SD across training seeds
  (n/a with one run per split); Positive counts paired runs with $\Delta>0$.
  Rows marked ``complete 3C'' and all E2 rows are scored on complete
  three-component test records only (about 19,700 per split), excluding the
  naturally vertical-only records.
  Held-out evaluations use station or 0.5$^\circ$ source-region splits with
  one run per split.}}
  \label{{tab:design-contrasts}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.6pt}}
  \renewcommand{{\arraystretch}}{{0.92}}
  \begin{{adjustbox}}{{max width=\textwidth}}
  \begin{{tabular}}{{@{{}}llllcccc@{{}}}}
    \toprule
    Setting & Backbone & Contrast & $\Delta$ & Split SD & Range & Run SD & Positive \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
  \end{{adjustbox}}
\end{{table}}
'''
    return table, frame


E2_SUNDIAL = [
    ('concat', 'Pooled concat, linear'),
    ('concat_robust', 'Pooled linear-Robust'),
    ('concat_matched_robust', 'Pooled-Matched-Robust'),
    ('token_concat_matched_robust', 'Token-Matched-Robust'),
    ('zh_norm', 'ZH-Norm'),
    ('seis3c', '\\method'),
    ('seis3c_rotation', '\\method + rot. task loss'),
    ('seis3c_robust', '\\method-Robust'),
]
E2_REFS = [('seislm', 'SeisLM'), ('seisclip', 'SeisCLIP'), ('seismollm', 'SeisMoLLM'),
           ('seist', 'SeisT'), ('xresnet_sup', 'XResNet1D-Sup'), ('xresnet_robust', 'XResNet1D-Robust')]


def table_e2() -> str:
    sundial = [RES / 'SEIS-E2' / 'pnw' / 'event_type' / 'mvp', REV / 'E2-token-concat' / 'event_type' / 'sundial']
    refs = [RES / 'SEIS-E2' / 'references' / 'event_type', RES / 'SEIS-E2' / 'pnw' / 'event_type' / 'mvp']
    panels = [('A', ['c:f1', 'c:roth', 'c:m1h', 'c:drop_z'], ['Clean', 'Rot.-H', 'Miss.-1H', 'Miss.-Z'], [False] * 4),
              ('B', ['c:z_only', 'c:robust', 'c:drop', 'c:worst'], ['Z-only', 'Robust Avg.', 'Drop', 'Worst'],
               [False, False, True, False])]
    out = []
    for panel, keys, heads, lower in panels:
        groups = [('Sundial', sundial, E2_SUNDIAL), ('References', refs, E2_REFS)]
        cells = {k: {} for k in keys}
        data = []
        for gname, roots, rows in groups:
            g = []
            for method, label in rows:
                vals = [split_values(roots, method, k) for k in keys]
                if all(v is None for v in vals):
                    continue
                for k, v in zip(keys, vals):
                    cells[k][(gname, method)] = v
                g.append((method, label, vals))
            data.append((gname, g))
        best = {k: bold_max(cells[k], lower_is_better=lo) for k, lo in zip(keys, lower)}
        lines = []
        for gname, g in data:
            lines.append(f'    \\multirow{{{len(g)}}}{{*}}{{{gname}}}')
            for method, label, vals in g:
                lines.append(f'      & {label} & ' + ' & '.join(
                    fmt(v, bold=(gname, method) in best[k]) for k, v in zip(keys, vals)) + ' \\\\')
            lines.append('    \\addlinespace')
        head = ' & '.join(heads)
        title = ('Clean, rotation, and missing-component conditions' if panel == 'A'
                 else 'Vertical-only and robustness summaries')
        out.append(rf'''  \begin{{adjustbox}}{{max width=\textwidth}}
  \begin{{tabular}}{{@{{}}L{{0.11\linewidth}}L{{0.25\linewidth}}cccc@{{}}}}
    \toprule
    \multicolumn{{6}}{{l}}{{\textbf{{{panel}. {title} (Sundial and references)}}}} \\
    Backbone & Method & {head} \\
    \midrule
{chr(10).join(lines[:-1])}
    \bottomrule
  \end{{tabular}}
  \end{{adjustbox}}''')
    # Panel C: backbones
    keys = ['c:f1', 'c:robust', 'c:worst', 'c:drop_z']
    lines = []
    for b in ('sundial', 'chronos2', 'mantis_v2'):
        roots = [RES / 'SEIS-E2' / 'pnw' / 'event_type' / SUB[b], REV / 'E2-token-concat' / 'event_type' / b,
                 REV / 'E2-train-seeds' / 'event_type' / b]
        methods = [('concat_matched_robust', 'Pooled-Matched-Robust'),
                   ('token_concat_matched_robust', 'Token-Matched-Robust'),
                   ('seis3c_robust', '\\method-Robust')]
        vals = {m: [split_values(roots, m, k, seeds=True) for k in keys] for m, _ in methods}
        fails = {}
        for m, _ in methods:
            dz = [v for split in SPLITS for v in runs(roots, m, split, 'drop_z').values()]
            fails[m] = f'{sum(v < FAILURE_F1 for v in dz)}/{len(dz)}' if dz else 'n/a'
        present = [(m, l) for m, l in methods if any(v is not None for v in vals[m])]
        best = {k: bold_max({m: vals[m][i] for m, _ in present}) for i, k in enumerate(keys)}
        lines.append(f'    \\multirow{{{len(present)}}}{{*}}{{{NAME[b]}}}')
        for m, label in present:
            lines.append(f'      & {label} & ' + ' & '.join(
                fmt(vals[m][i], bold=m in best[k]) for i, k in enumerate(keys)) + ' \\\\')
        lines.append('    \\addlinespace')
    out.append(rf'''  \begin{{adjustbox}}{{max width=\textwidth}}
  \begin{{tabular}}{{@{{}}L{{0.11\linewidth}}L{{0.25\linewidth}}cccc@{{}}}}
    \toprule
    \multicolumn{{6}}{{l}}{{\textbf{{C. Robust-trained designs across backbones (all training runs)}}}} \\
    Backbone & Method & Clean & Robust Avg. & Worst & Miss.-Z \\
    \midrule
{chr(10).join(lines[:-1])}
    \bottomrule
  \end{{tabular}}
  \end{{adjustbox}}''')
    panels_tex = '\n\n  \\vspace{4pt}\n\n'.join(out)
    return rf'''\begin{{table}}[!htbp]
  \centering
  \caption{{Cross-condition earthquake/explosion robustness (E2). All entries are
  Macro-F1 on the complete three-component test records (about 19,700 per
  split), mean $\pm$ sample standard deviation over the three event-group
  splits. Naturally vertical-only records are excluded because the synthetic
  views either leave them unchanged or, for Miss.-Z, reduce them to all-zero
  inputs; results on all records are in Supplementary
  Table~\ref{{S-tab:e2-all-records}}. Rot.-H is the mean over the 11 nonzero horizontal rotations;
  Miss.-1H averages missing N and missing E; Robust Avg. and Drop follow
  Equations~\eqref{{eq:robust-f1}}--\eqref{{eq:robust-drop}}; Worst is the minimum
  condition F1 within a split. Panels A and B use one training run per split.
  Panel C averages, within each split, all available training runs (three per
  split for Sundial, one for Chronos-2 and Mantis-v2) before taking mean and SD
  over splits. Bold marks the best mean in each column (lowest for Drop)
  within each panel or backbone.}}
  \label{{tab:e2-main}}
  \scriptsize
  \setlength{{\tabcolsep}}{{3pt}}
  \renewcommand{{\arraystretch}}{{0.93}}
{panels_tex}
\end{{table}}
'''


def table_shortcut() -> str:
    units = [('event', 'Event-grouped'), ('station', 'Held-out stations'), ('source_block', 'Held-out source regions')]
    floor = {u: pd.read_csv(REV / 'metadata-floor' / u / 'per_split.csv') if (REV / 'metadata-floor' / u / 'per_split.csv').exists() else None
             for u, _ in units}
    meta_rows = [('latlon', 'Source latitude/longitude'), ('depth', 'Catalogue depth'),
                 ('hour', 'Origin hour (local)'), ('station', 'Station identity'),
                 ('acquisition', 'Channel code, missing count'), ('all', 'All metadata')]
    lines = [r'    \multicolumn{7}{l}{\textit{Metadata only (gradient-boosted trees, no waveform)}} \\']
    for feat, label in meta_rows:
        cells = []
        for u, _ in units:
            f = floor[u]
            if f is None:
                cells += ['n/a', 'n/a']
                continue
            sub = f[f['features'] == feat]
            cells += [fmt(sub['test_macro_f1'].to_numpy(), 3), fmt(sub['test_auroc'].to_numpy(), 3)]
        lines.append(f'    {label} & & ' + ' & '.join(cells) + ' \\\\')
    lines.append(r'    \addlinespace')
    lines.append(r'    \multicolumn{7}{l}{\textit{Waveform adapters (frozen TSFM, matched capacity)}} \\')
    roots = {
        'event': lambda b: e1_roots('event_type', b),
        'station': lambda b: [REV / 'E1-station-split' / 'event_type' / b],
        'source_block': lambda b: [REV / 'E1-source-block-split' / 'event_type' / b],
    }
    for b in ('sundial', 'chronos2'):
        for m, label in (('concat_matched', 'Pooled concat + MLP'), ('token_concat_matched', 'Token concat + MLP'),
                         ('seis3c', '\\method')):
            cells = []
            for u, _ in units:
                f1 = split_values(roots[u](b), m, 'f1')
                au = split_values(roots[u](b), m, 'auroc')
                ran = (u == 'event') or (u == 'station' and b == 'sundial') or u == 'source_block'
                if f1 is None and ran and not (b == 'chronos2' and m == 'token_concat_matched'):
                    cells += [PENDING, PENDING]
                else:
                    cells += [fmt(f1, 3), fmt(au, 3)]
            lines.append(f'    {label} & {NAME[b]} & ' + ' & '.join(cells) + ' \\\\')
    body = '\n'.join(lines)
    head = ' & '.join(f'\\multicolumn{{2}}{{c}}{{{name}}}' for _, name in units)
    return rf'''\begin{{table}}[!htbp]
  \centering
  \caption{{Shortcut controls and held-out evaluation for PNW earthquake/explosion
  classification. Metadata-only classifiers use the same train/validation/test
  membership as the waveform models, with the decision threshold chosen on
  validation Macro-F1; station identity is encoded as a smoothed training-set
  explosion rate. Held-out stations: test stations never appear in training.
  Held-out source regions: events are split by 0.5$^\circ$ source cells.
  Station identity carries no information under held-out stations by
  construction (AUROC 0.500); its Macro-F1 there reflects a degenerate
  threshold. Metadata Macro-F1 uses a validation-selected threshold and
  waveform Macro-F1 the argmax rule, so AUROC is the fairer comparison. Entries
  are mean $\pm$ sample standard deviation over three splits (one run per split).}}
  \label{{tab:shortcut}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.6pt}}
  \renewcommand{{\arraystretch}}{{0.93}}
  \begin{{adjustbox}}{{max width=\textwidth}}
  \begin{{tabular}}{{@{{}}llcccccc@{{}}}}
    \toprule
    Model or features & Backbone & {head} \\
    \cmidrule(lr){{3-4}}\cmidrule(lr){{5-6}}\cmidrule(lr){{7-8}}
    & & Macro-F1 & AUROC & Macro-F1 & AUROC & Macro-F1 & AUROC \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
  \end{{adjustbox}}
\end{{table}}
'''


ABLATIONS = [
    ('seis3c_robust', 'Full \\method-Robust'),
    ('seis3c_no_component_id_robust', 'Without component identity'),
    ('seis3c_no_mask_aware_robust', 'Without observation mask'),
    ('seis3c_no_rotation_task_loss_robust', 'Without rotated-view task loss'),
    ('seis3c_no_js_robust', 'Without prediction JS'),
    ('seis3c_no_channel_mask_robust', 'Without channel-mask training'),
    ('token_concat_matched_robust', 'Token concat instead of fusion$^\\ddagger$'),
    ('concat_matched_robust', 'Pooled concat instead of fusion$^\\ddagger$'),
]


def table_ablation() -> str:
    roots = [RES / 'SEIS-E2' / 'pnw' / 'event_type' / 'mvp', REV / 'E2-token-concat' / 'event_type' / 'sundial']
    keys = ['c:f1', 'c:roth', 'c:missing_mean', 'c:robust', 'c:drop', 'c:worst']
    full = {k: split_values(roots, 'seis3c_robust', k) for k in keys}
    vals = {m: {k: split_values(roots, m, k) for k in keys} for m, _ in ABLATIONS}
    best = {k: bold_max({m: vals[m][k] for m, _ in ABLATIONS}, lower_is_better=(k == 'c:drop')) for k in keys}
    lines = []
    for m, label in ABLATIONS:
        cells = [fmt_stack(vals[m][k], bold=m in best[k]) for k in keys]
        if m == 'seis3c_robust' or vals[m]['c:robust'] is None:
            delta = 'n/a'
        else:
            d = full['c:robust'] - vals[m]['c:robust']
            delta = f'\\shortstack{{${d.mean():+.4f}$\\\\$\\pm {d.std(ddof=1):.4f}$}}'
        lines.append(f'    {label} & ' + ' & '.join(cells) + f' & {delta} \\\\')
    ablation_body = '\n'.join(lines)

    # Panel B: footprint and cost
    effs = {b: (_load(REV / 'efficiency' / f'{b}.json') or {'methods': {}})['methods']
            for b in ('sundial', 'chronos2', 'mantis_v2')}

    def latency(b, m):
        entry = effs[b].get(m)
        if not entry:
            return 'n/a', 'n/a'
        mem = entry.get('inference_peak_gpu_gb')
        return (f"{entry['inference']['milliseconds_per_record_mean']:.2f}",
                f'{mem:.2f}' if mem is not None else 'n/a')

    fp = []
    for b in ('sundial', 'chronos2', 'mantis_v2'):
        for m, label, root in (('concat_matched', 'Pooled concat + MLP', e1_roots('event_type', b)[0]),
                               ('token_concat_matched', 'Token concat + MLP', e1_roots('event_type', b)[1]),
                               ('seis3c', '\\method', e1_roots('event_type', b)[0])):
            recs = [_load(root / 'per_split' / f'{m}__seed{s}.json') for s in SPLITS]
            recs = [r for r in recs if r]
            if not recs:
                continue
            tr, tot = int(recs[0]['n_trainable']), recs[0].get('n_total')
            pct = f'{100 * tr / tot:.2f}\\%' if tot else 'n/a'
            tot_s = f'{int(tot):,}' if tot else 'n/a'
            secs = [r.get('train_seconds') for r in recs if r.get('train_seconds')]
            mem = [r.get('peak_gpu_gb') for r in recs if r.get('peak_gpu_gb')]
            t = f'{np.mean(secs) / 3600:.2f}' if secs else 'n/a'
            g = f'{np.mean(mem):.1f}' if mem else 'n/a'
            lat, imem = latency(b, m)
            fp.append(f'    {NAME[b]} & {label} & {tr:,} & {tot_s} & {pct} & {t} & {g} & {lat} & {imem} \\\\')
    x = [_load(RES / 'SEIS-E1' / 'pnw' / 'event_type' / 'mvp' / 'per_split' / f'xresnet_sup__seed{s}.json') for s in SPLITS]
    x = [r for r in x if r]
    if x:
        secs = [r.get('train_seconds') for r in x if r.get('train_seconds')]
        mem = [r.get('peak_gpu_gb') for r in x if r.get('peak_gpu_gb')]
        lat, imem = latency('sundial', 'xresnet_robust')
        t = f'{np.mean(secs) / 3600:.2f}' if secs else 'n/a'
        g = f'{np.mean(mem):.1f}' if mem else 'n/a'
        fp.append(f"    XResNet1D & supervised & {int(x[0]['n_trainable']):,} & {int(x[0]['n_trainable']):,} & 100\\% & "
                  f"{t} & {g} & {lat} & {imem} \\\\")
    footprint = '\n'.join(fp)
    return rf'''\begin{{table}}[!htbp]
  \centering
  \caption{{Ablation and model footprint. Panel A isolates \method components on
  the Sundial backbone under the E2 protocol, scored on complete
  three-component records with one training run per split; the between-run
  standard deviation of comparable Sundial E2 differences is 0.014--0.020
  (Table~\ref{{tab:design-contrasts}}), so single rows should not be ranked.
  Missing mean averages Miss.-1H, Miss.-Z, and Z-only; $\Delta$ is the full
  model minus the row in robust-average Macro-F1, paired by split. Cells give
  the mean above $\pm$ one sample standard deviation over three splits. $\ddagger$ marks separately
  designed, parameter-matched controls rather than single-component removals.
  Bold marks the best mean in each column (lowest for Drop). Panel B reports
  trainable and total parameters, mean E1 training time and peak GPU memory
  per training run (NVIDIA GB10, batch 32, bf16), and, for split 42, mean GPU
  compute time per three-component record over the full clean test split
  (27,740 records, batch 64, bf16, three repeats; excludes data loading) and
  peak GPU memory during inference.}}
  \label{{tab:ablation-footprint}}
  \scriptsize
  \setlength{{\tabcolsep}}{{3pt}}
  \renewcommand{{\arraystretch}}{{1.05}}
  \begin{{adjustbox}}{{max width=\textwidth}}
  \begin{{tabular}}{{@{{}}L{{0.24\linewidth}}ccccccc@{{}}}}
    \toprule
    \multicolumn{{8}}{{l}}{{\textbf{{A. Component and objective ablation (Sundial, E2)}}}} \\
    Configuration &
    \shortstack{{Clean\\Macro-F1}} & \shortstack{{Rot.-H\\mean}} & \shortstack{{Missing\\mean}} &
    \shortstack{{Robust\\Avg.}} & \shortstack{{Clean-to-\\Robust Drop}} & \shortstack{{Worst\\condition}} &
    \shortstack{{$\Delta$ robust Avg.\\(full minus row)}} \\
    \midrule
{ablation_body}
    \bottomrule
  \end{{tabular}}
  \end{{adjustbox}}

  \medskip
  \begin{{adjustbox}}{{max width=\textwidth}}
  \begin{{tabular}}{{@{{}}llrrrcccc@{{}}}}
    \toprule
    \multicolumn{{9}}{{l}}{{\textbf{{B. Model footprint and cost}}}} \\
    Backbone & Configuration & \shortstack{{Trainable\\parameters}} & \shortstack{{Total\\parameters}} &
    \shortstack{{Trainable\\share}} & \shortstack{{Train\\time (h)}} & \shortstack{{Peak\\memory (GB)}} &
    \shortstack{{Latency\\(ms/record)}} & \shortstack{{Inference\\memory (GB)}} \\
    \midrule
{footprint}
    \bottomrule
  \end{{tabular}}
  \end{{adjustbox}}
\end{{table}}
'''


def table_e3() -> str:
    lines = []
    for direction, title in (('stead_to_pnw', 'A. STEAD $\\rightarrow$ PNW'), ('pnw_to_stead', 'B. PNW $\\rightarrow$ STEAD')):
        lines.append(f'    \\multicolumn{{6}}{{l}}{{\\textbf{{{title}}}}} \\\\')
        roots = [RES / 'SEIS-E3' / direction / 'mvp', RES / 'SEIS-E3' / direction / 'references']
        rows = [('concat_matched_robust', 'Sundial Pooled-Matched-Robust'), ('seis3c_robust', 'Sundial \\method-Robust'),
                ('seislm', 'SeisLM frozen-linear'), ('seisclip', 'SeisCLIP frozen-linear'),
                ('seismollm', 'SeisMoLLM frozen-linear'), ('seist', 'SeisT frozen-linear')]
        keys = ['src_auroc', 'tgt_auroc', 'transfer_drop', 'tgt_f1']
        vals = {m: [split_values(roots, m, k) for k in keys] for m, _ in rows}
        best = {k: bold_max({m: vals[m][i] for m, _ in rows}, lower_is_better=(k == 'transfer_drop'))
                for i, k in enumerate(keys)}
        ref = vals['concat_matched_robust'][1]
        for m, label in rows:
            cells = [fmt(vals[m][i], bold=m in best[k]) for i, k in enumerate(keys)]
            if m == 'seis3c_robust':
                d = vals[m][1] - ref
                delta = f'{signed(d.mean())} [{signed(d.min())}, {signed(d.max())}]'
            elif m == 'concat_matched_robust':
                delta = 'reference'
            else:
                delta = 'n/a'
            lines.append(f'    {label} & ' + ' & '.join(cells) + f' & {delta} \\\\')
        lines.append('    \\midrule')
    body = '\n'.join(lines[:-1])
    return rf'''\begin{{table}}[!htbp]
  \centering
  \caption{{Secondary cross-corpus transfer check (E3): source-only training,
  earthquake/noise target evaluation. Target Macro-F1 uses a threshold fixed on
  source validation data; target labels are never used for tuning. Entries are
  mean $\pm$ sample standard deviation over three splits; $\Delta$ is the
  paired target-AUROC difference from the pooled matched baseline (mean and
  range over splits). Bold marks the best mean (lowest for transfer drop)
  within each direction.}}
  \label{{tab:e3-main}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.4pt}}
  \resizebox{{\textwidth}}{{!}}{{%
  \begin{{tabular}}{{@{{}}lccccc@{{}}}}
    \toprule
    Method & \shortstack{{Source\\AUROC}} & \shortstack{{Target\\AUROC}} & \shortstack{{Transfer\\drop}} &
    \shortstack{{Target\\Macro-F1}} & \shortstack{{$\Delta$ target AUROC\\(range)}} \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}}}
\end{{table}}
'''



# ------------------------------------------------------- supplementary tables

_STAGE_ORDER = {'E1': 0, 'E2': 1}
_BACKBONE_ORDER = {'sundial': 0, 'chronos2': 1, 'mantis_v2': 2}
_METHOD_ORDER = {m: i for i, m in enumerate((
    'concat', 'concat_matched', 'token_z_only_matched', 'token_concat_matched', 'seis3c', 'xresnet_sup',
    'concat_matched_robust', 'token_concat_matched_robust', 'seis3c_robust'))}


def _row_key(stage, backbone, method, split=0):
    backbone = {v: k for k, v in NAME.items()}.get(backbone, backbone)
    return (_STAGE_ORDER.get(stage, 9), _BACKBONE_ORDER.get(backbone, 9), _METHOD_ORDER.get(method, 99), split)


def _si_table(label, caption, colspec, head, body, size='\\scriptsize'):
    return rf"""\begin{{table}}[!htbp]
  \centering
  \caption{{{caption}}}
  \label{{{label}}}
  {size}
  \setlength{{\tabcolsep}}{{3pt}}
  \begin{{adjustbox}}{{max width=\textwidth}}
  \begin{{tabular}}{{{colspec}}}
    \toprule
    {head} \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
  \end{{adjustbox}}
\end{{table}}
"""


def si_e0_protocol() -> str:
    configs = [('zscore', 'balanced', RES / 'SEIS-E0' / 'event_type'),
               ('zscore', 'natural', REV / 'E0-protocol' / 'event_type' / 'zscore__natural'),
               ('shared_rms', 'balanced', REV / 'E0-protocol' / 'event_type' / 'shared_rms__balanced'),
               ('shared_rms', 'natural', REV / 'E0-protocol' / 'event_type' / 'shared_rms__natural')]
    names = {'zscore': 'Per-component z-score', 'shared_rms': 'Shared 3C RMS (E1)'}
    lines = []
    for norm, bal, root in configs:
        recs = [_load(root / 'per_split' / f'sundial__seed{s}.json') for s in SPLITS]
        if not all(recs):
            lines.append(f'    {names[norm]} & {bal} & {PENDING} & & \\\\')
            continue
        f1 = [r['macro_f1'] for r in recs]
        au = [r['macro_auroc'] for r in recs]
        n = int(np.mean([r['n_test'] for r in recs]))
        lines.append(f'    {names[norm]} & {bal} & {n:,} & {fmt(f1)} & {fmt(au)} \\\\')
    return _si_table('tab:e0-protocol',
                     'Sundial frozen linear probe (E0) on the E1 splits and P-arrival windows under two '
                     'normalizations and two test-set class balances. Balanced uses the E0 survey\'s '
                     'class-balanced validation/test sets; natural keeps the 8.5\\% explosion prevalence used '
                     'in E1 and E2. Mean $\\pm$ sample SD over three splits.',
                     '@{}llrcc@{}', 'Normalization & Test balance & $n$ test & Macro-F1 & AUROC',
                     '\n'.join(lines))


def si_per_class() -> str:
    frame = pd.read_csv(REV / 'analysis' / 'per_class_metrics.csv')
    frame = frame[frame['task'] == 'event_type']
    names = {'concat_matched': 'Pooled concat + MLP', 'seis3c': '\\method', 'xresnet_sup': 'XResNet1D-Sup',
             'concat_matched_robust': 'Pooled-Matched-Robust', 'seis3c_robust': '\\method-Robust',
             'token_concat_matched': 'Token concat + MLP', 'token_concat_matched_robust': 'Token-Matched-Robust'}
    rows = []
    for (stage, b, m), g in frame.groupby(['stage', 'backbone', 'method'], sort=False):
        cells = [fmt(g[c].to_numpy(), 3) for c in ('macro_auroc', 'explosion_precision', 'explosion_recall',
                                                    'earthquake_precision', 'earthquake_recall')]
        rows.append((_row_key(stage, b, m),
                     f'    {stage} & {NAME[b]} & {names.get(m, m)} & ' + ' & '.join(cells) + ' \\\\'))
    lines = [line for _, line in sorted(rows)]
    return _si_table('tab:per-class',
                     'Earthquake/explosion per-class precision and recall and macro-AUROC on '
                     'natural-prevalence test sets (about 25,500 earthquakes and 2,380 explosions per split). '
                     'Mean $\\pm$ sample SD over three splits; thresholds are the argmax of the class scores.',
                     '@{}lllccccc@{}',
                     'Stage & Backbone & Method & AUROC & Expl. precision & Expl. recall & Eq. precision & Eq. recall',
                     '\n'.join(lines))


def si_confusion() -> str:
    data = json.loads((REV / 'analysis' / 'confusion_matrices.json').read_text())
    names = {'concat_matched': 'Pooled concat + MLP', 'seis3c': '\\method', 'xresnet_sup': 'XResNet1D',
             'concat_matched_robust': 'Pooled-Matched-Robust', 'seis3c_robust': '\\method-Robust',
             'token_concat_matched': 'Token concat + MLP', 'token_concat_matched_robust': 'Token-Matched-Robust'}
    rows = []
    for r in data:
        if r['task'] != 'event_type':
            continue
        (tn, fp), (fn, tp) = r['rows_true_cols_pred']
        rows.append((_row_key(r['stage'], r['backbone'], r['method'], int(r['split'])),
                     f"    {r['stage']} & {NAME[r['backbone']]} & {names.get(r['method'], r['method'])} & "
                     f"{r['split']} & {tn:,} & {fp:,} & {fn:,} & {tp:,} \\\\"))
    lines = [line for _, line in sorted(rows)]
    return _si_table('tab:confusion',
                     'Per-split clean-test confusion counts for earthquake (negative) versus explosion '
                     '(positive). TN/FP: earthquakes predicted as earthquake/explosion; FN/TP: explosions '
                     'predicted as earthquake/explosion.',
                     '@{}lllrrrrr@{}', 'Stage & Backbone & Method & Split & TN & FP & FN & TP',
                     '\n'.join(lines))


def si_strata() -> str:
    frame = pd.read_csv(REV / 'analysis' / 'natural_missing_strata.csv')
    frame = frame[~frame['experiment'].str.contains('natural-mask')]
    names = {'concat': 'Pooled concat, linear', 'concat_matched': 'Pooled concat + MLP', 'seis3c': '\\method',
             'token_concat_matched': 'Token concat + MLP', 'concat_matched_robust': 'Pooled-Matched-Robust',
             'seis3c_robust': '\\method-Robust', 'token_concat_matched_robust': 'Token-Matched-Robust'}
    rows = []
    for (exp, m), g in frame.groupby(['experiment', 'method'], sort=False):
        stage, backbone = exp.split()[0], exp.split()[1]
        cells = []
        for stratum in ('complete 3C', 'natural Z-missing', 'natural Z-only'):
            v = g[g['stratum'] == stratum]
            cells.append(fmt(v['macro_f1'].to_numpy(), 3) if len(v) == 3 else 'n/a')
        n = g[g['stratum'] == 'natural Z-only']['n'].mean()
        rows.append((_row_key(stage, backbone, m),
                     f'    {stage} & {NAME.get(backbone, backbone)} & {names.get(m, m)} & ' + ' & '.join(cells) + ' \\\\'))
    lines = [line for _, line in sorted(rows)]
    return _si_table('tab:strata',
                     'Clean-test Macro-F1 stratified by PNW \\texttt{trace\\_missing\\_channel}: complete '
                     'three-component records (about 19,700 per split), records missing one channel '
                     '(almost always Z; about 600), and vertical-only short-period records stored with '
                     'zero-filled horizontals (about 7,600). Mean $\\pm$ sample SD over three splits.',
                     '@{}lllccc@{}', 'Stage & Backbone & Method & Complete 3C & Z missing & Vertical-only',
                     '\n'.join(lines))


def si_natmask() -> str:
    lines = []
    for stage, sub_e, methods, keys in (
        ('E1', 'SEIS-E1', ('concat_matched', 'seis3c'), ('f1',)),
        ('E2', 'SEIS-E2', ('concat_matched_robust', 'seis3c_robust'), ('f1', 'robust', 'worst')),
    ):
        for b in ('sundial', 'chronos2', 'mantis_v2'):
            for m in methods:
                orig = [RES / sub_e / 'pnw' / 'event_type' / SUB[b]]
                nat = [REV / 'natural-mask-eval' / stage / 'event_type' / b]
                cells = []
                for k in ('f1', 'robust', 'worst'):
                    if k not in keys:
                        cells += ['--', '--']
                        continue
                    cells += [fmt(split_values(orig, m, k), 4), fmt(split_values(nat, m, k), 4)]
                if split_values(nat, m, 'f1') is None:
                    continue
                label = {'concat_matched': 'Pooled concat + MLP', 'seis3c': '\\method',
                         'concat_matched_robust': 'Pooled-Matched-Robust', 'seis3c_robust': '\\method-Robust'}[m]
                lines.append(f'    {stage} & {NAME[b]} & {label} & ' + ' & '.join(cells) + ' \\\\')
    return _si_table('tab:natmask',
                     'Re-scoring stored checkpoints with a data-derived observation mask: raw components '
                     'that are identically zero are marked unobserved and excluded from the shared RMS. '
                     '``As trained\'\' uses the protocol of the main experiments (all components marked '
                     'observed in clean views). No model is retrained. Mean $\\pm$ sample SD over three splits.',
                     '@{}lllcccccc@{}',
                     'Stage & Backbone & Method & \\multicolumn{2}{c}{Clean Macro-F1} & '
                     '\\multicolumn{2}{c}{Robust Avg.} & \\multicolumn{2}{c}{Worst} \\\\\n'
                     '    & & & As trained & Data mask & As trained & Data mask & As trained & Data mask',
                     '\n'.join(lines))

def si_e2_all_records() -> str:
    lines = []
    for b in ('sundial', 'chronos2', 'mantis_v2'):
        roots = [RES / 'SEIS-E2' / 'pnw' / 'event_type' / SUB[b], REV / 'E2-token-concat' / 'event_type' / b,
                 REV / 'E2-train-seeds' / 'event_type' / b]
        for m, label in (('concat_matched_robust', 'Pooled-Matched-Robust'),
                         ('token_concat_matched_robust', 'Token-Matched-Robust'),
                         ('seis3c_robust', '\\method-Robust')):
            dz = [v for split in SPLITS for v in runs(roots, m, split, 'drop_z').values()]
            fails = f'{sum(v < FAILURE_F1 for v in dz)}/{len(dz)}'
            cells = [fmt(split_values(roots, m, k, seeds=True), 4) for k in ('robust', 'worst', 'drop_z', 'c:drop_z')]
            lines.append(f'    {NAME[b]} & {label} & ' + ' & '.join(cells) + f' & {fails} \\\\')
    return _si_table('tab:e2-all-records',
                     'E2 robust-trained designs scored on all test records, including the naturally vertical-only '
                     'records (27\\%), compared with Miss.-Z on complete three-component records (last score column). '
                     'For a vertical-only record the Miss.-Z view is an all-zero input, which a trained model assigns '
                     'to a constant class. In the runs counted as failures (all-record Miss.-Z Macro-F1 below '
                     f'{FAILURE_F1}), every such record was predicted as an explosion, whereas on complete records the '
                     'same runs scored 0.71--0.88, except one Mantis-v2 pooled-concatenation run (0.59). Mean $\\pm$ sample SD over splits of the mean over training runs.',
                     '@{}llccccc@{}',
                     'Backbone & Method & Robust Avg. & Worst & Miss.-Z (all) & Miss.-Z (complete) & Failures',
                     '\n'.join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'paper' / 'v2' / 'tables')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    contrasts, frame = table_contrasts()
    outputs = {
        'e1_main.tex': table_e1(),
        'design_contrasts.tex': contrasts,
        'e2_main.tex': table_e2(),
        'shortcut.tex': table_shortcut(),
        'ablation.tex': table_ablation(),
        'si_e3.tex': table_e3(),
        'si_e0_protocol.tex': si_e0_protocol(),
        'si_per_class.tex': si_per_class(),
        'si_confusion.tex': si_confusion(),
        'si_strata.tex': si_strata(),
        'si_natmask.tex': si_natmask(),
        'si_e2_all_records.tex': si_e2_all_records(),
    }
    header = '% Generated by scripts/build_revision_tables.py from stored results. Do not edit by hand.\n'
    for name, text in outputs.items():
        (args.output_dir / name).write_text(header + text, encoding='utf-8')
    frame.to_csv(REV / 'analysis' / 'design_contrasts.csv', index=False)
    pending = sum(text.count('\\pending') for text in outputs.values())
    print(f'[done] wrote {len(outputs)} tables to {args.output_dir}; pending cells: {pending}')


if __name__ == '__main__':
    main()
