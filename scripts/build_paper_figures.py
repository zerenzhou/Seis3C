#!/usr/bin/env python3
"""Build manuscript figures from experiment artifacts and the PNW cache."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_E1_ROOT = ROOT / 'results/SEIS-E1/pnw/event_type'
DEFAULT_E2_DIR = ROOT / 'results/SEIS-E2/pnw/event_type/mvp/per_split'
DEFAULT_OUTPUT_DIR = ROOT / 'paper/v1/figures'
SEEDS = (42, 123, 2024)

METHODS = {
    'concat_matched_robust': {
        'label': 'Concat-Matched-Robust', 'color': '#333333',
        'marker': 's', 'linestyle': ':',
    },
    'zh_norm': {
        'label': 'ZH-Norm', 'color': '#777777',
        'marker': 'X', 'linestyle': '--',
    },
    'seis3c_robust': {
        'label': 'Seis3C-Robust', 'color': '#0072B2',
        'marker': 'o', 'linestyle': '-',
    },
    'xresnet_robust': {
        'label': 'XResNet1D-Robust', 'color': '#D55E00',
        'marker': '^', 'linestyle': '-.',
    },
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--e1-root', type=Path, default=DEFAULT_E1_ROOT)
    parser.add_argument('--e2-dir', type=Path, default=DEFAULT_E2_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--revision', action='store_true',
        help='build the revised Figure 3 (fig03_design.pdf) from results/SEIS-REV',
    )
    parser.add_argument(
        '--skip-waveforms', action='store_true',
        help='Do not access the local SeisBench PNW waveform cache.',
    )
    return parser.parse_args()


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'missing authoritative result: {path}')
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def load_runs(directory: Path, method: str) -> list[dict]:
    runs = []
    for seed in SEEDS:
        path = directory / f'{method}__seed{seed}.json'
        run = load_json(path)
        if int(run['seed']) != seed or run['method'] != method:
            raise ValueError(f'inconsistent method or seed metadata in {path}')
        runs.append(run)
    return runs


def mean_sd(values) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=0))


def metric_by_run(runs: list[dict], path: tuple[str, ...]) -> tuple[float, float]:
    values = []
    for run in runs:
        value = run
        for key in path:
            value = value[key]
        values.append(float(value))
    return mean_sd(values)


def format_params(value: int) -> str:
    if value >= 1_000_000:
        return f'{value / 1_000_000:.2f}M'
    if value >= 1_000:
        return f'{value / 1_000:.1f}k'
    return str(value)


# Manuscript style shared by all figures (matches the Figure 1 architecture panels
# after scaling to the 372-pt text width): Arial-metric font, 7.2-pt bold panel
# titles, 6-pt labels, 5.7-pt ticks/legends/notes, slate ink and rules.
TEXT_WIDTH_IN = 372.0 / 72.0
INK, EDGE, RULE, GRID = '#26333D', '#52616A', '#C8D1D8', '#E3E8EB'
COMPONENT_COLORS = {'Z': '#56B4E9', 'N': '#E69F00', 'E': '#009E73'}
TITLE_FS, LABEL_FS, NOTE_FS = 7.2, 6.0, 5.7
PAPER_RC = {
    'font.family': 'Liberation Sans', 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
    'mathtext.bf': 'Liberation Sans:bold', 'pdf.fonttype': 42,
    'font.size': LABEL_FS, 'axes.labelsize': LABEL_FS, 'xtick.labelsize': NOTE_FS,
    'ytick.labelsize': NOTE_FS, 'legend.fontsize': NOTE_FS, 'axes.linewidth': 0.5,
    'axes.edgecolor': EDGE, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': 0.5,
    'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'axes.labelpad': 2.5,
    'legend.handletextpad': 0.4, 'legend.borderaxespad': 0.2,
}


def style_axis(axis: plt.Axes, panel: str, title: str, *, grid_axis='y', set_title=True) -> None:
    if set_title:
        axis.set_title(f'{panel} {title}', loc='left', fontweight='bold', pad=7)
    else:
        axis._panel_title = f'{panel} {title}'
    if grid_axis:
        axis.grid(axis=grid_axis, color=GRID, linewidth=0.4)
        axis.set_axisbelow(True)
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)


def _place_panel_titles(fig: plt.Figure, axes, gap_pt: float = 5.0) -> None:
    """Left-align each panel title with the left edge of its panel content."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for axis in axes:
        left = inv.transform(axis.get_tightbbox(renderer).p0)[0]
        top = inv.transform(axis.get_window_extent(renderer).p1)[1]
        fig.text(left, top + gap_pt / 72.0 / fig.get_figheight(), axis._panel_title,
                 fontsize=TITLE_FS, fontweight='bold', ha='left', va='bottom')


def _display_trace(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=float)
    scale = np.quantile(np.abs(signal), 0.995)
    return signal / max(scale, 1e-8)


def _plot_three_component(axis: plt.Axes, sample: dict, panel: str, title: str) -> None:
    offsets = (2.3, 0.0, -2.3)
    signal = _display_trace(sample['signal'].numpy())
    time = np.arange(signal.shape[-1]) / 100.0
    for component, offset, label in zip(signal, offsets, ('Z', 'N', 'E')):
        axis.plot(time, component + offset, color=COMPONENT_COLORS[label], linewidth=0.3)
        axis.text(-0.8, offset, label, color=INK, va='center', ha='right', fontsize=LABEL_FS)
    arrival = float(sample['meta']['arrival_sample_in_window']) / 100.0
    if np.isfinite(arrival):
        axis.axvline(arrival, color=INK, linewidth=0.5, linestyle=(0, (3, 2)))
        axis.text(arrival + 0.3, 3.45, 'P', color=INK, fontsize=NOTE_FS, va='top')
    axis.set_xlim(0, 30)
    axis.set_ylim(-3.5, 3.5)
    axis.set_yticks([])
    axis.set_xlabel('Time (s)')
    style_axis(axis, panel, title, grid_axis=None, set_title=False)
    axis.spines['left'].set_visible(False)


def _draw_waveform_figure(selected: list[dict]) -> plt.Figure:
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.95))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.15, 1.0), hspace=0.62, wspace=0.16,
                            left=0.03, right=0.99, top=0.93, bottom=0.09)
    panels = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    _plot_three_component(panels[0], selected[0], '(a)', 'Earthquake example')
    _plot_three_component(panels[1], selected[1], '(b)', 'Explosion example')

    axis = fig.add_subplot(grid[1, 0])
    panels.append(axis)
    signal = _display_trace(selected[0]['signal'].numpy())
    time = np.arange(signal.shape[-1]) / 100.0
    angle = np.deg2rad(90.0)
    rotated_n = np.cos(angle) * signal[1] - np.sin(angle) * signal[2]
    rotated_e = np.sin(angle) * signal[1] + np.cos(angle) * signal[2]
    original, rotated = EDGE, '#D55E00'
    axis.plot(time, signal[1] + 1.6, color=original, linewidth=0.3, label='Original')
    axis.plot(time, rotated_n + 1.6, color=rotated, linewidth=0.3, alpha=0.85, label='Rotated 90°')
    axis.plot(time, signal[2] - 2.0, color=original, linewidth=0.3)
    axis.plot(time, rotated_e - 2.0, color=rotated, linewidth=0.3, alpha=0.85)
    axis.text(-0.8, 1.6, 'N', color=INK, va='center', ha='right', fontsize=LABEL_FS)
    axis.text(-0.8, -2.0, 'E', color=INK, va='center', ha='right', fontsize=LABEL_FS)
    axis.set_xlim(0, 30)
    axis.set_ylim(-3.6, 4.6)
    axis.set_yticks([])
    axis.set_xlabel('Time (s)')
    axis.legend(frameon=False, loc='upper left', ncol=2, handlelength=1.6, columnspacing=1.0,
                borderaxespad=0.0)
    style_axis(axis, '(c)', 'Horizontal coordinate rotation', grid_axis=None, set_title=False)
    axis.spines['left'].set_visible(False)

    axis = fig.add_subplot(grid[1, 1])
    panels.append(axis)
    states = (
        ('Clean', 'On', 'On', 'On'),
        ('Missing N', 'On', 'Off', 'On'),
        ('Missing E', 'On', 'On', 'Off'),
        ('Missing Z', 'Off', 'On', 'On'),
        ('Z only', 'On', 'Off', 'Off'),
    )
    axis.axis('off')
    axis._panel_title = '(d) Component-availability views'
    table = axis.table(
        cellText=states,
        colLabels=('Condition', 'Z', 'N', 'E'),
        cellLoc='center',
        colLoc='center',
        colWidths=(0.34, 0.22, 0.22, 0.22),
        bbox=(0.0, 0.0, 1.0, 1.0),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(LABEL_FS)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(RULE)
        cell.set_linewidth(0.4)
        text = cell.get_text()
        text.set_color(INK)
        if row == 0:
            cell.set_facecolor('#ECEFF1')
            text.set_weight('bold')
        elif column == 0:
            cell.set_facecolor('#FFFFFF')
            text.set_ha('left')
            cell.PAD = 0.06
        elif text.get_text() == 'On':
            cell.set_facecolor('#E4EEE4')
        else:
            cell.set_facecolor('#FFFFFF')
            text.set_color('#8A969E')
    _place_panel_titles(fig, panels)
    return fig


def build_waveform_figure(output_dir: Path) -> Path:
    from src.data.pnw_lp import PNWLPDataset

    dataset = PNWLPDataset(
        task='event_type', split='test', seed=42, balance=False,
        window_anchor='p_arrival', normalize='shared_rms',
    )
    selected = []
    for source_type in ('earthquake', 'explosion'):
        rows = dataset._entries[dataset._entries['source_type'] == source_type]
        rows = rows.sort_values('sb_idx')
        center = len(rows) // 2
        search_offsets = [0]
        for distance in range(1, min(center, len(rows) - center)):
            search_offsets.extend((-distance, distance))
        for offset in search_offsets:
            sample = dataset[int(rows.index[center + offset])]
            channel_rms = np.sqrt(np.mean(np.square(sample['signal'].numpy()), axis=1))
            if np.all(channel_rms > 1e-4):
                selected.append(sample)
                break
        else:
            raise RuntimeError(f'no complete three-component {source_type} example found')

    with plt.rc_context(PAPER_RC):
        fig = _draw_waveform_figure(selected)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'fig02_observation_challenges.pdf'
    with plt.rc_context(PAPER_RC):
        fig.savefig(output_path, bbox_inches='tight', pad_inches=0.01,
                    metadata={'Creator': Path(__file__).name})
    plt.close(fig)
    return output_path


def _plot_e1_effects(axis: plt.Axes, e1_root: Path) -> None:
    backbones = (
        ('Sundial', 'mvp'), ('Chronos-2', 'chronos2'), ('Mantis-v2', 'mantis_v2'),
    )
    seed_colors = ('#999999', '#666666', '#BBBBBB')
    for row, (label, directory) in enumerate(backbones):
        result = load_json(
            e1_root / directory / 'bootstrap/seis3c_vs_concat_matched__clean.json'
        )
        comparisons = result['comparisons']
        for color, comparison in zip(seed_colors, comparisons):
            axis.scatter(
                comparison['point_effect'], row, color=color, s=19,
                edgecolor='white', linewidth=0.4, zorder=3,
            )
        aggregate = result['across_split_summary']['clean']
        effect = float(aggregate['point_effect_mean'])
        low = float(aggregate['ci_low'])
        high = float(aggregate['ci_high'])
        axis.errorbar(
            effect, row, xerr=[[effect - low], [high - effect]],
            color='#0072B2', marker='D', markersize=5.0, capsize=2.5,
            linewidth=1.3, zorder=4,
        )
    axis.axvline(0, color='#333333', linewidth=0.8)
    axis.set_yticks(range(len(backbones)), [item[0] for item in backbones])
    axis.invert_yaxis()
    axis.set_xlabel(r'$\Delta$ Macro-F1: Seis3C minus matched concat')
    axis.set_xlim(-0.018, 0.066)
    style_axis(axis, '(a)', 'Clean adaptation effects', grid_axis='x')


def build_robustness_figure(e1_root: Path, e2_dir: Path, output_dir: Path) -> Path:
    runs_by_method = {method: load_runs(e2_dir, method) for method in METHODS}
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.7))
    _plot_e1_effects(axes[0, 0], e1_root)

    axis = axes[0, 1]
    angles = tuple(range(0, 360, 30))
    for method, visual in METHODS.items():
        means, sds = [], []
        for angle in angles:
            mean, sd = metric_by_run(
                runs_by_method[method],
                ('test_e2', 'rotated_h', 'by_angle', str(angle), 'macro_f1'),
            )
            means.append(mean)
            sds.append(sd)
        means_array = np.asarray(means)
        sds_array = np.asarray(sds)
        axis.plot(
            angles, means_array, label=visual['label'], color=visual['color'],
            marker=visual['marker'], linestyle=visual['linestyle'],
            linewidth=1.35, markersize=3.6,
        )
        axis.fill_between(
            angles, means_array - sds_array, means_array + sds_array,
            color=visual['color'], alpha=0.10, linewidth=0,
        )
    axis.set_xlabel('Horizontal rotation (degrees)')
    axis.set_ylabel('Macro-F1')
    axis.set_xticks((0, 90, 180, 270, 330))
    axis.set_ylim(0.60, 0.88)
    style_axis(axis, '(b)', 'Rotation response')

    axis = axes[1, 0]
    missing_conditions = (
        ('drop_n', 'Missing N'), ('drop_e', 'Missing E'),
        ('drop_z', 'Missing Z'), ('z_only', 'Z only'),
    )
    x = np.arange(len(missing_conditions), dtype=float)
    offsets = np.linspace(-0.21, 0.21, len(METHODS))
    for offset, (method, visual) in zip(offsets, METHODS.items()):
        means, sds = [], []
        for key, _ in missing_conditions:
            mean, sd = metric_by_run(
                runs_by_method[method], ('test_e2', 'missing', key, 'macro_f1'),
            )
            means.append(mean)
            sds.append(sd)
        axis.errorbar(
            x + offset, means, yerr=sds, color=visual['color'],
            marker=visual['marker'], linestyle='none', markersize=5.0,
            capsize=2.0, elinewidth=1.0,
        )
    axis.set_xticks(x, [label for _, label in missing_conditions])
    axis.set_ylabel('Macro-F1')
    axis.set_ylim(0.58, 0.88)
    style_axis(axis, '(c)', 'Missing components')

    axis = axes[1, 1]
    annotation_offsets = {
        'concat_matched_robust': (5, -16), 'zh_norm': (5, 5),
        'seis3c_robust': (-82, 7), 'xresnet_robust': (-98, -17),
    }
    for method, visual in METHODS.items():
        runs = runs_by_method[method]
        clean_mean, clean_sd = metric_by_run(runs, ('test_e2', 'clean', 'macro_f1'))
        robust_mean, robust_sd = metric_by_run(runs, ('test_e2', 'summary', 'f1_robust'))
        axis.errorbar(
            clean_mean, robust_mean, xerr=clean_sd, yerr=robust_sd,
            color=visual['color'], marker=visual['marker'], markersize=6.2,
            capsize=2.0, elinewidth=1.0, linestyle='none',
        )
        axis.annotate(
            f"{visual['label']}\n({format_params(int(runs[0]['n_trainable']))})",
            (clean_mean, robust_mean), xytext=annotation_offsets[method],
            textcoords='offset points', fontsize=6.8, color=visual['color'],
        )
    axis.plot((0.76, 0.87), (0.76, 0.87), color='#BDBDBD', linewidth=0.8, zorder=0)
    axis.set_xlabel('Clean Macro-F1')
    axis.set_ylabel('Robust-average Macro-F1')
    axis.set_xlim(0.765, 0.87)
    axis.set_ylim(0.72, 0.85)
    style_axis(axis, '(d)', 'Clean--robust trade-off')

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.005),
        ncol=4, frameon=False, fontsize=7.5, handlelength=2.5, columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.09, right=0.985, top=0.95, bottom=0.13, hspace=0.40, wspace=0.31)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'fig03_robustness.pdf'
    fig.savefig(output_path, bbox_inches='tight', metadata={'Creator': Path(__file__).name})
    plt.close(fig)
    return output_path


# ----------------------------------------------------------- revision figure

REV = ROOT / 'results/SEIS-REV'
DESIGNS = {
    'pooled': {'label': 'Pooled concat', 'color': '#777777', 'marker': 's'},
    'token': {'label': 'Token concat', 'color': '#E69F00', 'marker': '^'},
    'seis3c': {'label': 'Seis3C', 'color': '#0072B2', 'marker': 'o'},
}
E1_METHOD = {'pooled': 'concat_matched', 'token': 'token_concat_matched', 'seis3c': 'seis3c'}
E2_METHOD = {k: f'{v}_robust' for k, v in E1_METHOD.items()}
BACKBONES = (('Sundial', 'sundial', 'mvp'), ('Chronos-2', 'chronos2', 'chronos2'),
             ('Mantis-v2', 'mantis_v2', 'mantis_v2'))


def _run_records(roots, method, split):
    """All training runs of one method on one split, keyed by training seed."""
    out = {}
    for root in roots:
        base = root / 'per_split' / f'{method}__seed{split}.json'
        if base.is_file() and split not in out:
            out[split] = load_json(base)
        for init in (1001, 1002):
            path = root / 'per_split' / f'{method}__seed{split}__init{init}.json'
            if path.is_file() and init not in out:
                out[init] = load_json(path)
    return out


def _e1_roots(task, key, sub):
    return [ROOT / 'results/SEIS-E1/pnw' / task / sub, REV / 'E1-token-concat' / task / key,
            REV / 'E1-train-seeds' / task / key]


def _e2_roots(key, sub):
    return [ROOT / 'results/SEIS-E2/pnw/event_type' / sub, REV / 'E2-token-concat/event_type' / key,
            REV / 'E2-train-seeds/event_type' / key]


def build_revision_figure(output_dir: Path) -> Path:
    with plt.rc_context(PAPER_RC):
        return _build_revision_figure(output_dir)


def _build_revision_figure(output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 3.55))

    # (a) E1 paired contrasts per training run
    axis = axes[0, 0]
    contrasts = (('token', 'pooled', 'Token $-$ pooled', '#E69F00'),
                 ('seis3c', 'token', 'Seis3C $-$ token', '#0072B2'))
    for row, (label, key, sub) in enumerate(BACKBONES):
        roots = _e1_roots('event_type', key, sub)
        for k, (cand, ref, name, color) in enumerate(contrasts):
            y = row + (k - 0.5) * 0.32
            split_means = []
            for split in SEEDS:
                rc = _run_records(roots, E1_METHOD[cand], split)
                rr = _run_records(roots, E1_METHOD[ref], split)
                common = sorted(set(rc) & set(rr))
                diffs = [rc[s]['test_clean']['macro_f1'] - rr[s]['test_clean']['macro_f1'] for s in common]
                axis.scatter(diffs, [y] * len(diffs), s=5, color=color, alpha=0.5, edgecolor='none', zorder=3)
                split_means.append(np.mean(diffs))
            axis.scatter([np.mean(split_means)], [y], s=16, color=color, marker='D', edgecolor='white',
                         linewidth=0.4, zorder=4, label=name if row == 0 else None)
    axis.axvline(0, color=EDGE, linewidth=0.5)
    axis.set_yticks(range(len(BACKBONES)), [b[0] for b in BACKBONES])
    axis.invert_yaxis()
    axis.set_xlabel(r'$\Delta$ earthquake/explosion Macro-F1 (E1)')
    axis.legend(loc='center right', bbox_to_anchor=(1.0, 0.70), frameon=False, handletextpad=0.2)
    style_axis(axis, '(a)', 'Where components are combined', grid_axis='x', set_title=False)

    # (b) polarity by design
    axis = axes[0, 1]
    # Bars per backbone: pooled, [vertical-only token head, Sundial only], token, Seis3C.
    width = 0.2
    z_only = {'label': 'Token, Z only', 'color': '#F5D79A', 'edge': DESIGNS['token']['color']}
    labelled = set()
    for row, (label, key, sub) in enumerate(BACKBONES):
        bars = []
        for design, visual in DESIGNS.items():
            values = [r['test_clean']['macro_f1'] for split in SEEDS
                      for r in [_run_records(_e1_roots('polarity', key, sub)[:2], E1_METHOD[design], split).get(split)] if r]
            bars.append((visual, values))
        z_root = REV / 'E1-token-z-only' / 'polarity' / key
        z_values = [r['test_clean']['macro_f1'] for split in SEEDS
                    for r in [_run_records([z_root], 'token_z_only_matched', split).get(split)] if r]
        if z_values:
            bars.insert(1, (z_only, z_values))
        for k, (visual, values) in enumerate(bars):
            x = row + (k - (len(bars) - 1) / 2) * width
            name = visual['label']
            axis.bar(x, np.mean(values), width=width * 0.9, color=visual['color'],
                     alpha=1.0 if 'edge' in visual else 0.85,
                     edgecolor=visual.get('edge', 'none'), linewidth=0.5 if 'edge' in visual else 0,
                     label=name if name not in labelled else None)
            labelled.add(name)
            axis.scatter([x] * len(values), values, s=3, color=INK, edgecolor='none', zorder=3)
    axis.set_xticks(range(len(BACKBONES)), [b[0] for b in BACKBONES])
    axis.set_ylabel('P-wave polarity Macro-F1')
    axis.set_ylim(0.5, 1.0)
    handles, names = axis.get_legend_handles_labels()
    order = [names.index(n) for n in ('Pooled concat', 'Token, Z only', 'Token concat', 'Seis3C') if n in names]
    axis.legend([handles[i] for i in order], [names[i] for i in order], loc='upper right', frameon=False,
                handlelength=1.0)
    style_axis(axis, '(b)', 'First-motion polarity (E1)', set_title=False)

    # (c) E2 condition minus clean on complete three-component records, every run
    import pandas as pd
    complete = pd.read_csv(REV / 'analysis' / 'e2_complete_records.csv').set_index('result')
    axis = axes[1, 0]
    conditions = (('roth', 'Rot.-H'), ('m1h', 'Miss.-1H'), ('drop_z', 'Miss.-Z'), ('z_only', 'Z-only'))
    roots = _e2_roots('sundial', 'mvp')

    def complete_rows(design):
        rows = []
        for split in SEEDS:
            for root in roots:
                for path in sorted((root / 'per_split').glob(f'{E2_METHOD[design]}__seed{split}*.json')):
                    key = str(path.relative_to(ROOT))
                    if key in complete.index and key not in [r.name for r in rows]:
                        rows.append(complete.loc[key])
        return rows

    for k, (design, visual) in enumerate(DESIGNS.items()):
        rows = complete_rows(design)
        for c, (key, _) in enumerate(conditions):
            x = c + (k - 1) * 0.24
            deltas = [r[key] - r['clean'] for r in rows]
            jitter = np.linspace(-0.05, 0.05, len(deltas))
            axis.scatter(x + jitter, deltas, s=4, color=visual['color'], alpha=0.65, edgecolor='none',
                         marker=visual['marker'])
            axis.scatter([x], [np.mean(deltas)], s=22, color=visual['color'], marker='_', linewidths=1.2)
    axis.axhline(0, color=EDGE, linewidth=0.5)
    axis.set_xticks(range(len(conditions)), [c[1] for c in conditions])
    axis.set_ylabel(r'Condition $-$ clean Macro-F1')
    style_axis(axis, '(c)', 'Robust training, Sundial (9 runs per design)', set_title=False)

    # (d) clean vs robust-average per run, complete records
    axis = axes[1, 1]
    for design, visual in DESIGNS.items():
        rows = complete_rows(design)
        axis.scatter([r['clean'] for r in rows], [r['robust'] for r in rows], s=9, color=visual['color'],
                     marker=visual['marker'], alpha=0.85, edgecolor='white', linewidth=0.3,
                     label={'pooled': 'Pooled-Matched-Robust', 'token': 'Token-Matched-Robust',
                            'seis3c': 'Seis3C-Robust'}[design])
    all_rows = [r for design in DESIGNS for r in complete_rows(design)]
    clean_all = [r['clean'] for r in all_rows]
    robust_all = [r['robust'] for r in all_rows]
    xlim = (np.floor(min(clean_all) * 100 - 0.5) / 100, np.ceil(max(clean_all) * 100 + 0.5) / 100)
    ylim = (np.floor(min(robust_all) * 100 - 0.5) / 100, np.ceil(max(robust_all) * 100 + 0.5) / 100)
    lo, hi = min(xlim[0], ylim[0]), max(xlim[1], ylim[1])
    axis.plot((lo, hi), (lo, hi), color=RULE, linewidth=0.6, zorder=0)
    axis.text(0.833, 0.840, 'robust = clean', fontsize=NOTE_FS, color='#8A969E', ha='right', va='center',
              rotation=0)
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    axis.set_xlabel('Clean Macro-F1')
    axis.set_ylabel('Robust-average Macro-F1')
    axis.legend(loc='upper left', frameon=False, handletextpad=0.2)
    style_axis(axis, '(d)', 'Clean versus robust, Sundial (each run)', set_title=False)

    fig.subplots_adjust(left=0.085, right=0.995, top=0.93, bottom=0.085, hspace=0.62, wspace=0.27)
    _place_panel_titles(fig, axes.flat)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'fig03_design.pdf'
    fig.savefig(output_path, bbox_inches='tight', pad_inches=0.01, metadata={'Creator': Path(__file__).name})
    plt.close(fig)
    return output_path



def build_design_schematic(output_dir: Path) -> Path:
    """Figure 1 lower panels (e, f), drawn to match the upper architecture panels.

    The upper panels (Seis3C_Architecture_MainFigure.pdf) are included cropped to
    their content at the full text width (372 pt), which scales them by 0.817.
    This drawing uses the same width, left edge, Arial-metric font, sizes after
    scaling (panel titles 7.2 pt bold, labels and box text 6.0 pt, notes 5.7 pt),
    colours, and line weights. Coordinates are in points.
    """
    import matplotlib as mpl
    from matplotlib.patches import FancyBboxPatch, Rectangle

    W, H = 372.0, 156.0
    ink, edge, rule = '#26333D', '#52616A', '#C8D1D8'
    fills = {'grey': '#ECEFF1', 'blue': '#D2E6F1', 'green': '#E4EEE4',
             'orange': '#F4DFC7', 'white': '#FFFFFF'}
    token_colors = {'Z': '#56B4E9', 'N': '#E69F00', 'E': '#009E73'}
    title_fs, label_fs, note_fs = 7.2, 6.0, 5.7
    rc = {'font.family': 'Liberation Sans', 'mathtext.fontset': 'custom',
          'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
          'mathtext.bf': 'Liberation Sans:bold', 'pdf.fonttype': 42}

    with mpl.rc_context(rc):
        fig = plt.figure(figsize=(W / 72, H / 72))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis('off')

        def text(x, y, s, size=label_fs, **kw):
            kw.setdefault('color', ink)
            ax.text(x, y, s, fontsize=size, linespacing=1.2, **kw)

        def box(x, y, w, h, s, fill):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=2.2',
                                        fc=fills[fill], ec=edge, lw=0.41))
            text(x + w / 2, y + h / 2, s, ha='center', va='center')

        def arrow(x0, y0, x1, y1):
            ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                        arrowprops={'arrowstyle': '-|>', 'color': edge, 'lw': 0.43,
                                    'mutation_scale': 4.5, 'shrinkA': 0, 'shrinkB': 0})

        def tokens(cx, top, n=6, size=5.0, gap=1.0):
            x0 = cx - (n * size + (n - 1) * gap) / 2
            for r, comp in enumerate('ZNE'):
                y = top - (r + 1) * size - r * gap
                for t in range(n):
                    ax.add_patch(Rectangle((x0 + t * (size + gap), y), size, size,
                                           fc=token_colors[comp], ec='none'))
                text(x0 - 3.0, y + size / 2, comp, size=note_fs, ha='right', va='center')

        # Shared vertical grid: panel title, column label, token block, three boxes, notes.
        y_title, y_label = H - 6.0, H - 20.0
        tok_top = H - 28.0
        box_h, step = 21.0, 30.0
        box_y = [tok_top - 25.0 - box_h - i * step for i in range(3)]
        note_y = box_y[2] - 5.0

        # (e) combination designs
        text(0, y_title, '(e) Combining component tokens (matched parameters)',
             size=title_fs, weight='bold', va='center')
        col_w, col_gap = 74.0, 10.0
        designs = [
            ('Pooled concat', ('mean over time\nper component', 'concatenate\n[Z; N; E]',
                               'residual MLP,\nhead'), 'grey',
             'components meet only\nafter time averaging'),
            ('Token concat', ('[Z$_t$; N$_t$; E$_t$]\nat each time $t$', 'residual MLP\nshared over $t$',
                              'mean over time,\nhead'), 'grey',
             'local Z/N/E patterns\nkept before pooling'),
            ('Seis3C', ('+ component identity\n+ mask state', 'masked attention\nover Z/N/E at $t$',
                        'gated pooling over\nobserved; time mean'), 'blue',
             'missing components excluded\nfrom attention and pooling'),
        ]
        for i, (label, steps, fill, note) in enumerate(designs):
            x = i * (col_w + col_gap)
            cx = x + col_w / 2
            text(cx, y_label, label, ha='center', va='center')
            tokens(cx + 3.0, tok_top)
            arrow(cx, tok_top - 19.0, cx, box_y[0] + box_h)
            for j, (y, s) in enumerate(zip(box_y, steps)):
                box(x, y, col_w, box_h, s, fill)
                if j < 2:
                    arrow(cx, y, cx, box_y[j + 1] + box_h)
            text(cx, note_y, note, size=note_fs, ha='center', va='top')

        # separator between (e) and (f)
        x_sep = 3 * col_w + 2 * col_gap + 7.0
        ax.plot([x_sep, x_sep], [note_y - 14.0, y_title + 3.0], color=rule, lw=0.5)

        # (f) training views, rows aligned with the boxes of (e)
        xf = x_sep + 7.0
        right = 368.0
        view_w, gap = 50.0, 10.0
        loss_x = xf + view_w + gap
        loss_w = right - loss_x
        text(xf, y_title, '(f) Robust training views', size=title_fs, weight='bold', va='center')
        text(xf + view_w / 2, y_label, 'Training view', ha='center', va='center')
        text(loss_x + loss_w / 2, y_label, 'Loss', ha='center', va='center')
        views = [
            ('clean view\n(always)', 'CE$(p, y)$', 'white'),
            ('rotated N/E\n(prob. 0.5)', 'CE$(p^{(\\alpha)}, y)$ +\n$\\lambda_{JS}$ JS$(p \\,\\Vert\\, p^{(\\alpha)})$',
             'orange'),
            ('masked view\n(prob. 0.5)', 'CE$(p^{(\\mathbf{m})}, y)$', 'green'),
        ]
        for y, (view, loss, fill) in zip(box_y, views):
            box(xf, y, view_w, box_h, view, fill)
            box(loss_x, y, loss_w, box_h, loss, fill)
            arrow(xf + view_w, y + box_h / 2, loss_x, y + box_h / 2)
        text(xf + view_w / 2, note_y, 'mask: drop N, E, or Z,\nor keep Z only',
             size=note_fs, ha='center', va='top')
        text(loss_x + loss_w / 2, note_y, 'one augmented view\nper batch',
             size=note_fs, ha='center', va='top')

        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / 'fig01_designs.pdf'
        fig.savefig(output_path, metadata={'Creator': Path(__file__).name})
        plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    if args.revision:
        print(build_revision_figure(args.output_dir))
        print(build_design_schematic(args.output_dir))
        return
    outputs = []
    if not args.skip_waveforms:
        outputs.append(build_waveform_figure(args.output_dir))
    outputs.append(build_robustness_figure(args.e1_root, args.e2_dir, args.output_dir))
    for output in outputs:
        print(output)


if __name__ == '__main__':
    main()
