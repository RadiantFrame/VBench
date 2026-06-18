"""Plot a radar chart from VBench per-dimension evaluation results.

Reads `*_eval_results.json` files in --results_dir, normalizes per-dimension
scores via NORMALIZE_DIC from constant.py, and saves a polar radar chart.
Supports multiple models for comparison.
"""
import os
import sys
import json
import glob
import argparse

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from constant import TASK_INFO, NORMALIZE_DIC

# Color palette for multiple models
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']


def load_scores(results_dir):
    scores = {}
    for fp in glob.glob(os.path.join(results_dir, '*_eval_results.json')):
        with open(fp) as f:
            data = json.load(f)
        for k, v in data.items():
            scores[k.replace('_', ' ')] = v[0]
    return scores


def normalize(scores):
    out = {}
    for dim, s in scores.items():
        if dim in NORMALIZE_DIC:
            mn, mx = NORMALIZE_DIC[dim]['Min'], NORMALIZE_DIC[dim]['Max']
            out[dim] = max(0.0, min(1.0, (s - mn) / (mx - mn)))
        else:
            out[dim] = s
    return out


def radar(models_data, save_path, dims=None):
    """
    models_data: list of (model_name, values_dict) tuples
    dims: list of dimension names (space-separated) to plot; if None, uses TASK_INFO
    """
    if dims is None:
        dims = TASK_INFO
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    for idx, (model_name, values_dict) in enumerate(models_data):
        color = COLORS[idx % len(COLORS)]
        vals = [values_dict.get(d, 0.0) for d in dims]
        vals += vals[:1]

        ax.plot(angles, vals, linewidth=2, label=model_name, color=color)
        ax.fill(angles, vals, alpha=0.15, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([d.replace(' ', '\n') for d in dims], fontsize=10)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(0, 1.0)
    ax.set_title('VBench Radar Comparison', y=1.08, fontsize=14)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'radar saved -> {save_path}')


def main():
    ap = argparse.ArgumentParser(
        description='Plot radar chart for one or more models'
    )
    ap.add_argument('--results_dir', action='append', required=True,
                    help='directory containing *_eval_results.json (can specify multiple times)')
    ap.add_argument('--model_name', action='append', required=True,
                    help='model name for legend (can specify multiple times, must match --results_dir count)')
    ap.add_argument('--save_path', default='./evaluation_results/radar.png')
    ap.add_argument('--no_norm', action='store_true',
                    help='use raw scores without Min/Max normalization')
    ap.add_argument('--intersection', action='store_true',
                    help='only plot dimensions present in ALL models (useful when some models have incomplete evals)')
    args = ap.parse_args()

    if len(args.results_dir) != len(args.model_name):
        print(f'Error: number of --results_dir ({len(args.results_dir)}) '
              f'must match number of --model_name ({len(args.model_name)})')
        sys.exit(1)

    models_data = []
    all_dim_sets = []
    for results_dir, model_name in zip(args.results_dir, args.model_name):
        raw = load_scores(results_dir)
        all_dim_sets.append(set(raw.keys()))
        print(f'\n{model_name}: loaded {len(raw)} dimensions')
        for k, v in raw.items():
            print(f'  {k:30s} {v:.4f}')

        plot_vals = raw if args.no_norm else normalize(raw)
        models_data.append((model_name, plot_vals))

    # Determine which dims to plot
    if args.intersection:
        common = set.intersection(*all_dim_sets)
        # Preserve TASK_INFO ordering for the intersection dims
        plot_dims = [d for d in TASK_INFO if d in common]
        skipped = set(TASK_INFO) - set(plot_dims)
        print(f'\n--intersection: plotting {len(plot_dims)} dims, skipping {sorted(skipped)}')
    else:
        plot_dims = None  # radar() will use TASK_INFO

    radar(models_data, args.save_path, dims=plot_dims)


if __name__ == '__main__':
    main()
