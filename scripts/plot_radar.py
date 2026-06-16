"""Plot a radar chart from VBench per-dimension evaluation results.

Reads `*_eval_results.json` files in --results_dir, normalizes per-dimension
scores via NORMALIZE_DIC from constant.py, and saves a polar radar chart.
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


def radar(values_dict, model_name, save_path):
    dims = TASK_INFO
    vals = [values_dict.get(d, 0.0) for d in dims]
    vals += vals[:1]
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.plot(angles, vals, linewidth=2, label=model_name, color='#1f77b4')
    ax.fill(angles, vals, alpha=0.25, color='#1f77b4')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([d.replace(' ', '\n') for d in dims], fontsize=10)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(0, 1.0)
    ax.set_title(f'VBench Radar - {model_name}', y=1.08, fontsize=14)
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'radar saved -> {save_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', default='./evaluation_results')
    ap.add_argument('--model_name', default='videocrafter-1')
    ap.add_argument('--save_path', default='./evaluation_results/radar.png')
    ap.add_argument('--no_norm', action='store_true', help='use raw scores without Min/Max normalization')
    args = ap.parse_args()

    raw = load_scores(args.results_dir)
    print(f'loaded {len(raw)} dimensions:')
    for k, v in raw.items():
        print(f'  {k:30s} {v:.4f}')

    plot_vals = raw if args.no_norm else normalize(raw)
    radar(plot_vals, args.model_name, args.save_path)


if __name__ == '__main__':
    main()
