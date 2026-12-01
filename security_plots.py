"""Poisoning sweep plots, using exactly the selected methods, seeds and client counts."""
import numpy as np
from security_aggregators import METHODS, DISPLAY


def plot(config_path=None, seeds=None, attacks=None, malicious_counts=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import robustness_workflow as workflow
    c = workflow.settings(config_path)
    frame = workflow.report(config_path)
    frame = frame[frame['test_client'].eq('pooled')]
    for key, values in [('seed', seeds), ('attack', attacks), ('malicious_count', malicious_counts)]:
        if values is not None:
            frame = frame[frame[key].isin(values)]
    if frame.empty:
        return []
    folder = workflow.results_root(c)/'figures'
    folder.mkdir(parents=True, exist_ok=True)
    titles = {'label_flip_attack_to_benign': 'Attack-to-Benign label flipping',
              'scaled_sign_flip': f'Scaled sign flipping (lambda={c["security"]["sign_flip_scale"]:g})',
              'model_replacement': 'Label-poisoned model replacement'}
    files = []
    for (kind, attack), subset in frame.groupby(['model', 'attack']):
        figure, axes = plt.subplots(1, 3, figsize=(13, 4.4))
        for axis, metric, title in zip(axes, ['mcc', 'f1', 'far'], ['MCC', 'Attack F1 (%)', 'False alarm rate (%)']):
            for method in METHODS:
                values = subset[subset['scenario'].eq(method)]
                if values.empty:
                    continue
                grouped = values.groupby('malicious_count')[metric].agg(['mean', 'std', 'count'])
                scale = 1 if metric == 'mcc' else 100
                axis.plot(grouped.index, grouped['mean']*scale, marker='o', label=DISPLAY[method],
                          linewidth=2 if method == 'fedavg_weighted' else 1.4)
                if (grouped['count'] > 1).all():
                    axis.fill_between(grouped.index, (grouped['mean']-grouped['std'])*scale,
                                      (grouped['mean']+grouped['std'])*scale, alpha=.12)
            ticks = sorted(subset['malicious_count'].unique())
            axis.set_xticks(ticks, [f'{n}\n{100*n/15:.2f}%' for n in ticks])
            axis.set_xlabel('Malicious clients / 15 (actual fraction)')
            axis.set_title(title)
            axis.set_ylim((-1.05, 1.05) if metric == 'mcc' else (-2, 102))
            axis.grid(alpha=.2)
        axes[-1].legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)
        seed_label = ','.join(map(str, sorted(subset['seed'].unique())))
        figure.suptitle(f'{kind.upper()} | {titles[attack]} | seed(s) {seed_label}')
        figure.tight_layout()
        from plot_support.audit_panel_alignment import require_matplotlib_panel_alignment
        figure.canvas.draw()
        require_matplotlib_panel_alignment(figure, json_out=folder/f'{kind}_{attack}_sweep.alignment.json')
        for suffix in ('png', 'pdf'):
            path = folder/f'{kind}_{attack}_sweep.{suffix}'
            figure.savefig(path, dpi=170, bbox_inches='tight')
            files.append(path)
        plt.close(figure)
    return files
