"""Compare aggregation methods on common axes using saved results."""
from pathlib import Path
import numpy as np
import pandas as pd
from aggregators import METHODS, DISPLAY


def plot(config_path=None, seeds=None, attacks=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import notebook_workflow as workflow
    c = workflow.settings(config_path)
    seeds = None if seeds is None else list(seeds)
    attacks = None if attacks is None else list(attacks)

    def selected(values):
        if seeds is not None:
            values = values[values['seed'].isin(seeds)]
        if attacks is not None:
            values = values[values['attack'].isin(attacks)]
        return values

    def attack_title(attack):
        if attack == 'scaled_sign_flip':
            return f'scaled sign-flipping (lambda={c["security"].get("sign_flip_scale", 10.):g})'
        return attack

    frame = workflow.report(config_path)
    if frame.empty:
        return []
    frame = selected(frame)
    if frame.empty:
        return []
    root = workflow.results_root(c)
    folder = root/'figures'
    if seeds is not None or attacks is not None:
        folder = folder/'selected'
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    labels = {'centralized': 'Centralized', **DISPLAY}

    def save(figure, name):
        figure.tight_layout()
        for suffix in ('png', 'pdf'):
            path = folder/f'{name}.{suffix}'
            figure.savefig(path, dpi=180, bbox_inches='tight')
            files.append(path)
        plt.close(figure)

    for kind in c['models']:
        pooled = frame[(frame['model'] == kind) & (frame['test_client'] == 'pooled')]
        for attack in pooled['attack'].unique():
            subset = pooled[pooled['attack'] == attack]
            methods = [name for name in ('centralized', *METHODS) if name in set(subset['scenario'])]
            figure, axes = plt.subplots(1, 4, figsize=(15, 4))
            for axis, metric, title in zip(axes, ('accuracy', 'f1', 'recall', 'far'),
                                           ('Accuracy', 'Attack F1', 'Attack Recall', 'False alarm rate')):
                grouped = subset.groupby('scenario')[metric].agg(['mean', 'std']).reindex(methods)
                errors = grouped['std'].fillna(0)*100 if subset['seed'].nunique() > 1 else None
                axis.bar(np.arange(len(methods)), grouped['mean']*100, yerr=errors, capsize=3)
                axis.set_xticks(np.arange(len(methods)), [labels.get(name, name) for name in methods],
                                rotation=35, ha='right', fontsize=8)
                axis.set_ylabel('%')
                axis.set_title(title)
                axis.grid(axis='y', alpha=.2)
            caption = (f'seed {int(subset["seed"].iloc[0])}' if subset['seed'].nunique() == 1
                       else 'mean and standard deviation across seeds')
            figure.suptitle(f'{kind.upper()} / {attack_title(attack)} / {caption}')
            save(figure, f'{kind}_{attack}_test_comparison')
    learning_path = root/'learning.csv'
    if learning_path.exists():
        learning = selected(pd.read_csv(learning_path))
        for (kind, attack), subset in learning[learning['client'] == 'pooled'].groupby(['model', 'attack']):
            figure, axes = plt.subplots(1, 2, figsize=(11, 4))
            for method, values in subset.groupby('scenario', sort=False):
                means = values.groupby('round')[['f1', 'far']].mean()
                for axis, metric in zip(axes, ('f1', 'far')):
                    axis.plot(means.index, means[metric]*100, label=labels.get(method, method))
            for axis, title in zip(axes, ('Validation Attack F1', 'Validation FAR')):
                axis.set(xlabel='Round', ylabel='%', title=title)
                axis.grid(alpha=.2)
                axis.legend(fontsize=8)
            figure.suptitle(f'{kind.upper()} / {attack_title(attack)}')
            save(figure, f'{kind}_{attack}_convergence')
        for kind in c['models']:
            subset = learning[(learning['model'] == kind) & (learning['scenario'] == 'fedavg_weighted') &
                              (learning['attack'] == 'clean') & (learning['seed'] == (seeds[0] if seeds else c['experiment_seeds'][0])) &
                              (learning['client'] != 'pooled')]
            if subset.empty:
                continue
            figure, axes = plt.subplots(1, 2, figsize=(12, 5))
            for index, (name, values) in enumerate(subset.groupby('client', sort=False)):
                for axis, metric in zip(axes, ('f1', 'far')):
                    axis.plot(values['round'], values[metric]*100, label=name,
                              color=plt.get_cmap('tab20')(index % 20))
            for axis, title in zip(axes, ('FedAvg client validation F1', 'FedAvg client validation FAR')):
                axis.set(xlabel='Round', ylabel='%', title=title)
                axis.grid(alpha=.2)
            axes[-1].legend(fontsize=7, ncol=3)
            save(figure, f'{kind}_fedavg_client_convergence')
    times = selected(pd.read_csv(root/'training_times.csv'))
    for (kind, attack), values in times.groupby(['model', 'attack']):
        grouped = values.groupby('scenario')[['train_seconds', 'aggregation_seconds']].mean()
        figure, axes = plt.subplots(1, 2, figsize=(12, 4))
        tick_labels = [labels.get(method, method) for method in grouped.index]
        for axis, metric, title in zip(axes, grouped.columns, ('Training time', 'Server aggregation time')):
            axis.bar(np.arange(len(grouped)), grouped[metric])
            axis.set_xticks(np.arange(len(grouped)), tick_labels, rotation=35, ha='right', fontsize=8)
            axis.set(ylabel='Seconds', title=f'{kind.upper()} {title}')
        figure.suptitle(f'{kind.upper()} / {attack_title(attack)}')
        name = f'{kind}_timing' if times[times['model'] == kind]['attack'].nunique() == 1 else f'{kind}_{attack}_timing'
        save(figure, name)
    return files
