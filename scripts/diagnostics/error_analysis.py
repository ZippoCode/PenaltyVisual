"""Where and how the fine-tuned model is wrong, compared with the kicking-foot baseline on the same clips.

It reads the ``predictions.csv`` of a ``run_train_kfold.py`` run (every clip scored by a model that never
saw it) and the annotations, and writes in ``paths.error_analysis_dir/<run>``:

- ``summary.csv``: accuracy and AUC on all clips, with the foot and majority baselines
- ``confusion.csv``: true side against predicted side
- ``subgroups.csv``: the same figures for every value of the annotated columns (camera, foot, ...)
- ``calibration.csv``: how often the model is right, by confidence
- ``errors.csv``: the wrong predictions, most confident first, with their annotations
- ``subgroups.png``: model and foot baseline accuracy by subgroup

The foot baseline is fitted, for every fold, on the clips of the other folds, as in ``run_train_kfold.py``.
Intervals are 95% bootstrap intervals that resample whole groups of ``paths.clip_groups_file``, because
clips of the same match are not independent.

    python scripts/diagnostics/error_analysis.py --run my_run
    python scripts/diagnostics/error_analysis.py --run pose_v1 --predictions path/to/predictions.csv
"""
import argparse
from pathlib import Path
from typing import Callable, Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.utils import logger

SUBGROUP_COLUMNS = ('camera_angle', 'foot', 'player_visibility', 'fake', 'run_speed', 'height', 'saved')
CONFIDENCE_BINS = (0.5, 0.6, 0.7, 0.8, 1.0)
MODEL_COLOR, FOOT_COLOR, TEXT, GRID = '#257de0', '#f47230', '#1f1f1f', '#d9d9d9'


def load(predictions_file: Path, annotations_file: Path, groups_file: Path, crops_dir: Path) -> pd.DataFrame:
    """One row per scored clip: prediction, confidence, annotations, group and foot-baseline prediction."""
    predictions = pd.read_csv(predictions_file)
    classes = [column[2:] for column in predictions.columns if column.startswith('p_')]
    probabilities = predictions[[f'p_{name}' for name in classes]].to_numpy()
    predictions['predicted'] = np.array(classes)[probabilities.argmax(axis=1)]
    predictions['confidence'] = probabilities.max(axis=1)
    predictions['correct'] = predictions['predicted'] == predictions['label']
    annotations = pd.read_csv(annotations_file).assign(clip=lambda table: table['video_file'].str[:-4])
    groups = pd.read_csv(groups_file).assign(clip=lambda table: table['video_file'].str[:-4])
    table = (predictions.merge(annotations.drop(columns=['video_file', 'side']), on='clip', how='left')
             .merge(groups[['clip', 'group']], on='clip', how='left'))
    if table['group'].isna().any() or table['foot'].isna().any():
        raise SystemExit(f"Clips without annotations or group: {', '.join(table.loc[table['group'].isna() | table['foot'].isna(), 'clip'])}")
    # The clips the training could use: annotated with one of the classes and with a crop.
    pool = annotations[annotations['side'].isin(classes)]
    pool = pool[[(crops_dir / f'{clip}.npz').exists() for clip in pool['clip']]].rename(columns={'side': 'label'})
    table['foot_predicted'] = foot_baseline(table, pool)
    table['foot_correct'] = table['foot_predicted'] == table['label']
    return table


def foot_baseline(table: pd.DataFrame, pool: pd.DataFrame) -> pd.Series:
    """For each fold, the most common side of each foot among the clips of ``pool`` that are not tested in it.

    In a cross-validation these are the clips of the other folds; with ``--test_groups``, all the others.

    It is what a logistic regression on the foot alone predicts. A foot never seen in training gets the most
    common side overall.
    """
    predicted = pd.Series(index=table.index, dtype=object)
    for fold in table['fold'].unique():
        train = pool[~pool['clip'].isin(table.loc[table['fold'] == fold, 'clip'])]
        overall = train['label'].value_counts().idxmax()
        by_foot = {foot: rows['label'].value_counts().idxmax() for foot, rows in train.groupby('foot')}
        test = table['fold'] == fold
        predicted[test] = [by_foot.get(foot, overall) for foot in table.loc[test, 'foot']]
    return predicted


def auc(rows: pd.DataFrame, positive: str) -> float:
    if rows['label'].nunique() < 2:
        return np.nan
    return roc_auc_score(rows['label'] == positive, rows[f'p_{positive}'])


def bootstrap(rows: pd.DataFrame, statistic: Callable[[pd.DataFrame], float], rng: np.random.Generator,
              repeats: int) -> tuple:
    """The statistic and its 95% interval, resampling whole groups."""
    by_group = [group for _, group in rows.groupby('group')]
    values = []
    for _ in range(repeats):
        sample = pd.concat([by_group[i] for i in rng.integers(0, len(by_group), len(by_group))])
        values.append(statistic(sample))
    low, high = np.nanpercentile(values, [2.5, 97.5]) if np.isfinite(values).any() else (np.nan, np.nan)
    return statistic(rows), low, high


def figures(rows: pd.DataFrame, rng: np.random.Generator, repeats: int, positive: str) -> Dict[str, float]:
    result = {'clips': len(rows), 'groups': rows['group'].nunique()}
    for name, statistic in [('model_accuracy', lambda r: r['correct'].mean()),
                            ('foot_accuracy', lambda r: r['foot_correct'].mean()),
                            ('model_minus_foot', lambda r: r['correct'].mean() - r['foot_correct'].mean()),
                            ('model_auc', lambda r: auc(r, positive))]:
        value, low, high = bootstrap(rows, statistic, rng, repeats)
        result.update({name: value, f'{name}_low': low, f'{name}_high': high})
    result['majority_accuracy'] = rows['label'].value_counts(normalize=True).max()
    return result


def calibration(table: pd.DataFrame) -> pd.DataFrame:
    bins = pd.cut(table['confidence'], CONFIDENCE_BINS, include_lowest=True)
    return (table.groupby(bins, observed=True)
            .agg(clips=('correct', 'size'), mean_confidence=('confidence', 'mean'), accuracy=('correct', 'mean'))
            .reset_index().rename(columns={'confidence': 'confidence_bin'}))


def plot_subgroups(subgroups: pd.DataFrame, overall: Dict[str, float], output: Path, min_clips: int) -> None:
    """Dot plot: model (blue) and foot baseline (orange) accuracy with their intervals, one row per subgroup."""
    rows = subgroups[subgroups['clips'] >= min_clips].reset_index(drop=True)
    rows = pd.concat([pd.DataFrame([{**overall, 'column': 'all', 'value': 'all clips'}]), rows], ignore_index=True)
    height = 0.42 * len(rows) + 1.6
    fig, ax = plt.subplots(figsize=(9, height))
    y = np.arange(len(rows))[::-1]
    for offset, prefix, color, label in [(0.13, 'model', MODEL_COLOR, 'Fine-tuned model'),
                                         (-0.13, 'foot', FOOT_COLOR, 'Kicking foot only')]:
        ax.hlines(y + offset, rows[f'{prefix}_accuracy_low'], rows[f'{prefix}_accuracy_high'], color=color, lw=2)
        ax.plot(rows[f'{prefix}_accuracy'], y + offset, 'o', color=color, ms=8, mec='white', mew=2, label=label)
    labels = [f"{row.value}  (n={row.clips})" if row.column == 'all' else f"{row.column}: {row.value}  (n={row.clips})"
              for row in rows.itertuples()]
    ax.set_yticks(y, labels, color=TEXT, fontsize=9)
    ax.axvline(0.5, color='#9c9c9c', lw=1, ls='--')
    low = min(rows['model_accuracy_low'].min(), rows['foot_accuracy_low'].min())
    ax.set_xlim(min(0.2, np.floor(low * 10) / 10), 0.9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Accuracy (95% interval, resampling matches)', color=TEXT)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_option(parser)
    parser.add_argument('--run', required=True, help='Name of the training run inside paths.finetune_dir')
    parser.add_argument('--predictions', type=Path,
                        help='Read this predictions.csv instead of the one of --run (e.g. from probe_wholebody.py)')
    parser.add_argument('--repeats', type=int, default=2000, help='Bootstrap samples')
    parser.add_argument('--min_clips', type=int, default=20, help='Smallest subgroup drawn in the figure')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    paths = Config.from_yaml(args.config).paths
    rng = np.random.default_rng(args.seed)

    table = load(args.predictions or paths.finetune_dir / args.run / 'predictions.csv', paths.annotations_file, paths.clip_groups_file,
                 paths.kicker_crops_dir)
    positive = sorted(table['label'].unique())[-1]
    output_dir = paths.error_analysis_dir / args.run
    output_dir.mkdir(parents=True, exist_ok=True)

    overall = figures(table, rng, args.repeats, positive)
    pd.DataFrame([overall]).to_csv(output_dir / 'summary.csv', index=False)
    pd.crosstab(table['label'], table['predicted'], rownames=['true'], colnames=['predicted']).to_csv(output_dir / 'confusion.csv')

    subgroups: List[Dict] = []
    for column in SUBGROUP_COLUMNS:
        for value, rows in table.groupby(column):
            subgroups.append({'column': column, 'value': value, **figures(rows, rng, args.repeats, positive)})
    subgroups_table = pd.DataFrame(subgroups)
    subgroups_table.to_csv(output_dir / 'subgroups.csv', index=False)
    calibration(table).to_csv(output_dir / 'calibration.csv', index=False)

    errors = table[~table['correct']].sort_values('confidence', ascending=False)
    keep = ['clip', 'fold', 'group', 'label', 'predicted', 'confidence', 'foot', 'foot_predicted', *SUBGROUP_COLUMNS[:1],
            *[column for column in SUBGROUP_COLUMNS[2:]], 'in_out']
    errors[list(dict.fromkeys(keep))].to_csv(output_dir / 'errors.csv', index=False)
    plot_subgroups(subgroups_table, overall, output_dir / 'subgroups.png', args.min_clips)

    logger.info(f"{len(table)} clips: model {overall['model_accuracy']:.1%}, foot {overall['foot_accuracy']:.1%}, "
                f"AUC {overall['model_auc']:.3f}. Results in {output_dir}")


if __name__ == '__main__':
    main()
