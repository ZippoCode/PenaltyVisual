"""Linear probe: is the kick direction linearly decodable from the HAR embeddings?

For each embeddings directory, the running and kicking embeddings of every clip
are concatenated and a standardised logistic regression is evaluated with
stratified k-fold cross-validation. Only clips present in every directory are
used, with the same folds, so the directories are compared on equal terms.
Labels come from the annotations CSV (not from the metadata stored in the
.npz files, which may predate later label fixes). Two baselines are computed on
the same folds: the majority class and a logistic regression on the kicking foot
only. With ``--repeats``, the folds are drawn several times and the accuracy is
averaged over the repetitions; ``std`` is the spread between repetitions.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from penalty_visual.config.config import Config, add_config_option


def load_features(directory: Path, clips: List[str]) -> np.ndarray:
    rows = []
    for clip in clips:
        data = np.load(directory / f"{clip}.npz", allow_pickle=True)
        rows.append(np.concatenate([data['running_embeddings'].ravel(), data['kicking_embeddings'].ravel()]))
    return np.stack(rows)


def evaluate(features: np.ndarray, labels: np.ndarray, folds: List[StratifiedKFold], model) -> Dict:
    scores = np.array([cross_val_score(model, features, labels, cv=cv, scoring='accuracy', n_jobs=-1).mean()
                       for cv in folds])
    return {'mean': round(float(scores.mean()), 4), 'std': round(float(scores.std()), 4),
            'repeats': [round(float(s), 4) for s in scores]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--embeddings', nargs='+', required=True, help='Embedding directories to compare')
    add_config_option(parser)
    parser.add_argument('--annotations', help='Default: paths.annotations_file in the config')
    parser.add_argument('--label', default='side')
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=5, help='Number of times the folds are drawn')
    parser.add_argument('--regularization', type=float, default=1.0, help='C of the logistic regression')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=None, help='Optional JSON file for the results')
    args = parser.parse_args()

    directories = [Path(d) for d in args.embeddings]
    annotations = pd.read_csv(args.annotations or Config.from_yaml(args.config).paths.annotations_file)
    annotations['clip'] = annotations['video_file'].map(lambda f: Path(f).stem)
    available = set.intersection(*[{p.stem for p in d.glob('*.npz')} for d in directories])
    annotations = annotations[annotations['clip'].isin(available)].sort_values('clip')
    clips = annotations['clip'].tolist()

    tasks = {
        '3-class (left/center/right)': annotations[args.label].to_numpy(),
        'binary (left/right)': None,
    }
    binary_mask = annotations[args.label].isin(['left', 'right']).to_numpy()
    tasks['binary (left/right)'] = annotations[args.label].to_numpy()[binary_mask]

    results = {'clips': len(clips), 'binary_clips': int(binary_mask.sum()), 'tasks': {}}
    features = {str(d): load_features(d, clips) for d in directories}
    foot = pd.get_dummies(annotations['foot']).to_numpy(dtype=float)
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=args.regularization, max_iter=5000,
                                                               random_state=args.seed))
    for task, labels in tasks.items():
        mask = binary_mask if task.startswith('binary') else np.ones(len(clips), dtype=bool)
        folds = [StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + i)
                 for i in range(args.repeats)]
        task_result = {'majority_baseline': evaluate(foot[mask], labels, folds,
                                                     DummyClassifier(strategy='most_frequent')),
                       'foot_baseline': evaluate(foot[mask], labels, folds, LogisticRegression())}
        for name, x in features.items():
            task_result[name] = evaluate(x[mask], labels, folds, probe)
        results['tasks'][task] = task_result

    print(json.dumps({t: {k: f"{v['mean']:.3f} ± {v['std']:.3f}" for k, v in r.items()}
                      for t, r in results['tasks'].items()}, indent=2))
    print(f"clips: {results['clips']} (binary: {results['binary_clips']})")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
