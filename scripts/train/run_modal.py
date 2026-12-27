"""Run ``run_train_kfold.py`` on rented GPUs (modal.com), one GPU per fold, all at the same time.

The training script runs unchanged. Settings are in the ``modal`` section of the config file;
the files keep the same relative paths in a private Modal volume.

    modal run scripts/train/run_modal.py::upload
    modal run --detach scripts/train/run_modal.py::train --name my_run --options "--classes left right"
    modal run scripts/train/run_modal.py::download --name my_run

``upload`` is needed once, and again when crops, annotations or groups change. ``train`` downloads the
results at the end; with ``--detach`` it goes on if this computer disconnects, and ``download``
fetches the results later. ``--crops control_crops_dir`` in ``upload`` and ``train`` uses another crop folder of the
config, e.g. the one of a control test. They are the same files written by the training script, with the folds joined.
If the ``WANDB_`` keys are in ``.env``, every fold can be followed live on Weights & Biases.
"""
import json
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Dict, List

import modal
import yaml
from dotenv import dotenv_values

# In the container this variable is set by the image; on this computer it can select another config file.
CONFIG_FILE = Path(os.environ.get('PENALTY_CONFIG') or Path(__file__).resolve().parents[2] / 'configs' / 'config.yaml')
CONFIG = yaml.safe_load(CONFIG_FILE.read_text(encoding='utf-8'))
SETTINGS, PATHS = CONFIG['modal'], CONFIG['paths']
PROJECT_DIR = PurePosixPath(SETTINGS['project_dir'])
VOLUME_DIR = PurePosixPath(SETTINGS['volume_dir'])
RESULT_FILES = ('predictions.csv', 'history.csv', 'results.json')


def build_image() -> modal.Image:
    image = (modal.Image.debian_slim(python_version='3.12')
             .pip_install('torch==2.8.0', 'torchvision==0.23.0', 'numpy==1.26.4', 'pandas==2.3.3',
                          'scikit-learn==1.6.1', 'PyYAML==6.0.3')
             # The pretrained weights are stored in the image, not downloaded by every fold.
             .run_commands('python -c "from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights as W; '
                           'mvit_v2_s(weights=W.KINETICS400_V1)"')
             .pip_install('wandb==0.22.3', 'python-dotenv==1.1.1')
             .env({'PYTHONPATH': str(PROJECT_DIR / 'src'),
                   'PENALTY_CONFIG': str(PROJECT_DIR / 'configs' / 'config.yaml')}))
    if modal.is_local():
        root = Path(__file__).resolve().parents[2]
        image = (image.add_local_dir(root / 'src', str(PROJECT_DIR / 'src'), ignore=['**/__pycache__', '**/*.egg-info'])
                 .add_local_file(root / 'scripts' / 'train' / 'run_train_kfold.py',
                                 str(PROJECT_DIR / 'scripts' / 'train' / 'run_train_kfold.py'))
                 .add_local_file(CONFIG_FILE, str(PROJECT_DIR / 'configs' / 'config.yaml')))
    return image


def wandb_secret() -> modal.Secret:
    """Only the Weights & Biases keys leave this computer, not the rest of ``.env``."""
    values = dotenv_values(Path(__file__).resolve().parents[2] / '.env') if modal.is_local() else {}
    return modal.Secret.from_dict({key: value for key, value in values.items() if key.startswith('WANDB_') and value})


app = modal.App('penalty-visual', image=build_image())
volume = modal.Volume.from_name(SETTINGS['volume_name'], create_if_missing=True)


def remote_path(name: str) -> PurePosixPath:
    """A path of the config inside the volume."""
    path = PurePosixPath(PATHS[name])
    if path.is_absolute() or '..' in path.parts or str(path).startswith('~'):
        raise ValueError(f"paths.{name} must be inside the project to be used on Modal: {path}")
    return path


def local_path(name: str) -> Path:
    return (CONFIG_FILE.resolve().parent / Path(PATHS['project_root']).expanduser()).resolve() / remote_path(name)


def merge_folds(run_dir: Path, folds: List[int]) -> Dict:
    """Join the files of the single folds in the ones a run on one machine would write."""
    import pandas as pd

    parts = [run_dir / f'fold_{fold}' for fold in folds]
    for name in ('predictions.csv', 'history.csv'):
        pd.concat([pd.read_csv(part / name) for part in parts]).to_csv(run_dir / name, index=False)
    reports = [json.loads((part / 'results.json').read_text()) for part in parts]
    merged = reports[0]
    merged['folds'] = [row for report in reports for row in report['folds']]
    merged['summary'] = {name: {'mean': round(statistics.fmean(row[name] for row in merged['folds']), 4),
                                'std': round(statistics.pstdev(row[name] for row in merged['folds']), 4)}
                         for name in merged['summary']}
    merged['arguments'].update(only_folds=folds, output_dir=str(run_dir))
    (run_dir / 'results.json').write_text(json.dumps(merged, indent=2))
    return merged['summary']


@app.function(gpu=SETTINGS['gpu'], cpu=SETTINGS['cpu'], memory=SETTINGS['memory_gb'] * 1024,
              timeout=int(SETTINGS['max_hours'] * 3600), max_containers=SETTINGS['max_gpus'],
              secrets=[wandb_secret()],
              volumes={str(VOLUME_DIR): volume})
def train_fold(name: str, fold: int, options: List[str]) -> None:
    config = {**CONFIG, 'paths': {**PATHS, 'project_root': str(VOLUME_DIR)}}
    if os.environ.get('WANDB_PROJECT'):
        options = [*options, '--wandb', '--run_name', name]
    with tempfile.NamedTemporaryFile('w', suffix='.yaml') as config_file:
        yaml.safe_dump(config, config_file)
        config_file.flush()
        subprocess.run([sys.executable, '-W', 'ignore', str(PROJECT_DIR / 'scripts' / 'train' / 'run_train_kfold.py'),
                        *options, '--config', config_file.name, '--only_folds', str(fold),
                        '--output_dir', str(VOLUME_DIR / remote_path('finetune_dir') / name / f'fold_{fold}')], check=True)
    volume.commit()


# Not preemptible: a restart would launch, and pay, all the folds again.
@app.function(timeout=24 * 3600, nonpreemptible=True, volumes={str(VOLUME_DIR): volume})
def train_folds(name: str, folds: List[int], options: List[str]) -> Dict:
    list(train_fold.starmap([(name, fold, options) for fold in folds]))
    volume.reload()
    summary = merge_folds(Path(VOLUME_DIR / remote_path('finetune_dir') / name), folds)
    volume.commit()
    return summary


def fetch_results(name: str) -> None:
    output_dir = local_path('finetune_dir') / name
    output_dir.mkdir(parents=True, exist_ok=True)
    for file_name in RESULT_FILES:
        content = b''.join(volume.read_file(str(remote_path('finetune_dir') / name / file_name)))
        (output_dir / file_name).write_bytes(content)
    print(f"Results in {output_dir}")


@app.local_entrypoint()
def upload(crops: str = 'kicker_crops_dir') -> None:
    """Copy crops, annotations and groups to the volume. The crops are compressed without loss."""
    files = sorted(local_path(crops).glob('*.npz'))
    if not files:
        raise SystemExit(f"No crops in {local_path(crops)}")
    with tempfile.TemporaryDirectory() as folder, volume.batch_upload(force=True) as batch:
        for name in ('annotations_file', 'clip_groups_file'):
            batch.put_file(local_path(name), str(remote_path(name)))
        for crop in files:
            compressed = Path(folder) / crop.name
            compress(crop, compressed)
            batch.put_file(compressed, str(remote_path(crops) / crop.name))
        size = sum(path.stat().st_size for path in Path(folder).iterdir())
        print(f"Uploading {len(files)} crops ({size / 1e9:.2f} GB) to the volume {SETTINGS['volume_name']}")
    print("Upload finished")


def compress(source: Path, target: Path) -> None:
    """Rewrite an npz (a zip of arrays) with compression: numpy reads back the same arrays."""
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as new:
        for member in old.namelist():
            new.writestr(member, old.read(member), zipfile.ZIP_DEFLATED)


@app.local_entrypoint()
def train(name: str, options: str = '', folds: int = 5, only_folds: str = '', crops: str = 'kicker_crops_dir') -> None:
    """``options`` goes to the training script; ``only_folds`` is a list such as "0,2"."""
    arguments = shlex.split(options)
    managed = {'--folds', '--only_folds', '--output_dir', '--config', '--wandb', '--run_name', '--crops_dir'} & {item.split('=')[0] for item in arguments}
    if managed:
        raise SystemExit(f"Not allowed in --options: {', '.join(sorted(managed))}")
    if '--test_groups' in arguments:
        folds = 1
    selected = [int(fold) for fold in only_folds.split(',')] if only_folds else list(range(folds))
    if not set(selected) <= set(range(folds)):
        raise SystemExit(f"--only-folds must be between 0 and {folds - 1}")
    try:
        exists = bool(volume.listdir(str(remote_path('finetune_dir') / name)))
    except (FileNotFoundError, modal.exception.NotFoundError):
        exists = False
    if exists:
        raise SystemExit(f"The run {name} is already in the volume: choose another --name")
    summary = train_folds.remote(name, selected, [*arguments, '--folds', str(folds),
                                                 '--crops_dir', str(VOLUME_DIR / remote_path(crops))])
    print(json.dumps(summary, indent=2))
    fetch_results(name)


@app.local_entrypoint()
def download(name: str) -> None:
    fetch_results(name)
