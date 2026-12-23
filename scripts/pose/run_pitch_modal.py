"""Run ``extract_pitch.py`` on Modal GPUs, many clips at the same time, and bring the results back.

The calibration code (No Bells Just Whistles, GPL v2) and its weights are downloaded into the Modal image at
the commit set in the ``pitch`` section of the config: they are never part of this repository. The clips are
read from the private volume (``scripts/pose/run_keeper_modal.py::upload`` puts them there).

    modal run scripts/pose/run_pitch_modal.py::extract --clips penalty_293,penalty_123   # test
    modal run --detach scripts/pose/run_pitch_modal.py::extract
    modal run scripts/pose/run_pitch_modal.py::download    # if a run was interrupted locally
"""
import os
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import List

import modal
import yaml

# In the container this variable is set by the image; on this computer it can select another config file.
CONFIG_FILE = Path(os.environ.get('PENALTY_CONFIG') or Path(__file__).resolve().parents[2] / 'configs' / 'config.yaml')
with open(CONFIG_FILE, encoding='utf-8') as f:
    CONFIG = yaml.safe_load(f)
SETTINGS, PATHS, PITCH = CONFIG['modal'], CONFIG['paths'], CONFIG['pitch']
PROJECT_DIR = PurePosixPath(SETTINGS['project_dir'])
VOLUME_DIR = PurePosixPath(SETTINGS['volume_dir'])
REPO_IN_IMAGE = PurePosixPath('/opt/nbjw')
WEIGHTS_IN_IMAGE = PurePosixPath('/opt/nbjw_weights')
CLIPS_PER_TASK = 70


def build_image() -> modal.Image:
    weights = ' && '.join(f"curl -sL -o {WEIGHTS_IN_IMAGE}/{name} {PITCH['weights_url']}/{name}"
                          for name in (PITCH['weights_keypoints'], PITCH['weights_lines']))
    image = (modal.Image.debian_slim(python_version='3.12')
             .apt_install('git', 'curl', 'libgl1', 'libglib2.0-0')
             .pip_install('torch==2.8.0', 'torchvision==0.23.0', 'numpy==1.26.4', 'pandas==2.3.3', 'PyYAML==6.0.3',
                          'opencv-python-headless==4.11.0.86', 'scipy==1.17.1', 'matplotlib==3.11.2', 'tqdm==4.67.1',
                          'pillow==13.0.0', 'lsq-ellipse==2.2.1')
             .run_commands(f"git clone {PITCH['repository']} {REPO_IN_IMAGE}",
                           f"git -C {REPO_IN_IMAGE} checkout {PITCH['commit']}",
                           f"mkdir -p {WEIGHTS_IN_IMAGE} && {weights}")
             .env({'PYTHONPATH': str(PROJECT_DIR / 'src'),
                   'PENALTY_CONFIG': str(PROJECT_DIR / 'configs' / 'config.yaml')}))
    if modal.is_local():
        root = Path(__file__).resolve().parents[2]
        image = (image.add_local_dir(root / 'src', str(PROJECT_DIR / 'src'), ignore=['**/__pycache__', '**/*.egg-info'])
                 .add_local_file(root / 'scripts' / 'pose' / 'extract_pitch.py',
                                 str(PROJECT_DIR / 'scripts' / 'pose' / 'extract_pitch.py'))
                 .add_local_file(CONFIG_FILE, str(PROJECT_DIR / 'configs' / 'config.yaml')))
    return image


app = modal.App('penalty-visual-pitch', image=build_image())
volume = modal.Volume.from_name(SETTINGS['volume_name'], create_if_missing=True)


def remote_path(name: str) -> PurePosixPath:
    path = PurePosixPath(PATHS[name])
    if path.is_absolute():
        raise SystemExit(f"paths.{name} must be relative to project_root to be used on Modal")
    return path


def local_path(name: str) -> Path:
    return (CONFIG_FILE.parent / PATHS['project_root']).resolve() / PATHS[name]


def remote_files(name: str) -> set:
    try:
        return {PurePosixPath(entry.path).name for entry in volume.listdir(str(remote_path(name)))}
    except (FileNotFoundError, modal.exception.NotFoundError):
        return set()


@app.function(gpu=SETTINGS['gpu'], cpu=4, memory=16384, timeout=3 * 3600, volumes={str(VOLUME_DIR): volume})
def pitch_task(clips: List[str]) -> None:
    os.chdir(REPO_IN_IMAGE)  # the calibration code reads its own files with relative paths
    sys.path.insert(0, str(PROJECT_DIR / 'scripts' / 'pose'))
    import extract_pitch
    config = {**CONFIG, 'paths': {**PATHS, 'project_root': str(VOLUME_DIR),
                                  'calibration_repo_dir': str(REPO_IN_IMAGE),
                                  'calibration_weights_dir': str(WEIGHTS_IN_IMAGE)}}
    with tempfile.NamedTemporaryFile('w', suffix='.yaml') as config_file:
        yaml.safe_dump(config, config_file)
        config_file.flush()
        extract_pitch.main(['--config', config_file.name, '--device', 'cuda', '--clips', *clips])
    volume.commit()


def fetch_results() -> None:
    output_dir = local_path('pitch_calibration_dir')
    output_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(remote_files('pitch_calibration_dir'))
    for file_name in names:
        content = b''.join(volume.read_file(str(remote_path('pitch_calibration_dir') / file_name)))
        (output_dir / file_name).write_bytes(content)
    print(f"{len(names)} files in {output_dir}")


@app.local_entrypoint()
def extract(force: bool = False, clips: str = '') -> None:
    """``clips`` limits the run to some clips, e.g. "penalty_293,penalty_123", for a test."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from extract_pitch import clips_to_do
    from penalty_visual.config.config import Config
    selected = set(clips.split(',')) if clips else None
    todo = [clip for clip in clips_to_do(Config.from_yaml(str(CONFIG_FILE)).paths) if not selected or clip in selected]
    if not force:
        done = remote_files('pitch_calibration_dir')
        todo = [clip for clip in todo if f'{clip}.npz' not in done]
    tasks = [todo[i:i + CLIPS_PER_TASK] for i in range(0, len(todo), CLIPS_PER_TASK)]
    print(f"{len(todo)} clips in {len(tasks)} tasks")
    list(pitch_task.map(tasks))
    fetch_results()


@app.local_entrypoint()
def download() -> None:
    fetch_results()
