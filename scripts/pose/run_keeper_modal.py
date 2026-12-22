"""Run ``extract_keeper.py`` on Modal, many clips at the same time, and bring the results back.

Settings are in the ``modal`` section of the config file; the files keep the same relative paths in the
private Modal volume used for training.

    modal run scripts/pose/run_keeper_modal.py::upload      # clips and kick frames, once
    modal run scripts/pose/run_keeper_modal.py::extract --clips penalty_293,penalty_512   # test
    modal run --detach scripts/pose/run_keeper_modal.py::extract
    modal run --detach scripts/pose/run_keeper_modal.py::pose     # goalkeeper pose, after extract
    modal run scripts/pose/run_keeper_modal.py::download    # if a run was interrupted locally

The clips are TV footage: the volume must stay private.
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
SETTINGS, PATHS = CONFIG['modal'], CONFIG['paths']
PROJECT_DIR = PurePosixPath(SETTINGS['project_dir'])
VOLUME_DIR = PurePosixPath(SETTINGS['volume_dir'])
WEIGHTS_IN_IMAGE = PROJECT_DIR / 'weights' / Path(CONFIG['yolo']['gap_filler_weights']).name
CLIPS_PER_TASK = 20
CPUS = 4


def build_image() -> modal.Image:
    image = (modal.Image.debian_slim(python_version='3.12')
             .apt_install('libgl1', 'libglib2.0-0')
             .pip_install('torch==2.8.0', 'torchvision==0.23.0', index_url='https://download.pytorch.org/whl/cpu')
             .pip_install('numpy==1.26.4', 'pandas==2.3.3', 'PyYAML==6.0.3', 'pillow==13.0.0',
                          'ultralytics==8.3.204', 'transformers==5.27.1', 'rtmlib==0.0.16', 'onnxruntime==1.32.0')
             # The goal detector is stored in the image, not downloaded by every task.
             .run_commands(f'python -c "from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection as M; '
                           f"AutoProcessor.from_pretrained('{CONFIG['keeper']['goal_model']}'); "
                           f"M.from_pretrained('{CONFIG['keeper']['goal_model']}')\"")
             # The same for the pose model of --pose.
             .run_commands(f"python -c \"from rtmlib import RTMPose; RTMPose('{CONFIG['wholebody']['model']}', "
                           f"model_input_size={tuple(CONFIG['wholebody']['input_size'])}, backend='onnxruntime', "
                           f"device='cpu')\"")
             .env({'PYTHONPATH': str(PROJECT_DIR / 'src'),
                   'PENALTY_CONFIG': str(PROJECT_DIR / 'configs' / 'config.yaml')}))
    if modal.is_local():
        root = Path(__file__).resolve().parents[2]
        weights = Path(CONFIG['yolo']['gap_filler_weights'])
        weights = weights if weights.is_absolute() else CONFIG_FILE.parent / PATHS['project_root'] / weights
        image = (image.add_local_dir(root / 'src', str(PROJECT_DIR / 'src'), ignore=['**/__pycache__', '**/*.egg-info'])
                 .add_local_file(root / 'scripts' / 'pose' / 'extract_keeper.py',
                                 str(PROJECT_DIR / 'scripts' / 'pose' / 'extract_keeper.py'))
                 .add_local_file(weights.resolve(), str(WEIGHTS_IN_IMAGE))
                 .add_local_file(CONFIG_FILE, str(PROJECT_DIR / 'configs' / 'config.yaml')))
    return image


app = modal.App('penalty-visual-keeper', image=build_image())
volume = modal.Volume.from_name(SETTINGS['volume_name'], create_if_missing=True)


def remote_path(name: str) -> PurePosixPath:
    path = PurePosixPath(PATHS[name])
    if path.is_absolute():
        raise SystemExit(f"paths.{name} must be relative to project_root to be used on Modal")
    return path


def local_path(name: str) -> Path:
    root = (CONFIG_FILE.parent / PATHS['project_root']).resolve()
    return root / PATHS[name]


def remote_files(name: str) -> set:
    try:
        return {PurePosixPath(entry.path).name for entry in volume.listdir(str(remote_path(name)))}
    except (FileNotFoundError, modal.exception.NotFoundError):
        return set()


@app.function(cpu=CPUS, memory=8192, timeout=3 * 3600, volumes={str(VOLUME_DIR): volume})
def keeper_task(clips: List[str], pose: bool = False) -> None:
    import torch
    torch.set_num_threads(CPUS)
    sys.path.insert(0, str(PROJECT_DIR / 'scripts' / 'pose'))
    import extract_keeper
    config = {**CONFIG, 'paths': {**PATHS, 'project_root': str(VOLUME_DIR)},
              'yolo': {**CONFIG['yolo'], 'gap_filler_weights': str(WEIGHTS_IN_IMAGE)}}
    with tempfile.NamedTemporaryFile('w', suffix='.yaml') as config_file:
        yaml.safe_dump(config, config_file)
        config_file.flush()
        extract_keeper.main(['--config', config_file.name, '--clips', *clips, *(['--pose'] if pose else [])])
    volume.commit()


@app.local_entrypoint()
def upload() -> None:
    """The clips, the kick frames and the crops missing on the volume."""
    clips = sorted(local_path('videos_dir').glob('*.mp4'))
    crops_there = remote_files('kicker_crops_dir')
    crops = [path for path in sorted(local_path('kicker_crops_dir').glob('*.npz')) if path.name not in crops_there]
    with volume.batch_upload(force=True) as batch:
        batch.put_file(local_path('kick_frames_file'), str(remote_path('kick_frames_file')))
        for clip in clips:
            batch.put_file(clip, str(remote_path('videos_dir') / clip.name))
        for crop in crops:
            batch.put_file(crop, str(remote_path('kicker_crops_dir') / crop.name))
    print(f"Uploaded {len(clips)} clips, the kick frames and {len(crops)} missing crops")


def fetch_results(name: str = 'keeper_boxes_dir') -> None:
    output_dir = local_path(name)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(remote_files(name))
    for file_name in names:
        content = b''.join(volume.read_file(str(remote_path(name) / file_name)))
        (output_dir / file_name).write_bytes(content)
    print(f"{len(names)} files in {output_dir}")


@app.local_entrypoint()
def extract(force: bool = False, clips: str = '') -> None:
    """``clips`` limits the run to some clips, e.g. "penalty_293,penalty_512", for a test."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from extract_keeper import clips_to_do
    from penalty_visual.config.config import Config
    selected = set(clips.split(',')) if clips else None
    clips = [clip for clip in clips_to_do(Config.from_yaml(str(CONFIG_FILE)).paths) if not selected or clip in selected]
    if not force:
        done = remote_files('keeper_boxes_dir')
        clips = [clip for clip in clips if f'{clip}.npz' not in done]
    tasks = [clips[i:i + CLIPS_PER_TASK] for i in range(0, len(clips), CLIPS_PER_TASK)]
    print(f"{len(clips)} clips in {len(tasks)} tasks")
    list(keeper_task.map(tasks))
    fetch_results()


@app.local_entrypoint()
def pose(force: bool = False, clips: str = '') -> None:
    """Pose of the goalkeeper, after ``extract``: it reads the boxes saved on the volume."""
    selected = set(clips.split(',')) if clips else None
    boxes = sorted(name[:-4] for name in remote_files('keeper_boxes_dir'))
    todo = [clip for clip in boxes if not selected or clip in selected]
    if not force:
        done = remote_files('keeper_keypoints_dir')
        todo = [clip for clip in todo if f'{clip}.npz' not in done]
    tasks = [todo[i:i + CLIPS_PER_TASK * 3] for i in range(0, len(todo), CLIPS_PER_TASK * 3)]
    print(f"{len(todo)} clips in {len(tasks)} tasks")
    list(keeper_task.starmap([(task, True) for task in tasks]))
    fetch_results('keeper_keypoints_dir')


@app.local_entrypoint()
def download() -> None:
    fetch_results()
    fetch_results('keeper_keypoints_dir')
