from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict


@dataclass
class PathConfig:
    """Files and folders of the project, all read from the ``paths`` section of the config file.

    There are no default values on purpose: the config file is the only place where a path is written.
    """
    project_root: Path
    annotations_file: Path
    kick_frames_file: Path
    clip_groups_file: Path
    videos_dir: Path
    kicker_crops_dir: Path
    embeddings_dir: Path
    keypoints_dir: Path
    wholebody_keypoints_dir: Path
    keeper_boxes_dir: Path
    keeper_keypoints_dir: Path
    pitch_calibration_dir: Path
    calibration_repo_dir: Path
    calibration_weights_dir: Path
    model_inputs_dir: Path
    long_videos_dir: Path
    new_clips_dir: Path
    raw_videos_dir: Path
    youtube_urls_file: Path
    yolo_dataset_dir: Path
    checkpoints_dir: Path
    control_crops_dir: Path
    control_crops_wide_dir: Path
    finetune_dir: Path
    prediction_videos_dir: Path
    schematic_dir: Path
    mvit_inputs_dir: Path
    keypoints_probe_dir: Path
    wholebody_probe_dir: Path
    clip_check_dir: Path
    error_analysis_dir: Path

    @classmethod
    def from_dict(cls, data: Dict[str, Any], config_file: Path) -> 'PathConfig':
        """``project_root`` is relative to the config file, every other path to ``project_root``."""
        names = [field.name for field in fields(cls)]
        missing = [name for name in names if not data.get(name)]
        unknown = [name for name in data if name not in names]
        if missing or unknown:
            problems = [f"missing: {', '.join(missing)}"] * bool(missing) + [f"unknown: {', '.join(unknown)}"] * bool(unknown)
            raise ValueError(f"Wrong 'paths' in {config_file} ({'; '.join(problems)}). See configs/config.example")
        root = (config_file.resolve().parent / Path(data['project_root']).expanduser()).resolve()
        return cls(root, *[root / Path(data[name]).expanduser() for name in names[1:]])
