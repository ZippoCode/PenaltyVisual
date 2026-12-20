import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from penalty_visual.config.config import Config, add_config_option
from penalty_visual.embeddings.get_har_embedding_extractor import get_har_embeddings_extractor
from penalty_visual.processing.penalty_kick_pipeline import PenaltyKickPipeline
from penalty_visual.utils.ioutils import get_device
from penalty_visual.utils import logger


def get_unprocessed_videos(annotations_path: str, output_dir: Path) -> str:
    df = pd.read_csv(annotations_path)
    original_count = len(df)
    existing_embeddings = []
    for _, row in df.iterrows():
        video_name = Path(row['video_file']).stem
        output_file = output_dir / f"{video_name}.npz"
        if output_file.exists():
            existing_embeddings.append(row['video_file'])
    df = df[~df['video_file'].isin(existing_embeddings)]
    logger.info(f"Found {len(existing_embeddings)} existing embeddings")
    logger.info(f"Processing {len(df)}/{original_count} videos")
    if len(df) == 0:
        logger.info("All videos already processed!")
        exit(0)
    temp_csv = Path(annotations_path).parent / f"temp_{Path(annotations_path).name}"
    df.to_csv(temp_csv, index=False)
    annotations_path = str(temp_csv)
    return annotations_path


def embed_saved_crops(crops_dir: Path, output_dir: Path, extractor, kick_frames: int) -> None:
    """Embed the crops written by save_kicker_crops.py: the whole run-up and its last ``kick_frames`` frames."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(crops_dir.glob('*.npz'))
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            frames, metadata = data['frames'][..., ::-1], data['metadata']  # the extractor expects BGR
        embeddings = extractor.process_penalty_kick(frames, frames[-kick_frames:])
        np.savez(output_dir / path.name, running_embeddings=embeddings['running_embedding'].numpy(),
                 kicking_embeddings=embeddings['kicking_embedding'].numpy(), metadata=metadata)
    logger.info(f"Embedded {len(paths)} clips from {crops_dir} to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    add_config_option(parser)
    parser.add_argument('--annotations', help='Default: paths.annotations_file in the config')
    parser.add_argument('--crops_dir', type=str, default=None,
                        help='Embed the crops saved here by save_kicker_crops.py instead of processing the videos')
    parser.add_argument('--output_dir', help='Default: paths.embeddings_dir in the config')
    parser.add_argument('--force', action='store_true', default=False, help='Force reprocessing of existing embeddings')

    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    output_dir = Path(args.output_dir or config.paths.embeddings_dir)
    all_annotations = str(args.annotations or config.paths.annotations_file)
    device = get_device()

    if args.crops_dir:
        embed_saved_crops(Path(args.crops_dir), output_dir, get_har_embeddings_extractor(config),
                          config.embedding.kick_frames_before)
        exit(0)

    if not args.force:
        annotations_path = get_unprocessed_videos(all_annotations, output_dir)
    else:
        annotations_path = all_annotations

    har_extractor = get_har_embeddings_extractor(config)
    with PenaltyKickPipeline(args.config, har_extractor, output_dir) as extractor:
        results = extractor.process_dataset_from_csv(annotations_path, config.paths.videos_dir)

    logger.info(f"\nProcessed: {len(results['successful'])}/{len(results['successful']) + len(results['failed'])}")
    if results['failed']:
        logger.info(f"Failed: {', '.join(results['failed'])}")
