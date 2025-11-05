import argparse
import pandas as pd
from pathlib import Path

from penalty_vision.embeddings.get_har_embedding_extractor import get_har_embeddings_extractor
from penalty_vision.processing.penalty_kick_pipeline import PenaltyKickPipeline
from penalty_vision.utils import Config
from penalty_vision.utils.ioutils import get_device
from penalty_vision.utils import logger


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
    temp_csv = Path(args.annotations).parent / f"temp_{Path(args.annotations).name}"
    df.to_csv(temp_csv, index=False)
    annotations_path = str(temp_csv)
    return annotations_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--annotations', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=False, default='embeddings')
    parser.add_argument('--force', action='store_true', default=False, help='Force reprocessing of existing embeddings')

    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    output_dir = Path(args.output_dir)
    device = get_device()

    if not args.force:
        annotations_path = get_unprocessed_videos(args.annotations, output_dir)
    else:
        annotations_path = args.annotations

    har_extractor = get_har_embeddings_extractor(config.embedding)
    with PenaltyKickPipeline(args.config, har_extractor, output_dir) as extractor:
        results = extractor.process_dataset_from_csv(annotations_path, config.paths.video_dir)

    logger.info(f"\nProcessed: {len(results['successful'])}/{len(results['successful']) + len(results['failed'])}")
    if results['failed']:
        logger.info(f"Failed: {', '.join(results['failed'])}")
