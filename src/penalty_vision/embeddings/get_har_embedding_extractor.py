from penalty_vision.config.config import EmbeddingConfig
from penalty_vision.embeddings.mean_har_embedding import MeanHAREmbeddingExtractor
from penalty_vision.embeddings.total_har_embeddings import AllHAREmbeddingExtractor
from penalty_vision.utils.logger import logger


def get_har_embeddings_extractor(config: EmbeddingConfig):
    logger.info(f"Using HAR Embedding Extractor: {config.extractor_type}")
    if config.extractor_type == "mean":
        return MeanHAREmbeddingExtractor(
            num_frames=config.num_frames,
            batch_size=config.batch_size,
            device=config.device,
            stride=config.stride
        )
    if config.extractor_type == "total":
        return AllHAREmbeddingExtractor(
            num_frames=config.num_frames,
            kicking_clips=config.kicking_clips,
            running_clips=config.running_clips,
            batch_size=config.batch_size,
            device=config.device
        )
    else:
        raise ValueError(f"Unknown extractor type: {config.extractor_type}")
