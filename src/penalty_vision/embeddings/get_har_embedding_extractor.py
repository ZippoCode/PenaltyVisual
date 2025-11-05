from penalty_vision.config.config import Config
from penalty_vision.embeddings.mean_har_embedding import MeanHAREmbeddingExtractor
from penalty_vision.embeddings.total_har_embeddings import AllHAREmbeddingExtractor
from penalty_vision.utils.logger import logger


def get_har_embeddings_extractor(config: Config):
    logger.info(f"Using HAR Embedding Extractor: {config.embedding.extractor_type}")
    if config.embedding.extractor_type == "mean":
        return MeanHAREmbeddingExtractor(
            num_frames=config.embedding.num_frames,
            batch_size=config.embedding.batch_size,
            device=config.device,
            stride=config.embedding.stride
        )
    if config.embedding.extractor_type == "total":
        return AllHAREmbeddingExtractor(
            num_frames=config.embedding.num_frames,
            kicking_clips=config.embedding.kicking_clips,
            running_clips=config.embedding.running_clips,
            batch_size=config.embedding.batch_size,
            device=config.device
        )
    else:
        raise ValueError(f"Unknown extractor type: {config.extractor_type}")
