from typing import Dict
from venv import logger

import numpy as np
import torch

from penalty_vision.embeddings.har_embedding_extractor import HAREmbeddingExtractor
from penalty_vision.utils.logger import logger

class AllHAREmbeddingExtractor(HAREmbeddingExtractor):

    def __init__(self, num_frames: int = 16, kicking_clips: int = 1, running_clips: int = 1, batch_size: int = 8, device: str = "cuda"):
        super().__init__(num_frames=num_frames, batch_size=batch_size, device=device)
        self.kicking_clips = kicking_clips
        self.running_clips = running_clips

    def extract_embeddings(self, frames: np.ndarray, num_clips: int) -> torch.Tensor:
        n_available = len(frames)

        if n_available < self.num_frames:
            indices = np.linspace(0, n_available - 1, self.num_frames, dtype=int)
            frames = frames[indices]
            n_available = self.num_frames

        clip_indices = np.linspace(0, n_available - self.num_frames, num_clips, dtype=int)

        clips = []
        for start_idx in clip_indices:
            end_idx = start_idx + self.num_frames
            clip = frames[start_idx:end_idx]
            clips.append(clip)

        all_embeddings = []
        for i in range(0, len(clips), self.batch_size):
            batch_clips = clips[i:i + self.batch_size]
            batch_tensors = []

            for clip in batch_clips:
                video_tensor = torch.from_numpy(clip).permute(0, 3, 1, 2).unsqueeze(0)
                video_tensor = video_tensor.float() / 255.0
                video_tensor = self.transform(video_tensor)
                batch_tensors.append(video_tensor)

            batch_tensor = torch.cat(batch_tensors, dim=0).to(self.device)

            with torch.no_grad():
                features = self.model(batch_tensor)

            all_embeddings.append(features.cpu())

        all_embeddings = torch.cat(all_embeddings, dim=0)
        return all_embeddings

    def process_penalty_kick(self, running_frames: np.ndarray, kicking_frames: np.ndarray) -> Dict[str, torch.Tensor]:
        running_embedding = self.extract_embeddings(running_frames, num_clips=self.running_clips)
        kicking_embedding = self.extract_embeddings(kicking_frames, num_clips=self.kicking_clips)
        logger.info(f"Running Embeddings Shape: {running_embedding.shape}")
        logger.info(f"Kicking Embeddings Shape: {kicking_embedding.shape}")

        return {
            "running_embedding": running_embedding,
            "kicking_embedding": kicking_embedding
        }
