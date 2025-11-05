from typing import Dict

import numpy as np
import torch

from penalty_vision.embeddings.har_embedding_extractor import HAREmbeddingExtractor


class MeanHAREmbeddingExtractor(HAREmbeddingExtractor):

    def __init__(self, num_frames: int = 16, stride: int = 8, batch_size: int = 8, device: str = "cuda"):
        super().__init__(num_frames=num_frames, batch_size=batch_size, device=device)
        self.stride = stride

    def extract_embeddings(self, frames: np.ndarray) -> torch.Tensor:
        n_available = len(frames)

        if n_available < self.num_frames:
            frames = self._resample_frames(frames)
            return self._process_clips_batch([frames]).cpu()

        if n_available == self.num_frames:
            return self._process_clips_batch([frames]).cpu()

        clips = []
        for start_idx in range(0, n_available - self.num_frames + 1, self.stride):
            end_idx = start_idx + self.num_frames
            clip = frames[start_idx:end_idx]
            clips.append(clip)

        all_embeddings = []

        for i in range(0, len(clips), self.batch_size):
            batch_clips = clips[i:i + self.batch_size]
            batch_embeddings = self._process_clips_batch(batch_clips)
            all_embeddings.append(batch_embeddings)

        all_embeddings = torch.cat(all_embeddings, dim=0)
        final_embedding = torch.mean(all_embeddings, dim=0, keepdim=True)

        return final_embedding.cpu()

    def process_penalty_kick(self, running_frames: np.ndarray, kicking_frames: np.ndarray) -> Dict[str, torch.Tensor]:
        running_embedding = self.extract_embeddings(running_frames)
        kicking_embedding = self.extract_embeddings(kicking_frames)

        return {
            "running_embedding": running_embedding,
            "kicking_embedding": kicking_embedding
        }
