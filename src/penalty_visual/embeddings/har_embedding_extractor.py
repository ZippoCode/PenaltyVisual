from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from abc import ABC, abstractmethod
from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights


class HAREmbeddingExtractor(ABC):

    def __init__(self, num_frames: int = 16, batch_size: int = 8, device: str = "cuda"):
        self.device = self._resolve_device(device)
        self.weights = MViT_V2_S_Weights.KINETICS400_V1
        self.num_frames = num_frames
        self.batch_size = batch_size

        model = mvit_v2_s(weights=self.weights)
        model.head = nn.Identity()
        self.model = model.to(self.device)
        self.model.eval()
        self.transform = self.weights.transforms()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        # MPS is not used: MViTv2 needs max_pool3d, which MPS does not implement
        # (with the CPU fallback it is no faster than plain CPU).
        if device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _resample_frames(self, frames: np.ndarray) -> np.ndarray:
        n_available = len(frames)
        if n_available < self.num_frames:
            indices = np.linspace(0, n_available - 1, self.num_frames, dtype=int)
            return frames[indices]
        return frames

    def _prepare_clip_tensor(self, frames: np.ndarray) -> torch.Tensor:
        """Convert BGR uint8 frames (T, H, W, C), as read by OpenCV, into the backbone input tensor."""
        rgb_frames = np.ascontiguousarray(frames[..., ::-1])
        video_tensor = torch.from_numpy(rgb_frames).permute(0, 3, 1, 2).unsqueeze(0)
        video_tensor = video_tensor.float() / 255.0
        video_tensor = self.transform(video_tensor)
        return video_tensor

    def model_view(self, frames: np.ndarray) -> np.ndarray:
        """Return the frames exactly as the backbone sees them, as BGR uint8 (T, H, W, C) for saving."""
        tensor = self._prepare_clip_tensor(frames)[0]  # (C, T, H, W), normalised RGB
        mean = torch.tensor(self.transform.mean).view(-1, 1, 1, 1)
        std = torch.tensor(self.transform.std).view(-1, 1, 1, 1)
        rgb = (tensor * std + mean).clamp(0, 1).permute(1, 2, 3, 0).numpy()
        return np.ascontiguousarray((rgb * 255).round().astype(np.uint8)[..., ::-1])

    def _process_clips_batch(self, clips: List[np.ndarray]) -> torch.Tensor:
        batch_tensors = []

        for clip in clips:
            tensor = self._prepare_clip_tensor(clip)
            batch_tensors.append(tensor)

        batch_tensor = torch.cat(batch_tensors, dim=0).to(self.device)

        with torch.no_grad():
            features = self.model(batch_tensor)

        return features

    @abstractmethod
    def extract_embeddings(self, frames: np.ndarray) -> torch.Tensor:
        pass

    @abstractmethod
    def process_penalty_kick(self, running_frames: np.ndarray, kicking_frames: np.ndarray) -> Dict[str, torch.Tensor]:
        pass
