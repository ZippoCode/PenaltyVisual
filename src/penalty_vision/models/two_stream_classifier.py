import torch
import torch.nn as nn


class PenaltyKickClassifier(nn.Module):

    def __init__(
            self,
            embedding_size=768,
            running_num_clips=2,
            kicking_num_clips=1,
            hidden_size=128,
            num_classes=3,
            dropout=0.3,
            metadata_size=4,
            metadata_dense=6
    ):
        super(PenaltyKickClassifier, self).__init__()

        self.running_branch = nn.Sequential(
            nn.Linear(embedding_size * running_num_clips, hidden_size),
            nn.LayerNorm(hidden_size)
        )
        self.kicking_branch = nn.Sequential(
            nn.Linear(embedding_size * kicking_num_clips, hidden_size),
            nn.LayerNorm(hidden_size)
        )
        self.metadata_dense = nn.Linear(metadata_size, metadata_dense)

        combined_size = hidden_size + hidden_size + metadata_dense

        self.classifier = nn.Sequential(
            nn.Linear(combined_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.LayerNorm(hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, num_classes)
        )

    def forward(self, running_embeddings, kicking_embeddings, metadata):
        batch_size = running_embeddings.shape[0]

        running_embeddings = running_embeddings.view(batch_size, -1)
        kicking_embeddings = kicking_embeddings.view(batch_size, -1)

        running_features = self.running_branch(running_embeddings)
        kicking_features = self.kicking_branch(kicking_embeddings)
        metadata_features = self.metadata_dense(metadata)

        combined = torch.cat([
            running_features,
            kicking_features,
            metadata_features
        ], dim=1)

        output = self.classifier(combined)

        return output
