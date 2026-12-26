import torch
import torch.nn as nn


class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation

    y = gamma(theta) * x + beta(theta)
    """

    def __init__(
        self,
        embedding_dim,
        num_features,
    ):
        super().__init__()

        self.gamma = nn.Linear(
            embedding_dim,
            num_features,
        )

        self.beta = nn.Linear(
            embedding_dim,
            num_features,
        )

    def forward(self, x, theta_embedding):
        """
        x : (B,C,H,W)

        theta_embedding : (B,D)
        """

        gamma = self.gamma(theta_embedding)

        beta = self.beta(theta_embedding)

        gamma = gamma.unsqueeze(-1).unsqueeze(-1)

        beta = beta.unsqueeze(-1).unsqueeze(-1)

        return gamma * x + beta