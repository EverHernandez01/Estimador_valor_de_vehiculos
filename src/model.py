"""PyTorch MLP with categorical embeddings for Fasecolda price regression."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Pre-norm residual block: x + Dropout(ReLU(Linear(LayerNorm(x))))."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, width)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.dropout(self.activation(self.linear(self.norm(inputs))))


class FasecoldaMLP(nn.Module):
    """MLP that concatenates categorical embeddings with numeric features.

    Args:
        cat_columns: Ordered categorical code columns (one embedding each).
        num_columns: Ordered numeric/ordinal/binary columns.
        cat_cardinalities: Number of categories per categorical column.
        embedding_dims: Embedding size per categorical column.
        hidden_dims: Widths of the hidden layers.
        dropout: Dropout probability after each hidden layer.
        output_bias: Initial output bias (mean of the training target in model-output space).
        residual: When True, a hidden layer with the same width as the previous
            one becomes a pre-norm residual block, which keeps deep stacks
            trainable. The first layer and width changes stay plain layers.
    """

    def __init__(
        self,
        cat_columns: Sequence[str],
        num_columns: Sequence[str],
        cat_cardinalities: dict[str, int],
        embedding_dims: dict[str, int],
        hidden_dims: Sequence[int] = (256, 128, 64),
        dropout: float = 0.2,
        output_bias: float = 0.0,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.cat_columns = list(cat_columns)
        self.num_columns = list(num_columns)
        self.hidden_dims = list(hidden_dims)
        self.dropout = dropout
        self.residual = residual

        self.embeddings = nn.ModuleDict(
            {
                column: nn.Embedding(
                    num_embeddings=cat_cardinalities[column],
                    embedding_dim=embedding_dims[column],
                )
                for column in self.cat_columns
            }
        )

        input_dim = sum(embedding_dims[column] for column in self.cat_columns) + len(
            self.num_columns
        )
        layers: list[nn.Module] = []
        previous_dim = input_dim
        for index, hidden_dim in enumerate(self.hidden_dims):
            if residual and index > 0 and hidden_dim == previous_dim:
                layers.append(ResidualBlock(hidden_dim, dropout))
                continue
            layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            previous_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.output = nn.Linear(previous_dim, 1)
        with torch.no_grad():
            self.output.bias.fill_(float(output_bias))

    def forward(
        self, cat_inputs: torch.Tensor, num_inputs: torch.Tensor
    ) -> torch.Tensor:
        """Predict price in millones de COP from categorical and numeric inputs."""
        embedded = [
            self.embeddings[column](cat_inputs[:, index])
            for index, column in enumerate(self.cat_columns)
        ]
        features = torch.cat(embedded + [num_inputs], dim=1)
        return self.output(self.mlp(features)).squeeze(1)

    def config(self) -> dict[str, object]:
        """Return the architecture metadata needed to rebuild the model."""
        return {
            "cat_columns": self.cat_columns,
            "num_columns": self.num_columns,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "residual": self.residual,
        }


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
