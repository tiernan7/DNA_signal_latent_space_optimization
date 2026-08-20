import torch
import torch.nn as nn


class DNAEncoder(nn.Module):
    def __init__(self, seq_length, latent_dim):
        super().__init__()

        self.seq_length = seq_length
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_length * 4, seq_length * 2),
            nn.ReLU(),
            nn.Linear(seq_length * 2, seq_length),
            nn.ReLU(),
            nn.Linear(seq_length, latent_dim)
        )

    def forward(self, x):
        """
        x: [B, L, 4]

        returns:
            z: [B, latent_dim]
        """
        z = self.encoder(x)
        return z


class DNADecoder(nn.Module):
    def __init__(self, seq_length, latent_dim):
        super().__init__()

        self.seq_length = seq_length
        self.latent_dim = latent_dim

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 2 * seq_length),
            nn.ReLU(),
            nn.Linear(2 * seq_length, seq_length * 4)
        )

    def forward(self, z):
        """
        z: [B, latent_dim]

        returns:
            reconstruction logits: [B, L, 4]
        """
        recon = self.decoder(z)

        recon = recon.reshape(
            -1,
            self.seq_length,
            4
        )

        return recon


class FoldingModel(nn.Module):
    def __init__(self, num_tasks, latent_dim):
        super().__init__()

        self.num_tasks = num_tasks

        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_tasks),
            nn.Sigmoid()
        )

    def forward(self, z):
        pred = self.predictor(z)
        return pred


class DNAFoldingAutoencoder(nn.Module):
    def __init__(self, seq_length, latent_dim, num_tasks):
        super().__init__()

        self.encoder = DNAEncoder(
            seq_length=seq_length,
            latent_dim=latent_dim
        )

        self.decoder = DNADecoder(
            seq_length=seq_length,
            latent_dim=latent_dim
        )

        self.folding_model = FoldingModel(
            num_tasks=num_tasks,
            latent_dim=latent_dim
        )

    def forward(self, x):
        """
        x: [B, L, 4]

        returns:
            recon: [B, L, 4]
            pred:  [B, L, L]
        """
        z = self.encoder(x)

        recon = self.decoder(z)
        pred = self.folding_model(z)

        return recon, pred