import torch
import torch.nn as nn


class DNAEncoder_Dummy(nn.Module):
    def __init__(self, seq_length, latent_dim):
        super().__init__()

        self.seq_length = seq_length
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_length * 4, seq_length * 2),
            nn.ReLU(),
            nn.Linear(seq_length * 2, seq_length * 2),
            nn.ReLU(),
            nn.Linear(seq_length * 2, latent_dim)
        )

    def forward(self, x):
        """
        x: [B, L, 4]

        returns:
            z: [B, latent_dim]
        """
        z = self.encoder(x)
        return z


class DNADecoder_Dummy(nn.Module):
    def __init__(self, seq_length, latent_dim):
        super().__init__()

        self.seq_length = seq_length
        self.latent_dim = latent_dim

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, seq_length),
            nn.ReLU(),
            nn.Linear(seq_length, 2 * seq_length),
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
    def __init__(self, latent_dim):
        super().__init__()

        self.latent_dim = latent_dim

        self.predictor = nn.Sequential(
            nn.Linear(self.latent_dim, 2 * self.latent_dim),
            nn.ReLU(),
            nn.Linear(2 * self.latent_dim, 2 * self.latent_dim),
            nn.ReLU(),
            nn.Linear(2 * self.latent_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        pred = self.predictor(z)
        return pred


class DNAFoldingAutoencoder(nn.Module):
    def __init__(self, models, seq_length, latent_dim):
        encoder, decoder, folding = models
        super().__init__()

        self.encoder = encoder
    
        self.decoder = decoder

        self.folding_model = folding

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
    
class DNAEncoder_Transformer(nn.Module):
    def __init__(
        self,
        seq_length,
        latent_dim,
        d_model=64,
        nhead=4,
        num_layers=2,
    ):
        super().__init__()

        self.seq_length = seq_length

        # [B, L, 4] -> [B, L, d_model]
        self.embedding = nn.Linear(4, d_model)

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, d_model)
        )

        self.position_embedding = nn.Parameter(
            torch.randn(1, seq_length + 1, d_model) * 0.02
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            activation="gelu",
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=layer,
            num_layers=num_layers,
        )

        self.to_latent = nn.Linear(
            d_model,
            latent_dim,
        )

    def forward(self, x):
        """
        x: [B, L, 4]
        returns: [B, latent_dim]
        """
        batch_size, seq_length, _ = x.shape

        x = self.embedding(x.float())

        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, x], dim=1)

        x = x + self.position_embedding[:, :seq_length + 1]

        x = self.transformer(x)

        # Contextualized CLS representation
        z = self.to_latent(x[:, 0])

        return z