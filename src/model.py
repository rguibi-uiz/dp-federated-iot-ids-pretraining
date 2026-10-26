import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """
    Encoder network f_theta(x)
    Maps input traffic features into latent representation z
    """

    def __init__(self, input_dim, hidden_dim=128, latent_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, x):
        z = self.net(x)
        return z


class ProjectionHead(nn.Module):
    """
    Projection head h_psi(z)
    Used only during contrastive training
    """

    def __init__(self, latent_dim=64, proj_dim=32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, proj_dim)
        )

    def forward(self, z):
        v = self.net(z)
        v = F.normalize(v, dim=1)
        return v


class Classifier(nn.Module):
    """
    Classification head g_phi(z)
    Used for intrusion detection prediction
    """

    def __init__(self, latent_dim=64, num_classes=2):
        super().__init__()

        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, z):
        logits = self.fc(z)
        return logits


class FedCSSLModel(nn.Module):
    """
    Complete architecture used in Fed-CSSL-DP

    Components:
    - Encoder
    - Projection head (contrastive training)
    - Classifier (supervised training)
    """

    def __init__(self, input_dim, hidden_dim=128, latent_dim=64, proj_dim=32, num_classes=2):
        super().__init__()

        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.projection = ProjectionHead(latent_dim, proj_dim)
        self.classifier = Classifier(latent_dim, num_classes)

    def forward_encoder(self, x):
        return self.encoder(x)

    def forward_projection(self, z):
        return self.projection(z)

    def forward_classifier(self, z):
        return self.classifier(z)

    def forward(self, x):
        """
        Standard forward pass for classification
        """
        z = self.encoder(x)
        logits = self.classifier(z)
        return logits