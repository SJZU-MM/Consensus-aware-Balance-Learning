import torch
from torch import nn
from torch.nn import functional as F

VISUAL_DIM = 512
AUDIO_DIM = 768
HIDDEN_DIM = 512
LATENT_DIM = 256


class Gaussian(nn.Module):
    def __init__(self):
        super().__init__()
        self.variance_layer = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        nn.init.constant_(self.variance_layer.bias, 1.0)
        self.mu_layer = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        self.gaussian_feature_layer = nn.Sequential(nn.Linear(LATENT_DIM, HIDDEN_DIM), nn.ReLU())

    def forward(self, features):
        mean = F.relu(self.mu_layer(features))
        variance = F.relu(self.variance_layer(features)) + 1e-3
        # Equation (5) uses variance as the multiplier.
        noise = torch.randn_like(variance)
        sample = self.gaussian_feature_layer(mean + variance * noise)
        return variance, mean, sample


def encode(frames, projection, lstm):
    sequence, (hidden, _) = lstm(projection(frames).transpose(1, 0))
    return hidden[0] + sequence.transpose(1, 0).mean(dim=1)


def similarity(features):
    unit = F.normalize(features, dim=-1)
    return unit @ unit.T


class AVFusion(nn.Module):

    def __init__(self):
        super().__init__()
        self.video_embedding_layer = nn.Sequential(nn.Linear(VISUAL_DIM, HIDDEN_DIM), nn.ReLU())
        self.video_lstm = nn.LSTM(HIDDEN_DIM, HIDDEN_DIM)
        self.video_Gaussian = Gaussian()
        self.audio_embedding_layer = nn.Sequential(nn.Linear(AUDIO_DIM, HIDDEN_DIM), nn.ReLU())
        self.audio_lstm = nn.LSTM(HIDDEN_DIM, HIDDEN_DIM)
        self.audio_Gaussian = Gaussian()
        self.class_linear = nn.Sequential(nn.Linear(HIDDEN_DIM, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, video, audio=None):
        v = encode(video, self.video_embedding_layer, self.video_lstm)
        logits = self.class_linear(v)
        if audio is None:
            return logits

        a = encode(audio, self.audio_embedding_layer, self.audio_lstm)
        # Each modality samples its own standard Gaussian noise.
        v_var, v_mu, v_sample = self.video_Gaussian(v)
        a_var, a_mu, a_sample = self.audio_Gaussian(a)

        # Distribution alignment as printed in Eq. (4).
        ratio = v_var / a_var
        delta = (v_mu - a_mu).square() / v_var
        kl = 0.5 * (ratio - ratio.log() + delta - 1).sum(dim=1).mean()
        sim = F.mse_loss(similarity(v + v_sample), similarity(a + a_sample))
        return logits, kl, sim


class BalancedLoss(nn.Module):

    def __init__(self, counts):
        super().__init__()
        if len(counts) != 3 or (counts <= 0).any():
            raise ValueError("Expected all three classes in the training split")
        inverse = counts.float().pow(-0.25)
        self.register_buffer("margins", 0.5 * inverse / inverse.max())

    def forward(self, output, labels):
        logits, kl, sim = output
        probabilities = logits.softmax(dim=1)
        target = 30.0 * (probabilities - self.margins)
        scores = torch.where(F.one_hot(labels, 3).bool(), target, probabilities)
        balance = F.cross_entropy(scores, labels)
        total = balance + 0.01 * kl + 0.9 * sim
        return total, balance, kl, sim
