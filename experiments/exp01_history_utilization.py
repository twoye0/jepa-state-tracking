import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


torch.set_num_threads(1)


# --------------------------------------------------
# 1. Data
# --------------------------------------------------

def generate_data(n):
    p0 = torch.randn(n, 1)
    v = torch.randn(n, 1)

    p1 = p0 + v
    p2 = p1 + v

    return p0, p1, p2, v


# --------------------------------------------------
# 2. Models
# --------------------------------------------------

class Encoder(nn.Module):
    def __init__(self, input_dim, latent_dim=16):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )

    def forward(self, z):
        return self.net(z)


class PositionDecoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()

        self.net = nn.Linear(latent_dim, 1)

    def forward(self, z):
        return self.net(z)


# --------------------------------------------------
# 3. Training
# --------------------------------------------------

def train_model(mode, seed=42):
    torch.manual_seed(seed)

    p0_train, p1_train, p2_train, _ = generate_data(4096)
    p0_test, p1_test, p2_test, _ = generate_data(2048)

    input_dim = 1 if mode == "observation" else 2

    context_encoder = Encoder(input_dim)
    predictor = Predictor()
    target_encoder = Encoder(1)

    for p in target_encoder.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(
        list(context_encoder.parameters())
        + list(predictor.parameters()),
        lr=1e-3,
    )

    if mode == "observation":
        x_train = p1_train
        x_test = p1_test
    else:
        x_train = torch.cat([p0_train, p1_train], dim=1)
        x_test = torch.cat([p0_test, p1_test], dim=1)

    # Train JEPA
    for step in range(1500):
        z_context = context_encoder(x_train)

        with torch.no_grad():
            z_target = target_encoder(p2_train)

        z_prediction = predictor(z_context)

        loss = F.mse_loss(z_prediction, z_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Evaluate latent prediction
    context_encoder.eval()
    predictor.eval()
    target_encoder.eval()

    with torch.no_grad():
        z_prediction_train = predictor(
            context_encoder(x_train)
        )

        z_prediction_test = predictor(
            context_encoder(x_test)
        )

        z_target_test = target_encoder(p2_test)

        latent_mse = F.mse_loss(
            z_prediction_test,
            z_target_test,
        ).item()

        mean_target = target_encoder(
            p2_train
        ).mean(dim=0, keepdim=True)

        baseline_mse = F.mse_loss(
            mean_target.expand_as(z_target_test),
            z_target_test,
        ).item()

    # --------------------------------------------------
    # 4. Decode predicted latent to future position
    # --------------------------------------------------

    decoder = PositionDecoder()

    decoder_optimizer = torch.optim.Adam(
        decoder.parameters(),
        lr=1e-3,
    )

    # Train decoder on target embeddings, not predicted
    # embeddings, to avoid learning a separate shortcut.
    with torch.no_grad():
        z_target_train = target_encoder(p2_train)

    for step in range(1500):
        decoded_position = decoder(z_target_train)

        decoder_loss = F.mse_loss(
            decoded_position,
            p2_train,
        )

        decoder_optimizer.zero_grad()
        decoder_loss.backward()
        decoder_optimizer.step()

    decoder.eval()

    with torch.no_grad():
        predicted_position = decoder(
            z_prediction_test
        )

        position_mse = F.mse_loss(
            predicted_position,
            p2_test,
        ).item()

    return latent_mse, baseline_mse, position_mse


# --------------------------------------------------
# 5. Main
# --------------------------------------------------

if __name__ == "__main__":
    seeds = [42, 123, 456]

    for seed in seeds:
        print(f"\n{'=' * 55}")
        print(f"SEED = {seed}")
        print(f"{'=' * 55}")

        for mode in ["observation", "history"]:
            latent_mse, baseline_mse, position_mse = (
                train_model(mode, seed)
            )

            print(f"\n[{mode}]")
            print(f"Latent MSE        : {latent_mse:.6f}")
            print(f"Mean Baseline MSE : {baseline_mse:.6f}")
            print(f"Future Position MSE: {position_mse:.6f}")