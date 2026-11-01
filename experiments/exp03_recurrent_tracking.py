import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


torch.set_num_threads(1)

SEQ_LEN = 10
LATENT_DIM = 16
HIDDEN_DIM = 64
TRAIN_STEPS = 1500


# --------------------------------------------------
# 1. Data
# --------------------------------------------------

def generate_data(n, seq_len=SEQ_LEN):
    p0 = torch.randn(n, 1)
    v = torch.randn(n, 1)

    t = torch.arange(seq_len + 1).float()

    positions = p0.unsqueeze(1) + (
        t.view(1, -1, 1) * v.unsqueeze(1)
    )

    return positions, v


# --------------------------------------------------
# 2. Models
# --------------------------------------------------

class TargetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, LATENT_DIM),
        )

    def forward(self, x):
        return self.net(x)


class ObservationJEPA(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(1, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
        )

        self.predictor = nn.Linear(
            HIDDEN_DIM, LATENT_DIM
        )

    def forward(self, observations):
        h = self.encoder(observations)
        return self.predictor(h), h


class RecurrentJEPA(nn.Module):
    def __init__(self):
        super().__init__()

        self.gru = nn.GRU(
            input_size=1,
            hidden_size=HIDDEN_DIM,
            batch_first=True,
        )

        self.predictor = nn.Linear(
            HIDDEN_DIM, LATENT_DIM
        )

    def forward(self, observations):
        h, _ = self.gru(observations)
        return self.predictor(h), h


# --------------------------------------------------
# 3. Training
# --------------------------------------------------

def train_model(model, target_encoder, train_positions):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    observations = train_positions[:, :-1]
    next_positions = train_positions[:, 1:]

    with torch.no_grad():
        targets = target_encoder(next_positions)

    for step in range(TRAIN_STEPS):
        predictions, _ = model(observations)

        loss = F.mse_loss(predictions, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model


# --------------------------------------------------
# 4. Linear Probe
# --------------------------------------------------

def evaluate_velocity_probe(
    model,
    train_positions,
    test_positions,
    train_velocity,
    test_velocity,
):
    model.eval()

    with torch.no_grad():
        _, train_hidden = model(
            train_positions[:, :-1]
        )
        _, test_hidden = model(
            test_positions[:, :-1]
        )

    # Probe at final observed time.
    z_train = train_hidden[:, -1].detach()
    z_test = test_hidden[:, -1].detach()

    probe = nn.Linear(HIDDEN_DIM, 1)

    optimizer = torch.optim.Adam(
        probe.parameters(),
        lr=1e-2,
    )

    for step in range(2000):
        prediction = probe(z_train)
        loss = F.mse_loss(
            prediction, train_velocity
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    probe.eval()

    with torch.no_grad():
        prediction = probe(z_test)

        mse = F.mse_loss(
            prediction, test_velocity
        ).item()

    return mse


# --------------------------------------------------
# 5. Evaluation
# --------------------------------------------------

def evaluate_latent(
    model,
    target_encoder,
    test_positions,
):
    model.eval()

    with torch.no_grad():
        predictions, _ = model(
            test_positions[:, :-1]
        )

        targets = target_encoder(
            test_positions[:, 1:]
        )

        # Evaluate final prediction.
        mse = F.mse_loss(
            predictions[:, -1],
            targets[:, -1],
        ).item()

    return mse


# --------------------------------------------------
# 6. Main
# --------------------------------------------------

if __name__ == "__main__":
    seeds = [42, 123, 456]

    for seed in seeds:
        torch.manual_seed(seed)

        train_positions, train_velocity = (
            generate_data(4096)
        )

        test_positions, test_velocity = (
            generate_data(2048)
        )

        target_encoder = TargetEncoder()

        for p in target_encoder.parameters():
            p.requires_grad_(False)

        print(f"\n{'=' * 55}")
        print(f"SEED = {seed}")
        print(f"{'=' * 55}")

        for name, model in [
            ("observation", ObservationJEPA()),
            ("recurrent", RecurrentJEPA()),
        ]:
            model = train_model(
                model,
                target_encoder,
                train_positions,
            )

            latent_mse = evaluate_latent(
                model,
                target_encoder,
                test_positions,
            )

            velocity_mse = evaluate_velocity_probe(
                model,
                train_positions,
                test_positions,
                train_velocity,
                test_velocity,
            )

            print(f"\n[{name}]")
            print(f"Final Latent MSE  : {latent_mse:.6f}")
            print(f"Velocity Probe MSE: {velocity_mse:.6f}")