import copy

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


# --------------------------------------------------
# 3. JEPA Training
# --------------------------------------------------

def train_jepa(mode, seed):
    torch.manual_seed(seed)

    p0_train, p1_train, p2_train, v_train = generate_data(4096)
    p0_test, p1_test, p2_test, v_test = generate_data(2048)

    input_dim = 1 if mode == "observation" else 2

    context_encoder = Encoder(input_dim)
    target_encoder = Encoder(1)
    predictor = Predictor()

    initial_encoder = copy.deepcopy(context_encoder)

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

    for step in range(1500):
        z_context = context_encoder(x_train)

        with torch.no_grad():
            z_target = target_encoder(p2_train)

        prediction = predictor(z_context)

        loss = F.mse_loss(prediction, z_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return (
        initial_encoder,
        context_encoder,
        x_train,
        x_test,
        v_train,
        v_test,
    )


# --------------------------------------------------
# 4. Linear Probe
# --------------------------------------------------

def evaluate_probe(
    encoder,
    x_train,
    x_test,
    v_train,
    v_test,
):
    encoder.eval()

    with torch.no_grad():
        z_train = encoder(x_train).detach()
        z_test = encoder(x_test).detach()

    probe = nn.Linear(z_train.shape[1], 1)

    optimizer = torch.optim.Adam(
        probe.parameters(),
        lr=1e-2,
    )

    for step in range(2000):
        prediction = probe(z_train)
        loss = F.mse_loss(prediction, v_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    probe.eval()

    with torch.no_grad():
        prediction = probe(z_test)

        mse = F.mse_loss(
            prediction, v_test
        ).item()

        baseline = F.mse_loss(
            v_train.mean().expand_as(v_test),
            v_test,
        ).item()

        r2 = 1 - mse / F.mse_loss(
            v_test.mean().expand_as(v_test),
            v_test,
        ).item()

    return mse, baseline, r2


# --------------------------------------------------
# 5. Main
# --------------------------------------------------

if __name__ == "__main__":
    seeds = [42, 123, 456]

    for seed in seeds:
        print(f"\n{'=' * 60}")
        print(f"SEED = {seed}")
        print(f"{'=' * 60}")

        for mode in ["observation", "history"]:
            (
                initial_encoder,
                trained_encoder,
                x_train,
                x_test,
                v_train,
                v_test,
            ) = train_jepa(mode, seed)

            initial_result = evaluate_probe(
                initial_encoder,
                x_train,
                x_test,
                v_train,
                v_test,
            )

            trained_result = evaluate_probe(
                trained_encoder,
                x_train,
                x_test,
                v_train,
                v_test,
            )

            print(f"\n[{mode}]")

            print(
                f"Initial Probe MSE : "
                f"{initial_result[0]:.6f}"
            )

            print(
                f"Trained Probe MSE : "
                f"{trained_result[0]:.6f}"
            )

            print(
                f"Mean Baseline MSE : "
                f"{trained_result[1]:.6f}"
            )

            print(
                f"Initial Probe R2  : "
                f"{initial_result[2]:.6f}"
            )

            print(
                f"Trained Probe R2  : "
                f"{trained_result[2]:.6f}"
            )