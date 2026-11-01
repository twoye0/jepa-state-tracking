import torch
import torch.nn as nn
import torch.nn.functional as F

from exp03_recurrent_tracking import (
    generate_data,
    TargetEncoder,
    RecurrentJEPA,
    train_model,
    SEQ_LEN,
    HIDDEN_DIM,
)

torch.set_num_threads(1)


def fit_linear_probe(z_train, y_train):
    """Fit a linear probe using least squares."""
    ones = torch.ones(
        z_train.shape[0], 1,
        dtype=z_train.dtype,
        device=z_train.device,
    )

    design = torch.cat([z_train, ones], dim=1)

    # Minimum-norm least-squares solution.
    solution = torch.linalg.lstsq(
        design, y_train
    ).solution

    return solution


def evaluate_probe(z_test, y_test, solution):
    ones = torch.ones(
        z_test.shape[0], 1,
        dtype=z_test.dtype,
        device=z_test.device,
    )

    design = torch.cat([z_test, ones], dim=1)
    prediction = design @ solution

    return F.mse_loss(prediction, y_test).item()


def run_experiment(seed):
    torch.manual_seed(seed)

    train_positions, train_velocity = generate_data(4096)
    test_positions, test_velocity = generate_data(2048)

    target_encoder = TargetEncoder()

    for p in target_encoder.parameters():
        p.requires_grad_(False)

    model = RecurrentJEPA()

    model = train_model(
        model,
        target_encoder,
        train_positions,
    )

    model.eval()

    with torch.no_grad():
        _, hidden_train = model(
            train_positions[:, :-1]
        )
        _, hidden_test = model(
            test_positions[:, :-1]
        )

    results = []

    for t in range(SEQ_LEN):
        z_train = hidden_train[:, t].detach()
        z_test = hidden_test[:, t].detach()

        solution = fit_linear_probe(
            z_train, train_velocity
        )

        mse = evaluate_probe(
            z_test, test_velocity, solution
        )

        results.append(mse)

    return results


if __name__ == "__main__":
    seeds = [42, 123, 456]

    all_results = []

    for seed in seeds:
        results = run_experiment(seed)
        all_results.append(results)

        print(f"\nSEED = {seed}")

        for t, mse in enumerate(results):
            print(
                f"t={t:2d} | Velocity Probe MSE: {mse:.6f}"
            )

    result_tensor = torch.tensor(all_results)

    print("\n" + "=" * 55)
    print("AVERAGE ACROSS SEEDS")
    print("=" * 55)

    for t in range(SEQ_LEN):
        mean = result_tensor[:, t].mean().item()
        std = result_tensor[:, t].std(
            unbiased=False
        ).item()

        theoretical = 1.0 if t == 0 else 0.0

        print(
            f"t={t:2d} | "
            f"MSE={mean:.6f} ± {std:.6f} | "
            f"Theoretical={theoretical:.1f}"
        )
        