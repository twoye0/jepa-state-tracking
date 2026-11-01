import copy

import torch
import torch.nn.functional as F

from exp03_recurrent_tracking import (
    generate_data,
    TargetEncoder,
    RecurrentJEPA,
    train_model,
    SEQ_LEN,
)

torch.set_num_threads(1)


# --------------------------------------------------
# 1. Linear Probe
# --------------------------------------------------

def fit_linear_probe(z_train, y_train):
    ones = torch.ones(
        z_train.shape[0], 1,
        dtype=z_train.dtype,
        device=z_train.device,
    )

    design = torch.cat([z_train, ones], dim=1)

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


# --------------------------------------------------
# 2. Evaluate All Timesteps
# --------------------------------------------------

def evaluate_velocity(
    model,
    train_positions,
    test_positions,
    train_velocity,
    test_velocity,
):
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
            z_train,
            train_velocity,
        )

        mse = evaluate_probe(
            z_test,
            test_velocity,
            solution,
        )

        results.append(mse)

    return results


# --------------------------------------------------
# 3. Experiment
# --------------------------------------------------

def run_experiment(seed):
    torch.manual_seed(seed)

    train_positions, train_velocity = generate_data(4096)
    test_positions, test_velocity = generate_data(2048)

    target_encoder = TargetEncoder()

    for p in target_encoder.parameters():
        p.requires_grad_(False)

    # Both models start from identical weights.
    initial_model = RecurrentJEPA()

    untrained_model = copy.deepcopy(initial_model)
    trained_model = copy.deepcopy(initial_model)

    # JEPA training only.
    trained_model = train_model(
        trained_model,
        target_encoder,
        train_positions,
    )

    untrained_results = evaluate_velocity(
        untrained_model,
        train_positions,
        test_positions,
        train_velocity,
        test_velocity,
    )

    trained_results = evaluate_velocity(
        trained_model,
        train_positions,
        test_positions,
        train_velocity,
        test_velocity,
    )

    return untrained_results, trained_results


# --------------------------------------------------
# 4. Main
# --------------------------------------------------

if __name__ == "__main__":
    seeds = [42, 123, 456]

    all_untrained = []
    all_trained = []

    for seed in seeds:
        untrained, trained = run_experiment(seed)

        all_untrained.append(untrained)
        all_trained.append(trained)

        print(f"\n{'=' * 65}")
        print(f"SEED = {seed}")
        print(f"{'=' * 65}")

        print(
            f"{'Time':<8}"
            f"{'Untrained':<15}"
            f"{'Trained':<15}"
            f"{'Delta':<15}"
        )

        for t in range(SEQ_LEN):
            delta = trained[t] - untrained[t]

            print(
                f"{t:<8}"
                f"{untrained[t]:<15.6f}"
                f"{trained[t]:<15.6f}"
                f"{delta:<15.6f}"
            )

    untrained_tensor = torch.tensor(all_untrained)
    trained_tensor = torch.tensor(all_trained)

    print("\n" + "=" * 65)
    print("AVERAGE ACROSS SEEDS")
    print("=" * 65)

    print(
        f"{'Time':<8}"
        f"{'Untrained':<15}"
        f"{'Trained':<15}"
        f"{'Delta':<15}"
    )

    for t in range(SEQ_LEN):
        untrained_mean = untrained_tensor[:, t].mean().item()
        trained_mean = trained_tensor[:, t].mean().item()

        delta = trained_mean - untrained_mean

        print(
            f"{t:<8}"
            f"{untrained_mean:<15.6f}"
            f"{trained_mean:<15.6f}"
            f"{delta:<15.6f}"
        )