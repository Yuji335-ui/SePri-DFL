"""Compare MNIST aggregation weights under the historical threshold-evasion attack."""

from copy import copy
from importlib import import_module

import numpy as np
from tensorflow import keras

import Server
from confidence_ablation import (
    METHODS,
    aggregate,
    format_accuracy,
    make_model,
    select_ppil_samples,
    split_clients,
)
from tool import show_accuracy


# The R2 matrix's nominal 30% setting gives three of the 12 clients.
ATTACK_CLIENT_COUNT = 3
ATTACK_SEED = 42
TARGET_ACCURACY = 0.51
REDUCE_RATIO = 0.8


def evaluate_submissions(predictions, public_labels, attack_reference, compromised, stage):
    attack = import_module("legacy_threshold_evasion").adaptive_confidence_attack
    submissions = list(predictions)
    random_state = np.random.get_state()
    try:
        for client_id in compromised:
            # The legacy attack uses NumPy's global RNG.
            np.random.seed(ATTACK_SEED + stage * 100 + client_id)
            scores = submissions[client_id]
            submissions[client_id] = attack(
                scores, np.argmax(np.asarray(scores), axis=1), public_labels,
                attack_reference, target_acc=TARGET_ACCURACY, reduce_ratio=REDUCE_RATIO,
            )
    finally:
        np.random.set_state(random_state)

    accuracies = [
        show_accuracy(np.argmax(np.asarray(scores), axis=1), public_labels)
        for scores in submissions
    ]
    return submissions, accuracies


def run_split(train_images, train_labels, test_images, test_labels, non_iid):
    reference = import_module("mnist_experiment_config")
    split_name = "Non-IID" if non_iid else "IID"
    steps_per_split = reference.num * (1 + len(METHODS))
    completed = steps_per_split if non_iid else 0

    def report_progress(stage, steps=1):
        nonlocal completed
        completed += steps
        total = 2 * steps_per_split
        filled = 20 * completed // total
        bar = "#" * filled + "-" * (20 - filled)
        print(f"[{bar}] {completed:3d}/{total} {split_name} {stage}", flush=True)

    public_images = train_images[31000:41000]
    public_labels = train_labels[31000:41000]
    pool_images = train_images[41000:50000]
    pool_labels = train_labels[41000:50000]
    clients = []
    initial_predictions = []
    predictions = []
    first_data_sizes = []
    second_data_sizes = []

    for client_id, (first, second) in enumerate(split_clients(train_labels, reference, non_iid)):
        model = make_model(reference, client_id)
        model.fit(train_images[first], train_labels[first])
        initial_predictions.append(model.predict(public_images)[0])
        selected = select_ppil_samples(train_labels[first], pool_labels, reference.pri)
        extra_images = pool_images[selected]
        model.incremental_input(train_images[first], extra_images, pool_labels[selected])
        augmented_images = np.row_stack((train_images[first], extra_images))
        public_scores, _ = model.predict(public_images)

        predictions.append(public_scores)
        first_data_sizes.append(len(first))
        second_data_sizes.append(len(first) + len(second))
        clients.append((model, augmented_images, second))
        report_progress(f"PPIL {client_id + 1}/{reference.num}")

    # 1Test.py uses the mean of the pre-PPIL public scores in both stages.
    attack_reference = Server.serverAggregation(initial_predictions)
    compromised = sorted(np.random.default_rng(ATTACK_SEED).choice(
        reference.num, size=ATTACK_CLIENT_COUNT, replace=False
    ))
    print(f"{split_name} Byzantine clients ({len(compromised)}/{reference.num}): {compromised}")
    predictions, accuracies = evaluate_submissions(
        predictions, public_labels, attack_reference, compromised, stage=1
    )

    results = {}
    for method in METHODS:
        first_global_scores = aggregate(method, predictions, first_data_sizes, accuracies)
        if first_global_scores is None:
            results[method] = None
            report_progress(f"{method} skipped (no eligible clients in stage 1)", reference.num)
            continue

        updated_weights = []
        second_predictions = []
        for client_id, (initial_model, augmented_images, second) in enumerate(clients):
            # ori.incremental_input assigns new W and pseudoinverse arrays, so the
            # pre-aggregation model and its feature generators can be shared.
            model = copy(initial_model)
            guide = make_model(reference, client_id)
            guide.fitRes(public_images, first_global_scores)
            model.incremental_input(augmented_images, train_images[second], train_labels[second])
            model.W = (model.W + guide.W) / 2

            public_scores, _ = model.predict(public_images)
            second_predictions.append(public_scores)
            updated_weights.append(model.W)

        second_predictions, second_accuracies = evaluate_submissions(
            second_predictions, public_labels, attack_reference, compromised, stage=2
        )
        second_global_scores = aggregate(
            method, second_predictions, second_data_sizes, second_accuracies
        )
        if second_global_scores is None:
            results[method] = None
            report_progress(f"{method} skipped (no eligible clients in stage 2)", reference.num)
            continue

        final_accuracies = []
        for client_id, ((initial_model, _, _), weights) in enumerate(zip(clients, updated_weights)):
            # Stage 2 needs the updated output weights and the original feature generators.
            model = copy(initial_model)
            model.W = weights
            guide = make_model(reference, client_id)
            guide.fitRes(public_images, second_global_scores)
            model.W = (model.W + guide.W) / 2
            _, hard_predictions = model.predict(test_images)
            final_accuracies.append(show_accuracy(hard_predictions, test_labels))
            report_progress(f"{method} {client_id + 1}/{reference.num}")

        results[method] = Server.serverAggregation(final_accuracies)
    return results


def format_accuracy(accuracy):
    return "N/A" if accuracy is None else f"{accuracy:.2%}"


def main():
    (train_images, train_labels), (test_images, test_labels) = keras.datasets.mnist.load_data()
    train_images = train_images.reshape(-1, 784).astype("float64") / 255
    test_images = test_images[:10000].reshape(-1, 784).astype("float64") / 255
    test_labels = test_labels[:10000]

    print("Running MNIST IID", flush=True)
    iid = run_split(train_images, train_labels, test_images, test_labels, non_iid=False)
    print("Running MNIST Non-IID", flush=True)
    non_iid = run_split(train_images, train_labels, test_images, test_labels, non_iid=True)

    print("\nFinal MNIST test accuracy under Threshold-evasion Attack (mean over all clients)")
    print(f"{'Aggregation':<14}{'IID':>12}{'Non-IID':>12}")
    for method in METHODS:
        print(f"{method:<14}{format_accuracy(iid[method]):>12}{format_accuracy(non_iid[method]):>12}")


if __name__ == "__main__":
    main()
