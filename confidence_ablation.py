"""Compare aggregation weights on MNIST using the SePri-DFL reference protocol."""

from copy import copy
from importlib import import_module

import numpy as np
from scipy.special import softmax, xlogy
from tensorflow import keras

import Server
from tool import dirichlet_split_noniid, show_accuracy


GAMMA = 0.5
METHODS = ("Equal", "Data size", "Accuracy", "Confidence")
ABLATION_METHODS = (*METHODS, "Inverse entropy")
INVERSE_ENTROPY_TEMP_FACTOR = 0.75

# BLS configurations shared by the historical MNIST IID and Non-IID base scripts.
# Each row gives (maptimes, enhencetimes, batchsize) for two clients.
CLIENT_MODEL_GROUPS = (
    (10, 10, 10),
    (10, 10, 20),
    (30, 40, 40),
    (40, 40, 60),
    (40, 40, 100),
    (50, 50, 100),
)


def make_model(reference, client_id):
    maps, enhancements, batch_size = CLIENT_MODEL_GROUPS[client_id // 2]
    return reference.broadnet_enhmap(
        maptimes=maps,
        enhencetimes=enhancements,
        traintimes=0,
        map_function=reference.fun,
        enhence_function=reference.fun,
        batchsize=batch_size,
        acc=1,
        mapstep=100,
        enhencestep=10,
        reg=reference.reg,
    )


def split_clients(labels, reference, non_iid):
    if non_iid:
        client_indices = dirichlet_split_noniid(labels[:30000], 0.3, reference.num)
    else:
        client_indices = [
            np.arange(2000 * i, 2000 * (i + 1)) for i in range(reference.num)
        ]

    splits = []
    for client_id, indices in enumerate(client_indices):
        first, second = reference.dirichlet_split_noniid_adjusted(
            labels[indices], alpha=0.3, n_clients=2, se=client_id
        )
        splits.append((indices[first], indices[second]))
    return splits


def select_ppil_samples(labels, pool_labels, ratio):
    budget = int(len(labels) * ratio)
    proportions = np.bincount(labels, minlength=10) / len(labels)
    weights = 1 / (proportions + 0.00005)
    weights /= weights.sum()

    selected = []
    for category, weight in enumerate(weights):
        candidates = np.flatnonzero(pool_labels == category)
        if len(candidates):
            count = min(int(weight * budget), len(candidates))
            selected.extend(np.random.choice(candidates, count, replace=False))
    return np.asarray(selected, dtype=int)


def log_client_weights(method, stage, data_sizes, accuracies, accepted, weights):
    weights_by_client = dict(zip(accepted, weights))
    print(f"\nNon-IID | Stage {stage} | {method} | accepted {len(accepted)}/{len(accuracies)}")
    print(f"{'Client':>6} {'Private samples':>15} {'Public accuracy':>15} {'Accepted':>8} {'Weight':>10}")
    for index, (size, accuracy) in enumerate(zip(data_sizes, accuracies)):
        status = "yes" if index in weights_by_client else "no"
        weight = weights_by_client.get(index, 0.0)
        print(f"{index + 1:>6} {size:>15} {accuracy:>15.2%} {status:>8} {weight:>10.4%}")


def log_entropy_tail(stage, accepted, probabilities, public_labels):
    labels = np.asarray(public_labels).reshape(-1)
    tail_size = max(1, (labels.size + 99) // 100)
    print(f"\nNon-IID | Stage {stage} | Inverse entropy tail | top {tail_size}/{labels.size} samples")
    print("Client  Entropy P01  Entropy P05  Entropy P50  Top 1% contribution  Top 1% accuracy")
    for client, probs in zip(accepted, probabilities):
        inverse = Server.calculate_inverse_entropy(probs)
        probs = probs / probs.sum(axis=1, keepdims=True)
        entropy = -xlogy(probs, probs).sum(axis=1)
        p01, p05, p50 = np.percentile(entropy, [1, 5, 50])
        tail = np.argsort(-inverse, kind="stable")[:tail_size]
        contribution = inverse[tail].sum() / inverse.sum()
        accuracy = np.mean(np.argmax(probs[tail], axis=1) == labels[tail])
        print(f"{client + 1:>6} {p01:>12.6g} {p05:>12.6g} {p50:>12.6g} "
              f"{contribution:>20.2%} {accuracy:>16.2%}")


def aggregate(method, predictions, data_sizes, accuracies, *, diagnostic_stage=None, public_labels=None):
    # Apply the same public-accuracy eligibility rule to every method.
    accepted = np.flatnonzero(np.asarray(accuracies) >= GAMMA)
    if not accepted.size:
        if diagnostic_stage is not None:
            log_client_weights(method, diagnostic_stage, data_sizes, accuracies, accepted, ())
        return None

    selected = [predictions[i] for i in accepted]
    if method == "Equal":
        return Server.serverAggregation(selected)
    if method == "Confidence":
        return Server.serverAggregation_with_confidence1(selected)

    if method == "Inverse entropy":
        raw_scores = [np.asarray(prediction) for prediction in selected]
        row_stds = np.concatenate([np.std(scores, axis=1) for scores in raw_scores])
        temperature = np.median(row_stds) * INVERSE_ENTROPY_TEMP_FACTOR
        if not np.isfinite(temperature) or temperature < 1e-12:
            raise ValueError("Invalid inverse-entropy Softmax temperature.")
        print(f"Inverse entropy temperature: {temperature:.8f} "
              f"(factor {INVERSE_ENTROPY_TEMP_FACTOR})", flush=True)
        probabilities = [softmax(scores / temperature, axis=1) for scores in raw_scores]
        _, weights = Server.serverAggregation_with_inverse_entropy(
            probabilities, return_weights=True
        )
        if diagnostic_stage is not None and public_labels is not None:
            log_entropy_tail(diagnostic_stage, accepted, probabilities, public_labels)
    else:
        scores = data_sizes if method == "Data size" else accuracies
        weights = np.asarray(scores, dtype=float)[accepted]
        weights /= weights.sum()
    if diagnostic_stage is not None:
        log_client_weights(method, diagnostic_stage, data_sizes, accuracies, accepted, weights)
    return sum(prediction * weight for prediction, weight in zip(selected, weights))


def run_split(train_images, train_labels, test_images, test_labels, non_iid):
    reference = import_module("mnist_experiment_config")
    split_name = "Non-IID" if non_iid else "IID"
    steps_per_split = reference.num * (1 + len(ABLATION_METHODS))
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
    predictions = []
    first_data_sizes = []
    second_data_sizes = []
    accuracies = []

    for client_id, (first, second) in enumerate(split_clients(train_labels, reference, non_iid)):
        model = make_model(reference, client_id)
        model.fit(train_images[first], train_labels[first])
        selected = select_ppil_samples(train_labels[first], pool_labels, reference.pri)
        extra_images = pool_images[selected]
        model.incremental_input(train_images[first], extra_images, pool_labels[selected])
        augmented_images = np.row_stack((train_images[first], extra_images))
        public_scores, public_predictions = model.predict(public_images)

        predictions.append(public_scores)
        first_data_sizes.append(len(first))
        second_data_sizes.append(len(first) + len(second))
        accuracies.append(show_accuracy(public_predictions, public_labels))
        clients.append((model, augmented_images, second))
        report_progress(f"PPIL {client_id + 1}/{reference.num}")

    results = {}
    for method in ABLATION_METHODS:
        log_weights = non_iid and method in ("Data size", "Inverse entropy")
        first_global_scores = aggregate(
            method, predictions, first_data_sizes, accuracies,
            diagnostic_stage=1 if log_weights else None,
            public_labels=public_labels,
        )
        if first_global_scores is None:
            results[method] = None
            report_progress(f"{method} skipped (no eligible clients in stage 1)", reference.num)
            continue

        updated_weights = []
        second_predictions = []
        second_accuracies = []
        for client_id, (initial_model, augmented_images, second) in enumerate(clients):
            # ori.incremental_input assigns new W and pseudoinverse arrays, so the
            # pre-aggregation model and its feature generators can be shared.
            model = copy(initial_model)
            guide = make_model(reference, client_id)
            guide.fitRes(public_images, first_global_scores)
            model.incremental_input(augmented_images, train_images[second], train_labels[second])
            model.W = (model.W + guide.W) / 2

            public_scores, public_predictions = model.predict(public_images)
            second_predictions.append(public_scores)
            second_accuracies.append(show_accuracy(public_predictions, public_labels))
            updated_weights.append(model.W)

        second_global_scores = aggregate(
            method, second_predictions, second_data_sizes, second_accuracies,
            diagnostic_stage=2 if log_weights else None,
            public_labels=public_labels,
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

    print("\nFinal MNIST test accuracy (mean over all clients)")
    print(f"{'Aggregation':<18}{'IID':>12}{'Non-IID':>12}")
    for method in ABLATION_METHODS:
        print(f"{method:<18}{format_accuracy(iid[method]):>12}{format_accuracy(non_iid[method]):>12}")


if __name__ == "__main__":
    main()
