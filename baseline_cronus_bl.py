"""Cronus Algorithms 5–6 adapted to the FBL-CL broad learning model."""

import argparse
from importlib import import_module

import numpy as np
from scipy.special import softmax
import tensorflow.keras as keras

from baseline_fedmd_bl import (
    add_experiment_arguments, dataset_partitions, evaluate, features,
    make_client, run_matrix, update_output_weights,
)


def robust_mean(submissions, epsilon):
    """Apply the paper's practical two-pass spectral filter per public sample."""
    # Shape: public samples × clients × classes.
    retained = np.stack(submissions, axis=1)
    remove_count = int(retained.shape[1] * epsilon / 2)
    for _ in range(2):
        if remove_count == 0:
            break
        centered = retained - retained.mean(axis=1, keepdims=True)
        covariance = centered.transpose(0, 2, 1) @ centered / retained.shape[1]
        _, eigenvectors = np.linalg.eigh(covariance)
        principal = eigenvectors[:, :, -1]
        deviations = np.abs(np.einsum("snc,sc->sn", centered, principal))
        keep = np.argsort(deviations, axis=1, kind="stable")[:, :-remove_count]
        retained = np.take_along_axis(retained, keep[:, :, None], axis=1)
    return retained.mean(axis=1)


def run_split(train_images, train_labels, test_images, test_labels, non_iid, rounds, epsilon, *,
              dataset_name="mnist"):
    reference = import_module("mnist_experiment_config")
    exchange_slice, _, private_indices = dataset_partitions(
        dataset_name, train_labels, non_iid, reference.num
    )
    public_images = train_images[exchange_slice]
    private_targets = [
        keras.utils.to_categorical(train_labels[indices], num_classes=10)
        for indices in private_indices
    ]

    clients = []
    for client_id, indices in enumerate(private_indices):
        client = make_client(reference, client_id)
        client.fit(train_images[indices], train_labels[indices])
        clients.append(client)
        print(f"Initialized client {client_id + 1}/{reference.num} ({len(indices)} private samples)",
              flush=True)

    removed = int(len(clients) * epsilon / 2)
    print(f"Cronus filter: epsilon={epsilon:g}, removes {removed} per sample per pass", flush=True)
    for round_id in range(1, rounds + 1):
        print(f"Cronus-BL round {round_id}/{rounds}", flush=True)
        submissions = [
            softmax(features(client, public_images) @ np.asarray(client.W), axis=1)
            for client in clients
        ]
        consensus = robust_mean(submissions, epsilon)
        for client, indices, targets in zip(clients, private_indices, private_targets):
            design = np.vstack((
                features(client, train_images[indices]), features(client, public_images)
            ))
            combined_targets = np.vstack((targets, consensus))
            update_output_weights(client, design, combined_targets, reference.reg)

    return evaluate(clients, test_images, test_labels, "Final")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_experiment_arguments(parser)
    parser.add_argument("--epsilon", type=float, default=0.3,
                        help="Assumed corruption fraction for spectral filtering (default 0.3)")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if not 0 <= args.epsilon < 0.5:
        parser.error("--epsilon must be in [0, 0.5)")

    run_matrix(args, "Cronus-BL", run_split, epsilon=args.epsilon)


if __name__ == "__main__":
    main()
