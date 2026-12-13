"""FedMD-BL evaluated with the historical SePri-DFL dataset setups."""

import argparse
from importlib import import_module

import numpy as np
from scipy.linalg import solve
import tensorflow.keras as keras

import Server
from bls import broadnet_enhmap
from confidence_ablation import CLIENT_MODEL_GROUPS
from smallNORBpkl_loader import smallnorb_loader
from tool import dirichlet_split_noniid, show_accuracy


DATASETS = ("mnist", "fashion-mnist", "norb")


def load_dataset(name):
    if name == "norb":
        train, labels, test, test_labels = smallnorb_loader()
        return np.asarray(train), np.asarray(labels).ravel(), np.asarray(test), np.asarray(test_labels).ravel()

    loader = keras.datasets.mnist if name == "mnist" else keras.datasets.fashion_mnist
    (train, labels), (test, test_labels) = loader.load_data()
    return (train.reshape(-1, 784).astype("float64") / 255, labels.ravel(),
            test[:10000].reshape(-1, 784).astype("float64") / 255, test_labels[:10000].ravel())


def dataset_partitions(name, train_labels, non_iid, client_count):
    if name == "norb":
        public_exchange = slice(0, 14000)
        public_init = slice(14000, 24000)
        private_labels = train_labels
    else:
        public_exchange = slice(31000, 41000)
        public_init = slice(41000, 50000)
        private_labels = train_labels[:30000]
    if non_iid:
        private = dirichlet_split_noniid(private_labels, alpha=0.3, n_clients=client_count)
    else:
        private = np.split(np.arange(client_count * 2000), client_count)
    return public_exchange, public_init, private


def add_experiment_arguments(parser):
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--split", choices=("iid", "non-iid", "both"), default="both")
    parser.add_argument("--rounds", type=int, default=2)


def run_matrix(args, method, run_split, **kwargs):
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    splits = ("iid", "non-iid") if args.split == "both" else (args.split,)
    results = []
    for name in names:
        if name == "norb":
            print("smallNORB uses historical private/public slices with overlapping indices.", flush=True)
        dataset = load_dataset(name)
        for split in splits:
            print(f"Running {name} {split.upper()} with {args.rounds} {method} rounds", flush=True)
            accuracy = run_split(*dataset, split == "non-iid", args.rounds, dataset_name=name, **kwargs)
            results.append((name, split.upper(), accuracy))
        del dataset

    print(f"\n{method} final mean test accuracy")
    print(f"{'Dataset':<16}{'Split':<10}{'Accuracy':>12}")
    for name, split, accuracy in results:
        print(f"{name:<16}{split:<10}{accuracy:>12.5%}")


def make_client(reference, client_id):
    maps, enhancements, batch_size = CLIENT_MODEL_GROUPS[client_id // 2]
    return broadnet_enhmap(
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


def features(client, images):
    return np.asarray(client.transform(client.normalscaler.transform(images)))


def update_output_weights(client, design, targets, ridge):
    """Fit a regularized correction around the current BLS output weights."""
    weights = np.asarray(client.W)
    gram = design.T @ design
    gram.flat[:: gram.shape[0] + 1] += ridge
    residual = targets - design @ weights
    client.W = weights + solve(gram, design.T @ residual, assume_a="pos")


def evaluate(clients, test_images, test_labels, stage):
    accuracies = [
        show_accuracy(client.predict(test_images), test_labels)
        for client in clients
    ]
    print(f"{stage}: mean test accuracy {np.mean(accuracies):.5%}", flush=True)
    print("Client test accuracy:", ", ".join(f"{accuracy:.5%}" for accuracy in accuracies))
    return float(np.mean(accuracies))


def run_split(train_images, train_labels, test_images, test_labels, non_iid, rounds, *, dataset_name="mnist"):
    reference = import_module("mnist_experiment_config")
    exchange_slice, init_slice, private_indices = dataset_partitions(
        dataset_name, train_labels, non_iid, reference.num
    )
    public_images = train_images[exchange_slice]
    public_init_images = train_images[init_slice]
    public_init_labels = train_labels[init_slice]

    # FedMD starts with access to each client's private dataset and revisits it each round.
    private_targets = [
        keras.utils.to_categorical(train_labels[indices], num_classes=10)
        for indices in private_indices
    ]

    clients = []
    for client_id, (indices, targets) in enumerate(zip(private_indices, private_targets)):
        client = make_client(reference, client_id)
        client.fit(public_init_images, public_init_labels)
        update_output_weights(client, features(client, train_images[indices]), targets, reference.reg)
        clients.append(client)
        print(f"Initialized client {client_id + 1}/{reference.num} ({len(indices)} private samples)",
              flush=True)

    for round_id in range(1, rounds + 1):
        print(f"FedMD-BL round {round_id}/{rounds}", flush=True)
        # Snapshot all predictions before modifying any model.
        submissions = [features(client, public_images) @ np.asarray(client.W) for client in clients]
        consensus = Server.serverAggregation(submissions)
        for client, indices, targets in zip(clients, private_indices, private_targets):
            # Digest the public consensus, then revisit private labels from the updated weights.
            update_output_weights(client, features(client, public_images), consensus, reference.reg)
            update_output_weights(client, features(client, train_images[indices]), targets, reference.reg)

    return evaluate(clients, test_images, test_labels, "Final")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_experiment_arguments(parser)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")

    run_matrix(args, "FedMD-BL", run_split)


if __name__ == "__main__":
    main()
