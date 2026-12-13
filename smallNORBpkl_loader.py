"""Load locally prepared, trusted smallNORB pickle files."""

import os
import pickle
from pathlib import Path


def smallnorb_loader():
    default_dir = Path(__file__).resolve().parent / "data" / "smallnorb"
    directory = Path(os.environ.get("SEPRI_NORB_DIR", str(default_dir))).expanduser()
    filenames = (
        "smallnorb_x_train_24300x2048.pkl",
        "smallnorb_y_train.pkl",
        "smallnorb_x_test_24300x2048.pkl",
        "smallnorb_y_test.pkl",
    )
    arrays = []
    for name in filenames:
        with (directory / name).open("rb") as stream:
            arrays.append(pickle.load(stream, encoding="bytes"))
    return tuple(arrays)
