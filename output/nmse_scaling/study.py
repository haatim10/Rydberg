"""Shared settings and archived user-count error blocks for the scaling plots."""

from hashlib import sha256
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parent / "frozen_user_transfer_20261106"
SPEC_PATH = ARCHIVE / "protocol.json"
SPEC = json.loads(SPEC_PATH.read_text())
SNRS = (-5.0, 5.0, 15.0)
REFERENCES = (5.0, 20.0)
ELEMENTS = (32, 64, 128)
USERS = tuple(SPEC["users"])
PATH_REGIMES = tuple((name, count) for name, count in SPEC["path_regimes"])
FITS = tuple(SPEC["fits"])
METHODS = tuple(SPEC["methods"])
DRAWS = SPEC["anchors_per_reference_path_group"]
PILOTS = SPEC["P"]
NOISE_SEED = 20261212041


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def saved_errors():
    with np.load(OUT / "saved_user_nmse.npz", allow_pickle=False) as archive:
        assert str(archive["source_protocol_sha256"]) == file_hash(SPEC_PATH)
        for key, expected in (("reference_db", REFERENCES), ("snr_db", SNRS), ("users", USERS),
                              ("path_regimes", [name for name, _ in PATH_REGIMES]), ("methods", METHODS)):
            np.testing.assert_array_equal(archive[key], expected)
        errors, power = archive["errors"], archive["power"]
    shape = (len(REFERENCES), len(PATH_REGIMES), len(USERS))
    assert errors.shape == (*shape, len(SNRS), len(METHODS), DRAWS)
    assert power.shape == (*shape, DRAWS) and (power > 0).all() and np.isfinite(errors).all()
    return errors, power


def archived_block(users, reference, regime):
    indices = (REFERENCES.index(reference), [name for name, _ in PATH_REGIMES].index(regime), USERS.index(users))
    errors, power = saved_errors()
    return errors[indices], power[indices]
