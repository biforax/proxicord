# Proxicord dataset auto-download: ann-benchmarks HDF5 -> certified fvecs/ivecs.
#
# Disclosed shell-out: the Rust downloader runs this script with
# `python -I <script> <hdf5> <out_dir>` (isolated mode, absolute paths as
# arguments). The HDF5 ladder rung is skipped with a named disclosure when
# the host has no python with h5py — never a silent skip.
#
# Mapping (the certified sift1m layout):
#   train     -> sift_base.fvecs      (1,000,000 x 128 float32)
#   test      -> sift_query.fvecs     (10,000 x 128 float32)
#   neighbors -> sift_groundtruth.ivecs (10,000 x 100 int32)
# GT provenance: ann-benchmarks' own exact-NN computation (disclose any
# recall delta vs the certified TEXMEX ground truth).

import struct
import sys

import h5py
import numpy as np


def write_fvecs(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n, d = arr.shape
    with open(path, "wb") as f:
        for i in range(n):
            f.write(struct.pack("<i", d))
            f.write(arr[i].tobytes())


def write_ivecs(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    n, d = arr.shape
    with open(path, "wb") as f:
        for i in range(n):
            f.write(struct.pack("<i", d))
            f.write(arr[i].tobytes())


def main():
    if len(sys.argv) != 3:
        print("usage: convert_hdf5_sift.py <hdf5> <out_dir>")
        return 2
    hdf5_path, out_dir = sys.argv[1], sys.argv[2]
    with h5py.File(hdf5_path, "r") as f:
        train = f["train"]
        test = f["test"]
        neighbors = f["neighbors"]
        print(
            "hdf5 shapes: train={} test={} neighbors={}".format(
                train.shape, test.shape, neighbors.shape
            )
        )
        # The sift corpus reads whole (train is ~512 MB as f32); write_fvecs
        # streams rows to disk one at a time. No chunked read is needed at
        # this scale.
        write_fvecs(f"{out_dir}/sift_base.fvecs", train[:])
        write_fvecs(f"{out_dir}/sift_query.fvecs", test[:])
        write_ivecs(f"{out_dir}/sift_groundtruth.ivecs", neighbors[:])
    print("wrote sift_base.fvecs / sift_query.fvecs / sift_groundtruth.ivecs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
