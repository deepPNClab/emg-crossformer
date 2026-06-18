import os
import argparse
from scipy.io import loadmat
import pickle

def convert_mat_to_pickle(root_dir, overwrite=False, remove_matlab_metadata=True):
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith(".mat"):
                mat_path = os.path.join(dirpath, filename)
                pkl_path = os.path.splitext(mat_path)[0] + ".pickle"

                if not overwrite and os.path.exists(pkl_path):
                    print(f"Skipping (exists): {pkl_path}")
                    continue

                try:
                    print(f"Processing: {mat_path}")

                    data = loadmat(mat_path, simplify_cells=True)

                    if remove_matlab_metadata:
                        data = {k: v for k, v in data.items() if not k.startswith("__")}

                    with open(pkl_path, "wb") as f:
                        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

                except Exception as e:
                    print(f"Failed on {mat_path}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert .mat files to .pickle recursively"
    )
    parser.add_argument(
        "root_dir",
        type=str,
        help="Root directory containing .mat files"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .pickle files"
    )
    parser.add_argument(
        "--keep-metadata",
        action="store_true",
        help="Keep MATLAB metadata keys (default: removed)"
    )

    args = parser.parse_args()

    convert_mat_to_pickle(
        root_dir=args.root_dir,
        overwrite=args.overwrite,
        remove_matlab_metadata=not args.keep_metadata
    )


if __name__ == "__main__":
    main()