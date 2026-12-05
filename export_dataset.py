"""Materialize the compact upper-chirp IFDM dataset a shard at a time."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import h5py
import numpy as np


SPLITS = ("train", "validation", "test_id", "ood_delay", "ood_doppler", "ood_noise",
          "long_nominal", "long_high_doppler")
FIELDS = {
    "inputs": {"y": ("f4", 256), "rho": ("f4", None), "chirp_direction": ("i1", None),
               "ord0": ("u1", 128), "phase_turns": ("f4", 128)},
    "labels": {"H_bar": ("f4", 256), "symbol_id": ("u1", 128), "noise_state": ("?", 128),
               "payload_mask": ("?", None), "ber_mask": ("?", None)},
}


def write_shard(source, target, count, replay, compression, window, reader):
    config = json.dumps(replay, sort_keys=True)
    digest = sha256(source.read_bytes()).hexdigest()
    with h5py.File(source, "r") as src:
        ids = src["trajectory_id"][:count]
        if target.exists():
            with h5py.File(target, "r") as done:
                compatible = (done.attrs.get("schema") == "ifdm-materialized-1"
                              and done.attrs.get("source_sha256") == digest
                              and done.attrs.get("replay_json") == config
                              and np.array_equal(done["trajectory_id"][:], ids))
            if not compatible:
                raise ValueError(f"Existing shard has a different input or replay configuration: {target}")
            return False

        packet_rows = int(reader.attr(src, "payload_blocks")) + 1
        rows = min(window, packet_rows)
        first_track = reader.Trajectory(src, 0)
        first_inputs, _ = first_track.window(0, 1, **replay)
        opts = {"compression": "gzip", "compression_opts": 1, "shuffle": True} if compression == "gzip" else {}
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=f".{target.stem}-", suffix=".partial", dir=target.parent,
                                         delete=False) as temp_handle:
            temp = Path(temp_handle.name)
        try:
            with h5py.File(temp, "w") as dst:
                dst.attrs.update(schema="ifdm-materialized-1", source_sha256=digest, replay_json=config,
                                 split=reader.attr(src, "split"), n=128, cp=16, fs_hz=3_840_000,
                                 chirp_sweep="up_only", nominal_fd_tb=first_track.nominal_fd_tb,
                                 payload_blocks=packet_rows-1, warmup=first_track.warmup)
                dst["trajectory_id"] = ids
                dst["family_id"] = ids
                dst["inputs/chirp_up"] = first_inputs["chirp_up"]
                for group, fields in FIELDS.items():
                    for name, (dtype, width) in fields.items():
                        dims = () if width is None else (width,)
                        dst.create_dataset(f"{group}/{name}", (count, packet_rows, *dims), dtype=dtype,
                                           chunks=(1, rows, *dims), **opts)
                for row in range(count):
                    track = reader.Trajectory(src, row)
                    for start in range(0, packet_rows, window):
                        size = min(window, packet_rows - start)
                        where = slice(start, start + size)
                        inputs, labels = track.window(start, size, **replay)
                        for group, values in (("inputs", inputs), ("labels", labels)):
                            for name in FIELDS[group]:
                                dst[f"{group}/{name}"][row, where] = values[name]
            lock = target.with_suffix(".publish-lock")
            with lock.open("x"):
                pass
            try:
                if target.exists():
                    raise FileExistsError(f"Another process published {target}; run the command again to verify it")
                temp.replace(target)
            finally:
                lock.unlink()
        finally:
            temp.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory containing the extracted dataset")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for materialized HDF5 shards")
    parser.add_argument("--split", choices=("all", *SPLITS), default="train")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--snr-db", type=float, default=18)
    parser.add_argument("--rho-on", type=float, default=.2)
    parser.add_argument("--noise", choices=("awgn", "iid", "burst"), default="awgn")
    parser.add_argument("--window", type=int, default=128, help="Consecutive rows computed per write")
    parser.add_argument("--compression", choices=("gzip", "none"), default="gzip")
    parser.add_argument("--limit-tracks", type=int, help="Limit total tracks for a small trial")
    args = parser.parse_args()
    if args.window < 1 or (args.limit_tracks is not None and args.limit_tracks < 1):
        parser.error("--window and --limit-tracks must be positive")
    if args.k < 0 or not 0 <= args.rho_on < 1 or not np.isfinite(args.snr_db):
        parser.error("Require K >= 0, 0 <= rho-on < 1, and finite SNR")

    root = args.source.resolve()
    if not (root / "read_dataset.py").is_file() or not (root / "data").is_dir():
        parser.error("--source must point at the extracted dataset directory")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("chirp_sweep") != "up_only":
        parser.error("Select the up-sweep-only compact dataset")
    out = args.out.resolve()
    if out.is_relative_to(root / "data"):
        parser.error("Choose an output directory outside the compact dataset's data directory")
    sys.path.insert(0, str(root))
    import read_dataset as reader

    replay = {"k": args.k, "snr_db": args.snr_db, "rho_on": args.rho_on, "noise": args.noise}
    splits = SPLITS if args.split == "all" else (args.split,)
    entries = [entry for entry in manifest["shards"] if entry["split"] in splits]
    limit = args.limit_tracks if args.limit_tracks is not None else sum(e["tracks"] for e in entries)
    total = 0
    for entry in entries:
        count = min(entry["tracks"], limit - total)
        if not count:
            break
        source = root / entry["path"]
        target = out / entry["split"] / source.name
        wrote = write_shard(source, target, count, replay, args.compression, args.window, reader)
        total += count
        print(f"{'Wrote' if wrote else 'Verified existing'} {target} ({count} tracks; {total} total)", flush=True)
    print(f"Finished {total} tracks.")


if __name__ == "__main__":
    main()
