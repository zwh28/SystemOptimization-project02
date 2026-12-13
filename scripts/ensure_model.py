"""Verify every file used for inference before accepting a local checkpoint."""
from pathlib import Path
from time import perf_counter
from qwenbench.common import read_json, sha256, write_json


def main():
    cfg = read_json("configs/experiment.json")
    expected = read_json("data/prepared_manifest.json")["model"]
    if any(cfg[k] != expected[k] for k in ("model_id", "revision")):
        raise SystemExit("Model revision differs from frozen inputs")
    root = Path(cfg["model_dir"])
    absent = [name for name in expected["sha256"] if not (root / name).is_file()]
    start = perf_counter()
    if absent:
        from huggingface_hub import snapshot_download
        snapshot_download(cfg["model_id"], revision=cfg["revision"], local_dir=root,
                          allow_patterns=absent)
    print(f"Download: {perf_counter()-start:.2f} s, {len(absent)} missing files")
    for name, digest in expected["sha256"].items():
        if sha256(root / name) != digest:
            raise SystemExit(f"SHA256 mismatch: {root/name}. Move the damaged file aside and retry.")
    manifest = root / "download_manifest.json"
    if not manifest.exists():
        write_json(manifest, expected)
    elif read_json(manifest) != expected:
        raise SystemExit(f"Unexpected model manifest: {manifest}")
    print("Model SHA256 OK", cfg["revision"])


if __name__ == "__main__":
    main()
