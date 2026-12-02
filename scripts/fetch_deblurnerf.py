#!/usr/bin/env python3
"""Fetch just the five official synthetic RGB sequences and their poses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path
import re
import subprocess

SCENES = {
    "blurcozy2room": "1NG5JbR4q98cnSbImfYbxh9BrsuzHft3h",
    "blurfactory": "1ur_h_HJnVYggFWzl3-2bq906QWtIFHEM",
    "blurpool": "1BN85fvmMTHjOYQxwBodslvahhS8D9UCw",
    "blurtanabata": "1ljepyPqs_i-ivnOd3owtT1RBIbo_8HDr",
    "blurwine": "1uwEIAx9_N04xKH5-BTWRH5de7-HzJSxz",
}
ENTRY = re.compile(r'aria-label="([^"]+)"[^>]{0,240}ssk=\'[^:]+:[^:]+:([A-Za-z0-9_-]+)-0-16\'')


def request(url, path=None):
    command = ["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "35",
               "--retry", "3", "--retry-delay", "1", "--retry-all-errors"]
    if path:
        command += ["--output", str(path)]
    return subprocess.check_output([*command, url])


def contents(folder_id):
    document = request(f"https://drive.google.com/drive/folders/{folder_id}").decode()
    rows = {unescape(label).split(" ", 1)[0]: identifier for label, identifier in ENTRY.findall(document)}
    if not rows:
        raise RuntimeError(f"No public Drive entries detected for {folder_id}")
    return rows


def valid(path):
    expected = {".png": b"\x89PNG\r\n\x1a\n", ".jpg": b"\xff\xd8", ".npy": b"\x93NUMPY"}[path.suffix.lower()]
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return file.read(len(expected)) == expected


def obtain(task):
    file_id, path = task
    if valid(path):
        return
    temporary = path.with_name(f".download-{path.name}")
    request(f"https://drive.google.com/uc?export=download&id={file_id}", temporary)
    # The temporary name keeps the original file extension for magic validation.
    if not valid(temporary):
        raise RuntimeError(f"Unexpected response while downloading {path.name}")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", action="append", choices=tuple(SCENES))
    args = parser.parse_args()
    for name in args.scene or SCENES:
        root = args.output / name
        entries = contents(SCENES[name])
        directory = root / "images_1"
        directory.mkdir(parents=True, exist_ok=True)
        tasks = [(entries["poses_bounds.npy"], root / "poses_bounds.npy")]
        images = contents(entries["images_1"])
        tasks.extend((identifier, directory / image) for image, identifier in sorted(images.items())
                     if re.fullmatch(r"\d+\.(png|jpg)", image, re.I))
        if len(tasks) != 35:
            raise ValueError(f"{name}: expected 34 images and poses, found {len(tasks)} files")
        with ThreadPoolExecutor(max_workers=5) as pool:
            for _ in pool.map(obtain, tasks):
                pass
        print(f"{name}: {len(tasks)-1} images and pose matrix verified", flush=True)


if __name__ == "__main__":
    main()
