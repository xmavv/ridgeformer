"""
Prepare HKPolyU from the official raw folders:
  contact-based_fingerprints/{first,second}_session/*.jpg
  processed_contactless_2d_fingerprint_images/{first,second}_session/pN/*.bmp|png
  (fallback: contactless_2d_fingerprint_images/...)

Creates:
  1) reorganized tree:  <out>/hkpolyu/<subject>/<session>/cl_*.png + cb_*.jpg
  2) subject-disjoint train/test manifests
  3) hkpolyu_test.json in repo root (for eval)
  4) datasets/manifest_jsons/hkpolyu.json (for training)

Example (Windows PowerShell, from repo root):
  python datasets/prepare_hkpolyu_split.py `
    --raw-root "D:\\dane\\HKPolyU" `
    --out-root "D:\\dane\\hkpolyu_reorg" `
    --train-ratio 0.7 `
    --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def posix(p: Path) -> str:
    return p.resolve().as_posix()


def find_dir(root: Path, candidates: list[str]) -> Path | None:
    lower_map = {c.lower(): c for c in candidates}
    for child in root.iterdir():
        if child.is_dir() and child.name.lower() in lower_map:
            return child
    return None


def session_dirs(parent: Path) -> list[Path]:
    if not parent or not parent.exists():
        return []
    sessions = []
    for child in sorted(parent.iterdir()):
        if child.is_dir() and "session" in child.name.lower():
            sessions.append(child)
    return sessions


def subject_from_cl_folder(name: str) -> str | None:
    # p1, P1, 1, person_1, ...
    m = re.match(r"^[pP]?(\d+)$", name)
    if m:
        return str(int(m.group(1)))  # normalize 01 -> 1
    m = re.search(r"(\d+)", name)
    return str(int(m.group(1))) if m else None


def subject_from_cb_file(name: str) -> str | None:
    # 1_1.jpg, 12_3.png, ...
    stem = Path(name).stem
    m = re.match(r"^(\d+)_", stem)
    if m:
        return str(int(m.group(1)))
    m = re.match(r"^(\d+)$", stem)
    return str(int(m.group(1))) if m else None


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def collect_raw(raw_root: Path):
    cb_root = find_dir(
        raw_root,
        [
            "contact-based_fingerprints",
            "contact_based_fingerprints",
            "contact-based",
            "Contact-based",
        ],
    )
    cl_proc = find_dir(
        raw_root,
        [
            "processed_contactless_2d_fingerprint_images",
            "processed_contactless_2d_fingerprint",
        ],
    )
    cl_raw = find_dir(
        raw_root,
        [
            "contactless_2d_fingerprint_images",
            "contactless_2d_fingerprint",
            "contact-2d-fingerprint images",
        ],
    )
    cl_root = cl_proc if cl_proc is not None else cl_raw

    if cb_root is None:
        raise FileNotFoundError(
            f"Nie znaleziono folderu contact-based w {raw_root}. "
            f"Jest: {[p.name for p in raw_root.iterdir() if p.is_dir()]}"
        )
    if cl_root is None:
        raise FileNotFoundError(
            f"Nie znaleziono folderu contactless (processed/raw) w {raw_root}. "
            f"Jest: {[p.name for p in raw_root.iterdir() if p.is_dir()]}"
        )

    print(f"CB root: {cb_root}")
    print(f"CL root: {cl_root}" + (" (processed)" if cl_root == cl_proc else " (raw fallback)"))

    # subject -> session -> {"cl": [Path], "cb": [Path]}
    data = defaultdict(lambda: defaultdict(lambda: {"cl": [], "cb": []}))

    for sess in session_dirs(cl_root):
        sess_key = sess.name
        for person_dir in sorted(sess.iterdir()):
            if not person_dir.is_dir():
                continue
            sid = subject_from_cl_folder(person_dir.name)
            if sid is None:
                continue
            imgs = list_images(person_dir)
            data[sid][sess_key]["cl"].extend(imgs)

    for sess in session_dirs(cb_root):
        sess_key = sess.name
        for img in list_images(sess):
            sid = subject_from_cb_file(img.name)
            if sid is None:
                continue
            data[sid][sess_key]["cb"].append(img)

    # drop subjects without both modalities
    cleaned = {}
    for sid, sessions in data.items():
        n_cl = sum(len(v["cl"]) for v in sessions.values())
        n_cb = sum(len(v["cb"]) for v in sessions.values())
        if n_cl == 0 or n_cb == 0:
            print(f"Pomijam subject {sid}: CL={n_cl}, CB={n_cb}")
            continue
        cleaned[sid] = sessions

    if not cleaned:
        raise RuntimeError(
            "Brak sparowanych subjectów CL+CB. Sprawdź nazwy plików "
            "(CL: foldery p1/p2/..., CB: pliki 1_1.jpg, 2_1.jpg, ...)."
        )

    print(f"Sparowane subjecty: {len(cleaned)}")
    return cleaned


def copy_or_link(src: Path, dst: Path, mode: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "link":
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)
    else:
        raise ValueError(mode)


def materialize(data, out_hkpolyu: Path, subjects: list[str], mode: str) -> dict:
    """
    Build .../hkpolyu/<subject>/<session>/cl_*.ext + cb_*.ext
    Return manifest dict keyed by subject id (string).
    """
    manifest = {}
    for sid in subjects:
        entry = {"Contactless": [], "Contactbased": []}
        for sess_name, bags in sorted(data[sid].items()):
            for i, src in enumerate(bags["cl"]):
                dst = out_hkpolyu / sid / sess_name / f"cl_{i:02d}{src.suffix.lower()}"
                copy_or_link(src, dst, mode)
                entry["Contactless"].append(posix(dst))
            for i, src in enumerate(bags["cb"]):
                dst = out_hkpolyu / sid / sess_name / f"cb_{i:02d}{src.suffix.lower()}"
                copy_or_link(src, dst, mode)
                entry["Contactbased"].append(posix(dst))
        if entry["Contactless"] and entry["Contactbased"]:
            manifest[sid] = entry
    return manifest


def split_subjects(subjects: list[str], train_ratio: float, seed: int):
    subjects = sorted(subjects, key=lambda x: int(x) if x.isdigit() else x)
    rng = random.Random(seed)
    rng.shuffle(subjects)
    n_train = max(1, int(round(len(subjects) * train_ratio)))
    if n_train >= len(subjects):
        n_train = len(subjects) - 1
    train = sorted(subjects[:n_train], key=lambda x: int(x) if x.isdigit() else x)
    test = sorted(subjects[n_train:], key=lambda x: int(x) if x.isdigit() else x)
    return train, test


def write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    print(f"Zapisano {path}  ({len(obj)} subjectów)")


def parse_args():
    p = argparse.ArgumentParser(description="HKPolyU raw -> reorg + train/test JSON")
    p.add_argument("--raw-root", type=str, required=True, help="Folder z 3 katalogami HKPolyU")
    p.add_argument(
        "--out-root",
        type=str,
        required=True,
        help="Gdzie zapisać hkpolyu/ (reorganized)",
    )
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--mode",
        choices=["copy", "link"],
        default="copy",
        help="copy=bezpiecznie na Windows; link=symlink (szybciej, bywa problem z uprawnieniami)",
    )
    p.add_argument(
        "--repo-root",
        type=str,
        default=".",
        help="Root repozytorium ridgeformer (tu ląduje hkpolyu_test.json)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    repo_root = Path(args.repo_root)

    data = collect_raw(raw_root)
    subjects = list(data.keys())
    train_ids, test_ids = split_subjects(subjects, args.train_ratio, args.seed)
    print(f"Split subject-disjoint: train={len(train_ids)}  test={len(test_ids)}")
    print(f"Test IDs (sample): {test_ids[:10]}{'...' if len(test_ids) > 10 else ''}")

    out_hkpolyu = out_root / "hkpolyu"
    out_hkpolyu.mkdir(parents=True, exist_ok=True)

    train_manifest = materialize(data, out_hkpolyu, train_ids, args.mode)
    test_manifest = materialize(data, out_hkpolyu, test_ids, args.mode)

    # training manifest (used via manifest_jsons/)
    write_json(repo_root / "datasets" / "manifest_jsons" / "hkpolyu.json", train_manifest)
    # eval manifest (hkpoly_test.py reads this from CWD = repo root)
    write_json(repo_root / "hkpolyu_test.json", test_manifest)

    # also keep copies next to reorg for backup
    write_json(out_root / "hkpolyu_train_manifest.json", train_manifest)
    write_json(out_root / "hkpolyu_test_manifest.json", test_manifest)

    split_info = {
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "train_subjects": train_ids,
        "test_subjects": test_ids,
        "raw_root": posix(raw_root),
        "out_hkpolyu": posix(out_hkpolyu),
    }
    write_json(out_root / "split_info.json", split_info)

    print("\nGotowe.")
    print("Dalej:")
    print("  1) Eval BASE / A:  python hkpoly_evaluation_phase2.py --checkpoint ...")
    print("  2) Trening A:      python train_attn_pooling.py --manifest-list hkpolyu.json ...")
    print("     (w root zrób link/katalog manifest_jsons -> datasets\\manifest_jsons)")


if __name__ == "__main__":
    main()
