"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Fresh Concrete Dataset Preparation Script (datasets/prepare_fresh_concrete_dataset.py)

Prepares datasets/fresh_concrete/ for future model training once genuine,
verified, properly licensed fresh concrete photographs or videos are collected.

Key Safeguards:
1. Video frame leakage prevention: extracts frames grouped by source video ID
   and performs group-aware Train / Validation / Test splitting so frames from
   the same video NEVER appear in both training and testing splits.
2. Validates image readability and minimum dimensions.
3. Refuses to fabricate synthetic images or train on empty folders.
"""

import hashlib
import json
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

DATASET_ROOT = Path(__file__).resolve().parent / "fresh_concrete"
CLASSES = [
    "segregation",
    "bleeding",
    "plastic_shrinkage",
    "plastic_settlement",
    "slump_loss",
    "premature_setting",
    "normal_concrete",
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTS = {".mp4", ".mov", ".avi"}


def extract_frames_from_labeled_videos(max_frames_per_video=8):
    """
    If verified labeled videos are placed inside datasets/fresh_concrete/<class_name>/,
    extracts evenly spaced frames into datasets/fresh_concrete/<class_name>/extracted_frames/
    using deterministic video-ID prefixes to preserve group boundaries.
    """
    extracted_total = 0
    for cls in CLASSES:
        cls_dir = DATASET_ROOT / cls
        if not cls_dir.is_dir():
            continue
        out_dir = cls_dir / "extracted_frames"
        for item in sorted(cls_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in VIDEO_EXTS:
                out_dir.mkdir(exist_ok=True)
                cap = cv2.VideoCapture(str(item))
                if not cap.isOpened():
                    continue
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total <= 0:
                    cap.release()
                    continue
                indices = sorted(set(int(x) for x in np.linspace(0, total - 1, min(max_frames_per_video, total))))
                video_id = hashlib.md5(item.name.encode("utf-8")).hexdigest()[:8]
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    out_file = out_dir / f"vid_{video_id}_{item.stem}_f{idx:05d}.jpg"
                    cv2.imwrite(str(out_file), frame)
                    extracted_total += 1
                cap.release()
    return extracted_total


def prepare_grouped_splits(output_manifest="fresh_dataset_manifest.json"):
    """
    Scans verified images under datasets/fresh_concrete/<class_name>/,
    deduplicates exact MD5 hashes, groups frames from the same video/session,
    and writes leakage-free Train / Validation / Test split manifest.
    """
    extract_frames_from_labeled_videos()

    records = []
    seen_md5 = set()
    class_counts = {c: 0 for c in CLASSES}

    for cls_idx, cls in enumerate(CLASSES):
        cls_dir = DATASET_ROOT / cls
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                md5 = hashlib.md5(p.read_bytes()).hexdigest()
                if md5 in seen_md5:
                    continue
                im = Image.open(p)
                im.verify()
                im = Image.open(p)
                if min(im.size) < 64:
                    continue
                seen_md5.add(md5)

                # Group frames from the same video ID so video frames never leak across splits
                if p.name.startswith("vid_"):
                    parts = p.name.split("_")
                    group_id = f"{cls}_vid_{parts[1]}" if len(parts) > 1 else f"{cls}_{p.stem}"
                else:
                    group_id = f"{cls}_{p.stem}"

                records.append({
                    "path": str(p.relative_to(DATASET_ROOT.parent)),
                    "class_name": cls,
                    "class_idx": cls_idx,
                    "group_id": group_id,
                })
                class_counts[cls] += 1
            except Exception:
                continue

    print("Fresh Concrete Dataset Audit:")
    for c, cnt in class_counts.items():
        print(f"  {c:20s}: {cnt} valid unique images")

    if len(records) < 35 or sum(1 for v in class_counts.values() if v >= 5) < 2:
        print("\n[Dataset Prep] Insufficient verified labelled images to generate train/val/test splits.")
        print("Place verified images or videos inside datasets/fresh_concrete/<class_name>/ and re-run.")
        return None

    y = np.array([r["class_idx"] for r in records])
    groups = np.array([r["group_id"] for r in records])
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.zeros(len(records)), y, groups))
    test_idx = set(splits[0][1].tolist())
    val_idx = set(splits[1][1].tolist())

    for i, rec in enumerate(records):
        if i in test_idx:
            rec["split"] = "test"
        elif i in val_idx:
            rec["split"] = "val"
        else:
            rec["split"] = "train"

    manifest_path = DATASET_ROOT / output_manifest
    payload = {
        "classes": CLASSES,
        "class_counts": class_counts,
        "total_images": len(records),
        "records": records,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved group-aware dataset manifest to {manifest_path}")
    return payload


if __name__ == "__main__":
    prepare_grouped_splits()
