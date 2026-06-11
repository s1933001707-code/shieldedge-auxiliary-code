import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from feature_utils import compressed_restored_frame, ensure_parent, iou_recall_accuracy, jpeg_size_kb, load_yolo_models


def natural_key(path):
    digits = re.findall(r"\d+", path.name)
    return int(digits[-1]) if digits else path.name


def image_directory(scene_dir):
    for name in ("images", "img1"):
        candidate = scene_dir / name
        if candidate.exists():
            return candidate
    return scene_dir


def process_scene(scene_dir, stream_id, teacher_model, edge_model, args):
    img_dir = image_directory(scene_dir)
    image_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}], key=natural_key)
    if not image_files:
        return pd.DataFrame()

    frame_size = (args.frame_width, args.frame_height)
    comp_size = (args.comp_width, args.comp_height)
    records = []
    prev_gray = None

    for frame_idx, img_path in enumerate(image_files[: args.max_frames]):
        raw_frame = cv2.imread(str(img_path))
        if raw_frame is None:
            continue
        frame = cv2.resize(raw_frame, frame_size)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            prev_gray = gray
        frame_diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
        prev_gray = gray

        edge_boxes = edge_model(frame, verbose=False)[0].boxes
        teacher_boxes = teacher_model(frame, verbose=False)[0].boxes
        restored = compressed_restored_frame(frame, args.comp_quality, comp_size, frame_size)
        comp_boxes = teacher_model(restored, verbose=False)[0].boxes
        size_high = jpeg_size_kb(frame, args.high_quality)
        size_comp = jpeg_size_kb(frame, args.comp_quality, comp_size)

        records.append({
            "stream_id": stream_id,
            "frame_id": frame_idx,
            "frame_diff": frame_diff,
            "edge_obj_count": int(len(edge_boxes)),
            "size_high": float(size_high),
            "size_comp": float(size_comp),
            "size_drop": float(size_high - size_comp),
            "acc_high": 1.0,
            "acc_comp": iou_recall_accuracy(teacher_boxes, comp_boxes),
        })
    return pd.DataFrame(records)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default="results/uavdt_features.csv")
    parser.add_argument("--teacher-model", default="yolov8x.pt")
    parser.add_argument("--edge-model", default="yolov8n.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--high-quality", type=int, default=90)
    parser.add_argument("--comp-quality", type=int, default=30)
    parser.add_argument("--frame-width", type=int, default=1280)
    parser.add_argument("--frame-height", type=int, default=720)
    parser.add_argument("--comp-width", type=int, default=640)
    parser.add_argument("--comp-height", type=int, default=360)
    return parser.parse_args()


def main():
    args = parse_args()
    data_root = Path(args.data_root).expanduser()
    ensure_parent(args.output)
    teacher_model, edge_model, device = load_yolo_models(args.teacher_model, args.edge_model, args.device)
    print(f"Using device: {device}")

    scenes = sorted([p for p in data_root.iterdir() if p.is_dir()])
    if not scenes:
        raise FileNotFoundError(f"No UAV/VisDrone scenes found under {data_root}")

    frames = []
    for stream_id, scene_dir in enumerate(tqdm(scenes, desc="Extracting UAV features")):
        df = process_scene(scene_dir, stream_id, teacher_model, edge_model, args)
        if not df.empty:
            frames.append(df)

    if not frames:
        raise RuntimeError("No features were extracted.")
    pd.concat(frames, ignore_index=True).to_csv(args.output, index=False)
    print(f"Saved features to {args.output}")


if __name__ == "__main__":
    main()
