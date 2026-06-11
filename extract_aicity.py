import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from feature_utils import compressed_restored_frame, ensure_parent, iou_recall_accuracy, jpeg_size_kb, load_yolo_models


def process_camera(video_path, stream_id, teacher_model, edge_model, max_frames, skip_frames, frame_size, high_quality, comp_quality, comp_size):
    records = []
    prev_gray = None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return pd.DataFrame()

    cap.set(cv2.CAP_PROP_POS_FRAMES, skip_frames)
    frame_idx = 0
    while frame_idx < max_frames:
        ok, raw_frame = cap.read()
        if not ok:
            break

        frame = cv2.resize(raw_frame, frame_size)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            prev_gray = gray
        frame_diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
        prev_gray = gray

        edge_boxes = edge_model(frame, verbose=False)[0].boxes
        teacher_boxes = teacher_model(frame, verbose=False)[0].boxes
        restored = compressed_restored_frame(frame, comp_quality, comp_size, frame_size)
        comp_boxes = teacher_model(restored, verbose=False)[0].boxes

        size_high = jpeg_size_kb(frame, high_quality)
        size_comp = jpeg_size_kb(frame, comp_quality, comp_size)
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
        frame_idx += 1

    cap.release()
    return pd.DataFrame(records)


def infer_stream_id(video_path, fallback_id):
    parts = Path(video_path).parts
    scene = next((p for p in parts if p.startswith("S") and len(p) == 3), None)
    camera = next((p for p in parts if p.startswith("c") and len(p) == 4), None)
    if scene and camera:
        return f"{scene}_{camera}"
    return f"cam_{fallback_id}"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default="results/aicity_features.csv")
    parser.add_argument("--teacher-model", default="yolov8x.pt")
    parser.add_argument("--edge-model", default="yolov8n.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--skip-frames", type=int, default=100)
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
    output = Path(args.output)
    ensure_parent(str(output))
    teacher_model, edge_model, device = load_yolo_models(args.teacher_model, args.edge_model, args.device)
    print(f"Using device: {device}")

    videos = sorted(data_root.glob("**/vdo.avi"))
    if not videos:
        raise FileNotFoundError(f"No AI City videos found under {data_root}")

    frames = []
    frame_size = (args.frame_width, args.frame_height)
    comp_size = (args.comp_width, args.comp_height)
    for idx, video_path in enumerate(tqdm(videos, desc="Extracting AI City features")):
        stream_id = infer_stream_id(video_path, idx)
        df = process_camera(video_path, stream_id, teacher_model, edge_model, args.max_frames, args.skip_frames, frame_size, args.high_quality, args.comp_quality, comp_size)
        if not df.empty:
            frames.append(df)

    if not frames:
        raise RuntimeError("No features were extracted.")
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)
    print(f"Saved features to {output}")


if __name__ == "__main__":
    main()
