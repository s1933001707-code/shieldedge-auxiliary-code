import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from feature_utils import compressed_restored_frame, ensure_parent, iou_recall_accuracy, jpeg_size_kb, load_yolo_models


DEFAULT_CAMERAS = [
    "ring_front_left",
    "ring_front_right",
    "ring_side_right",
    "ring_rear_right",
    "ring_rear_left",
    "ring_side_left",
]


def process_dataset(args, teacher_model, edge_model):
    data_root = Path(args.data_root).expanduser()
    log_ids = sorted([p for p in data_root.iterdir() if p.is_dir()])
    if not log_ids:
        raise FileNotFoundError(f"No Argoverse 2 logs found under {data_root}")

    records = []
    global_frame_idx = 0
    prev_grays = {cam: None for cam in args.cameras}
    frame_size = (args.frame_width, args.frame_height)
    comp_size = (args.comp_width, args.comp_height)

    for log_dir in tqdm(log_ids, desc="Extracting Argoverse 2 features"):
        cam_base = log_dir / "sensors" / "cameras"
        if not all((cam_base / cam).exists() for cam in args.cameras):
            continue

        cam_images = {}
        for cam in args.cameras:
            cam_images[cam] = sorted([p for p in (cam_base / cam).iterdir() if p.suffix.lower() == ".jpg"])
        min_frames = min(len(imgs) for imgs in cam_images.values())
        if min_frames < args.min_frames:
            continue
        min_frames = min(min_frames, args.max_frames_per_log)

        for frame_offset in range(min_frames):
            for stream_id, cam in enumerate(args.cameras):
                raw_frame = cv2.imread(str(cam_images[cam][frame_offset]))
                if raw_frame is None:
                    continue
                frame = cv2.resize(raw_frame, frame_size)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev_grays[cam] is None:
                    prev_grays[cam] = gray
                frame_diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_grays[cam].astype(np.float32))))
                prev_grays[cam] = gray

                edge_boxes = edge_model(frame, verbose=False)[0].boxes
                teacher_boxes = teacher_model(frame, verbose=False)[0].boxes
                restored = compressed_restored_frame(frame, args.comp_quality, comp_size, frame_size)
                comp_boxes = teacher_model(restored, verbose=False)[0].boxes
                size_high = jpeg_size_kb(frame, args.high_quality)
                size_comp = jpeg_size_kb(frame, args.comp_quality, comp_size)

                records.append({
                    "stream_id": stream_id,
                    "frame_id": global_frame_idx,
                    "frame_diff": frame_diff,
                    "edge_obj_count": int(len(edge_boxes)),
                    "size_high": float(size_high),
                    "size_comp": float(size_comp),
                    "size_drop": float(size_high - size_comp),
                    "acc_high": 1.0,
                    "acc_comp": iou_recall_accuracy(teacher_boxes, comp_boxes),
                })
            global_frame_idx += 1

    return pd.DataFrame(records)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default="results/av2_features.csv")
    parser.add_argument("--teacher-model", default="yolov8x.pt")
    parser.add_argument("--edge-model", default="yolov8n.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS)
    parser.add_argument("--min-frames", type=int, default=20)
    parser.add_argument("--max-frames-per-log", type=int, default=100)
    parser.add_argument("--high-quality", type=int, default=90)
    parser.add_argument("--comp-quality", type=int, default=30)
    parser.add_argument("--frame-width", type=int, default=1280)
    parser.add_argument("--frame-height", type=int, default=720)
    parser.add_argument("--comp-width", type=int, default=640)
    parser.add_argument("--comp-height", type=int, default=360)
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_parent(args.output)
    teacher_model, edge_model, device = load_yolo_models(args.teacher_model, args.edge_model, args.device)
    print(f"Using device: {device}")
    df = process_dataset(args, teacher_model, edge_model)
    if df.empty:
        raise RuntimeError("No features were extracted.")
    df.to_csv(args.output, index=False)
    print(f"Saved features to {args.output}")


if __name__ == "__main__":
    main()
