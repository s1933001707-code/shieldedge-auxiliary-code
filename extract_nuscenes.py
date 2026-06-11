import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from feature_utils import compressed_restored_frame, ensure_parent, iou_recall_accuracy, jpeg_size_kb, load_yolo_models

try:
    from nuscenes.nuscenes import NuScenes
except ImportError as exc:
    raise ImportError("Install nuscenes-devkit to run this script.") from exc


DEFAULT_SENSORS = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]


def update_covisibility(nusc, sample, sensors, co_visible_count, visible_count):
    cam_visible_tokens = {i: set() for i in range(len(sensors))}
    for stream_id, cam_name in enumerate(sensors):
        cam_token = sample["data"][cam_name]
        try:
            _, boxes, _ = nusc.get_sample_data(cam_token)
            for box in boxes:
                ann = nusc.get("sample_annotation", box.token)
                cam_visible_tokens[stream_id].add(ann["instance_token"])
            visible_count[stream_id] += len(cam_visible_tokens[stream_id])
        except Exception:
            continue

    for i in range(len(sensors)):
        for j in range(len(sensors)):
            if i != j:
                co_visible_count[i, j] += len(cam_visible_tokens[i].intersection(cam_visible_tokens[j]))


def extract_features(args, teacher_model, edge_model):
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=args.verbose)
    frame_size = (args.frame_width, args.frame_height)
    comp_size = (args.comp_width, args.comp_height)
    prev_grays = {cam: None for cam in args.sensors}
    records = []
    global_frame_idx = 0
    n_cams = len(args.sensors)
    co_visible_count = np.zeros((n_cams, n_cams), dtype=np.float64)
    visible_count = np.zeros(n_cams, dtype=np.float64)

    scenes = nusc.scene[: args.max_scenes] if args.max_scenes else nusc.scene
    for scene in tqdm(scenes, desc="Extracting nuScenes features"):
        sample_token = scene["first_sample_token"]
        frames_in_scene = 0
        while sample_token:
            sample = nusc.get("sample", sample_token)
            if args.covis_output:
                update_covisibility(nusc, sample, args.sensors, co_visible_count, visible_count)

            for stream_id, cam_name in enumerate(args.sensors):
                cam_data = nusc.get("sample_data", sample["data"][cam_name])
                img_path = Path(args.dataroot) / cam_data["filename"]
                raw_frame = cv2.imread(str(img_path))
                if raw_frame is None:
                    continue

                frame = cv2.resize(raw_frame, frame_size)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev_grays[cam_name] is None:
                    prev_grays[cam_name] = gray
                frame_diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_grays[cam_name].astype(np.float32))))
                prev_grays[cam_name] = gray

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
            frames_in_scene += 1
            if args.max_frames_per_scene and frames_in_scene >= args.max_frames_per_scene:
                break
            sample_token = sample["next"]

    if args.covis_output:
        denom = np.maximum(visible_count[:, None], 1.0)
        covis = co_visible_count / denom
        np.fill_diagonal(covis, 1.0)
        ensure_parent(args.covis_output)
        np.save(args.covis_output, np.clip(covis, 0.0, 1.0))

    return pd.DataFrame(records)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--output", default="results/nuscenes_sync_features.csv")
    parser.add_argument("--covis-output", default="results/nuscenes_covis.npy")
    parser.add_argument("--teacher-model", default="yolov8x.pt")
    parser.add_argument("--edge-model", default="yolov8n.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sensors", nargs="+", default=DEFAULT_SENSORS)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--max-frames-per-scene", type=int, default=None)
    parser.add_argument("--high-quality", type=int, default=90)
    parser.add_argument("--comp-quality", type=int, default=30)
    parser.add_argument("--frame-width", type=int, default=1280)
    parser.add_argument("--frame-height", type=int, default=720)
    parser.add_argument("--comp-width", type=int, default=640)
    parser.add_argument("--comp-height", type=int, default=360)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_parent(args.output)
    teacher_model, edge_model, device = load_yolo_models(args.teacher_model, args.edge_model, args.device)
    print(f"Using device: {device}")
    df = extract_features(args, teacher_model, edge_model)
    if df.empty:
        raise RuntimeError("No features were extracted.")
    df.to_csv(args.output, index=False)
    print(f"Saved features to {args.output}")
    if args.covis_output:
        print(f"Saved covisibility matrix to {args.covis_output}")


if __name__ == "__main__":
    main()
