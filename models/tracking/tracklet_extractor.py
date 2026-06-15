"""
Tracklet 추출기 (Phase 4)

학습된 YOLO + Ultralytics 내장 tracker로 영상에서 사람 궤적(tracklet)을 추출합니다.
추출된 시퀀스는 RNN 행동 분류 또는 LLM 분석의 입력으로 사용할 수 있습니다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment]

from models.utils.video import get_video_info


def extract_tracklets(
    video_path: str,
    model_path: str = "yolov8n.pt",
    device: str = "0",
    tracker: str = "bytetrack.yaml",
    conf: float = 0.3,
    classes: list[int] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """
    영상 전체를 추적(track)하며 tracklet별 bbox 시퀀스를 수집합니다.

    Returns:
        tracklets: {track_id: [{frame, bbox, conf}, ...]}
        요약 통계
    """
    if YOLO is None:
        raise RuntimeError("ultralytics 가 필요합니다.")
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"영상을 찾을 수 없습니다: {video_path}")

    effective_device = device
    if device not in ("cpu", "CPU", ""):
        try:
            import torch
            if not torch.cuda.is_available():
                effective_device = "cpu"
        except Exception:
            effective_device = "cpu"

    info = get_video_info(video_path)
    model = YOLO(model_path)
    cls_filter = classes if classes is not None else [0]

    tracklets: dict[int, list[dict[str, Any]]] = {}
    frame_idx = 0

    for results in model.track(
        source=video_path,
        tracker=tracker,
        classes=cls_filter,
        conf=conf,
        device=effective_device,
        persist=persist,
        stream=True,
        verbose=False,
    ):
        if results.boxes is None:
            frame_idx += 1
            continue

        for box in results.boxes:
            if box.id is None:
                continue
            tid = int(box.id[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf_val = float(box.conf[0])
            entry = {
                "frame": frame_idx,
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "confidence": round(conf_val, 4),
            }
            tracklets.setdefault(tid, []).append(entry)

        frame_idx += 1

    summary = {
        "video": video_path,
        "width": info["width"],
        "height": info["height"],
        "fps": info["fps"],
        "total_frames": info["total_frames"],
        "model": model_path,
        "tracker": tracker,
        "track_count": len(tracklets),
        "tracklets": {str(k): v for k, v in tracklets.items()},
    }
    return summary


def save_tracklets(data: dict[str, Any], output_dir: str = "models/data/tracklets") -> str:
    """tracklet 결과를 JSON 파일로 저장합니다."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(data["video"]).stem
    out_path = out_dir / f"{stem}_tracklets.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return str(out_path)


def tracklet_to_feature_sequence(tracklet: list[dict[str, Any]]) -> list[list[float]]:
    """
    단일 tracklet을 RNN 입력용 정규화 피처 시퀀스로 변환합니다.
    각 스텝: [cx_norm, cy_norm, w_norm, h_norm, confidence]
    """
    if not tracklet:
        return []

    # bbox 기준으로 영상 크기 추정 (tracklet에는 없으므로 픽셀 좌표 그대로 상대 비율화)
    max_x = max(t["bbox"][2] for t in tracklet)
    max_y = max(t["bbox"][3] for t in tracklet)
    max_x = max(max_x, 1.0)
    max_y = max(max_y, 1.0)

    seq = []
    for t in tracklet:
        x1, y1, x2, y2 = t["bbox"]
        cx = (x1 + x2) / 2 / max_x
        cy = (y1 + y2) / 2 / max_y
        w = (x2 - x1) / max_x
        h = (y2 - y1) / max_y
        seq.append([cx, cy, w, h, t["confidence"]])
    return seq


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLO + Tracker로 tracklet 추출")
    parser.add_argument("video", help="입력 영상 경로")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output-dir", default="models/data/tracklets")
    args = parser.parse_args()

    data = extract_tracklets(args.video, args.model, args.device)
    path = save_tracklets(data, args.output_dir)
    print(f"tracklet {data['track_count']}개 추출 → {path}")