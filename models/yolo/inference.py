"""
YOLO 추론 모듈 (이미지 / 영상)

프론트엔드 및 LLM 분석 파이프라인에서 사용합니다.
학습된 가중치(.pt) 또는 사전학습 모델로 사람(person)을 검출하고 JSON 직렬화 가능한 결과를 반환합니다.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment]

from models.utils.video import extract_frame, get_video_info, sample_frames_evenly
from models.yolo.bbox import annotate_image_detections, annotate_video_frame, draw_boxes_on_frame


def _resolve_device(device: str) -> str:
    """CUDA 미지원 환경이면 cpu로 자동 전환합니다."""
    if device in ("cpu", "CPU", ""):
        return "cpu"
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
    except Exception:
        return "cpu"
    return device


def _parse_results(results: Any, img_w: int, img_h: int) -> list[dict[str, Any]]:
    """Ultralytics Results를 프론트엔드·LLM용 dict 목록으로 변환합니다."""
    detections: list[dict[str, Any]] = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            detections.append({
                "class_id": cls_id,
                "class_name": "person",
                "confidence": round(conf, 4),
                "bbox": {
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                },
                "bbox_normalized": {
                    "cx": round(((x1 + x2) / 2) / img_w, 6),
                    "cy": round(((y1 + y2) / 2) / img_h, 6),
                    "w": round((x2 - x1) / img_w, 6),
                    "h": round((y2 - y1) / img_h, 6),
                },
            })
    return detections


def load_detector(model_path: str = "yolov8n.pt", device: str = "0") -> Any:
    """YOLO 모델을 로드합니다."""
    if YOLO is None:
        raise RuntimeError("ultralytics 가 필요합니다: pip install ultralytics")
    return YOLO(model_path)


def detect_image(
    image_path: str,
    model_path: str = "yolov8n.pt",
    device: str = "0",
    conf: float = 0.25,
    classes: list[int] | None = None,
    include_annotated: bool = False,
    annotate_max_width: int = 1280,
) -> dict[str, Any]:
    """
    단일 이미지에서 사람을 검출합니다.

    Returns:
        detections, 이미지 크기, 원본 경로 등을 담은 dict
    """
    if cv2 is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다.")

    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")

    frame = cv2.imread(str(path))  # type: ignore[union-attr, call-arg]
    if frame is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {image_path}")

    h, w = frame.shape[:2]
    effective_device = _resolve_device(device)
    model = load_detector(model_path, effective_device)
    cls_filter = classes if classes is not None else [0]

    results = model(frame, classes=cls_filter, device=effective_device, conf=conf, verbose=False)
    detections = _parse_results(results, w, h)

    result: dict[str, Any] = {
        "source": str(path),
        "source_type": "image",
        "width": w,
        "height": h,
        "model": model_path,
        "device": effective_device,
        "detection_count": len(detections),
        "detections": detections,
    }

    if include_annotated and detections:
        b64 = annotate_image_detections(str(path), detections, max_width=annotate_max_width)
        if b64:
            result["annotated_image_base64"] = b64

    return result


def detect_video(
    video_path: str,
    model_path: str = "yolov8n.pt",
    device: str = "0",
    conf: float = 0.25,
    num_frames: int = 8,
    start_frame: int | None = None,
    end_frame: int | None = None,
    include_annotated: bool = False,
    annotate_max_width: int = 1280,
) -> dict[str, Any]:
    """
    영상에서 균등 샘플링한 프레임들에 대해 사람 검출을 수행합니다.

    프론트엔드에서 업로드 영상 분석 시 사용합니다.
    """
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"영상을 찾을 수 없습니다: {video_path}")

    info = get_video_info(video_path)
    start = start_frame if start_frame is not None else 0
    end = end_frame if end_frame is not None else max(0, info["total_frames"] - 1)
    frame_indices = sample_frames_evenly(start, end, num_frames)

    effective_device = _resolve_device(device)
    model = load_detector(model_path, effective_device)

    frame_results: list[dict[str, Any]] = []
    total_dets = 0

    for idx in frame_indices:
        frame = extract_frame(video_path, idx)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        results = model(frame, classes=[0], device=effective_device, conf=conf, verbose=False)
        dets = _parse_results(results, w, h)
        total_dets += len(dets)
        entry: dict[str, Any] = {
            "frame_idx": idx,
            "detection_count": len(dets),
            "detections": dets,
        }
        if include_annotated and dets:
            b64 = annotate_video_frame(frame, dets, max_width=annotate_max_width)
            if b64:
                entry["annotated_image_base64"] = b64
        frame_results.append(entry)

    return {
        "source": video_path,
        "source_type": "video",
        "width": info["width"],
        "height": info["height"],
        "fps": info["fps"],
        "total_frames": info["total_frames"],
        "sampled_frames": frame_indices,
        "model": model_path,
        "device": effective_device,
        "detection_count": total_dets,
        "frame_results": frame_results,
    }


def draw_detections(
    image_path: str,
    detections: list[dict[str, Any]],
    output_path: str,
) -> str:
    """검출 결과를 이미지에 그려 파일로 저장합니다."""
    if cv2 is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다.")

    frame = cv2.imread(image_path)  # type: ignore[union-attr, call-arg]
    if frame is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {image_path}")

    annotated = draw_boxes_on_frame(frame, detections)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), annotated)  # type: ignore[union-attr, call-arg]
    return str(out)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="YOLO 이미지/영상 추론")
    parser.add_argument("source", help="이미지 또는 영상 경로")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--frames", type=int, default=8, help="영상 샘플 프레임 수")
    parser.add_argument("--output", default=None, help="주석 이미지 저장 경로 (이미지 입력 시)")
    args = parser.parse_args()

    src = Path(args.source)
    if src.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        result = detect_video(str(src), args.model, args.device, args.conf, args.frames)
    else:
        result = detect_image(str(src), args.model, args.device, args.conf)
        if args.output and result["detections"]:
            draw_detections(str(src), result["detections"], args.output)
            print(f"주석 이미지: {args.output}")

    print(json.dumps(result, ensure_ascii=False, indent=2))