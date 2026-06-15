"""
BBox 그리기 및 인코딩 유틸리티

이미지·영상 프레임에 YOLO 검출 bbox를 그려 base64 JPEG로 변환합니다.
프론트엔드 canvas 오버레이와 별도로, 백엔드에서도 주석 이미지를 생성할 수 있습니다.
"""

from __future__ import annotations

import base64
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None  # type: ignore
    np = None  # type: ignore

# BGR (OpenCV) — 프론트엔드 #2dd4a0 / #0b0f14 와 동일 톤
BOX_COLOR = (160, 212, 45)
LABEL_BG = (160, 212, 45)
TEXT_COLOR = (20, 15, 11)


def draw_boxes_on_frame(frame: Any, detections: list[dict[str, Any]]) -> Any:
    """numpy BGR 프레임에 bbox와 라벨을 그립니다."""
    if cv2 is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다.")

    out = frame.copy()
    for det in detections:
        b = det["bbox"]
        x1, y1 = int(b["x1"]), int(b["y1"])
        x2, y2 = int(b["x2"]), int(b["y2"])
        conf = det.get("confidence", 0)
        label = f"사람 {conf * 100:.0f}%"

        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, 2)  # type: ignore[union-attr, call-arg]
        ty = max(y1 - 8, 18)
        (tw, th), _ = cv2.getTextSize(  # type: ignore[union-attr, call-arg]
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2  # type: ignore[union-attr, call-arg]
        )
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), LABEL_BG, -1)  # type: ignore[union-attr, call-arg]
        cv2.putText(  # type: ignore[union-attr, call-arg]
            out, label, (x1 + 4, ty),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_COLOR, 2, cv2.LINE_AA,  # type: ignore[union-attr, call-arg]
        )
    return out


def resize_frame(frame: Any, max_width: int = 1280) -> Any:
    """전송·저장용으로 프레임 크기를 줄입니다."""
    if cv2 is None or np is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다.")

    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)  # type: ignore[union-attr, call-arg]


def frame_to_jpeg_base64(frame: Any, quality: int = 85, max_width: int = 1280) -> str:
    """BGR 프레임을 data URL 없이 raw base64 JPEG 문자열로 인코딩합니다."""
    if cv2 is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다.")

    resized = resize_frame(frame, max_width)
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])  # type: ignore[union-attr, call-arg]
    if not ok:
        raise ValueError("JPEG 인코딩 실패")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def annotate_image_detections(
    image_path: str,
    detections: list[dict[str, Any]],
    max_width: int = 1280,
) -> str | None:
    """이미지 파일에 bbox를 그려 base64 JPEG로 반환합니다. 검출 없으면 None."""
    if cv2 is None or not detections:
        return None

    frame = cv2.imread(image_path)  # type: ignore[union-attr, call-arg]
    if frame is None:
        return None
    annotated = draw_boxes_on_frame(frame, detections)
    return frame_to_jpeg_base64(annotated, max_width=max_width)


def annotate_video_frame(
    frame: Any,
    detections: list[dict[str, Any]],
    max_width: int = 1280,
) -> str | None:
    """영상 프레임(numpy)에 bbox를 그려 base64 JPEG로 반환합니다."""
    if not detections:
        return None
    annotated = draw_boxes_on_frame(frame, detections)
    return frame_to_jpeg_base64(annotated, max_width=max_width)