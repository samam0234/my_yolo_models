"""
기존 XML 어노테이션이 실제로 어떤 신호를 주는지 이해하기 위한 시각화 유틸리티입니다.

각 영상에는 **단 1개의 키포인트**(특정 키프레임 1곳) + 이벤트/행동 시간 창만 존재하기 때문에,
이 도구를 사용하면 해당 키포인트가 실제 영상 프레임의 어느 위치에 있는지 정확히 확인할 수 있습니다.

이것은 약지도 학습(weak supervision) 전략을 설계하기 위한 기반입니다:
"이 단일 (x, y) 키포인트 + 시간 창을 어떻게 신뢰할 수 있는 사람 바운딩 박스로 변환할 수 있을까?"
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore

from models.parsers.nia2019_xml import NIAAnnotation, load_annotation


def _find_video_path(ann: NIAAnnotation) -> Optional[str]:
    """xml 파일과 같은 위치 또는 알려진 경로에서 실제 .mp4 영상을 찾습니다."""
    candidates = [
        os.path.join(ann.scene_dir, ann.video_filename),
    ]
    # 상위 폴더까지 한 단계 올라가서도 확인 (구조가 다를 경우 대비)
    candidates.append(os.path.join(os.path.dirname(ann.scene_dir), ann.video_filename))

    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def visualize_keypoint_on_keyframe(
    xml_path: str,
    output_dir: str = "models/data/debug",
    frame_offset: int = 0,   # 0 = XML에 기록된 정확한 키프레임을 사용
    box_size: int = 180,     # 키포인트 주변에 그릴 임시 박스 크기 (나중에 실제 detector 결과로 교체 예정)
    save: bool = True,
) -> Optional[str]:
    """
    XML에 기록된 키포인트가 있는 프레임을 추출하고 다음을 그립니다:
    - 키포인트 위치에 원(circle)
    - 키포인트 주변에 대략적인 바운딩 박스 (향후 YOLO bbox 시뮬레이션용)
    - 이벤트/액션 정보 텍스트

    저장된 디버그 이미지의 경로를 반환합니다. (영상을 찾을 수 없으면 None)
    """
    if cv2 is None:
        raise RuntimeError("OpenCV가 설치되어 있지 않습니다. 다음 명령으로 설치하세요: pip install opencv-python-headless")

    ann = load_annotation(xml_path)
    video_path = _find_video_path(ann)

    if not video_path:
        print(f"[오류] {xml_path} 에 해당하는 영상을 찾을 수 없습니다.")
        print("  시도한 scene 폴더:", ann.scene_dir)
        return None

    kp = ann.person.keypoint
    if kp is None:
        print("[경고] 이 어노테이션에 키포인트가 없습니다.")
        return None

    target_frame = kp.keyframe + frame_offset

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[오류] 영상을 열 수 없습니다: {video_path}")
        return None

    # 지정 프레임으로 이동 (seek)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_frame))
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print(f"[오류] 프레임 {target_frame} 을(를) 읽을 수 없습니다.")
        return None

    h, w = frame.shape[:2]

    # 키포인트 그리기
    cx, cy = int(kp.x), int(kp.y)
    cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
    cv2.circle(frame, (cx, cy), 20, (0, 255, 255), 2)

    # 임시 휴리스틱 박스 (추후 실제 detector 결과로 대체 예정)
    half = box_size // 2
    x1 = max(0, cx - half)
    y1 = max(0, cy - int(half * 1.6))  # 사람 키를 고려해 세로로 조금 더 길게
    x2 = min(w, cx + half)
    y2 = min(h, cy + int(half * 1.8))
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 화면에 정보 오버레이
    text_lines = [
        f"Scene: {Path(ann.scene_dir).name}",
        f"Frame: {target_frame} / {ann.total_frames}",
        f"Keypoint: ({cx}, {cy})",
        f"Event: {ann.event.start_time} ~ {ann.event.duration}",
    ]
    for i, line in enumerate(text_lines):
        cv2.putText(frame, line, (20, 40 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, line, (20, 40 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1, cv2.LINE_AA)

    # 액션 정보 표시
    if ann.person.actions:
        acts = ", ".join(a.action_name for a in ann.person.actions)
        cv2.putText(frame, f"Actions: {acts}", (20, 40 + len(text_lines) * 28 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

    # 이미지 저장
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"{Path(ann.scene_dir).name}_{Path(ann.video_filename).stem}_frame{target_frame}_keypoint.jpg"
    out_path = str(out_dir / out_name)
    cv2.imwrite(out_path, frame)
    print(f"[완료] 디버그 이미지 저장됨: {out_path}")
    return out_path


if __name__ == "__main__":
    # 예시: part5의 샘플 몇 개를 선택해서 시각화
    import glob

    samples = sorted(glob.glob("part5/outsidedoor_01_complete/*/*.xml"))[:2]
    for xml in samples:
        visualize_keypoint_on_keyframe(xml)
