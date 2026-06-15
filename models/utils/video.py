"""
영상 처리 공통 유틸리티

프로젝트 전반에서 반복되던 영상 경로 탐색·프레임 추출 로직을 한곳에 모았습니다.
weak_label_generator, visualize, inference, tracklet_extractor 등에서 공통 사용합니다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Generator, Iterator, Optional

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore


def resolve_video_path(
    video_filename: str,
    xml_path: str | None = None,
    scene_dir: str | None = None,
) -> str | None:
    """
    영상 파일명과 힌트 경로를 이용해 실제 mp4 전체 경로를 찾습니다.

    탐색 순서:
    1. xml_path 또는 scene_dir 기준 동일 폴더
    2. 프로젝트 루트의 part1~part5 재귀 탐색
    3. 현재 작업 디렉토리 전체 재귀 탐색
    """
    candidates: list[Path] = []
    cleaned = video_filename.replace("_cam01", "").replace("_cam02", "")

    if xml_path:
        try:
            p = Path(xml_path)
            if not p.is_absolute():
                p = (Path.cwd() / p).resolve()
            xml_dir = p.parent
            candidates.append(xml_dir / video_filename)
            candidates.append(xml_dir / cleaned)
        except Exception:
            pass

    if scene_dir:
        base = Path(scene_dir)
        if not base.is_absolute():
            base = (Path.cwd() / base).resolve()
        candidates.append(base / video_filename)
        candidates.append(base / cleaned)

    try:
        root = Path(__file__).resolve().parents[2]
    except Exception:
        root = Path.cwd()

    for part in ("part1", "part2", "part3", "part4", "part5"):
        part_base = root / part
        if part_base.exists():
            for name in (video_filename, cleaned):
                for hit in part_base.rglob(name):
                    candidates.append(hit)

    for name in (video_filename, cleaned):
        for hit in Path.cwd().rglob(name):
            candidates.append(hit)

    seen: set[str] = set()
    for c in candidates:
        try:
            rp = c.resolve()
            key = str(rp)
            if key not in seen and rp.is_file():
                return key
            seen.add(key)
        except Exception:
            if c.is_file():
                return str(c)
    return None


def get_video_info(video_path: str) -> dict[str, Any]:
    """영상 메타데이터(해상도, fps, 총 프레임 수)를 반환합니다."""
    if cv2 is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다.")

    cap = cv2.VideoCapture(video_path)  # type: ignore[union-attr, call-arg]
    if not cap.isOpened():  # type: ignore[union-attr]
        raise FileNotFoundError(f"영상을 열 수 없습니다: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # type: ignore[union-attr, call-arg]
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # type: ignore[union-attr, call-arg]
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)  # type: ignore[union-attr, call-arg]
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)  # type: ignore[union-attr, call-arg]
    cap.release()  # type: ignore[union-attr, call-arg]

    return {
        "path": video_path,
        "width": w,
        "height": h,
        "fps": fps,
        "total_frames": total,
    }


def extract_frame(video_path: str, frame_idx: int) -> Optional[Any]:
    """지정 프레임 인덱스의 이미지(numpy BGR)를 반환합니다. 실패 시 None."""
    if cv2 is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다.")

    cap = cv2.VideoCapture(video_path)  # type: ignore[union-attr, call-arg]
    if not cap.isOpened():  # type: ignore[union-attr]
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))  # type: ignore[union-attr, call-arg]
    ret, frame = cap.read()  # type: ignore[union-attr, call-arg]
    cap.release()  # type: ignore[union-attr, call-arg]
    return frame if ret else None


def extract_frames_in_range(
    video_path: str,
    start_frame: int,
    end_frame: int,
    step: int = 1,
) -> Generator[tuple[int, Any], None, None]:
    """
    [start_frame, end_frame] 구간에서 step 간격으로 프레임을 순차 추출합니다.

    Yields:
        (프레임 인덱스, BGR 이미지)
    """
    if cv2 is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다.")

    cap = cv2.VideoCapture(video_path)  # type: ignore[union-attr, call-arg]
    if not cap.isOpened():  # type: ignore[union-attr]
        return

    start = max(0, start_frame)
    end = max(start, end_frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)  # type: ignore[union-attr, call-arg]

    for idx in range(start, end + 1, max(1, step)):
        if idx != start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)  # type: ignore[union-attr, call-arg]
        ret, frame = cap.read()  # type: ignore[union-attr, call-arg]
        if not ret or frame is None:
            break
        yield idx, frame

    cap.release()  # type: ignore[union-attr, call-arg]


def sample_frames_evenly(
    start_frame: int,
    end_frame: int,
    num_samples: int,
) -> list[int]:
    """구간 내에서 균등 간격으로 프레임 인덱스 목록을 생성합니다."""
    if num_samples <= 0:
        return []
    start = max(0, start_frame)
    end = max(start, end_frame)
    span = end - start
    if span <= 0 or num_samples == 1:
        return [start]
    step = span / (num_samples - 1)
    return [int(round(start + i * step)) for i in range(num_samples)]


def save_frame(frame: Any, output_path: str, quality: int = 92) -> str:
    """프레임을 JPEG로 저장하고 경로를 반환합니다."""
    if cv2 is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(  # type: ignore[union-attr, call-arg]
        str(path),
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, quality],  # type: ignore[union-attr, call-arg]
    )
    return str(path)