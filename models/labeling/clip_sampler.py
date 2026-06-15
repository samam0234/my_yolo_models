"""
이벤트 시간 창 기반 클립/프레임 샘플러 (Phase 2 보조)

trespass_events.csv 또는 NIAAnnotation에서 이벤트 구간(event_start_frame ~ event_end_frame)을
읽어 학습·추론에 사용할 프레임 인덱스 목록을 생성합니다.

weak_label_generator가 단일 keypoint 프레임만 쓰는 것과 달리,
이 모듈은 이벤트 전체 구간에서 균등 샘플링하거나 action 구간을 반영할 수 있습니다.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import pandas as pd

from models.parsers.nia2019_xml import NIAAnnotation, discover_all_annotations, load_annotation
from models.utils.video import resolve_video_path, sample_frames_evenly


@dataclass
class ClipSample:
    """하나의 이벤트에서 샘플링된 클립 정보"""

    scene: str
    video: str
    xml_path: str
    video_path: str | None
    event_start_frame: int
    event_end_frame: int
    keypoint_frame: int | None
    keypoint_xy: tuple[float, float] | None
    frame_indices: list[int] = field(default_factory=list)
    actions: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _row_to_clip_sample(row: pd.Series, frames_per_event: int, step: int | None) -> ClipSample:
    """CSV 행 하나를 ClipSample으로 변환합니다."""
    start = int(row["event_start_frame"])
    end = int(row["event_end_frame"])
    kp_frame = int(row["keypoint_frame"]) if pd.notna(row.get("keypoint_frame")) else None
    kp_xy = None
    if pd.notna(row.get("keypoint_x")) and pd.notna(row.get("keypoint_y")):
        kp_xy = (float(row["keypoint_x"]), float(row["keypoint_y"]))

    if step is not None and step > 0:
        indices = list(range(start, end + 1, step))
    else:
        indices = sample_frames_evenly(start, end, frames_per_event)
        if kp_frame is not None and kp_frame not in indices:
            indices.append(kp_frame)
            indices = sorted(set(indices))

    video = str(row["video"])
    xml_path = str(row["xml_path"])

    return ClipSample(
        scene=str(row["scene"]),
        video=video,
        xml_path=xml_path,
        video_path=resolve_video_path(video, xml_path=xml_path),
        event_start_frame=start,
        event_end_frame=end,
        keypoint_frame=kp_frame,
        keypoint_xy=kp_xy,
        frame_indices=indices,
        actions=str(row.get("actions", "")),
        metadata={
            "location": row.get("location", ""),
            "time": row.get("time", ""),
            "season": row.get("season", ""),
            "character": row.get("character", ""),
        },
    )


def sample_clips_from_csv(
    events_csv: str = "models/data/trespass_events.csv",
    frames_per_event: int = 5,
    step: int | None = None,
    limit: int | None = None,
) -> list[ClipSample]:
    """
    trespass_events.csv에서 이벤트별 프레임 샘플 목록을 생성합니다.

    Args:
        events_csv: 이벤트 CSV 경로
        frames_per_event: 이벤트 구간당 균등 샘플 개수 (step이 None일 때)
        step: 고정 프레임 간격 샘플링 (지정 시 frames_per_event 무시)
        limit: 처리할 최대 이벤트 수
    """
    df = pd.read_csv(events_csv)
    df = df.dropna(subset=["event_start_frame", "event_end_frame"])
    if limit:
        df = df.head(limit)

    return [_row_to_clip_sample(row, frames_per_event, step) for _, row in df.iterrows()]


def sample_clips_from_annotation(
    ann: NIAAnnotation,
    frames_per_event: int = 5,
) -> ClipSample:
    """단일 NIAAnnotation에서 ClipSample을 생성합니다."""
    start = ann.event.start_frame or 0
    end = ann.event.end_frame or start
    kp = ann.person.keypoint
    indices = sample_frames_evenly(start, end, frames_per_event)
    if kp and kp.keyframe not in indices:
        indices.append(kp.keyframe)
        indices = sorted(set(indices))

    return ClipSample(
        scene=Path(ann.scene_dir).name,
        video=ann.video_filename,
        xml_path=ann.xml_path,
        video_path=resolve_video_path(ann.video_filename, xml_path=ann.xml_path, scene_dir=ann.scene_dir),
        event_start_frame=start,
        event_end_frame=end,
        keypoint_frame=kp.keyframe if kp else None,
        keypoint_xy=(kp.x, kp.y) if kp else None,
        frame_indices=indices,
        actions="|".join(a.action_name for a in ann.person.actions),
        metadata=dict(ann.metadata),
    )


def iter_clip_frames(sample: ClipSample) -> Iterator[tuple[int, Any]]:
    """
    ClipSample에 담긴 프레임 인덱스를 실제 영상에서 순회합니다.

    Yields:
        (프레임 인덱스, BGR 이미지)
    """
    from models.utils.video import extract_frame

    if not sample.video_path:
        return

    for idx in sample.frame_indices:
        frame = extract_frame(sample.video_path, idx)
        if frame is not None:
            yield idx, frame


def export_clip_manifest(
    samples: list[ClipSample],
    output_path: str = "models/data/clip_manifest.csv",
) -> str:
    """샘플링 결과를 CSV 매니페스트로 저장합니다."""
    rows = []
    for s in samples:
        for fi in s.frame_indices:
            rows.append({
                "scene": s.scene,
                "video": s.video,
                "xml_path": s.xml_path,
                "video_path": s.video_path or "",
                "frame_idx": fi,
                "event_start": s.event_start_frame,
                "event_end": s.event_end_frame,
                "keypoint_frame": s.keypoint_frame,
                "actions": s.actions,
            })
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    return str(out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="이벤트 구간 기반 프레임 샘플링")
    parser.add_argument("--events", default="models/data/trespass_events.csv")
    parser.add_argument("--frames", type=int, default=5, help="이벤트당 샘플 프레임 수")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", default="models/data/clip_manifest.csv")
    args = parser.parse_args()

    clips = sample_clips_from_csv(args.events, frames_per_event=args.frames, limit=args.limit)
    path = export_clip_manifest(clips, args.output)
    found = sum(1 for c in clips if c.video_path)
    print(f"클립 {len(clips)}개, 영상 발견 {found}개, 매니페스트: {path}")