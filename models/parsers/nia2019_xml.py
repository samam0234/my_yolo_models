"""
NIA2019 침입(Trespass) XML 파서

기존 어노테이션은 매우 sparse(희소)합니다:
- 하나의 전역 침입 <event> 시간 창
- 하나의 <object> (person_1):
  - **단 1개의 키포인트**(x, y) — 특정 키프레임 1곳에만 기록됨
  - 하나 이상의 <action> 구간 (walking, pulling 등)
- 풍부한 메타데이터 (장소, 시간대, 계절, 인물 정보 등)

이 파서는 XML을 깔끔한 dataclass로 변환하여,
이벤트 시간 창 + 키포인트를 YOLO + RNN + LLM을 위한 **약지도 학습 seed**로 활용할 수 있게 해줍니다.
"""

from __future__ import annotations

import os
import re
import glob
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Any
from pathlib import Path


@dataclass
class Keypoint:
    x: float
    y: float
    keyframe: int   # 이 키포인트가 기록된 프레임 인덱스


@dataclass
class PersonAction:
    action_name: str
    frame_ranges: List[Tuple[int, int]] = field(default_factory=list)  # (시작 프레임, 종료 프레임) 목록


@dataclass
class TrespassEvent:
    event_name: str = "trespass"
    start_time: str = ""          # 예: "00:04:44.9"
    duration: str = ""            # 예: "00:00:10.9"
    start_frame: Optional[int] = None
    end_frame: Optional[int] = None


@dataclass
class PersonObject:
    name: str = "person_1"
    keypoint: Optional[Keypoint] = None
    actions: List[PersonAction] = field(default_factory=list)


@dataclass
class NIAAnnotation:
    xml_path: str
    video_filename: str
    # 나중에 실제 .mp4를 찾을 수 있도록 상대 scene 디렉토리를 저장
    scene_dir: str

    width: int
    height: int
    fps: float
    total_frames: int

    event: TrespassEvent
    person: PersonObject

    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def video_path_candidates(self) -> List[str]:
        """작업 공간 루트 기준으로 해당 mp4가 있을 수 있는 경로 후보 목록"""
        base = self.scene_dir
        name = self.video_filename
        return [
            os.path.join(base, name),
            os.path.join(base, name.replace(".mp4", "_cam01.mp4")),  # 안전장치
        ]


def _parse_time_to_seconds(t: str) -> float:
    """'00:05:21.5' 또는 '05:21.5' 형식의 시간을 초(float)로 변환"""
    parts = list(map(float, t.strip().split(":")))
    if len(parts) == 3:
        h, m, s = parts
        return h * 3600 + m * 60 + s
    elif len(parts) == 2:
        m, s = parts
        return m * 60 + s
    return parts[0]


def _seconds_to_frame(seconds: float, fps: float) -> int:
    """초 단위 시간을 프레임 번호로 변환"""
    return int(round(seconds * fps))


def _find_text(root: ET.Element, path: str, default: str = "") -> str:
    """XML에서 지정 경로의 텍스트를 안전하게 추출"""
    el = root.find(path)
    return el.text.strip() if el is not None and el.text else default


def load_annotation(xml_path: str) -> NIAAnnotation:
    """단일 NIA2019 XML 파일을 구조화된 NIAAnnotation 객체로 파싱합니다."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 기본 영상 정보 파싱
    filename = _find_text(root, "filename")
    size = root.find("size")
    width = int(_find_text(size, "width", "0") or 0)
    height = int(_find_text(size, "height", "0") or 0)

    header = root.find("header") or ET.Element("header")
    fps = float(_find_text(header, "fps", "30") or 30)
    total_frames = int(_find_text(header, "frames", "0") or 0)
    duration_str = _find_text(header, "duration", "")

    # 이벤트 정보
    ev = root.find("event") or ET.Element("event")
    event = TrespassEvent(
        event_name=_find_text(ev, "eventname", "trespass"),
        start_time=_find_text(ev, "starttime"),
        duration=_find_text(ev, "duration"),
    )

    # header의 fps를 이용해 이벤트의 프레임 범위 계산
    if event.start_time:
        start_sec = _parse_time_to_seconds(event.start_time)
        dur_sec = _parse_time_to_seconds(event.duration) if event.duration else 0
        event.start_frame = _seconds_to_frame(start_sec, fps)
        event.end_frame = _seconds_to_frame(start_sec + dur_sec, fps)

    # 객체 정보 (대부분 1개)
    obj_el = root.find("object")
    person = PersonObject()
    if obj_el is not None:
        person.name = _find_text(obj_el, "objectname", "person_1")

        # 단일 키포인트 (매우 sparse함!)
        pos = obj_el.find("position")
        if pos is not None:
            kf = int(_find_text(pos, "keyframe", "0") or 0)
            kp_el = pos.find("keypoint")
            if kp_el is not None:
                x = float(_find_text(kp_el, "x", "0"))
                y = float(_find_text(kp_el, "y", "0"))
                person.keypoint = Keypoint(x=x, y=y, keyframe=kf)

        # 액션 정보 (여러 개 있을 수 있음)
        for act_el in obj_el.findall("action"):
            aname = _find_text(act_el, "actionname")
            if not aname:
                continue
            pa = PersonAction(action_name=aname)
            for fr in act_el.findall("frame"):
                start = int(_find_text(fr, "start", "0") or 0)
                end = int(_find_text(fr, "end", str(start)) or start)
                pa.frame_ranges.append((start, end))
            person.actions.append(pa)

    # 메타데이터 (header 필드 + source)
    meta: Dict[str, Any] = {}
    for tag in ["inout", "location", "season", "weather", "time", "population", "character"]:
        val = _find_text(header, tag)
        if val:
            meta[tag] = val

    source = root.find("source")
    if source is not None:
        meta["database"] = _find_text(source, "database")
        meta["annotation"] = _find_text(source, "annotation")

    # scene 디렉토리 (xml과 mp4가 함께 있는 폴더)
    scene_dir = str(Path(xml_path).parent)

    return NIAAnnotation(
        xml_path=xml_path,
        video_filename=filename,
        scene_dir=scene_dir,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        event=event,
        person=person,
        metadata=meta,
    )


def discover_all_annotations(root_dir: str = ".") -> List[NIAAnnotation]:
    """
    작업 공간을 탐색하여 part*/outsidedoor_*_complete/ 아래의 모든 NIA2019 XML을 찾습니다.
    scene 순으로 정렬된 파싱된 어노테이션 목록을 반환합니다.
    """
    pattern = os.path.join(root_dir, "part*", "outsidedoor_*_complete", "*", "*.xml")
    xml_paths = sorted(glob.glob(pattern))
    annotations: List[NIAAnnotation] = []
    for p in xml_paths:
        try:
            ann = load_annotation(p)
            annotations.append(ann)
        except Exception as e:
            print(f"[경고] 파싱 실패: {p} → {e}")
    return annotations


def get_event_clip_summary(ann: NIAAnnotation) -> str:
    """침입 이벤트에 대한 사람이 읽기 쉬운 한 줄 요약을 반환합니다."""
    loc = ann.metadata.get("location", "?")
    time_of_day = ann.metadata.get("time", "?")
    season = ann.metadata.get("season", "?")
    char = ann.metadata.get("character", "?")
    actions = ", ".join(a.action_name for a in ann.person.actions) or "unknown"
    return (
        f"{ann.video_filename} | {loc} {time_of_day} {season} | "
        f"char={char} | event={ann.event.start_time}~{ann.event.duration} | "
        f"actions=[{actions}] | keypoint={ann.person.keypoint}"
    )


if __name__ == "__main__":
    # 직접 실행 시 간단한 자체 테스트
    anns = discover_all_annotations(".")
    print(f"{len(anns)}개의 어노테이션을 찾았습니다.\n")
    for ann in anns[:5]:
        print(get_event_clip_summary(ann))
    if anns:
        print("\n--- 첫 번째 객체 전체 예시 ---")
        ex = anns[0]
        print("이벤트 프레임 범위:", ex.event.start_frame, "-", ex.event.end_frame)
        print("키포인트:", ex.person.keypoint)
        print("액션 목록:", [(a.action_name, a.frame_ranges) for a in ex.person.actions])
        print("메타데이터:", ex.metadata)
