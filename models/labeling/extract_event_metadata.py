"""
XML 어노테이션을 이용해 모든 침입(trespass) 이벤트의 개요를 깔끔한 CSV/JSON으로 내보냅니다.

생성되는 테이블에는 다음 정보가 포함됩니다:
- 어떤 scene에 침입 이벤트가 있는지
- 정확한 이벤트 시간 창
- 사람이 수행한 행동(actions)
- 단일 키포인트 seed 정보
- 메타데이터 (장소, 시간대, 계절, 인물 등)

이 데이터를 보고 YOLO 학습을 위해 먼저 샘플링할 클립을 결정할 수 있습니다.
"""

import csv
import json
from pathlib import Path
from typing import List, Dict, Any

from models.parsers.nia2019_xml import discover_all_annotations, NIAAnnotation


def annotation_to_row(ann: NIAAnnotation) -> Dict[str, Any]:
    """NIAAnnotation 객체를 CSV/JSON 행(row) 형태의 딕셔너리로 변환합니다."""
    kp = ann.person.keypoint
    return {
        "scene": Path(ann.scene_dir).name,
        "video": ann.video_filename,
        "width": ann.width,
        "height": ann.height,
        "fps": ann.fps,
        "event_start_time": ann.event.start_time,
        "event_duration": ann.event.duration,
        "event_start_frame": ann.event.start_frame,
        "event_end_frame": ann.event.end_frame,
        "keypoint_frame": kp.keyframe if kp else None,
        "keypoint_x": kp.x if kp else None,
        "keypoint_y": kp.y if kp else None,
        "actions": "|".join(a.action_name for a in ann.person.actions),
        "location": ann.metadata.get("location", ""),
        "time": ann.metadata.get("time", ""),
        "season": ann.metadata.get("season", ""),
        "weather": ann.metadata.get("weather", ""),
        "character": ann.metadata.get("character", ""),
        "population": ann.metadata.get("population", ""),
        "xml_path": ann.xml_path,
    }


def export_event_table(output_dir: str = "models/data", fmt: str = "csv") -> str:
    """모든 어노테이션을 분석하여 이벤트 테이블을 CSV 또는 JSON 파일로 저장합니다."""
    anns = discover_all_annotations(".")
    rows = [annotation_to_row(a) for a in anns]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if fmt == "csv":
        out_path = out_dir / "trespass_events.csv"
        if rows:
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        print(f"{len(rows)}개의 이벤트를 내보냈습니다 → {out_path}")
        return str(out_path)

    elif fmt == "json":
        out_path = out_dir / "trespass_events.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(f"{len(rows)}개의 이벤트를 내보냈습니다 → {out_path}")
        return str(out_path)

    raise ValueError("fmt은 'csv' 또는 'json'이어야 합니다.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="XML 어노테이션에서 침입 이벤트 메타데이터를 CSV/JSON으로 추출합니다."
    )
    parser.add_argument(
        "--fmt", choices=["csv", "json", "both"], default="both",
        help="출력 형식 (기본: both)"
    )
    parser.add_argument(
        "--output-dir", default="models/data",
        help="결과 파일 저장 경로 (기본: models/data)"
    )
    args = parser.parse_args()

    if args.fmt in ("csv", "both"):
        export_event_table(output_dir=args.output_dir, fmt="csv")
    if args.fmt in ("json", "both"):
        export_event_table(output_dir=args.output_dir, fmt="json")
