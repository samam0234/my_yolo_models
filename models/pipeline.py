"""
침입자 식별 통합 파이프라인

프론트엔드에서 호출하기 위한 단일 진입점입니다.
YOLO 검출 → (선택) RNN 보조 → LLM 분석을 한 번에 수행합니다.

사용 예:
    from models.pipeline import analyze_media

    result = analyze_media("uploads/test.mp4", user_prompt="울타리 넘는 사람 찾아줘")
    print(result["llm_analysis"]["summary"])
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from models.llm_analysis.analyzer import AnalyzerConfig, TrespassAnalyzer
from models.yolo.inference import detect_image, detect_video, draw_detections

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def analyze_media(
    source_path: str,
    model_path: str = "yolov8n.pt",
    device: str = "0",
    conf: float = 0.25,
    video_frames: int = 8,
    user_prompt: str = "",
    scene_metadata: Optional[dict[str, Any]] = None,
    llm_config: Optional[AnalyzerConfig] = None,
    save_annotated_image: Optional[str] = None,
    include_bbox_images: bool = True,
) -> dict[str, Any]:
    """
    이미지 또는 영상에 대해 YOLO 검출 + LLM 침입 분석을 수행합니다.

    Args:
        source_path: 이미지/영상 파일 경로
        model_path: YOLO 가중치 (.pt)
        device: cuda 디바이스 또는 cpu
        conf: 검출 confidence 임계값
        video_frames: 영상 샘플 프레임 수
        user_prompt: 사용자 추가 지시 (프론트엔드 입력)
        scene_metadata: 장소·시간대 등 메타데이터
        llm_config: LLM 백엔드 설정
        save_annotated_image: 이미지 입력 시 bbox 주석 저장 경로 (로컬 파일)
        include_bbox_images: True면 API 응답에 bbox가 그려진 JPEG base64 포함

    Returns:
        detection, llm_analysis, prompts 등을 포함한 통합 결과 dict
    """
    path = Path(source_path)
    if not path.is_file():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {source_path}")

    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        detection = detect_image(
            str(path), model_path, device, conf,
            include_annotated=include_bbox_images,
        )
        if save_annotated_image and detection["detections"]:
            draw_detections(str(path), detection["detections"], save_annotated_image)
            detection["annotated_image_path"] = save_annotated_image
    elif suffix in VIDEO_EXTENSIONS:
        detection = detect_video(
            str(path), model_path, device, conf, video_frames,
            include_annotated=include_bbox_images,
        )
    else:
        raise ValueError(f"지원하지 않는 파일 형식: {suffix}")

    analyzer = TrespassAnalyzer(llm_config)
    llm_result = analyzer.analyze(
        detection,
        user_context=user_prompt,
        scene_metadata=scene_metadata,
    )

    return {
        "source": str(path),
        "source_type": detection["source_type"],
        "detection": detection,
        "llm_analysis": llm_result.to_dict(),
        "llm_raw": llm_result.raw_response,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="YOLO + LLM 침입자 식별 파이프라인")
    parser.add_argument("source", help="이미지 또는 영상 경로")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--prompt", default="", help="사용자 추가 프롬프트")
    parser.add_argument("--llm-backend", default="auto", choices=["auto", "ollama", "openai", "mock"])
    parser.add_argument("--llm-model", default="llama3.1")
    parser.add_argument("--output-image", default=None, help="주석 이미지 저장 경로")
    args = parser.parse_args()

    cfg = AnalyzerConfig(backend=args.llm_backend, model=args.llm_model)
    result = analyze_media(
        args.source,
        model_path=args.model,
        device=args.device,
        user_prompt=args.prompt,
        llm_config=cfg,
        save_annotated_image=args.output_image,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))