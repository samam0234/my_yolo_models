"""
LLM 프롬프트 빌더

YOLO 검출 결과·영상 메타데이터·사용자 추가 맥락을 조합해
침입자 식별·행동 분석용 한국어 프롬프트를 생성합니다.
"""

from __future__ import annotations

import json
from typing import Any, Optional


SYSTEM_PROMPT = """당신은 CCTV 감시 영상 보안 분석 전문가입니다.
YOLO 객체 검출 결과를 바탕으로 침입자(무단 출입자) 여부와 행동 특이점을 분석합니다.

반드시 아래 JSON 형식으로만 응답하세요 (다른 텍스트 없이):
{
  "is_trespasser": true 또는 false,
  "confidence": 0.0~1.0,
  "summary": "한 문장 요약 (한국어)",
  "behavior_notes": ["행동 특이점1", "행동 특이점2"],
  "intent_signals": ["의도 추정 근거1"],
  "risk_level": "low" | "medium" | "high",
  "recommended_action": "권장 조치 (한국어)"
}
"""


def _summarize_detections(detection_result: dict[str, Any]) -> str:
    """검출 결과를 LLM이 읽기 쉬운 텍스트로 요약합니다."""
    source_type = detection_result.get("source_type", "unknown")

    if source_type == "image":
        count = detection_result.get("detection_count", 0)
        dets = detection_result.get("detections", [])
        lines = [f"- 이미지 1장, 검출된 사람: {count}명"]
        for i, d in enumerate(dets[:5], 1):
            b = d["bbox"]
            lines.append(
                f"  {i}. 신뢰도 {d['confidence']:.2f}, "
                f"bbox=({b['x1']:.0f},{b['y1']:.0f})~({b['x2']:.0f},{b['y2']:.0f})"
            )
        return "\n".join(lines)

    if source_type == "video":
        frames = detection_result.get("frame_results", [])
        total = detection_result.get("detection_count", 0)
        sampled = detection_result.get("sampled_frames", [])
        lines = [
            f"- 영상 샘플 프레임 {len(sampled)}장 (인덱스: {sampled})",
            f"- 전체 검출 수: {total}",
        ]
        for fr in frames[:6]:
            lines.append(
                f"  프레임 {fr['frame_idx']}: 사람 {fr['detection_count']}명"
            )
        return "\n".join(lines)

    return json.dumps(detection_result, ensure_ascii=False, indent=2)


def build_trespass_analysis_prompt(
    detection_result: dict[str, Any],
    user_context: str = "",
    scene_metadata: Optional[dict[str, Any]] = None,
    rnn_scores: Optional[dict[str, float]] = None,
) -> dict[str, str]:
    """
    침입자 분석용 system/user 프롬프트 쌍을 생성합니다.

    Returns:
        {"system": ..., "user": ...}
    """
    meta_lines = []
    if scene_metadata:
        for k, v in scene_metadata.items():
            if v:
                meta_lines.append(f"- {k}: {v}")

    rnn_text = ""
    if rnn_scores:
        rnn_text = (
            "\n\n[RNN 시퀀스 분류 보조 점수]\n"
            + json.dumps(rnn_scores, ensure_ascii=False)
        )

    user_parts = [
        "## 분석 요청",
        "아래 YOLO 검출 결과를 보고 이 영상/이미지에 침입자(무단 출입자)가 있는지 판단하세요.",
        "",
        "## 검출 요약",
        _summarize_detections(detection_result),
    ]

    if meta_lines:
        user_parts += ["", "## 장면 메타데이터"] + meta_lines

    if user_context.strip():
        user_parts += ["", "## 사용자 추가 맥락", user_context.strip()]

    if rnn_text:
        user_parts.append(rnn_text)

    user_parts += [
        "",
        "## 판단 기준 힌트",
        "- 감시 구역 경계(울타리, 출입문) 근처에 사람이 있으면 침입 의심",
        "- 검출 신뢰도가 낮거나 사람이 없으면 is_trespasser=false",
        "- 여러 프레임에서 일관되게 사람이 검출되면 confidence를 높게",
        "- climbwall, pulling 등 침입 행동 메타데이터가 있으면 참고",
    ]

    return {
        "system": SYSTEM_PROMPT,
        "user": "\n".join(user_parts),
    }


def build_simple_user_prompt(
    detection_result: dict[str, Any],
    custom_instruction: str,
) -> dict[str, str]:
    """
    프론트엔드에서 사용자가 직접 입력한 프롬프트를 덧붙이는 간단 버전.
    """
    base = build_trespass_analysis_prompt(detection_result)
    base["user"] += f"\n\n## 사용자 지시\n{custom_instruction}"
    return base