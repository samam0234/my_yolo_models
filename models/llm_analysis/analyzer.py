"""
LLM 침입자 분석기

Ollama(로컬) 또는 OpenAI 호환 API로 프롬프트를 전송하고
구조화된 침입 분석 결과를 반환합니다.
LLM을 사용할 수 없을 때는 규칙 기반 fallback으로 동작합니다.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from models.llm_analysis.prompt_builder import build_trespass_analysis_prompt


@dataclass
class AnalyzerConfig:
    """LLM 분석기 설정"""

    backend: str = "auto"           # auto | ollama | openai | mock
    model: str = "llama3.1"         # Ollama 모델명 또는 API 모델명
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    temperature: float = 0.2
    timeout_sec: float = 120.0


@dataclass
class TrespassAnalysisResult:
    """구조화된 침입 분석 결과"""

    is_trespasser: bool = False
    confidence: float = 0.0
    summary: str = ""
    behavior_notes: list[str] = field(default_factory=list)
    intent_signals: list[str] = field(default_factory=list)
    risk_level: str = "low"
    recommended_action: str = ""
    raw_response: str = ""
    backend_used: str = "mock"

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_trespasser": self.is_trespasser,
            "confidence": self.confidence,
            "summary": self.summary,
            "behavior_notes": self.behavior_notes,
            "intent_signals": self.intent_signals,
            "risk_level": self.risk_level,
            "recommended_action": self.recommended_action,
            "backend_used": self.backend_used,
        }


def _extract_json_from_text(text: str) -> dict[str, Any]:
    """LLM 응답 텍스트에서 JSON 블록을 추출합니다."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


def _rule_based_fallback(detection_result: dict[str, Any]) -> TrespassAnalysisResult:
    """
    LLM 없이 YOLO 검출 수만으로 간단 판단 (개발·테스트용).
    """
    count = detection_result.get("detection_count", 0)
    source_type = detection_result.get("source_type", "image")

    if source_type == "video":
        frames = detection_result.get("frame_results", [])
        frames_with_person = sum(1 for f in frames if f.get("detection_count", 0) > 0)
        ratio = frames_with_person / max(len(frames), 1)
        is_trespass = ratio >= 0.3 and count > 0
        conf = min(0.9, 0.4 + ratio * 0.5)
        summary = (
            f"영상 {len(frames)}프레임 중 {frames_with_person}프레임에서 사람 검출. "
            + ("침입 의심." if is_trespass else "침입 징후 미약.")
        )
    else:
        is_trespass = count > 0
        conf = 0.75 if count == 1 else (0.5 if count > 1 else 0.1)
        summary = f"이미지에서 사람 {count}명 검출. " + (
            "침입자 가능성 있음." if is_trespass else "검출된 사람 없음."
        )

    return TrespassAnalysisResult(
        is_trespasser=is_trespass,
        confidence=round(conf, 2),
        summary=summary,
        behavior_notes=["규칙 기반 fallback 분석 (LLM 미연결)"],
        intent_signals=[],
        risk_level="high" if is_trespass and conf > 0.7 else ("medium" if is_trespass else "low"),
        recommended_action="LLM 연결 후 재분석 권장" if is_trespass else "추가 조치 불필요",
        raw_response="",
        backend_used="mock",
    )


def _call_ollama(prompts: dict[str, str], config: AnalyzerConfig) -> str:
    """Ollama /api/chat 호출."""
    import urllib.request

    payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": prompts["system"]},
            {"role": "user", "content": prompts["user"]},
        ],
        "stream": False,
        "options": {"temperature": config.temperature},
    }
    url = f"{config.ollama_base_url.rstrip('/')}/api/chat"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=config.timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body.get("message", {}).get("content", "")


def _call_openai_compatible(prompts: dict[str, str], config: AnalyzerConfig) -> str:
    """OpenAI 호환 /chat/completions 호출."""
    import urllib.request

    payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": prompts["system"]},
            {"role": "user", "content": prompts["user"]},
        ],
        "temperature": config.temperature,
    }
    url = f"{config.openai_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.openai_api_key}",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=config.timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def _resolve_backend(config: AnalyzerConfig) -> str:
    if config.backend != "auto":
        return config.backend

    try:
        import urllib.request
        urllib.request.urlopen(
            f"{config.ollama_base_url.rstrip('/')}/api/tags",
            timeout=3,
        )
        return "ollama"
    except Exception:
        pass

    if config.openai_api_key:
        return "openai"
    return "mock"


class TrespassAnalyzer:
    """YOLO 검출 결과 → LLM 침입 분석 파이프라인."""

    def __init__(self, config: Optional[AnalyzerConfig] = None):
        self.config = config or AnalyzerConfig()

    def analyze(
        self,
        detection_result: dict[str, Any],
        user_context: str = "",
        scene_metadata: Optional[dict[str, Any]] = None,
        rnn_scores: Optional[dict[str, float]] = None,
    ) -> TrespassAnalysisResult:
        """
        검출 결과를 LLM에 보내 침입자 여부를 분석합니다.
        LLM 실패 시 규칙 기반 fallback으로 대체합니다.
        """
        prompts = build_trespass_analysis_prompt(
            detection_result, user_context, scene_metadata, rnn_scores
        )
        backend = _resolve_backend(self.config)

        if backend == "mock":
            return _rule_based_fallback(detection_result)

        try:
            if backend == "ollama":
                raw = _call_ollama(prompts, self.config)
            else:
                raw = _call_openai_compatible(prompts, self.config)

            parsed = _extract_json_from_text(raw)
            if not parsed:
                fb = _rule_based_fallback(detection_result)
                fb.behavior_notes.append(f"LLM JSON 파싱 실패, fallback 사용")
                fb.raw_response = raw
                fb.backend_used = backend
                return fb

            return TrespassAnalysisResult(
                is_trespasser=bool(parsed.get("is_trespasser", False)),
                confidence=float(parsed.get("confidence", 0.5)),
                summary=str(parsed.get("summary", "")),
                behavior_notes=list(parsed.get("behavior_notes", [])),
                intent_signals=list(parsed.get("intent_signals", [])),
                risk_level=str(parsed.get("risk_level", "medium")),
                recommended_action=str(parsed.get("recommended_action", "")),
                raw_response=raw,
                backend_used=backend,
            )
        except Exception as exc:
            fb = _rule_based_fallback(detection_result)
            fb.behavior_notes.append(f"LLM 호출 실패 ({backend}): {exc}")
            fb.backend_used = "mock"
            return fb