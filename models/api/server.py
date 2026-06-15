"""
침입자 식별 API 서버 (프론트엔드 연동용)

FastAPI로 YOLO + LLM 파이프라인을 HTTP 엔드포인트로 노출합니다.
frontend/ 폴더의 웹 페이지에서 이 API를 호출하면 됩니다.

실행:
    python -m models.api.server
    python -m models.api.server --port 8000 --model yolov8n.pt
"""

from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from models.llm_analysis.analyzer import AnalyzerConfig
from models.pipeline import analyze_media
from models.yolo.inference import detect_image, detect_video

UPLOAD_DIR = Path("models/data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_DIST = FRONTEND_DIR / "dist"

app = FastAPI(
    title="침입자 식별 API",
    description="YOLO 검출 + LLM 분석 파이프라인",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 서버 전역 설정 (CLI로 덮어쓸 수 있음)
_server_model = "yolov8n.pt"
_server_device = "0"


def _save_upload(upload: UploadFile) -> Path:
    """업로드 파일을 임시 저장하고 경로를 반환합니다."""
    suffix = Path(upload.filename or "file").suffix or ".bin"
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest


def _frontend_index() -> Path | None:
    """React 빌드(dist) 우선, 없으면 None."""
    dist_index = FRONTEND_DIST / "index.html"
    if dist_index.is_file():
        return dist_index
    return None


@app.get("/")
async def serve_frontend():
    """React 빌드된 프론트엔드 (frontend/dist)."""
    index = _frontend_index()
    if index is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": "frontend/dist 가 없습니다. frontend/ 에서 npm run build 를 실행하세요.",
                "dev_hint": "개발 시: cd frontend && npm run dev (http://localhost:5173)",
            },
        )
    return FileResponse(index)


if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


@app.get("/health")
def health() -> dict[str, str]:
    """서버 상태 확인."""
    return {"status": "ok", "model": _server_model, "device": _server_device}


@app.post("/detect/image")
async def api_detect_image(
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    device: Optional[str] = Form(None),
    conf: float = Form(0.25),
    include_bbox_images: str = Form("true"),
) -> JSONResponse:
    """이미지 업로드 → YOLO 사람 검출만 수행."""
    path = _save_upload(file)
    try:
        result = detect_image(
            str(path),
            model_path=model or _server_model,
            device=device or _server_device,
            conf=conf,
            include_annotated=include_bbox_images.lower() in ("true", "1", "yes"),
        )
        return JSONResponse(content=result)
    finally:
        path.unlink(missing_ok=True)


@app.post("/detect/video")
async def api_detect_video(
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    device: Optional[str] = Form(None),
    conf: float = Form(0.25),
    num_frames: int = Form(8),
    include_bbox_images: str = Form("true"),
) -> JSONResponse:
    """영상 업로드 → 샘플 프레임 YOLO 검출."""
    path = _save_upload(file)
    try:
        result = detect_video(
            str(path),
            model_path=model or _server_model,
            device=device or _server_device,
            conf=conf,
            num_frames=num_frames,
            include_annotated=include_bbox_images.lower() in ("true", "1", "yes"),
        )
        return JSONResponse(content=result)
    finally:
        path.unlink(missing_ok=True)


@app.post("/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    prompt: str = Form(""),
    model: Optional[str] = Form(None),
    device: Optional[str] = Form(None),
    conf: float = Form(0.25),
    num_frames: int = Form(8),
    llm_backend: str = Form("auto"),
    llm_model: str = Form("llama3.1"),
    location: str = Form(""),
    time_of_day: str = Form(""),
    include_bbox_images: str = Form("true"),
) -> JSONResponse:
    """
    이미지/영상 업로드 → YOLO 검출 + LLM 침입자 분석 (프론트엔드 메인 엔드포인트).
    """
    path = _save_upload(file)
    try:
        metadata: dict[str, Any] = {}
        if location:
            metadata["location"] = location
        if time_of_day:
            metadata["time"] = time_of_day

        llm_cfg = AnalyzerConfig(backend=llm_backend, model=llm_model)
        result = analyze_media(
            str(path),
            model_path=model or _server_model,
            device=device or _server_device,
            conf=conf,
            video_frames=num_frames,
            user_prompt=prompt,
            scene_metadata=metadata or None,
            llm_config=llm_cfg,
            include_bbox_images=include_bbox_images.lower() in ("true", "1", "yes"),
        )
        return JSONResponse(content=result)
    finally:
        path.unlink(missing_ok=True)


def main():
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="침입자 식별 API 서버")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    global _server_model, _server_device
    _server_model = args.model
    _server_device = args.device

    print(f"API 서버: http://{args.host}:{args.port}")
    if _frontend_index():
        print(f"  웹 UI  : http://{args.host}:{args.port}/  (React 빌드)")
    else:
        print("  웹 UI  : npm run build 후 제공 · 개발: cd frontend && npm run dev")
    print(f"  모델   : {_server_model}, 디바이스: {_server_device}")
    print("  API    : GET /health, POST /analyze, POST /detect/image, POST /detect/video")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()