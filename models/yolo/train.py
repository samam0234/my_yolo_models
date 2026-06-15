"""
정식 YOLO 학습 스크립트 (Trespass Person Detection)

Weak Label Generator로 생성된 데이터(models/data/yolo_dataset)를 사용해
Ultralytics YOLO를 fine-tuning 합니다.

특징:
- 4K 감시 영상에 적합한 기본 설정
- Ultralytics config 파일 지원 (models/yolo/configs/)
- resume, validation-only, export 등 편의 기능
- 프로젝트 이름 자동 관리
- 학습 후 best 모델 경로 출력

실행 예시:

    # 가장 기본 (테스트 데이터셋으로 먼저 확인)
    python -m models.yolo.train --data models/data/yolo_dataset_test/data.yaml --epochs 10

    # 정식 weak label 데이터셋으로 학습
    python -m models.yolo.train --data models/data/yolo_dataset/data.yaml --epochs 80

    # config 파일 사용 (추천)
    python -m models.yolo.train --cfg models/yolo/configs/weak_person.yaml

    # resume
    python -m models.yolo.train --resume runs/yolo/trespass_person_weak/weights/last.pt

    # 검증만 하고 싶을 때
    python -m models.yolo.train --data ... --epochs 1 --validate-only
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

from ultralytics import YOLO


DEFAULT_PROJECT = "models/data/runs/yolo"


def load_config(cfg_path: Optional[str]) -> dict:
    """간단한 yaml config 로더 (ultralytics 스타일)."""
    if not cfg_path:
        return {}

    import yaml
    path = Path(cfg_path)
    if not path.exists():
        raise FileNotFoundError(f"Config 파일을 찾을 수 없습니다: {path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    print(f"[Config] {path} 로드됨")
    return cfg


def train_yolo(
    data_yaml: str,
    model: str = "yolov8n.pt",
    epochs: int = 60,
    imgsz: int = 1280,
    batch: int = 8,
    device: str = "0",
    project: str = DEFAULT_PROJECT,
    name: Optional[str] = None,
    resume: Optional[str] = None,
    cfg: Optional[str] = None,
    validate_only: bool = False,
    patience: int = 15,
    **extra_kwargs,
):
    """YOLO 학습 실행 (정식 버전)."""

    # 이름 자동 생성
    if name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        name = f"trespass_person_weak_{timestamp}"

    print("\n" + "=" * 70)
    print("[YOLO Fine-tuning] Trespass Weak Supervision")
    print(f"  data       : {data_yaml}")
    print(f"  model      : {model}")
    print(f"  epochs     : {epochs}")
    print(f"  imgsz      : {imgsz}")
    print(f"  batch      : {batch}")
    print(f"  device     : {device}")
    print(f"  project    : {project}")
    print(f"  run name   : {name}")
    print(f"  resume     : {resume}")
    print(f"  cfg        : {cfg}")
    print("=" * 70 + "\n")

    # Config 파일 병합 (CLI 인자가 우선)
    config_args = load_config(cfg)
    # 기본값 병합 (CLI > config > function default)
    imgsz = config_args.get("imgsz", imgsz)
    epochs = config_args.get("epochs", epochs)
    batch = config_args.get("batch", batch)
    patience = config_args.get("patience", patience)

    # 모델 로드
    yolo_model = YOLO(resume) if resume else YOLO(model)

    train_kwargs = dict(
        data=data_yaml,
        epochs=epochs if not validate_only else 1,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        patience=patience,
        # 4K 감시 영상에 비교적 잘 맞는 augmentation (너무 aggressive하지 않게)
        mosaic=0.7,
        mixup=0.1,
        copy_paste=0.1,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        **config_args,
        **extra_kwargs,
    )

    if validate_only:
        print("[모드] Validation only (1 epoch + val)")
        train_kwargs["epochs"] = 1
        # 학습 없이 바로 val
        results = yolo_model.val(data=data_yaml, imgsz=imgsz, batch=batch, device=device)
    else:
        if resume:
            print("[모드] Resume training")
        results = yolo_model.train(**train_kwargs)

    # 결과 출력
    print("\n" + "=" * 70)
    print("[학습 완료]")
    if hasattr(results, "best"):
        best_path = Path(results.best)
        print(f"  Best weights : {best_path}")
        print(f"  Last weights : {best_path.parent / 'last.pt'}")

        # 간단한 추가 정보
        if (best_path.parent / "results.csv").exists():
            print(f"  results.csv  : {best_path.parent / 'results.csv'}")

    print(f"  runs 폴더    : {Path(project) / name}")
    print("=" * 70)

    return results


def export_model(
    weights_path: str,
    fmt: str = "onnx",
    imgsz: int = 1280,
    device: str = "0",
) -> str:
    """
    학습된 YOLO 가중치를 ONNX 등 배포용 포맷으로보냅니다.

    Args:
        weights_path: .pt 가중치 경로
        fmt: onnx | torchscript | engine 등 (ultralytics export 형식)
        imgsz: 추론 입력 크기
        device:보내기 디바이스

    Returns:
        보낸 파일 경로
    """
    model = YOLO(weights_path)
    out = model.export(format=fmt, imgsz=imgsz, device=device)
    print(f"[보내기 완료] {out}")
    return str(out)


def main():
    parser = argparse.ArgumentParser(
        description="Trespass Weak Supervision YOLO 학습 (정식 버전)"
    )
    parser.add_argument("--data", default="models/data/yolo_dataset/data.yaml",
                        help="YOLO data.yaml 경로")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="시작 모델 (yolov8n.pt, yolov8s.pt, yolov8m.pt 등)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="입력 이미지 크기 (4K 데이터라 1280~1600 추천)")
    parser.add_argument("--batch", type=int, default=6, help="배치 크기 (GPU 메모리에 맞게)")
    parser.add_argument("--device", default="0", help="cuda device 번호 또는 cpu")
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=None, help="실험 이름 (없으면 자동 생성)")
    parser.add_argument("--cfg", default=None,
                        help="추가 설정 yaml 파일 (models/yolo/configs/ 안에 있는 것 사용)")
    parser.add_argument("--resume", default=None, help="last.pt 경로 (학습 재개)")
    parser.add_argument("--validate-only", action="store_true",
                        help="학습 없이 validation만 수행")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--export", default=None, metavar="FMT",
                        help="학습 후 가중치보내기 (onnx, torchscript 등)")
    parser.add_argument("--export-only", default=None,
                        help="학습 없이 기존 weights만보내기 (예: runs/.../best.pt)")

    args = parser.parse_args()

    if args.export_only:
        export_model(args.export_only, fmt=args.export or "onnx", imgsz=args.imgsz, device=args.device)
        return

    train_yolo(
        data_yaml=args.data,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        resume=args.resume,
        cfg=args.cfg,
        validate_only=args.validate_only,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
