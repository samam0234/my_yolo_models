"""
테스트 전용 스크립트: Weak Label Generator 검증용

목적:
- 실제 전체 데이터를 돌리기 전에 작은 샘플로 weak labeling이 잘 동작하는지 빠르게 확인
- 매칭 품질(키포인트와 detection의 일치율, 거리, confidence 등) 리포트 출력
- 생성된 라벨 파일 포맷 검증
- 디버그 이미지도 함께 생성해서 시각적으로 확인 가능

사용법 (프로젝트 루트에서):

    # 가장 안전한 기본 테스트 (5개만, 디버그 이미지 포함)
    python -m models.labeling.test_weak_label_generator

    # 조금 더 많이 보고 싶을 때
    python -m models.labeling.test_weak_label_generator --limit 20

    # 모델 변경해서 테스트
    python -m models.labeling.test_weak_label_generator --limit 10 --model yolov8m.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd

from models.labeling.weak_label_generator import generate_weak_labels


def validate_yolo_labels(label_dir: Path) -> Dict:
    """생성된 YOLO 라벨 파일 몇 개를 파싱해서 포맷이 올바른지 검사."""
    label_files = list(label_dir.rglob("*.txt"))
    if not label_files:
        return {"valid": 0, "total": 0, "errors": ["라벨 파일이 하나도 없습니다."]}

    errors = []
    valid_count = 0

    for lbl in label_files[:min(30, len(label_files))]:  # 최대 30개만 샘플 검사
        try:
            content = lbl.read_text(encoding="utf-8").strip()
            if not content:
                errors.append(f"{lbl.name}: 비어 있음")
                continue

            parts = content.split()
            if len(parts) != 5:
                errors.append(f"{lbl.name}: 필드 수 오류 ({len(parts)}개)")
                continue

            cls_id, cx, cy, w, h = parts
            cx, cy, w, h = map(float, (cx, cy, w, h))

            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                errors.append(f"{lbl.name}: 정규화 값 범위 오류 (cx={cx}, cy={cy}, w={w}, h={h})")
                continue

            if int(cls_id) != 0:
                errors.append(f"{lbl.name}: class id가 0이 아님 (현재는 person만 지원)")
                continue

            valid_count += 1
        except Exception as e:
            errors.append(f"{lbl.name}: 파싱 실패 - {e}")

    return {
        "valid": valid_count,
        "total_checked": min(30, len(label_files)),
        "total_files": len(label_files),
        "errors": errors[:10],  # 너무 많으면 10개까지만
    }


def run_test(
    limit: int = 5,
    model_name: str = "yolov8n.pt",
    device: str = "0",
    max_dist: float = 380.0,
    output_dir: str = "models/data/yolo_dataset_test",
) -> None:
    print("=" * 60)
    print("Weak Label Generator 테스트 모드")
    print(f"  limit     = {limit}")
    print(f"  model     = {model_name}")
    print(f"  device    = {device}")
    print(f"  max_dist  = {max_dist}")
    print(f"  output    = {output_dir}")
    print("=" * 60)

    # 강제로 debug=True + 작은 limit으로 안전하게 실행
    stats = generate_weak_labels(
        events_csv="models/data/trespass_events.csv",
        output_dir=output_dir,
        model_name=model_name,
        device=device,
        limit=limit,
        max_distance=max_dist,
        train_ratio=0.8,
        save_debug_images=True,
        debug_dir=str(Path(output_dir) / "debug"),
    )

    print("\n[생성 통계]")
    print(f"  생성된 라벨 수 : {stats['total_generated']}")
    print(f"  스킵된 이벤트  : {stats['skipped']}")
    print(f"  Train / Val    : {stats['train']} / {stats['val']}")
    print(f"  데이터셋 위치  : {stats['dataset_dir']}")

    # 라벨 포맷 검증
    label_dir = Path(output_dir) / "labels"
    validation = validate_yolo_labels(label_dir)

    print("\n[라벨 포맷 검증]")
    print(f"  전체 라벨 파일 수 : {validation['total_files']}")
    print(f"  검사한 파일 수    : {validation['total_checked']}")
    print(f"  정상 파일 수      : {validation['valid']}")

    if validation["errors"]:
        print("  발견된 문제점:")
        for err in validation["errors"]:
            print(f"    - {err}")
    else:
        print("  ✅ 포맷 검사 통과 (샘플)")

    # 요약 CSV 분석 (생성된 데이터 품질 파악)
    summary_path = Path(output_dir) / "generation_summary.csv"
    if summary_path.exists():
        df = pd.read_csv(summary_path)
        if len(df) > 0:
            print("\n[매칭 품질 요약]")
            print(f"  평균 detection confidence : {df['det_conf'].mean():.3f}")
            print(f"  평균 keypoint 거리        : {df['match_dist'].mean():.1f} px")
            inside_rate = df["inside"].mean() * 100 if "inside" in df.columns else 0
            print(f"  keypoint가 bbox 내부 비율 : {inside_rate:.1f}%")
            print(f"  최고/최저 거리            : {df['match_dist'].max():.1f} / {df['match_dist'].min():.1f} px")

    print("\n" + "=" * 60)
    print("테스트 완료!")
    print(f"디버그 이미지는 다음 위치에서 확인하세요: {Path(output_dir) / 'debug'}")
    print("정식으로 전체 데이터를 생성하려면:")
    print(f"  python -m models.labeling.weak_label_generator --limit 100 --debug")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Weak Label Generator 테스트 (안전한 소량 실행 + 품질 리포트)"
    )
    parser.add_argument("--limit", type=int, default=5, help="처리할 이벤트 수 (기본 5개, 매우 빠름)")
    parser.add_argument("--model", default="yolov8n.pt", help="사용할 YOLO 모델")
    parser.add_argument("--device", default="0", help="device (0=GPU, cpu)")
    parser.add_argument("--max-dist", type=float, default=380.0, help="keypoint 매칭 최대 허용 거리(px)")
    parser.add_argument(
        "--output",
        default="models/data/yolo_dataset_test",
        help="테스트 결과 저장 위치 (기본: yolo_dataset_test)",
    )

    args = parser.parse_args()

    run_test(
        limit=args.limit,
        model_name=args.model,
        device=args.device,
        max_dist=args.max_dist,
        output_dir=args.output,
    )
