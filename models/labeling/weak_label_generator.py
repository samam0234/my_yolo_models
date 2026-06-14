"""
Weak Label Generator (Phase 2)

XML의 극도로 sparse한 정보(단 1개의 keypoint + event 시간 창)를 이용해
pretrained YOLO (사람 검출)로 실제 바운딩 박스를 찾아 YOLO 학습용 라벨을 자동 생성합니다.

전략 (현재 구현):
1. trespass_events.csv에서 각 이벤트의 keypoint_frame을 신뢰할 수 있는 seed로 사용
2. 해당 프레임에서 Ultralytics YOLO로 사람(person) 검출
3. 검출된 여러 사람 중 XML keypoint (x, y)와 가장 가까운 사람을 "침입자(trespasser)"로 선택
4. 선택된 bbox를 YOLO 포맷(정규화된 cx, cy, w, h)으로 저장
5. 학습용 이미지(프레임)도 함께 저장 → images/ + labels/ 구조 생성

생성되는 구조:
models/data/yolo_dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml

이후 ultralytics YOLO fine-tuning에 바로 사용할 수 있습니다.
"""

from __future__ import annotations

import sys
import shutil
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------
# 실행 환경 보정 (직접 실행해도 "from models.xxx" 가 동작하게 함)
# 이 블록은 모든 import보다 위에 있어야 타입체커/isort 경고가 나지 않습니다.
# 사용법:
#   - 권장: 프로젝트 루트에서
#       models\venv\Scripts\python.exe -m models.labeling.weak_label_generator ...
#   - 또는: python models/labeling/weak_label_generator.py (프로젝트 루트에서)
# ------------------------------------------------------------------
if __package__ in (None, ""):
    # 이 파일을 직접 python ...py 로 실행한 경우
    # __file__ = d:\trespass\models\labeling\weak_label_generator.py
    # project_root = d:\trespass
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
# ------------------------------------------------------------------

import pandas as pd
from tqdm import tqdm

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment]



def _resolve_video_path(xml_path: str, video_filename: str) -> str | None:
    """XML 경로( CSV에 기록된 상대경로 포함 )를 기준으로 실제 mp4 풀 경로를 찾습니다."""
    candidates: list[Path] = []

    # 1) CSV에 적힌 xml_path 를 최대한 살려서 해석
    try:
        p = Path(xml_path)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        xml_dir = p.parent
        candidates.append(xml_dir / video_filename)
        candidates.append(xml_dir / video_filename.replace("_cam01", "").replace("_cam02", ""))
    except Exception:
        pass

    # 2) 프로젝트 루트 기준으로도 시도 (part1, part2 ... 구조 대응)
    try:
        root = Path(__file__).resolve().parents[2]
    except Exception:
        root = Path.cwd()

    cleaned = video_filename.replace("_cam01", "").replace("_cam02", "")
    for part in ("part1", "part2", "part3", "part4", "part5"):
        base = root / part
        if base.exists():
            # 재귀적으로 같은 이름의 mp4 찾기 (scene 폴더 안에 있음)
            for name in (video_filename, cleaned):
                for hit in base.rglob(name):
                    candidates.append(hit)

    # 3) 현재 작업 디렉토리 전체에서도 filename으로 마지막 탐색
    for name in (video_filename, cleaned):
        for hit in Path.cwd().rglob(name):
            candidates.append(hit)

    # 중복 제거 + 존재하는 것만
    seen = set()
    for c in candidates:
        try:
            rp = c.resolve()
            if rp not in seen and rp.exists():
                return str(rp)
            seen.add(rp)
        except Exception:
            if c.exists():
                return str(c)
    return None


def _find_best_person_match(
    detections: list[dict[str, Any]],
    keypoint: tuple[float, float],
    max_distance: float = 300.0,
) -> dict[str, Any] | None:
    """
    검출된 사람들 중 keypoint와 가장 가까운 사람을 선택합니다.
    detections: [{"bbox": (x1,y1,x2,y2), "conf": float, ...}, ...]
    """
    if not detections:
        return None

    kx, ky = keypoint
    best = None
    best_dist = float("inf")

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        dist = ((cx - kx) ** 2 + (cy - ky) ** 2) ** 0.5

        # keypoint가 bbox 내부에 있으면 강력한 신호
        inside = (x1 <= kx <= x2) and (y1 <= ky <= y2)
        if inside:
            dist = dist * 0.3  # 내부에 있으면 거리 패널티 크게 낮춤

        if dist < best_dist and dist < max_distance:
            best_dist = dist
            best = det
            best["match_distance"] = dist
            best["keypoint_inside"] = inside

    return best


def _yolo_detection_to_label(det: dict[str, Any], img_w: int, img_h: int) -> str:
    """YOLO 검출 결과를 YOLO 라벨 문자열 (class cx cy w h) 로 변환."""
    x1, y1, x2, y2 = det["bbox"]
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    # class 0 = person (현재는 사람만 타겟)
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def generate_weak_labels(
    events_csv: str = "models/data/trespass_events.csv",
    output_dir: str = "models/data/yolo_dataset",
    model_name: str = "yolov8n.pt",
    device: str = "0",           # "0" = GPU, "cpu"
    limit: int | None = None,    # 테스트용으로 처음 N개만 처리
    frame_offset: int = 0,       # keypoint_frame 에서 약간 이동하고 싶을 때
    max_distance: float = 350.0,
    train_ratio: float = 0.85,
    save_debug_images: bool = False,
    debug_dir: str = "models/data/debug/weak_labels",
) -> dict[str, Any]:
    """
    메인 함수. CSV를 읽어 weak YOLO 라벨을 자동 생성합니다.
    """
    if cv2 is None:
        raise RuntimeError("opencv-python-headless 가 필요합니다: pip install opencv-python-headless")
    if YOLO is None:
        raise RuntimeError("ultralytics 가 필요합니다: pip install ultralytics")

    # 타입 체커를 위한 명시적 보증 (None 체크 후에도 Pylance가 가끔 경고함)
    assert YOLO is not None

    print(f"[1/5] 이벤트 메타데이터 로딩: {events_csv}")
    df = pd.read_csv(events_csv)

    # 유효한 keypoint가 있는 행만 사용
    df = df.dropna(subset=["keypoint_frame", "keypoint_x", "keypoint_y"])
    if limit:
        df = df.head(limit)
    print(f"  처리 대상 이벤트: {len(df)}개")

    # CUDA가 없는데 device=0 같은 값을 주면 ultralytics가 바로 죽으므로 미리 보정
    effective_device = device
    if device not in ("cpu", "CPU") and device != "":
        try:
            import torch
            if not torch.cuda.is_available():
                print("  [경고] CUDA 사용 불가 → device='cpu' 로 자동 전환합니다.")
                effective_device = "cpu"
        except Exception:
            effective_device = "cpu"

    print(f"[2/5] Pretrained YOLO 로딩: {model_name} (device={effective_device})")
    model = YOLO(model_name)

    out_root = Path(output_dir)
    images_dir = out_root / "images"
    labels_dir = out_root / "labels"
    for split in ["train", "val"]:
        (images_dir / split).mkdir(parents=True, exist_ok=True)
        (labels_dir / split).mkdir(parents=True, exist_ok=True)

    if save_debug_images:
        Path(debug_dir).mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    skipped = 0

    print("[3/5] Weak label 생성 중...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating labels"):
        scene = str(row["scene"])
        video = str(row["video"])
        xml_path = str(row["xml_path"])
        kp_frame = int(row["keypoint_frame"]) + frame_offset
        kx = float(row["keypoint_x"])
        ky = float(row["keypoint_y"])

        video_path = _resolve_video_path(xml_path, video)
        if not video_path or not Path(video_path).is_file():
            print(f"[스킵] 영상 없음: {video}")
            skipped += 1
            continue

        # 프레임 추출
        cap = cv2.VideoCapture(video_path)  # type: ignore[union-attr, call-arg]
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, kp_frame))  # type: ignore[union-attr, call-arg]
        ret, frame = cap.read()  # type: ignore[union-attr, call-arg]
        cap.release()  # type: ignore[union-attr, call-arg]

        if not ret or frame is None:
            print(f"[스킵] 프레임 추출 실패: {video} @ frame {kp_frame}")
            skipped += 1
            continue

        h, w = frame.shape[:2]

        # YOLO 추론 (person 클래스만)
        # ultralytics Results/Boxes 타입이 Pylance에서 자주 경고를 유발하므로 ignore 처리
        results = model(frame, classes=[0], device=effective_device, verbose=False)  # type: ignore[union-attr, arg-type]
        dets: list[dict[str, Any]] = []
        for r in results:  # type: ignore[union-attr]
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()  # type: ignore[index, union-attr]
                conf = float(box.conf[0])  # type: ignore[index, union-attr]
                dets.append({
                    "bbox": (x1, y1, x2, y2),
                    "conf": conf,
                })

        # Keypoint와 가장 잘 맞는 사람 선택
        best = _find_best_person_match(dets, (kx, ky), max_distance=max_distance)
        if best is None:
            skipped += 1
            continue

        # YOLO 라벨 생성
        label_str = _yolo_detection_to_label(best, w, h)

        # 파일명 규칙 (scene + video stem + frame)
        base_name = f"{scene}_{Path(video).stem}_f{kp_frame}"
        img_path = images_dir / "train" / f"{base_name}.jpg"   # 임시로 train에 넣고 나중에 split
        label_path = labels_dir / "train" / f"{base_name}.txt"

        # 이미지 저장 (jpg로 압축해서 저장)
        cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])  # type: ignore[union-attr, call-arg]
        with open(label_path, "w", encoding="utf-8") as f:
            f.write(label_str + "\n")

        records.append({
            "image": str(img_path.relative_to(out_root)),
            "label": str(label_path.relative_to(out_root)),
            "scene": scene,
            "frame": kp_frame,
            "keypoint": (kx, ky),
            "det_conf": best["conf"],
            "match_dist": best.get("match_distance", -1),
            "inside": best.get("keypoint_inside", False),
        })

        # 디버그 이미지 (선택)
        if save_debug_images:
            dbg = frame.copy()
            x1, y1, x2, y2 = best["bbox"]
            # opencv-python 타입 스텁이 불완전해서 Pylance 노란줄이 자주 뜹니다.
            cv2.rectangle(dbg, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)  # type: ignore[union-attr, call-arg]
            cv2.circle(dbg, (int(kx), int(ky)), 6, (0, 0, 255), -1)  # type: ignore[union-attr, call-arg]
            cv2.putText(dbg, f"conf={best['conf']:.2f} dist={best.get('match_distance', 0):.1f}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)  # type: ignore[union-attr, call-arg]
            cv2.imwrite(str(Path(debug_dir) / f"{base_name}_debug.jpg"), dbg)  # type: ignore[union-attr, call-arg]

    print(f"[4/5] 생성 완료. 유효 라벨: {len(records)}개, 스킵: {skipped}개")

    # Train / Val 분할 (scene 기준으로 최대한 분리)
    print("[5/5] Train/Val split 및 data.yaml 생성...")
    df_labels = pd.DataFrame(records)
    scenes = df_labels["scene"].unique()
    n_train = int(len(scenes) * train_ratio)
    train_scenes = set(scenes[:n_train])
    df_labels["split"] = df_labels["scene"].apply(lambda s: "train" if s in train_scenes else "val")

    # 실제 파일을 split 폴더로 이동
    for split in ["train", "val"]:
        split_imgs = images_dir / split
        split_labels = labels_dir / split
        split_imgs.mkdir(parents=True, exist_ok=True)
        split_labels.mkdir(parents=True, exist_ok=True)

    for _, r in df_labels.iterrows():
        src_img = out_root / r["image"]
        src_lbl = out_root / r["label"]
        split = r["split"]

        dst_img = images_dir / split / src_img.name
        dst_lbl = labels_dir / split / src_lbl.name

        if src_img != dst_img:
            shutil.move(str(src_img), str(dst_img))
        if src_lbl != dst_lbl:
            shutil.move(str(src_lbl), str(dst_lbl))

    # data.yaml 생성
    data_yaml = out_root / "data.yaml"
    data_yaml.write_text(
        f"""# Auto-generated weak supervision YOLO dataset
# Source: NIA2019 Trespass XML + pretrained YOLO person detection seeded by single keypoint

train: {str(images_dir / 'train')}
val: {str(images_dir / 'val')}

nc: 1
names: ['person']
""",
        encoding="utf-8",
    )

    # 요약 저장
    summary_path = out_root / "generation_summary.csv"
    df_labels.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"  data.yaml 저장: {data_yaml}")
    print(f"  요약 CSV: {summary_path}")
    print(f"  Train: {len(df_labels[df_labels.split == 'train'])} | Val: {len(df_labels[df_labels.split == 'val'])}")

    return {
        "total_generated": len(records),
        "skipped": skipped,
        "train": len(df_labels[df_labels.split == "train"]),
        "val": len(df_labels[df_labels.split == "val"]),
        "dataset_dir": str(out_root),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="XML keypoint + Pretrained YOLO로 weak YOLO 라벨 자동 생성",
        epilog=(
            "실행 예시 (PowerShell, d:\\trespass 프로젝트 루트 기준):\n"
            "  # 권장 (venv python 직접 지정)\n"
            "  models\\venv\\Scripts\\python.exe -m models.labeling.weak_label_generator --limit 5 --debug\n\n"
            "  # venv 활성화 후\n"
            "  models\\venv\\Scripts\\Activate.ps1\n"
            "  python -m models.labeling.weak_label_generator --limit 10\n\n"
            "  # GPU가 없거나 에러 날 때\n"
            "  models\\venv\\Scripts\\python.exe -m models.labeling.weak_label_generator --device cpu --limit 3"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--events", default="models/data/trespass_events.csv", help="이벤트 CSV 경로")
    parser.add_argument("--output", default="models/data/yolo_dataset", help="YOLO 데이터셋 출력 경로")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics 모델 (yolov8n.pt / yolov8m.pt 등)")
    parser.add_argument("--device", default="0", help="cuda device (0, cpu). GPU 없으면 --device cpu")
    parser.add_argument("--limit", type=int, default=None, help="처리할 이벤트 최대 개수 (처음엔 3~10 추천)")
    parser.add_argument("--debug", action="store_true", help="디버그 이미지 저장 (models/data/debug/weak_labels)")
    parser.add_argument("--max-dist", type=float, default=350.0, help="keypoint 매칭 최대 거리 (pixel)")

    args = parser.parse_args()

    stats = generate_weak_labels(
        events_csv=args.events,
        output_dir=args.output,
        model_name=args.model,
        device=args.device,
        limit=args.limit,
        max_distance=args.max_dist,
        save_debug_images=args.debug,
    )
    print("\n=== Weak Label Generation 완료 ===")
    print(stats)
    print("\n다음 단계: YOLO 학습 예시")
    print(f"  models\\venv\\Scripts\\python.exe -m models.yolo.train --data {args.output}/data.yaml --model {args.model}")
