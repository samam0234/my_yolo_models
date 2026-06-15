# models/ - Trespass Detection Pipeline

이 폴더는 NIA2019 Trespass 데이터셋을 이용해 **수작업 라벨링 없이** 사람(침입자)을 학습하고, 행동을 분석하는 전체 파이프라인을 구축하는 공간입니다.

## 목표 (사용자 요청)

1. **기존 XML 어노테이션(BBox 힌트 + Skeleton 힌트 + Event/Action 정보)을 활용**하여 수작업 툴 없이도 YOLO 학습용 데이터를 자동 생성.
2. YOLO로 사람 검출 학습 (Detection 또는 Pose).
3. RNN (또는 시퀀스 모델)로 시간적 맥락을 모델링 → 침입 행동 패턴 분류.
4. 검출된 사람/행동에 대해 **LLM**이 "침입 여부", "침입 방식의 특이점", "의도 신호" 등을 고수준으로 분석.

## 현재 데이터의 현실 (중요)

각 XML은 다음만 제공합니다:
- 하나의 이벤트 시간 창 (`<event>`: trespass 시작/지속)
- 객체 1개 (`person_1`) + **단 1개의 keypoint (x, y)** (특정 keyframe 1곳)
- 여러 개의 action 구간 (walking, pulling 등) + 프레임 범위

**아주 sparse** 합니다. 완전한 스켈레톤이나 dense bbox track이 없습니다.

→ 따라서 "pretrained foundation model (YOLO, YOLO-Pose 등) + XML의 sparse hint (event time + single keypoint)를 결합한 weak supervision" 방식으로 접근해야 합니다.

## 계획된 파이프라인 구조

```
models/
├── parsers/
│   └── nia2019_xml.py          # XML 파서 (dataclass)
├── labeling/
│   ├── weak_label_generator.py # XML hint + pretrained detector로 YOLO 라벨 자동 생성
│   └── clip_sampler.py         # 이벤트 시간대 중심으로 프레임/클립 샘플링
├── yolo/
│   ├── train.py                # Ultralytics YOLO fine-tuning (detection / pose)
│   └── configs/
├── tracking/
│   └── tracklet_extractor.py   # YOLO + tracker로 tracklet(시퀀스) 추출
├── sequence/
│   ├── rnn_model.py            # LSTM / GRU / Transformer for behavior sequence
│   └── train_rnn.py
├── llm_analysis/
│   ├── prompt_builder.py
│   ├── analyzer.py             # LLM 호출 → 침입 여부/행동 특이점 구조화 분석
│   └── (optional_vlm)          # VLM으로 키프레임 설명 생성
├── data/
│   ├── yolo_dataset/           # 자동 생성된 YOLO 포맷 데이터
│   └── tracklets/              # 추출된 tracklet 피처
├── utils/
│   └── video.py                # 프레임 추출, 시각화 헬퍼
└── README.md
```

## 단계별 진행 상황

1. **Phase 1 ✅ 완료**: Parser + Event metadata 추출 + 시각화
   - `parsers/nia2019_xml.py`
   - `labeling/extract_event_metadata.py` → `models/data/trespass_events.csv` (235 events)
   - `utils/visualize.py` (keypoint + heuristic box 시각화)

2. **Phase 2 ✅ 완료**: Weak labeling + 클립 샘플링
   - `labeling/weak_label_generator.py` — Pretrained YOLO + XML keypoint로 YOLO 라벨 자동 생성
   - `labeling/clip_sampler.py` — 이벤트 시간 창 기반 프레임 샘플링
   - `utils/video.py` — 영상 경로 탐색·프레임 추출 공통 모듈

3. **Phase 3 ✅ 완료**: YOLO 학습·추론
   - `yolo/train.py` — fine-tuning, resume, validate-only, ONNX보내기
   - `yolo/inference.py` — 이미지/영상 사람 검출 (프론트엔드용)

4. **Phase 4 ✅ 완료**: Tracking
   - `tracking/tracklet_extractor.py` — YOLO + ByteTrack tracklet 추출

5. **Phase 5 ✅ 완료**: Sequence + LLM + API
   - `sequence/rnn_model.py`, `sequence/train_rnn.py` — tracklet 시퀀스 분류 (보조)
   - `llm_analysis/prompt_builder.py`, `llm_analysis/analyzer.py` — LLM 침입자 분석
   - `pipeline.py` — YOLO + LLM 통합 파이프라인
   - `api/server.py` — FastAPI 서버 (frontend/ 웹 페이지 연동용)

## 시작하기 전에 필요한 것

- GPU (YOLO 학습 + pose inference 추천, 최소 8GB+)
- `ultralytics`, `opencv-python`, `torch`, `supervision` (tracking), `pandas` 등
- LLM: 로컬(Ollama + Llama3.1 or Qwen2.5) 또는 API

---

## 실행 순서 (Execution Order) — 반드시 이 순서로!

**Weak Label Generator(`weak_label_generator.py`)를 돌리려면 아래 순서를 지켜야 합니다.**

1. **가상환경 + 의존성 설치** (최초 1회, 가장 중요)
   ```powershell
   cd models

   # 추천: 프로젝트 루트에 .venv 생성
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # (또는 기존 models\venv 를 계속 쓰는 경우)
   # models\venv\Scripts\Activate.ps1

   pip install -r models/requirements.txt
   ```

   > **"pip install 해도 적용이 안 된다"** 문제의 95%는
   > - venv를 활성화하지 않고 pip를 한 경우
   > - VS Code가 다른 python을 보고 있는 경우
   > 입니다. 반드시 **활성화된 venv 안에서** pip를 실행하고, 스크립트도 그 venv의 python으로 실행하세요.

2. **Phase 1: Event Metadata 추출** (trespass_events.csv 생성)
   `weak_label_generator.py`는 이 파일을 **입력으로 필수**로 요구합니다.
   ```powershell
   python -m models.labeling.extract_event_metadata
   ```
   결과: `models/data/trespass_events.csv` (235개 이벤트)

3. **Phase 2: 안전한 테스트 실행 (강력 추천)**
   전체 데이터를 돌리기 전에 **test 스크립트**부터 돌리세요.
   ```powershell
   python -m models.labeling.test_weak_label_generator --limit 5 --debug
   ```

4. **Phase 2: 본격 Weak Label 생성**
   ```powershell
   python -m models.labeling.weak_label_generator --limit 50 --debug --device cpu
   # GPU 있는 경우
   python -m models.labeling.weak_label_generator --limit 200 --device 0
   ```

5. **Phase 3**: YOLO 학습 (`models/yolo/train.py`)
6. **프론트엔드 연동**: API 서버 실행 후 `frontend/` 웹 페이지에서 호출
   ```powershell
   pip install -r models/requirements.txt
   python -m models.api.server --port 8000
   ```

**중요 원칙**
- `models/` 안의 모든 스크립트는 **프로젝트 루트(`trespass/`)에서 실행**해야 합니다.
- 내부에서 `from models.parsers...` 같은 **패키지 import**를 사용하고, `discover_all_annotations(".")`가 현재 작업 디렉토리(CWD)를 기준으로 `part*/...` XML을 찾기 때문입니다.
- `models/labeling/`이나 `models/parsers/` 폴더 안에서 직접 `python extract_....py`를 실행하면 **ImportError** + 경로 오류가 발생합니다.

### 1. 의존성 설치 (최초 1회)

```powershell
# 프로젝트 루트에서
cd D:\trespass

# 가상환경 생성 (권장 위치: 프로젝트 루트)
python -m venv .venv

# 활성화 (PowerShell)
.\.venv\Scripts\Activate.ps1

# 필요 패키지 설치
pip install -r models/requirements.txt
```

> 참고: 기존에 `models/venv/`를 사용 중이었다면 무시해도 됩니다. (`.gitignore` 처리 완료)

### 2. 스크립트 실행 예시

#### Event Metadata 추출 (CSV/JSON 생성)

```powershell
cd D:\trespass

# 방법 A — 가장 추천 (모듈 실행)
python -m models.labeling.extract_event_metadata

# 특정 형식만 원할 때
python -m models.labeling.extract_event_metadata --fmt csv
python -m models.labeling.extract_event_metadata --fmt json --output-dir models/data

# 방법 B — PYTHONPATH 지정 후 직접 실행
$env:PYTHONPATH = "."
python models/labeling/extract_event_metadata.py
```

실행 결과:
- `models/data/trespass_events.csv`
- `models/data/trespass_events.json`

이 파일들이 생성되면 이후 YOLO 학습 데이터 샘플링이나 weak labeling에 활용할 수 있습니다.

#### 다른 스크립트 실행 패턴 (일반 규칙)

```powershell
# 일반적인 실행
python -m models.labeling.some_script
python -m models.parsers.nia2019_xml          # (직접 실행 가능하게 만들었다면)
python -m models.utils.visualize

# 또는
$env:PYTHONPATH = "."
python models/labeling/some_script.py
```

### 3. 실행 시 문제 해결

- `ModuleNotFoundError: No module named 'models'`  
  → 반드시 프로젝트 **루트**에서 `-m` 옵션으로 실행하거나 `PYTHONPATH=.`를 설정하세요.

- XML을 찾지 못함 (0개 이벤트)  
  → CWD가 `trespass/` 루트인지 확인하세요. `part1/outsidedoor_XX_complete/` 폴더들이 보여야 합니다.

- 가상환경이 활성화되지 않음  
  → `.\.venv\Scripts\Activate.ps1` 실행 후 `( .venv )` 프롬프트가 보이는지 확인.

---

## Phase 2: Weak Label Generator 사용법 (현재 메인 작업)

**`models/labeling/weak_label_generator.py`** 는 XML의 단일 키포인트를 seed로 삼아 pretrained YOLO로 실제 사람 bbox를 찾아 자동으로 YOLO 학습 데이터를 만듭니다.

### 이 py를 실행하기 위한 준비사항 (필수)

- **선행 작업**: `models/data/trespass_events.csv` 파일이 **반드시 먼저** 생성되어 있어야 합니다.
  - 아직 없다면 위 "실행 순서"의 2번 단계(`extract_event_metadata`)를 먼저 실행하세요.
- **의존성**: `pandas`, `tqdm`, `opencv-python-headless`, `ultralytics`, `torch` 등이 설치되어 있어야 합니다.
  - `pip install -r models/requirements.txt` 를 **venv를 활성화한 상태**에서 실행하세요.
  - 설치 후에도 "ModuleNotFound"가 나면 현재 shell의 python이 venv의 python인지 확인:
    ```powershell
    python -c "import sys; print(sys.executable)"
    ```
- **실행 위치**: 항상 프로젝트 루트(`D:\trespass`)에서 실행.
- **추천 실행 방식**: `python -m models.labeling.xxx` (모듈 실행). 파일 내부에 직접 실행 보정 코드가 있지만, `-m` 방식이 가장 안정적입니다.
- **첫 실행은 절대 전체 데이터로 하지 마세요**. `--limit` 으로 작은 수부터 테스트.

### 1. 안전한 테스트 실행 (강력 추천 — 이 파일을 처음 돌릴 때 반드시!)

전체 데이터를 돌리기 전에 작은 샘플로 품질을 확인하는 **전용 테스트 스크립트**가 있습니다.

```powershell
cd D:\trespass
.\.venv\Scripts\Activate.ps1     # models\venv 를 쓰는 경우 해당 Activate 실행

# 가장 안전하고 빠른 테스트 (기본 5개 + 디버그 이미지)
python -m models.labeling.test_weak_label_generator --limit 5 --debug

# 모델 바꿔서 더 보고 싶을 때
python -m models.labeling.test_weak_label_generator --limit 15 --model yolov8n.pt
```

이 스크립트(`test_weak_label_generator.py`)는 다음을 자동으로 해줍니다:
- 작은 수량으로 weak label 생성 (`models/data/yolo_dataset_test/`)
- 라벨 포맷 검증 (정규화 범위, class id 등)
- 매칭 품질 리포트 (평균 거리, confidence, keypoint inside 비율)
- 디버그 이미지 자동 저장

### 2. 정식 Weak Label 생성 (`weak_label_generator.py` 직접 사용)

테스트 결과가 만족스러우면 본 스크립트를 실행합니다.

```powershell
# 처음에는 limit를 작게 해서 확인
python -m models.labeling.weak_label_generator --limit 30 --debug --device cpu

# GPU가 있고 자신 있으면
python -m models.labeling.weak_label_generator --limit 200 --debug --device 0

# 모델 크기 변경
python -m models.labeling.weak_label_generator --model yolov8m.pt --device 0
```

주요 옵션:
- `--limit N` : 처음 N개 이벤트만 처리 (강력 추천)
- `--debug` : 디버그 이미지 저장 (매칭이 잘 되는지 시각적으로 확인)
- `--device cpu` : GPU가 없거나 CUDA 에러 날 때 필수
- `--max-dist 350` : keypoint와 detection 매칭 최대 거리 (pixel)

생성 결과 예시:
```
models/data/yolo_dataset/
├── images/train, val/
├── labels/train, val/
├── data.yaml
└── generation_summary.csv
```

생성 결과:
```
models/data/yolo_dataset/
├── images/train, val/
├── labels/train, val/
├── data.yaml
└── generation_summary.csv
```

### 3. YOLO 학습 (정식 버전)

```powershell
# 가장 간단
python -m models.yolo.train --data models/data/yolo_dataset/data.yaml --epochs 60

# config 파일 추천 (더 많은 옵션 제어)
python -m models.yolo.train --cfg models/yolo/configs/weak_person.yaml

# resume
python -m models.yolo.train --resume models/data/runs/yolo/trespass_person_weak/weights/last.pt

# 빠른 검증만 하고 싶을 때
python -m models.yolo.train --data ... --validate-only
```

`models/yolo/configs/weak_person.yaml` 에 4K 감시 영상에 적합한 기본 설정이 들어있습니다.

(주의: 4K 데이터라 `imgsz=1280~1600` 정도가 현실적입니다. GPU 메모리에 따라 batch를 조절하세요.)

---

## 프론트엔드 (React + Vite)

`frontend/` 는 **React** 기반 단일 페이지 UI입니다. Python FastAPI 백엔드와 분리되어 있습니다.

### 개발 모드 (권장)

터미널 1 — API 서버:
```powershell
cd D:\My_free_vsCode\my_yolo_models
.\venv\Scripts\Activate.ps1
python -m models.api.server --port 8000 --device cpu
```

터미널 2 — React 개발 서버 (Vite proxy → 8000):
```powershell
cd frontend
npm install
npm run dev
```

브라우저: **http://localhost:5173**

### 프로덕션 (빌드 후 API에서 제공)

```powershell
cd frontend
npm run build
cd ..
python -m models.api.server --port 8000 --device cpu
```

브라우저: **http://127.0.0.1:8000/**

### 주요 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| GET | `/health` | 서버 상태 확인 |
| POST | `/analyze` | 이미지/영상 업로드 → YOLO 검출 + LLM 침입 분석 (**메인**) |
| POST | `/detect/image` | YOLO 검출만 (이미지) |
| POST | `/detect/video` | YOLO 검출만 (영상) |

### `/analyze` 요청 파라미터 (multipart/form-data)

- `file` — 이미지 또는 영상 파일 (필수)
- `prompt` — 사용자 추가 프롬프트 (예: "울타리 넘는 사람 찾아줘")
- `llm_backend` — `auto` | `ollama` | `openai` | `mock` (기본: auto)
- `llm_model` — Ollama 모델명 (기본: `llama3.1`)
- `model` — YOLO 가중치 경로 (기본: `yolov8n.pt`, 학습 후 `best.pt` 지정 가능)
- `conf`, `num_frames` — 검출 임계값, 영상 샘플 프레임 수

### LLM 설정 (Ollama 로컬)

```powershell
# Ollama 설치 후
ollama pull llama3.1
ollama serve
```

Ollama가 없으면 `mock` 백엔드로 YOLO 검출 수 기반 규칙 분석이 동작합니다.

### CLI로 파이프라인 직접 실행

```powershell
# 이미지 1장 분석
python -m models.pipeline uploads/test.jpg --prompt "침입자 있는지 확인해줘"

# YOLO 추론만
python -m models.yolo.inference part1/146-5/146-5_cam01_trespass03_place01_day_spring.mp4 --frames 5

# tracklet 추출
python -m models.tracking.tracklet_extractor part1/146-5/146-5_cam01_trespass03_place01_day_spring.mp4

# 클립 샘플링 매니페스트 생성
python -m models.labeling.clip_sampler --limit 20
```

### 응답 예시 (`/analyze`)

```json
{
  "source_type": "video",
  "detection": { "detection_count": 3, "frame_results": [...] },
  "llm_analysis": {
    "is_trespasser": true,
    "confidence": 0.82,
    "summary": "여러 프레임에서 울타리 근처 사람이 검출됨",
    "risk_level": "high",
    "recommended_action": "현장 확인 및 기록 보존"
  }
}
```
