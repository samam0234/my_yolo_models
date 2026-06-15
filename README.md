# Trespass Dataset

NIA2019 야외 침입(무단침입) 영상 데이터셋 정리 프로젝트입니다.

## 폴더 구조

```
trespass/
├── frontend/                        # React 웹 UI (YOLO + LLM 침입자 분석)
├── models/                          # 학습 모델, 결과물 등을 위한 폴더
├── part1/
│   ├── merge_parts.py
│   ├── outsidedoor_01.zip.part*     # 분할 압축 파일들
│   ├── outsidedoor_01_complete.zip  # (병합 완료된 zip, 있는 경우)
│   └── outsidedoor_01_complete/     # 추출된 데이터
│       ├── 145-1/
│       ├── 145-2/
│       ├── ...
│       └── 146-5/
├── part2/
│   ├── merge_parts.py
│   ├── outsidedoor_02.zip.part*
│   └── outsidedoor_02_complete/
│       ├── 146-6/ ~ 148-6/
├── part3/
│   ├── merge_parts.py
│   ├── outsidedoor_03.zip.part*
│   └── outsidedoor_01_complete/     # (일부 part에서 01 이름으로 들어있음)
│       ├── 149-1/ ~ 150-4/
├── part4/
│   ├── merge_parts.py
│   ├── outsidedoor_04.zip.part*
│   └── outsidedoor_01_complete/
│       ├── 150-5/ ~ 152-4/
├── part5/
│   ├── merge_parts.py
│   ├── outsidedoor_05.zip.part*
│   └── outsidedoor_01_complete/
│       ├── 152-5/ ~ 154-5/
└── README.md
```

> **참고**: `zip` / `.part*` 파일들을 제외하고 보면, 실제 데이터는 각 `partX/outsidedoor_XX_complete/` 아래에 scene 단위 폴더(145-1, 146-6 등)로 구성되어 있습니다.

## Scene 데이터 (실제 콘텐츠)

각 `145-1`, `146-6` 등의 폴더 안에는 다음 파일들이 들어 있습니다 (대부분 8개):

- `xxx_cam01_trespassXX_placeYY_day_spring.mp4`
- `xxx_cam01_trespassXX_placeYY_day_spring.xml`
- `xxx_cam01_trespassXX_placeYY_day_summer.mp4`
- `xxx_cam01_trespassXX_placeYY_day_summer.xml`
- `xxx_cam02_...` (위와 동일한 4개)

**전체 범위**: 145-1 ~ 154-5 (총 59개 scene)

### 파일명 예시
`152-5_cam01_trespass02_place02_day_spring.mp4`

- `152-5`: 시퀀스 ID
- `cam01` / `cam02`: 카메라 번호
- `trespass01` / `02` / `03`: 침입 유형
- `place02`: 장소 코드
- `day` / `night`: 시간대
- `spring` / `summer`: 계절

## part1 ~ part5 (분할 압축)

이 데이터셋은 용량이 매우 커서 여러 개의 part로 나뉘어 있습니다.

- `outsidedoor_01.zip.part*` ~ `outsidedoor_05.zip.part*`
- 각 `partX/` 폴더에 `merge_parts.py`가 들어있습니다.
- `merge_parts.py`를 실행하면 해당 part의 분할 파일들을 하나로 합쳐서 `outsidedoor_XX_complete.zip`을 만들고, 그 안의 내용을 `outsidedoor_XX_complete/` 폴더로 풀어줍니다.

사용 예 (part5의 경우):

```powershell
cd part5
python merge_parts.py
```

## models/

모델 학습 결과, 가중치 파일, 추론 결과 등을 저장하기 위한 공간입니다. (현재 비어 있음)

## 데이터 형식 (XML)

각 mp4에 대응하는 xml 파일은 NIA2019 포맷이며 주요 내용은 다음과 같습니다:

- 영상 정보: 4K(3840×2160), 30fps, duration
- 이벤트: `<eventname>trespass</eventname>` + 시작 시간, 지속 시간
- 객체: person의 위치(keypoint)와 행동(action, 예: walking)

예시 XML 일부:
```xml
<folder>trespass</folder>
<filename>153-1_cam01_trespass01_place08_day_spring.mp4</filename>
...
<event>
    <eventname>trespass</eventname>
    <starttime>00:04:44.9</starttime>
    <duration>00:00:10.9</duration>
</event>
```

## 출처

NIA2019 Database v1 (국가정보화진흥원)

데이터 사용 시 원본 제공처의 라이선스 및 이용 조건을 반드시 확인하세요.

---

## ML / 모델 개발 (models/ 폴더)

`models/` 폴더에서 **수작업 라벨링 없이** 침입자 검출 + 행동 분석 파이프라인을 구축 중입니다.

주요 아이디어:
- 기존 XML의 sparse keypoint + event/action 시간 정보를 **weak supervision seed**로 사용
- Pretrained YOLO + tracker로 사람을 자동으로 찾고, XML 힌트로 trespasser 트랙을 선택 → YOLO 학습 데이터 자동 생성
- YOLO로 사람(또는 pose) 검출 학습
- RNN/시퀀스 모델로 시간적 행동 패턴 모델링
- LLM으로 "이 사람이 왜 침입처럼 보이는가", "침입 방식의 특이 행동"을 고수준 분석

자세한 내용과 진행 상황은 [models/README.md](models/README.md)를 참고하세요.

현재 완료된 기반:
- NIA2019 XML 파서 (dataclass)
- 모든 이벤트 메타데이터 CSV/JSON 추출 (`models/data/trespass_events.csv`)
- Keypoint 시각화 유틸 (OpenCV 필요)

다음 단계: Weak label generator (pretrained detector + keypoint 매칭으로 bbox 자동 생성).

### models/ 스크립트 실행 방법

`models/` 안에 있는 Python 파일들은 **항상 프로젝트 루트에서** 실행해야 합니다.

**추천 실행법** (예: 이벤트 메타데이터 추출):

```powershell
cd D:\trespass

# 가장 안정적인 방법
python -m models.labeling.extract_event_metadata

# 옵션 사용 예시
python -m models.labeling.extract_event_metadata --fmt csv
python -m models.labeling.extract_event_metadata --fmt both --output-dir models/data

# 또는
$env:PYTHONPATH = "."
python models/labeling/extract_event_metadata.py
```

자세한 설치 방법, 가상환경 설정, 문제 해결은 [models/README.md](models/README.md)의 **"실행 방법 (How to Run Scripts)"** 섹션을 참고하세요.

## 웹 UI (frontend/ 폴더)

`frontend/`에는 감시 **이미지·영상**을 업로드해 YOLO 검출 + LLM 침입 분석을 실행하는 React 앱이 있습니다.

- **React 개발 서버** 실행 (`npm run dev`, http://localhost:5173)
- **API 서버** 연동 (`python -m models.api.server`)
- 앱 화면 사용법, 분석 설정, 프로덕션 빌드 방법

위 내용은 **[frontend/README.md](frontend/README.md)** 에 정리되어 있습니다. 웹 UI를 실행하거나 사용 방법이 필요하면 해당 문서를 먼저 확인하세요.
