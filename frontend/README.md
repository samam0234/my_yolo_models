# 침입자 식별 웹 UI (React)

YOLO 사람 검출 + LLM 침입 분석 파이프라인을 사용하는 React 프론트엔드입니다.  
감시 **이미지·영상**을 업로드하면 백엔드 API가 사람을 검출하고, LLM이 침입 여부를 판단합니다.

## 사전 요구 사항

| 항목 | 설명 |
|------|------|
| **Node.js** | 18 이상 권장 (Vite 6 + React 19) |
| **API 서버** | 프로젝트 루트에서 Python FastAPI 서버 실행 필요 |
| **LLM (선택)** | Ollama 로컬 모델 또는 OpenAI 호환 API. 없으면 Mock(YOLO 규칙) 모드 사용 |

## 설치

```powershell
cd frontend
npm install
```

## 실행 방법

프론트엔드만으로는 분석이 되지 않습니다. **API 서버를 먼저** 띄운 뒤 React 개발 서버를 실행하세요.

### 1) API 서버 실행 (터미널 1)

프로젝트 루트(`my_yolo_models`)에서:

```powershell
# 가상환경이 있다면 활성화 후
.\venv\Scripts\python.exe -m models.api.server --port 8000 --device cpu
```

GPU 사용 시 `--device 0`, 다른 포트는 `--port 8080` 등으로 변경할 수 있습니다.

### 2) React 개발 서버 실행 (터미널 2)

```powershell
cd frontend
npm run dev
```

브라우저에서 **http://localhost:5173** 을 엽니다.

개발 모드에서는 Vite가 `/health`, `/analyze` 요청을 `http://127.0.0.1:8000`으로 프록시합니다 (`vite.config.js` 참고).  
따라서 **API 서버 주소 입력란은 비워 두면** 됩니다.

### 프로덕션 빌드 (단일 서버로 제공)

```powershell
cd frontend
npm run build
```

빌드 결과는 `frontend/dist/`에 생성됩니다. 이후 API 서버만 실행하면 웹 UI도 함께 제공됩니다.

```powershell
# 프로젝트 루트에서
.\venv\Scripts\python.exe -m models.api.server --port 8000
```

브라우저에서 **http://localhost:8000** 으로 접속합니다.

### 기타 npm 스크립트

| 명령 | 설명 |
|------|------|
| `npm run dev` | 개발 서버 (포트 5173, HMR) |
| `npm run build` | `dist/` 프로덕션 빌드 |
| `npm run preview` | 빌드 결과 로컬 미리보기 |

### API URL 환경 변수 (선택)

프론트를 별도 호스트에 배포할 때 백엔드 주소를 빌드 시 지정할 수 있습니다.

```powershell
# 예: API가 https://api.example.com 에 있을 때
$env:VITE_API_URL="https://api.example.com"
npm run build
```

개발 모드(`npm run dev`)에서는 Vite proxy를 쓰므로 보통 설정하지 않아도 됩니다.

---

## 앱 사용 가이드

화면은 크게 **3단계**로 구성됩니다.

### 상단 — 서버 연결 상태

- **서버 연결됨**: API가 정상 동작 중입니다. 모델명·디바이스가 표시됩니다.
- **서버 오프라인**: API 서버가 꺼져 있거나 주소가 잘못되었습니다. 터미널에서 `models.api.server`를 실행한 뒤 **새로고침**을 누르세요.
- 30초마다 자동으로 상태를 다시 확인합니다.

### 1. 영상 / 이미지 업로드

- 드롭존을 **클릭**하거나 파일을 **드래그 앤 드롭**합니다.
- 지원 형식: **JPG, PNG, BMP, WebP, MP4, AVI, MOV, MKV, WebM**
- 선택한 파일 이름과 미리보기(이미지 또는 영상 플레이어)가 표시됩니다.
- 분석이 끝나면 검출된 **바운딩 박스(BBox)** 가 미리보기 위에 그려집니다.

### 2. 분석 설정

| 설정 | 설명 | 기본값 |
|------|------|--------|
| **API 서버 주소** | 프로덕션·원격 API URL. 개발 시 비움 | (비움 → proxy) |
| **프롬프트** | LLM에 전달할 지시문 | (비움) |
| **LLM 백엔드** | `auto` / `ollama` / `mock` / `openai` | `auto` |
| **LLM 모델명** | Ollama·OpenAI 모델 이름 | `llama3.1` |
| **검출 신뢰도 임계값** | YOLO confidence (0.1~0.9) | `0.25` |
| **영상 샘플 프레임 수** | 영상에서 추출해 분석할 프레임 수 (1~30) | `8` |
| **BBox 표시 방식** | 백엔드(OpenCV) / 프론트(canvas) / 자동 | `auto` |
| **API bbox 이미지 요청** | 서버가 bbox가 그려진 JPEG(base64) 포함 여부 | `예` |
| **장소** | 메타데이터 (선택) | — |
| **시간대** | 예: `DAY`, `NIGHT` (선택) | — |

**침입자 분석 시작** 버튼을 누르면 `/analyze` API로 파일과 설정이 전송됩니다.  
영상은 프레임 추출·검출·LLM 호출로 **수십 초** 걸릴 수 있습니다.

#### LLM 백엔드 안내

- **자동 (`auto`)**: Ollama가 있으면 사용, 없으면 Mock으로 폴백
- **Ollama**: 로컬에 Ollama가 실행 중이어야 합니다 (`ollama serve`, 모델 pull)
- **Mock**: LLM 없이 YOLO 검출 결과만으로 단순 규칙 판단 (테스트용)
- **OpenAI 호환 API**: 환경 변수·설정에 맞는 API 키·엔드포인트 필요 (백엔드 `AnalyzerConfig` 참고)

### 3. 분석 결과

분석이 완료되면 아래 항목이 표시됩니다.

- **판정**: `침입자 의심` / `침입 징후 없음`, LLM 신뢰도(%), 위험도(`low` / `medium` / `high`)
- **요약**: LLM이 생성한 상황 설명
- **행동 특이점**: 의심 행동 목록
- **권장 조치**: 후속 대응 제안
- **YOLO 검출**: 이미지는 검출 인원·bbox 좌표, 영상은 프레임별 검출 수
- **LLM 백엔드**: 실제 사용된 백엔드 (`ollama`, `mock` 등)

업로드 영역의 미리보기에는 검출 박스가 오버레이됩니다. **BBox 표시 방식** 설정에 따라 서버 렌더 이미지 또는 브라우저 canvas 그리기를 사용합니다.

---

## 아키텍처 요약

```
브라우저 (React, :5173 개발 / :8000 프로덕션)
    │  POST /analyze, GET /health
    ▼
FastAPI (models/api/server.py, :8000)
    │  YOLO 검출 + LLM 분석
    ▼
JSON 응답 → ResultsPanel / BBoxViewer
```

주요 소스:

- `src/App.jsx` — 전체 상태·분석 흐름
- `src/api.js` — API 호출
- `src/components/` — 업로드, 설정 폼, 결과, BBox 뷰어

---

## 문제 해결

| 증상 | 확인 사항 |
|------|-----------|
| **서버 오프라인** | API 서버가 `8000` 포트에서 실행 중인지 확인. 방화벽·다른 프로세스 점유 여부 확인 |
| **분석 실패 (HTTP 오류)** | 터미널 API 로그 확인. 모델 파일·GPU/CPU 설정·업로드 파일 형식 확인 |
| **LLM 오류 / 빈 요약** | `mock`으로 먼저 테스트. Ollama 사용 시 `ollama list`로 모델 설치 여부 확인 |
| **프로덕션에서 UI 404** | `npm run build` 후 `frontend/dist` 존재 여부 확인 |
| **CORS / 다른 포트 API** | 개발: `vite.config.js` proxy 포트 수정. 배포: `VITE_API_URL` 또는 UI의 API 서버 주소 입력 |

---

## 개발 팁

- 코드 수정 시 Vite HMR로 브라우저가 자동 갱신됩니다.
- API만 바꿀 때는 React 서버를 재시작할 필요 없습니다.
- `frontend/dist`는 `.gitignore` 대상일 수 있으므로 배포 전마다 `npm run build`를 실행하세요.