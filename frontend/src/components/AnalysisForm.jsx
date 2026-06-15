/**
 * 분석 설정 폼 + 실행 버튼
 */
export default function AnalysisForm({
  settings,
  onChange,
  onSubmit,
  loading,
}) {
  const set = (key) => (e) =>
    onChange({ ...settings, [key]: e.target.value });

  return (
    <section className="card">
      <h2>2. 분석 설정</h2>

      <div className="form-group">
        <label htmlFor="apiUrl">API 서버 주소 (프로덕션 빌드 시)</label>
        <input
          id="apiUrl"
          type="url"
          value={settings.apiUrl}
          onChange={set("apiUrl")}
          placeholder="개발 시 비워두면 Vite proxy 사용"
        />
      </div>

      <div className="form-group">
        <label htmlFor="prompt">프롬프트 (LLM에 전달할 지시)</label>
        <textarea
          id="prompt"
          value={settings.prompt}
          onChange={set("prompt")}
          placeholder="예: 울타리를 넘는 사람이 침입자인지 판단해 주세요."
        />
      </div>

      <div className="form-row">
        <div className="form-group">
          <label htmlFor="llmBackend">LLM 백엔드</label>
          <select id="llmBackend" value={settings.llmBackend} onChange={set("llmBackend")}>
            <option value="auto">자동 (Ollama → mock)</option>
            <option value="ollama">Ollama (로컬)</option>
            <option value="mock">Mock (YOLO 규칙만)</option>
            <option value="openai">OpenAI 호환 API</option>
          </select>
        </div>
        <div className="form-group">
          <label htmlFor="llmModel">LLM 모델명</label>
          <input
            id="llmModel"
            type="text"
            value={settings.llmModel}
            onChange={set("llmModel")}
            placeholder="llama3.1"
          />
        </div>
      </div>

      <div className="form-row">
        <div className="form-group">
          <label htmlFor="conf">
            검출 신뢰도 임계값{" "}
            <span className="range-value">{settings.conf}</span>
          </label>
          <input
            id="conf"
            type="range"
            min="0.1"
            max="0.9"
            step="0.05"
            value={settings.conf}
            onChange={set("conf")}
          />
        </div>
        <div className="form-group">
          <label htmlFor="numFrames">영상 샘플 프레임 수</label>
          <input
            id="numFrames"
            type="number"
            min="1"
            max="30"
            value={settings.numFrames}
            onChange={set("numFrames")}
          />
        </div>
      </div>

      <div className="form-row">
        <div className="form-group">
          <label htmlFor="bboxSource">BBox 표시 방식</label>
          <select id="bboxSource" value={settings.bboxSource} onChange={set("bboxSource")}>
            <option value="auto">자동 (백엔드 우선 → 프론트엔드)</option>
            <option value="backend">백엔드 (OpenCV 서버 렌더)</option>
            <option value="frontend">프론트엔드 (브라우저 canvas)</option>
          </select>
        </div>
        <div className="form-group">
          <label htmlFor="includeBboxImages">API bbox 이미지 요청</label>
          <select
            id="includeBboxImages"
            value={settings.includeBboxImages}
            onChange={set("includeBboxImages")}
          >
            <option value="true">예 (base64 JPEG 포함)</option>
            <option value="false">아니오 (좌표만)</option>
          </select>
        </div>
      </div>

      <div className="form-row">
        <div className="form-group">
          <label htmlFor="location">장소 (선택)</label>
          <input
            id="location"
            type="text"
            value={settings.location}
            onChange={set("location")}
            placeholder="예: PLACE01 울타리 구역"
          />
        </div>
        <div className="form-group">
          <label htmlFor="timeOfDay">시간대 (선택)</label>
          <input
            id="timeOfDay"
            type="text"
            value={settings.timeOfDay}
            onChange={set("timeOfDay")}
            placeholder="예: DAY / NIGHT"
          />
        </div>
      </div>

      <button
        type="button"
        className="btn btn-primary"
        onClick={onSubmit}
        disabled={loading}
      >
        침입자 분석 시작
      </button>

      {loading && (
        <div className="loading">
          <div className="spinner" />
          <span>YOLO 검출 및 LLM 분석 중… (영상은 수십 초 걸릴 수 있습니다)</span>
        </div>
      )}
    </section>
  );
}