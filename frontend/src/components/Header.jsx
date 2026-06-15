/**
 * 상단 헤더 — 제목 및 API 서버 연결 상태
 */
export default function Header({ online, statusText, onRefresh }) {
  return (
    <header className="header">
      <div>
        <h1>
          <span>YOLO</span> + LLM 침입자 식별
        </h1>
        <p className="subtitle">감시 영상·이미지 업로드 → 사람 검출 → AI 침입 분석</p>
      </div>
      <div className="header-actions">
        <div className={`status-pill ${online ? "online" : "offline"}`}>
          <span className="status-dot" />
          <span>{statusText}</span>
        </div>
        <button type="button" className="btn btn-secondary" onClick={onRefresh}>
          새로고침
        </button>
      </div>
    </header>
  );
}