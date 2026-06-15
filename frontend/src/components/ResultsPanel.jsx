/**
 * LLM + YOLO 분석 결과 패널
 */
export default function ResultsPanel({ result }) {
  if (!result) return null;

  const llm = result.llm_analysis || {};
  const det = result.detection || {};
  const isTrespass = !!llm.is_trespasser;
  const risk = (llm.risk_level || "low").toLowerCase();
  const notes = llm.behavior_notes || [];

  return (
    <section className="card results">
      <h2>3. 분석 결과</h2>

      <div className={`verdict ${isTrespass ? "trespass" : "safe"}`}>
        <span className="verdict-badge">
          {isTrespass ? "침입자 의심" : "침입 징후 없음"}
        </span>
        <span>신뢰도 {((llm.confidence || 0) * 100).toFixed(0)}%</span>
        <span className={`risk-tag risk-${risk}`}>위험도: {risk}</span>
      </div>

      <div className="result-block">
        <h3>요약</h3>
        <p>{llm.summary || "—"}</p>
      </div>

      <div className="result-block">
        <h3>행동 특이점</h3>
        <ul>
          {notes.length ? notes.map((n, i) => <li key={i}>{n}</li>) : <li>없음</li>}
        </ul>
      </div>

      <div className="result-block">
        <h3>권장 조치</h3>
        <p>{llm.recommended_action || "—"}</p>
      </div>

      <div className="result-block">
        <h3>
          YOLO 검출{" "}
          <DetCount result={result} det={det} />
        </h3>
        <DetectionList result={result} det={det} />
      </div>

      <p className="meta-line">LLM 백엔드: {llm.backend_used || "—"}</p>
    </section>
  );
}

function DetCount({ result, det }) {
  if (result.source_type === "video") {
    const frames = det.frame_results?.length || 0;
    return (
      <span style={{ fontWeight: "normal", textTransform: "none", letterSpacing: 0 }}>
        · 총 {det.detection_count || 0}건 · 샘플 {frames}프레임
      </span>
    );
  }
  return (
    <span style={{ fontWeight: "normal", textTransform: "none", letterSpacing: 0 }}>
      · {det.detection_count || 0}명
    </span>
  );
}

function DetectionList({ result, det }) {
  if (result.source_type === "image" && det.detections?.length) {
    return (
      <div className="detection-list">
        {det.detections.map((d, i) => {
          const b = d.bbox;
          return (
            <div key={i} className="detection-item">
              #{i + 1} 신뢰도 {(d.confidence * 100).toFixed(1)}% · bbox (
              {b.x1.toFixed(0)}, {b.y1.toFixed(0)}) ~ ({b.x2.toFixed(0)}, {b.y2.toFixed(0)})
            </div>
          );
        })}
      </div>
    );
  }

  if (result.source_type === "video" && det.frame_results?.length) {
    return (
      <div className="detection-list frame-results">
        {det.frame_results.map((fr) => (
          <div key={fr.frame_idx} className="detection-item">
            프레임 {fr.frame_idx}: 사람 {fr.detection_count}명
          </div>
        ))}
      </div>
    );
  }

  return <div className="detection-item">검출된 사람 없음</div>;
}