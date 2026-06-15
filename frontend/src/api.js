/**
 * FastAPI 백엔드 연동 (models/api/server.py)
 */

const DEFAULT_API = "";

/** Vite dev: proxy 사용(빈 문자열). 프로덕션 빌드: 동일 origin 또는 env */
export function getApiBase() {
  return import.meta.env.VITE_API_URL ?? DEFAULT_API;
}

export async function fetchHealth(apiBase = getApiBase()) {
  const res = await fetch(`${apiBase}/health`, { signal: AbortSignal.timeout(4000) });
  if (!res.ok) throw new Error("서버 응답 오류");
  return res.json();
}

/**
 * @param {File} file
 * @param {object} options
 */
export async function analyzeMedia(file, options = {}) {
  const {
    apiBase = getApiBase(),
    prompt = "",
    llmBackend = "auto",
    llmModel = "llama3.1",
    conf = 0.25,
    numFrames = 8,
    location = "",
    timeOfDay = "",
    includeBboxImages = true,
  } = options;

  const form = new FormData();
  form.append("file", file);
  form.append("prompt", prompt);
  form.append("llm_backend", llmBackend);
  form.append("llm_model", llmModel);
  form.append("conf", String(conf));
  form.append("num_frames", String(numFrames));
  form.append("location", location);
  form.append("time_of_day", timeOfDay);
  form.append("include_bbox_images", includeBboxImages ? "true" : "false");

  const res = await fetch(`${apiBase}/analyze`, { method: "POST", body: form });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}