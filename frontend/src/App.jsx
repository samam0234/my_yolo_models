import { useCallback, useEffect, useState } from "react";
import { analyzeMedia, fetchHealth, getApiBase } from "./api";
import AnalysisForm from "./components/AnalysisForm";
import FileUpload from "./components/FileUpload";
import Header from "./components/Header";
import ResultsPanel from "./components/ResultsPanel";
import "./App.css";

const INITIAL_SETTINGS = {
  apiUrl: "",
  prompt: "",
  llmBackend: "auto",
  llmModel: "llama3.1",
  conf: "0.25",
  numFrames: "8",
  location: "",
  timeOfDay: "",
  bboxSource: "auto",
  includeBboxImages: "true",
};

function isVideoFile(file) {
  return (
    file.type.startsWith("video/") ||
    /\.(mp4|avi|mov|mkv|webm)$/i.test(file.name)
  );
}

function isValidMedia(file) {
  return (
    file.type.startsWith("image/") ||
    file.type.startsWith("video/") ||
    /\.(jpg|jpeg|png|bmp|webp|mp4|avi|mov|mkv|webm)$/i.test(file.name)
  );
}

export default function App() {
  const [online, setOnline] = useState(false);
  const [statusText, setStatusText] = useState("서버 확인 중…");
  const [settings, setSettings] = useState(INITIAL_SETTINGS);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isVideo, setIsVideo] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const checkHealth = useCallback(async () => {
    try {
      const base = settings.apiUrl.trim() || getApiBase();
      const data = await fetchHealth(base);
      setOnline(true);
      setStatusText(`서버 연결됨 · ${data.model} · ${data.device}`);
    } catch {
      setOnline(false);
      setStatusText("서버 오프라인 — API 서버를 먼저 실행하세요");
    }
  }, [settings.apiUrl]);

  useEffect(() => {
    checkHealth();
    const id = setInterval(checkHealth, 30000);
    return () => clearInterval(id);
  }, [checkHealth]);

  const handleFileSelect = useCallback((f) => {
    if (!isValidMedia(f)) {
      setError("지원 형식: JPG, PNG, MP4, AVI, MOV 등");
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(f);
    setIsVideo(isVideoFile(f));
    setPreviewUrl(URL.createObjectURL(f));
    setError("");
    setResult(null);
  }, [previewUrl]);

  const handleAnalyze = async () => {
    if (!file) {
      setError("이미지 또는 영상 파일을 선택해 주세요.");
      return;
    }
    setError("");
    setLoading(true);
    setResult(null);

    try {
      const apiBase = settings.apiUrl.trim() || getApiBase();
      const data = await analyzeMedia(file, {
        apiBase,
        prompt: settings.prompt,
        llmBackend: settings.llmBackend,
        llmModel: settings.llmModel,
        conf: parseFloat(settings.conf),
        numFrames: parseInt(settings.numFrames, 10),
        location: settings.location,
        timeOfDay: settings.timeOfDay,
        includeBboxImages: settings.includeBboxImages === "true",
      });
      setResult(data);
    } catch (err) {
      setError(`분석 실패: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const detection = result?.detection ?? null;

  return (
    <div className="app">
      <Header online={online} statusText={statusText} onRefresh={checkHealth} />

      <div className="grid">
        <FileUpload
          file={file}
          previewUrl={previewUrl}
          isVideo={isVideo}
          detection={detection}
          bboxSource={settings.bboxSource}
          onFileSelect={handleFileSelect}
        />
        <AnalysisForm
          settings={settings}
          onChange={setSettings}
          onSubmit={handleAnalyze}
          loading={loading}
        />
      </div>

      {error && <div className="error-box" style={{ marginTop: 20 }}>{error}</div>}

      <ResultsPanel result={result} />

      <footer className="footer">
        개발: <code>npm run dev</code> (5173) + API <code>python -m models.api.server</code> (8000)
        <br />
        프로덕션: <code>npm run build</code> 후 API 서버가 <code>frontend/dist</code> 제공
      </footer>
    </div>
  );
}