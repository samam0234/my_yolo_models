import { useCallback, useRef, useState } from "react";
import BBoxViewer from "./BBoxViewer";

/**
 * 파일 업로드 + 미리보기 + bbox 오버레이 (이미지·영상)
 */
export default function FileUpload({
  file,
  previewUrl,
  isVideo,
  detection,
  bboxSource,
  onFileSelect,
}) {
  const inputRef = useRef(null);
  const [dragOver, setDragOver] = useState(false);

  const pick = () => inputRef.current?.click();

  const onDrop = useCallback(
    (e) => {
      e.preventDefault();
      setDragOver(false);
      const f = e.dataTransfer?.files?.[0];
      if (f) onFileSelect(f);
    },
    [onFileSelect]
  );

  return (
    <section className="card">
      <h2>1. 영상 / 이미지 업로드</h2>

      <div
        className={`dropzone ${dragOver ? "dragover" : ""}`}
        onClick={pick}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => e.key === "Enter" && pick()}
      >
        <input
          ref={inputRef}
          type="file"
          hidden
          accept="image/*,video/*,.mp4,.avi,.mov,.mkv,.webm"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onFileSelect(f);
          }}
        />
        <div className="dropzone-icon">📁</div>
        <p>
          클릭하거나 파일을 <strong>드래그</strong>하세요
        </p>
        <p style={{ marginTop: 6, fontSize: "0.75rem" }}>JPG, PNG, MP4, AVI, MOV</p>
      </div>

      {file && <p className="file-name">{file.name}</p>}

      <div className={`preview-wrap ${previewUrl ? "" : "empty"}`}>
        {previewUrl && detection ? (
          <BBoxViewer
            isVideo={isVideo}
            previewUrl={previewUrl}
            detection={detection}
            bboxSource={bboxSource}
            fps={detection.fps}
          />
        ) : previewUrl && isVideo ? (
          <video src={previewUrl} controls muted playsInline />
        ) : previewUrl ? (
          <img src={previewUrl} alt="미리보기" style={{ maxWidth: "100%", maxHeight: 360 }} />
        ) : null}
      </div>

    </section>
  );
}