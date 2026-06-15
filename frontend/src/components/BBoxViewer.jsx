import { useEffect, useRef, useState } from "react";
import { base64ToDataUrl, drawBboxesOnCanvas, renderImageWithBboxes } from "../utils/drawBbox";

/**
 * BBox 뷰어 — 이미지·영상 모두 지원
 *
 * bboxSource:
 *   - "frontend": canvas에 좌표 기반 그리기 (클라이언트)
 *   - "backend":  서버가 반환한 annotated_image_base64 표시
 *   - "auto":     백엔드 이미지 있으면 우선, 없으면 프론트엔드
 */
export default function BBoxViewer({
  isVideo,
  previewUrl,
  detection,
  bboxSource = "auto",
  fps = 30,
}) {
  if (!previewUrl || !detection) {
    return null;
  }

  if (isVideo) {
    return (
      <VideoBBoxViewer
        previewUrl={previewUrl}
        detection={detection}
        bboxSource={bboxSource}
        fps={fps}
      />
    );
  }

  return (
    <ImageBBoxViewer
      previewUrl={previewUrl}
      detection={detection}
      bboxSource={bboxSource}
    />
  );
}

function ImageBBoxViewer({ previewUrl, detection, bboxSource }) {
  const canvasRef = useRef(null);
  const imgRef = useRef(null);
  const backendB64 = detection.annotated_image_base64;
  const useBackend =
    bboxSource === "backend" ||
    (bboxSource === "auto" && backendB64);
  const detections = detection.detections || [];

  useEffect(() => {
    if (useBackend) return;
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (canvas && img?.complete) {
      renderImageWithBboxes(canvas, img, detections);
    }
  }, [previewUrl, detections, useBackend]);

  if (useBackend && backendB64) {
    return (
      <img
        src={base64ToDataUrl(backendB64)}
        alt="백엔드 bbox 주석 이미지"
        style={{ maxWidth: "100%", maxHeight: 360 }}
      />
    );
  }

  return (
    <>
      <img
        ref={imgRef}
        src={previewUrl}
        alt="미리보기"
        style={{ display: "none" }}
        onLoad={() => {
          const canvas = canvasRef.current;
          const img = imgRef.current;
          if (canvas && img) renderImageWithBboxes(canvas, img, detections);
        }}
      />
      <canvas ref={canvasRef} />
      <p className="bbox-hint">프론트엔드 bbox (canvas)</p>
    </>
  );
}

function VideoBBoxViewer({ previewUrl, detection, bboxSource, fps }) {
  const frameResults = detection.frame_results || [];
  const [frameIndex, setFrameIndex] = useState(0);
  const canvasRef = useRef(null);
  const videoRef = useRef(null);

  const current = frameResults[frameIndex];
  const backendB64 = current?.annotated_image_base64;
  const useBackend =
    bboxSource === "backend" ||
    (bboxSource === "auto" && backendB64);

  // 프론트엔드: video seek 후 canvas에 bbox
  useEffect(() => {
    if (useBackend || !current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const targetFrame = current.frame_idx;
    const timeSec = targetFrame / (fps || 30);

    const onSeeked = () => {
      const maxW = canvas.parentElement?.clientWidth || 600;
      const scale = Math.min(1, maxW / video.videoWidth);
      canvas.width = video.videoWidth * scale;
      canvas.height = video.videoHeight * scale;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      drawBboxesOnCanvas(ctx, current.detections || [], scale);
    };

    video.addEventListener("seeked", onSeeked);
    video.currentTime = Math.min(timeSec, video.duration || timeSec);

    return () => video.removeEventListener("seeked", onSeeked);
  }, [frameIndex, current, useBackend, fps, previewUrl]);

  if (!frameResults.length) {
    return <video src={previewUrl} controls muted playsInline style={{ maxWidth: "100%" }} />;
  }

  return (
    <div className="video-bbox-viewer">
      <div className="frame-slider">
        <label htmlFor="frameSlider">
          샘플 프레임 {frameIndex + 1} / {frameResults.length}
          (프레임 #{current?.frame_idx ?? "—"}, 검출 {current?.detection_count ?? 0}명)
        </label>
        <input
          id="frameSlider"
          type="range"
          min={0}
          max={frameResults.length - 1}
          value={frameIndex}
          onChange={(e) => setFrameIndex(Number(e.target.value))}
        />
      </div>

      {useBackend && backendB64 ? (
        <>
          <img
            src={base64ToDataUrl(backendB64)}
            alt={`프레임 ${current.frame_idx} bbox`}
            style={{ maxWidth: "100%", maxHeight: 360 }}
          />
          <p className="bbox-hint">백엔드 bbox (OpenCV)</p>
        </>
      ) : (
        <>
          <video ref={videoRef} src={previewUrl} muted playsInline style={{ display: "none" }} />
          <canvas ref={canvasRef} />
          <p className="bbox-hint">프론트엔드 bbox (canvas)</p>
        </>
      )}
    </div>
  );
}