/**
 * 프론트엔드 canvas bbox 그리기 (이미지·영상 공통)
 */

const BOX_COLOR = "#2dd4a0";
const LABEL_BG = "rgba(45, 212, 160, 0.9)";
const TEXT_COLOR = "#0b0f14";

/**
 * canvas 2D context에 bbox 목록을 그립니다.
 * @param {CanvasRenderingContext2D} ctx
 * @param {Array} detections
 * @param {number} scale 원본 대비 canvas 스케일
 */
export function drawBboxesOnCanvas(ctx, detections, scale = 1) {
  if (!detections?.length) return;

  detections.forEach((det) => {
    const b = det.bbox;
    const x1 = b.x1 * scale;
    const y1 = b.y1 * scale;
    const x2 = b.x2 * scale;
    const y2 = b.y2 * scale;
    const w = x2 - x1;
    const h = y2 - y1;

    ctx.strokeStyle = BOX_COLOR;
    ctx.lineWidth = 3;
    ctx.strokeRect(x1, y1, w, h);

    const label = `사람 ${(det.confidence * 100).toFixed(0)}%`;
    ctx.font = "bold 14px sans-serif";
    const tw = ctx.measureText(label).width;
    const ly = Math.max(y1 - 4, 18);
    ctx.fillStyle = LABEL_BG;
    ctx.fillRect(x1, ly - 18, tw + 10, 22);
    ctx.fillStyle = TEXT_COLOR;
    ctx.fillText(label, x1 + 5, ly);
  });
}

/**
 * 이미지 요소를 canvas에 맞게 그리고 bbox 오버레이
 */
export function renderImageWithBboxes(canvas, img, detections) {
  const maxW = canvas.parentElement?.clientWidth || 600;
  const scale = Math.min(1, maxW / img.naturalWidth);
  canvas.width = img.naturalWidth * scale;
  canvas.height = img.naturalHeight * scale;

  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  drawBboxesOnCanvas(ctx, detections, scale);
}

/**
 * base64 JPEG → data URL
 */
export function base64ToDataUrl(b64) {
  if (!b64) return null;
  if (b64.startsWith("data:")) return b64;
  return `data:image/jpeg;base64,${b64}`;
}