// 照片选择、上传、画框和下载。
import { createScorePanel, drawFaceAnnotations } from "./emotion-ui.js";

// 预览前先校验文件，后端上传接口也独立执行体积与像素限制。
const MAX_UPLOAD_BYTES = 10_000_000;
const MAX_IMAGE_PIXELS = 16_000_000;
const REQUEST_TIMEOUT_MS = 30_000;

const byId = (id) => document.getElementById(id);
const fileInput = byId("image-file");
const dropZone = byId("drop-zone");
const uploadTitle = byId("upload-title");
const uploadDetail = byId("upload-detail");
const analyzeButton = byId("analyze-image");
const status = byId("status");
const originalEmpty = byId("original-empty");
const originalPreview = byId("original-preview");
const imageMeta = byId("image-meta");
const resultEmpty = byId("result-empty");
const resultMessage = byId("result-message");
const canvas = byId("result-canvas");
const downloadFormat = byId("download-format");
const downloadButton = byId("download-image");
const showScores = createScorePanel(byId("scores-panel"));

let selection = null;
let activeRequest = null;
let latestResult = null;
let exporting = false;

function setStatus(message, kind = "normal") {
  status.textContent = message;
  status.dataset.kind = kind;
}

function updateActions() {
  analyzeButton.disabled = !selection?.ready || activeRequest !== null;
  analyzeButton.textContent = activeRequest ? "正在识别…" : "开始识别";
  downloadButton.disabled = latestResult === null || exporting;
  downloadFormat.disabled = downloadButton.disabled;
}

function resetResults(message = "等待识别") {
  latestResult = null;
  canvas.hidden = true;
  canvas.width = 0;
  canvas.height = 0;
  resultEmpty.hidden = false;
  resultMessage.textContent = message;
  showScores([]);
  updateActions();
}

function clearSelection() {
  if (activeRequest) {
    activeRequest.abort();
    activeRequest = null;
  }
  if (selection) URL.revokeObjectURL(selection.url);
  selection = null;
  originalPreview.hidden = true;
  originalPreview.removeAttribute("src");
  originalEmpty.hidden = false;
  imageMeta.textContent = "";
  uploadTitle.textContent = "拖放图片到这里";
  uploadDetail.textContent = "JPEG、PNG、BMP、WebP · 最大 10 MB";
  resetResults();
}

async function selectFile(file) {
  clearSelection();
  if (file.size > MAX_UPLOAD_BYTES) {
    setStatus("单张图片上限为 10 MB，请选择更小的图片。", "warning");
    return;
  }

  const next = { file, url: URL.createObjectURL(file), ready: false };
  selection = next;
  setStatus("正在读取图片…");
  originalPreview.src = next.url;

  try {
    await originalPreview.decode();
  } catch {
    if (selection === next) {
      clearSelection();
      setStatus("无法预览图片，请选择有效的 JPEG、PNG、BMP 或 WebP 文件。", "warning");
    }
    return;
  }

  // 解码可能在用户换图后才完成，只显示当前选中的文件。
  if (selection !== next) return;
  const { naturalWidth: width, naturalHeight: height } = originalPreview;
  if (width * height > MAX_IMAGE_PIXELS) {
    clearSelection();
    setStatus("图片超过 1600 万像素，请缩小后重试。", "warning");
    return;
  }

  next.ready = true;
  originalPreview.hidden = false;
  originalEmpty.hidden = true;
  uploadTitle.textContent = file.name;
  uploadDetail.textContent = file.size >= 1_000_000
    ? `${(file.size / 1_000_000).toFixed(1)} MB`
    : `${Math.max(1, Math.round(file.size / 1000))} KB`;
  imageMeta.textContent = `${width} × ${height} 像素`;
  setStatus("图片已加载，可以开始识别。");
  updateActions();
}

function showResults(result) {
  // 后端的检测坐标基于解码后的尺寸，画布也使用同一坐标系。
  canvas.width = result.image_width;
  canvas.height = result.image_height;
  const context = canvas.getContext("2d");
  context.drawImage(originalPreview, 0, 0, canvas.width, canvas.height);
  drawFaceAnnotations(context, result.results);
  latestResult = result;
  canvas.hidden = false;
  resultEmpty.hidden = true;
  showScores(result.results);
  setStatus(`识别完成，共检测到 ${result.results.length} 张人脸。`, "success");
}

async function analyzeImage() {
  if (!selection?.ready || activeRequest) return;
  const requested = selection;
  const controller = new AbortController();
  activeRequest = controller;
  resetResults("正在识别…");
  setStatus("正在识别图片，请稍候。");
  const form = new FormData();
  form.append("img", requested.file);
  form.append("source", "photo");
  let timedOut = false;
  const timeout = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch("api/emotion", {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    const result = await response.json().catch(() => null);
    // 换图后到达的旧结果不能覆盖当前预览。
    if (selection !== requested) return;
    if (!response.ok) {
      const detail = result?.detail;
      resetResults("识别未完成");
      setStatus(typeof detail === "string" ? detail : "识别服务暂时不可用，请重试。", "warning");
      return;
    }
    if (!result || !Array.isArray(result.results)) {
      throw new Error("Invalid emotion response");
    }
    if (result.results.length === 0) {
      resetResults("未检测到人脸");
      setStatus("未检测到人脸，请试试正脸清晰的照片。", "warning");
      return;
    }
    if (result.image_width !== originalPreview.naturalWidth || result.image_height !== originalPreview.naturalHeight) {
      resetResults("无法标注图片");
      setStatus("浏览器与服务器读到的图片方向不一致，请将图片重新保存后再上传。", "warning");
      return;
    }
    showResults(result);
  } catch {
    if (selection === requested && (timedOut || !controller.signal.aborted)) {
      resetResults("识别未完成");
      setStatus(timedOut ? "识别请求超时，请重试。" : "暂时无法完成识别，请重试。", "warning");
    }
  } finally {
    window.clearTimeout(timeout);
    if (activeRequest === controller) {
      activeRequest = null;
      updateActions();
    }
  }
}

async function downloadImage() {
  if (!latestResult || exporting) return;
  const result = latestResult;
  const fileName = selection.file.name;
  const format = downloadFormat.value;
  exporting = true;
  updateActions();

  try {
    let exportCanvas = canvas;
    if (format === "jpeg") {
      exportCanvas = document.createElement("canvas");
      exportCanvas.width = canvas.width;
      exportCanvas.height = canvas.height;
      const context = exportCanvas.getContext("2d");
      context.fillStyle = "white";
      context.fillRect(0, 0, exportCanvas.width, exportCanvas.height);
      context.drawImage(canvas, 0, 0);
    }
    const blob = await new Promise((resolve) => exportCanvas.toBlob(resolve, `image/${format}`, 0.95));
    if (latestResult !== result) return;
    if (!blob) throw new Error("Canvas export failed");
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${fileName.replace(/\.[^.]+$/, "") || "图片"}-表情识别.${format === "jpeg" ? "jpg" : "png"}`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch {
    if (latestResult === result) setStatus("导出失败，请重试。", "warning");
  } finally {
    exporting = false;
    updateActions();
  }
}

byId("choose-image").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const [file] = fileInput.files;
  fileInput.value = "";
  if (file) void selectFile(file);
});
analyzeButton.addEventListener("click", analyzeImage);
downloadButton.addEventListener("click", downloadImage);

dropZone.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
  dropZone.classList.add("is-dragging");
});
dropZone.addEventListener("dragleave", (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("is-dragging");
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("is-dragging");
  const files = event.dataTransfer.files;
  if (files.length === 1) void selectFile(files[0]);
  if (files.length > 1) setStatus("每次请选择一张图片。", "warning");
});
