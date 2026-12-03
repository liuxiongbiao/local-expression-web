// 管理摄像头会话、采样上传和实时画框。
import {
  CAMERA_RESULT_POLICY,
  FRAME_INTERVAL_MS,
  MAX_RESULT_AGE_MS,
  stabilizeCameraFaces,
} from "./camera-results.mjs";
import { createScorePanel, drawFaceAnnotations } from "./emotion-ui.js";

const RETRY_DELAY_MS = 1000;
const REQUEST_TIMEOUT_MS = 8000;
const CAMERA_JPEG_QUALITY = 0.85;
const CAMERA_ERRORS = {
  NotAllowedError: "请在浏览器的站点设置中允许摄像头访问，然后重试。",
  SecurityError: "当前页面无法请求摄像头权限，请检查浏览器的站点设置。",
  NotFoundError: "未找到可用的摄像头，请连接设备后重试。",
  NotReadableError: "摄像头无法读取，可能正被其他应用使用。",
  OverconstrainedError: "摄像头无法使用当前拍摄设置，请尝试重新连接设备。",
};
const STATE_LABELS = { off: "已关闭", starting: "正在开启", on: "已开启" };
const resultPolicy = new URLSearchParams(window.location.search).get("smoothing") === "baseline"
  ? {} : CAMERA_RESULT_POLICY;

const byId = (id) => document.getElementById(id);
const surface = byId("camera-surface");
const empty = byId("camera-empty");
const emptyMessage = byId("camera-empty-message");
const frame = byId("camera-frame");
const video = byId("camera-video");
const overlay = byId("camera-overlay");
const overlayContext = overlay.getContext("2d");
const sample = document.createElement("canvas");
const sampleContext = sample.getContext("2d", { alpha: false });
const startButton = byId("start-camera");
const stopButton = byId("stop-camera");
const frameSize = byId("frame-size");
const mirror = byId("mirror-preview");
const badge = byId("camera-state");
const status = byId("camera-status");
const updateRate = byId("update-rate");
const captureSize = byId("capture-size");
const uploadSize = byId("upload-size");
const uploadBytes = byId("upload-bytes");
const requestDuration = byId("request-duration");
const showScores = createScorePanel(byId("scores-panel"));

let session = null;
let prediction = null;
let nextSendAt = 0;

function setStatus(message, kind = "normal") {
  if (status.textContent !== message) status.textContent = message;
  status.dataset.kind = kind;
}

function setCameraState(state) {
  badge.dataset.state = state;
  badge.textContent = STATE_LABELS[state];
  startButton.disabled = state !== "off";
  stopButton.disabled = state === "off";
}

function paintOverlay() {
  if (!prediction) {
    overlayContext.clearRect(0, 0, overlay.width, overlay.height);
    return;
  }

  const { width, height, faces } = prediction;
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width;
    overlay.height = height;
  }
  overlayContext.clearRect(0, 0, width, height);
  const displayWidth = frame.clientWidth || width;
  drawFaceAnnotations(overlayContext, faces, {
    mirrored: mirror.checked,
    fontSize: Math.max(10, Math.round(14 * width / displayWidth)),
  });
}

function clearPrediction(run) {
  if (run) {
    window.clearTimeout(run.expiry);
    run.tracks = [];
  }
  prediction = null;
  paintOverlay();
  showScores([]);
}

function resetRate(run) {
  if (run) run.resultTimes.length = 0;
  updateRate.textContent = "—";
}

function resetSampling(run) {
  if (run) run.revision += 1;
  clearPrediction(run);
  resetRate(run);
  for (const field of [uploadSize, uploadBytes, requestDuration]) field.textContent = "—";
}

function fitPreview() {
  const run = session;
  const { videoWidth, videoHeight } = video;
  if (!run || frame.hidden || !videoWidth || !videoHeight) return;

  // Give the video and its overlay the same fitted bounds, including for portrait streams.
  const scale = Math.min(surface.clientWidth / videoWidth, surface.clientHeight / videoHeight);
  frame.style.width = `${videoWidth * scale}px`;
  frame.style.height = `${videoHeight * scale}px`;
  if (run.sourceWidth !== videoWidth || run.sourceHeight !== videoHeight) {
    run.sourceWidth = videoWidth;
    run.sourceHeight = videoHeight;
    captureSize.textContent = `${videoWidth} × ${videoHeight}`;
    resetSampling(run);
  }
  paintOverlay();
}

function releaseTracks(stream) {
  for (const track of stream.getTracks()) track.stop();
}

function stopCamera(message, kind = "normal") {
  const previous = session;
  session = null;
  window.clearTimeout(previous?.timer);
  previous?.request?.abort();
  if (previous?.stream) releaseTracks(previous.stream);
  video.pause();
  video.srcObject = null;
  frame.hidden = true;
  empty.hidden = false;
  emptyMessage.textContent = "摄像头尚未开启";
  resetSampling(previous);
  captureSize.textContent = "—";
  setCameraState("off");
  setStatus(message, kind);
}

function scheduleFrame(run, delay = 0) {
  if (session !== run) return;
  run.timer = window.setTimeout(() => void analyzeFrame(run), Math.ceil(delay));
}

function recordResult(run, sentAt) {
  const times = run.resultTimes;
  times.push(sentAt);
  if (times.length > 5) times.shift();
  if (times.length > 1) {
    const seconds = (times.at(-1) - times[0]) / 1000;
    updateRate.textContent = ((times.length - 1) / seconds).toFixed(1);
  }
}

function showRetry(run, message) {
  clearPrediction(run);
  resetRate(run);
  setStatus(message, "warning");
}

async function analyzeFrame(run) {
  if (session !== run) return;
  const remaining = nextSendAt - performance.now();
  if (remaining > 0) {
    scheduleFrame(run, remaining);
    return;
  }
  const { videoWidth: sourceWidth, videoHeight: sourceHeight } = video;
  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !sourceWidth || !sourceHeight) {
    scheduleFrame(run, FRAME_INTERVAL_MS);
    return;
  }

  // 使用会话版本识别切换分辨率前的帧和在途请求。
  const revision = run.revision;
  const scale = Math.min(1, Number(frameSize.value) / Math.max(sourceWidth, sourceHeight));
  const width = Math.max(1, Math.round(sourceWidth * scale));
  const height = Math.max(1, Math.round(sourceHeight * scale));
  const capturedAt = performance.now();
  let sentAt = null;
  let retryDelay = 0;
  let timeout;

  try {
    if (sample.width !== width || sample.height !== height) {
      sample.width = width;
      sample.height = height;
    }
    sampleContext.drawImage(video, 0, 0, width, height);
    const jpeg = await new Promise((resolve) => {
      sample.toBlob(resolve, "image/jpeg", CAMERA_JPEG_QUALITY);
    });
    if (session !== run || run.revision !== revision) return;
    if (!jpeg) throw new Error("Unable to encode camera frame");

    const form = new FormData();
    form.append("img", jpeg, "camera.jpg");
    form.append("source", "camera");
    uploadSize.textContent = `${width} × ${height}`;
    uploadBytes.textContent = `${(jpeg.size / 1024).toFixed(1)} KiB`;
    const request = new AbortController();
    run.request = request;
    timeout = window.setTimeout(() => request.abort(), REQUEST_TIMEOUT_MS);
    sentAt = performance.now();
    nextSendAt = sentAt + FRAME_INTERVAL_MS;
    const response = await fetch("api/emotion", { method: "POST", body: form, signal: request.signal });
    if (session !== run) return;

    if (!response.ok) {
      // 等本次响应结束后再安排下一帧，保持请求串行。
      await response.text();
      if (session !== run || run.revision !== revision) return;
      const wait = Number(response.headers.get("Retry-After")) * 1000;
      retryDelay = RETRY_DELAY_MS;
      let message = "识别暂时失败，正在重试。";
      if (response.status === 429) {
        if (Number.isFinite(wait)) retryDelay = Math.max(RETRY_DELAY_MS, wait);
        message = retryDelay > RETRY_DELAY_MS ? "请求较频繁，稍后将自动重试。" : "识别服务正忙，正在重试。";
      }
      requestDuration.textContent = "—";
      showRetry(run, message);
      return;
    }

    const result = await response.json();
    if (session !== run || run.revision !== revision) return;
    if (sourceWidth !== video.videoWidth || sourceHeight !== video.videoHeight) return;
    if (result.image_width !== width || result.image_height !== height || !Array.isArray(result.results)) {
      throw new Error("Invalid camera analysis response");
    }

    const resultAgeMs = performance.now() - capturedAt;
    requestDuration.textContent = `${Math.round(resultAgeMs)} ms`;
    if (resultAgeMs >= MAX_RESULT_AGE_MS) {
      showRetry(run, "识别响应较慢，正在获取新画面。");
      return;
    }

    recordResult(run, sentAt);
    if (result.results.length === 0) {
      clearPrediction(run);
      setStatus("当前画面未检测到人脸。");
      return;
    }
    const previousIsFresh = prediction && performance.now() - prediction.capturedAt < MAX_RESULT_AGE_MS;
    const ordered = result.results.sort((left, right) => (
      left.region.x - right.region.x || left.region.y - right.region.y
    ));
    run.tracks = stabilizeCameraFaces(ordered, previousIsFresh ? run.tracks : [], resultPolicy);
    const faces = run.tracks.map(({ face, label }) => ({
      ...face, dominant_emotion: label,
    }));
    prediction = { capturedAt, width, height, faces };
    window.clearTimeout(run.expiry);
    run.expiry = window.setTimeout(() => {
      if (session === run) showRetry(run, "正在等待新的识别结果。");
    }, Math.max(0, capturedAt + MAX_RESULT_AGE_MS - performance.now()));
    paintOverlay();
    showScores(faces);
    setStatus(`当前画面检测到 ${faces.length} 张人脸。`, "success");
  } catch {
    if (session === run && run.revision === revision) {
      requestDuration.textContent = "—";
      showRetry(run, "暂时无法分析画面，正在重试。");
      retryDelay = RETRY_DELAY_MS;
    }
  } finally {
    window.clearTimeout(timeout);
    run.request = null;
    const intervalRemaining = sentAt === null ? FRAME_INTERVAL_MS : nextSendAt - performance.now();
    scheduleFrame(run, Math.max(retryDelay, intervalRemaining));
  }
}

async function startCamera() {
  if (session) return;
  if (!window.isSecureContext) {
    setStatus("摄像头需要 HTTPS 或本机地址，请从受支持的地址打开此页面。", "warning");
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("当前浏览器无法调用摄像头，请在支持摄像头的浏览器中打开。", "warning");
    return;
  }

  const run = {
    stream: null, timer: null, request: null, expiry: null, revision: 0, resultTimes: [], tracks: [],
  };
  session = run;
  setCameraState("starting");
  emptyMessage.textContent = "正在等待摄像头授权";
  setStatus("请在浏览器提示中允许使用摄像头。");

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "user" }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    if (session !== run) {
      releaseTracks(stream);
      return;
    }

    run.stream = stream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (session === run) stopCamera("摄像头已断开，请重新连接后开启。", "warning");
      }, { once: true });
    }
    frame.hidden = false;
    empty.hidden = true;
    video.srcObject = stream;
    await video.play();
    if (session !== run) return;
    fitPreview();
    setCameraState("on");
    setStatus("摄像头已开启，正在识别画面。");
    scheduleFrame(run);
  } catch (error) {
    if (session === run) {
      stopCamera(CAMERA_ERRORS[error.name] ?? "暂时无法开启摄像头，请检查设备后重试。", "warning");
    }
  }
}

startButton.addEventListener("click", startCamera);
stopButton.addEventListener("click", () => stopCamera("摄像头已停止。"));
frameSize.addEventListener("change", () => {
  if (!session) return;
  resetSampling(session);
  if (badge.dataset.state === "on") setStatus("正在用新的上传分辨率识别。");
});
mirror.addEventListener("change", () => {
  frame.classList.toggle("is-mirrored", mirror.checked);
  paintOverlay();
});
new ResizeObserver(fitPreview).observe(surface);
video.addEventListener("resize", fitPreview);
document.addEventListener("visibilitychange", () => {
  if (document.hidden && session) stopCamera("页面已切到后台，摄像头已关闭。");
});
window.addEventListener("pagehide", () => {
  if (session) stopCamera("摄像头已关闭。");
});
