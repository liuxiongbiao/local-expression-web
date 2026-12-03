// 照片页和摄像头页共用的画框、表情标题和分数面板。
const EMOTIONS = {
  angry: "愤怒",
  disgust: "厌恶",
  fear: "恐惧",
  happy: "高兴",
  sad: "悲伤",
  surprise: "惊讶",
  neutral: "中性",
};
const FACE_COLORS = ["#83e6c1", "#c2adff", "#ffd191", "#9dc8ff", "#ffafc3"];

function emotionLabel(emotion) {
  return EMOTIONS[emotion] ?? "表情不明确";
}

function faceColor(index) {
  return FACE_COLORS[index % FACE_COLORS.length];
}

export function drawFaceAnnotations(context, faces, { mirrored = false, fontSize } = {}) {
  const { width, height } = context.canvas;
  const size = fontSize ?? Math.max(14, Math.round(Math.max(width / 30, height / 20)));
  const strokeWidth = Math.max(2, Math.round(size / 8));
  const padding = Math.max(4, Math.round(size / 3));
  context.font = `700 ${size}px "Microsoft YaHei", "PingFang SC", sans-serif`;
  context.textBaseline = "middle";

  for (const [index, face] of faces.entries()) {
    const { x, y, w, h } = face.region;
    // 镜像预览只翻转横向画框坐标，检测结果仍以原图坐标表示。
    const left = mirrored ? width - x - w : x;
    const color = faceColor(index);
    const label = `${index + 1} · ${emotionLabel(face.dominant_emotion)}`;
    const labelWidth = Math.min(width, Math.ceil(context.measureText(label).width) + padding * 2);
    const labelHeight = size + padding * 2;
    const labelX = Math.max(0, Math.min(left, width - labelWidth));
    const labelY = Math.max(0, Math.min(y >= labelHeight ? y - labelHeight : y, height - labelHeight));

    context.lineWidth = strokeWidth + 2;
    context.strokeStyle = "#171522";
    context.strokeRect(left, y, w, h);
    context.lineWidth = strokeWidth;
    context.strokeStyle = color;
    context.strokeRect(left, y, w, h);
    context.fillStyle = color;
    context.fillRect(labelX, labelY, labelWidth, labelHeight);
    context.fillStyle = "#161522";
    context.fillText(label, labelX + padding, labelY + labelHeight / 2, Math.max(1, labelWidth - padding * 2));
  }
}

function createScoreRow(emotion, score) {
  const row = document.createElement("li");
  row.className = "score-row";
  const label = document.createElement("span");
  label.textContent = EMOTIONS[emotion];
  const track = document.createElement("span");
  track.className = "score-track";
  track.setAttribute("aria-hidden", "true");
  const fill = document.createElement("span");
  fill.className = "score-fill";
  fill.style.width = `${Math.max(0, Math.min(100, score))}%`;
  track.append(fill);
  const value = document.createElement("span");
  value.className = "score-value";
  value.textContent = `${score.toFixed(1)}%`;
  row.append(label, track, value);
  return row;
}

export function createScorePanel(panel) {
  const empty = panel.querySelector("#scores-empty");
  const content = panel.querySelector("#score-content");
  const picker = panel.querySelector("#face-picker");
  const name = panel.querySelector("#face-name");
  const dominantEmotion = panel.querySelector("#dominant-emotion");
  const dominantScore = panel.querySelector("#dominant-score");
  const scoreList = panel.querySelector("#score-list");
  let faces = [];
  let selected = 0;

  function selectFace(index) {
    selected = index;
    const face = faces[index];
    const dominant = face.dominant_emotion;
    content.style.setProperty("--face-color", faceColor(index));
    name.textContent = `人脸 ${index + 1}`;
    dominantEmotion.textContent = emotionLabel(dominant);
    dominantScore.textContent = dominant === null ? "" : `${face.emotion[dominant].toFixed(1)}%`;
    for (const [buttonIndex, button] of Array.from(picker.children).entries()) {
      button.setAttribute("aria-pressed", String(buttonIndex === index));
    }

    const scores = Object.entries(face.emotion).sort((left, right) => right[1] - left[1]);
    scoreList.replaceChildren(...scores.map(([emotion, score]) => createScoreRow(emotion, score)));
  }

  return (results) => {
    const changedCount = faces.length !== results.length;
    faces = results;
    const count = faces.length;
    empty.hidden = count !== 0;
    content.hidden = count === 0;
    picker.hidden = count < 2;

    if (changedCount) {
      picker.replaceChildren();
      if (count > 1) {
        for (const index of faces.keys()) {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = `人脸 ${index + 1}`;
          button.style.setProperty("--face-color", faceColor(index));
          button.addEventListener("click", () => selectFace(index));
          picker.append(button);
        }
      }
    }

    if (count === 0) {
      selected = 0;
      name.textContent = "";
      dominantEmotion.textContent = "";
      dominantScore.textContent = "";
      scoreList.replaceChildren();
      return;
    }
    selectFace(Math.min(selected, count - 1));
  };
}
