// 网页和离线评测共用的人脸关联、三帧平滑和表情判定规则。
export const FRAME_INTERVAL_MS = 500;
export const MAX_RESULT_AGE_MS = 1500;
const HISTORY_LENGTH = 3;
const TRACK_IOU = 0.35;

// 分数采用百分制，分差和保留旧标签的容差以百分点计。
export const CAMERA_RESULT_POLICY = Object.freeze({
  newestWeight: 2,
  minimumScore: 45,
  minimumMargin: 8,
  retain: Object.freeze({ minimumScore: 32, maximumGap: 10 }),
});

function overlap(left, right) {
  const width = Math.max(0, Math.min(left.x + left.w, right.x + right.w) - Math.max(left.x, right.x));
  const height = Math.max(0, Math.min(left.y + left.h, right.y + right.h) - Math.max(left.y, right.y));
  const intersection = width * height;
  return intersection ? intersection / (left.w * left.h + right.w * right.h - intersection) : 0;
}

export function stabilizeCameraFaces(faces, previous, policy = {}) {
  const { newestWeight = 1, retain } = policy;
  const contenders = new Map();
  const candidates = faces.map((face) => previous.filter((track) => {
    if (overlap(face.region, track.face.region) < TRACK_IOU) return false;
    contenders.set(track, (contenders.get(track) ?? 0) + 1);
    return true;
  }));

  return faces.map((face, index) => {
    const [candidate] = candidates[index];
    // 只有两帧中的人脸框能唯一匹配时才复用历史，避免不同人之间串分。
    const track = candidates[index].length === 1 && contenders.get(candidate) === 1 ? candidate : null;
    const previousScores = track?.history ?? [];
    const history = [...previousScores.slice(1 - HISTORY_LENGTH), face.emotion];
    const extraWeight = newestWeight - 1; // 当前帧在历史列表里已经占一份权重。
    const emotion = Object.fromEntries(Object.keys(face.emotion).map((label) => [
      label, (history.reduce((sum, scores) => sum + (scores[label] ?? 0), 0) + extraWeight * face.emotion[label])
        / (history.length + extraWeight),
    ]));
    const smoothed = { ...face, emotion };
    const ranking = rankCameraScores(smoothed);
    const proposed = decideCameraLabel(ranking, policy);
    const previousLabel = track?.label;
    const previousScore = emotion[previousLabel];
    // 近似并列时，最多借用同一张脸上一帧的标签一次。
    const retained = Boolean(
      retain && previousLabel && previousLabel !== proposed && !track.retained
      && previousScore >= retain.minimumScore && ranking.score - previousScore <= retain.maximumGap
    );
    return { face: smoothed, history, ranking, label: retained ? previousLabel : proposed, retained };
  });
}

export function rankCameraScores(face) {
  const ranked = Object.entries(face.emotion).sort((left, right) => right[1] - left[1]);
  const [highest, score] = ranked[0] ?? [null, 0];
  const label = face.emotion[face.dominant_emotion] === score ? face.dominant_emotion : highest;
  return { label, score, margin: score - (ranked[1]?.[1] ?? 0) };
}

export function decideCameraLabel(
  { label, score, margin }, { minimumScore = 0, minimumMargin = 0 } = {},
) {
  return score >= minimumScore && margin >= minimumMargin ? label : null;
}
