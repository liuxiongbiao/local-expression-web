import { readFileSync } from "node:fs";
import {
  CAMERA_RESULT_POLICY, MAX_RESULT_AGE_MS, stabilizeCameraFaces,
} from "../../webapp/public/assets/camera-results.mjs";

const { newestWeight, minimumScore, minimumMargin } = CAMERA_RESULT_POLICY;
const rules = {
  smoothed: {},
  "score-60": { minimumScore: 60 },
  "margin-10": { minimumMargin: 10 },
  "score-60-margin-10": { minimumScore: 60, minimumMargin: 10 },
  weighted: { newestWeight },
  "weighted-gate": { newestWeight, minimumScore, minimumMargin },
  "camera-default": CAMERA_RESULT_POLICY,
};
const repeats = Number(process.argv[2] ?? 0);
const timings = Object.fromEntries(Object.keys(rules).map((rule) => [rule, []]));
const samples = JSON.parse(readFileSync(0, "utf8"));
const clips = samples.map((sample) => {
  const tracks = Object.fromEntries(Object.keys(rules).map((rule) => [rule, []]));
  let previousTime = -Infinity;
  return (sample.frames ?? []).map((frame) => {
    const time = frame.nominal_time_s * 1000;
    const continuous = time - previousTime < MAX_RESULT_AGE_MS;
    previousTime = time;
    const labels = { raw: frame.detections.map((face) => face.dominant_emotion) };
    for (const [rule, policy] of Object.entries(rules)) {
      const previous = continuous ? tracks[rule] : [];
      tracks[rule] = stabilizeCameraFaces(frame.detections, previous, policy);
      for (let attempt = 0; attempt < repeats; attempt++) {
        const started = performance.now();
        stabilizeCameraFaces(frame.detections, previous, policy);
        timings[rule].push(performance.now() - started);
      }
      labels[rule] = tracks[rule].map(({ label }) => label);
    }
    return {
      continuous,
      ranked: tracks.smoothed.map(({ ranking }) => ranking),
      camera_ranked: tracks["camera-default"].map(({ ranking }) => ranking),
      camera_retained: tracks["camera-default"].map(({ retained }) => retained),
      labels,
    };
  });
});

function timingSummary(values) {
  values.sort((left, right) => left - right);
  const percentile = (fraction) => values[Math.ceil(values.length * fraction) - 1] ?? null;
  return { count: values.length, p50_ms: percentile(0.50), p95_ms: percentile(0.95) };
}

const processing = repeats ? Object.fromEntries(Object.entries(timings).map(([rule, values]) => [
  rule, timingSummary(values),
])) : {};
process.stdout.write(JSON.stringify({ rules: { raw: null, ...rules }, clips, processing }));
