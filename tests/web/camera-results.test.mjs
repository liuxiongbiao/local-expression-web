import assert from "node:assert/strict";
import { test } from "node:test";
import {
  CAMERA_RESULT_POLICY, decideCameraLabel, rankCameraScores, stabilizeCameraFaces,
} from "../../webapp/public/assets/camera-results.mjs";

function face(x, happy, sad) {
  return {
    region: { x, y: 10, w: 70, h: 100 },
    dominant_emotion: happy > sad ? "happy" : "sad",
    emotion: { angry: 0, disgust: 0, fear: 0, happy, sad, surprise: 0, neutral: 0 },
  };
}

test("three frames suppress a one-frame spike and follow the next sustained label", () => {
  let tracks = [];
  const labels = [];
  for (const [index, [happy, sad]] of [[90, 10], [90, 10], [10, 90], [90, 10], [10, 90], [10, 90]].entries()) {
    tracks = stabilizeCameraFaces([face(10 + index, happy, sad)], tracks);
    labels.push(decideCameraLabel(rankCameraScores(tracks[0].face)));
  }
  assert.deepEqual(labels, ["happy", "happy", "happy", "happy", "sad", "sad"]);
  assert.equal(tracks[0].history.length, 3);
  assert.equal(tracks[0].face.region.x, 15);
});

test("two people keep separate score histories even when result order changes", () => {
  const previous = stabilizeCameraFaces([face(10, 90, 10), face(160, 10, 90)], []);
  const tracks = stabilizeCameraFaces([face(165, 50, 50), face(12, 50, 50)], previous);
  assert.equal(tracks[0].face.emotion.sad, 70);
  assert.equal(tracks[1].face.emotion.happy, 70);
});

test("missing, unassociated, and ambiguous faces restart the history", () => {
  const previous = stabilizeCameraFaces([face(10, 90, 10), face(50, 10, 90)], []);
  const [ambiguous, arrived] = stabilizeCameraFaces([face(28, 25, 75), face(200, 25, 75)], previous);
  assert.equal(ambiguous.history.length, 1);
  assert.equal(arrived.history.length, 1);
  const resumed = stabilizeCameraFaces([face(10, 25, 75)], stabilizeCameraFaces([], previous));
  assert.equal(resumed[0].face.emotion.sad, 75);
  const contention = stabilizeCameraFaces([face(8, 50, 50), face(20, 50, 50)], previous.slice(0, 1));
  assert.deepEqual(contention.map((track) => track.history.length), [1, 1]);
});

test("the highest score and first-to-second margin can be evaluated independently", () => {
  const nearTie = rankCameraScores({
    ...face(10, 60, 33),
    emotion: { happy: 49, sad: 46, neutral: 5 },
  });
  assert.deepEqual(nearTie, { label: "happy", score: 49, margin: 3 });
  assert.equal(decideCameraLabel(nearTie), "happy");
  assert.equal(decideCameraLabel(nearTie, { minimumScore: 60 }), null);
  assert.equal(decideCameraLabel(nearTie, { minimumMargin: 10 }), null);
  const wideGap = rankCameraScores({ ...face(10, 55, 34), emotion: { happy: 55, sad: 34, neutral: 11 } });
  assert.equal(decideCameraLabel(wideGap, { minimumScore: 60 }), null);
  assert.equal(decideCameraLabel(wideGap, { minimumMargin: 10 }), "happy");
  assert.equal(decideCameraLabel(rankCameraScores(face(10, 50, 50))), "sad");
});

test("camera policy bridges one near-tie and then shows ongoing uncertainty", () => {
  let tracks = [];
  const labels = [];
  const retained = [];
  for (const [happy, sad] of [[75, 25], [75, 25], [18, 82], [49, 51], [0, 100]]) {
    tracks = stabilizeCameraFaces([face(10, happy, sad)], tracks, CAMERA_RESULT_POLICY);
    labels.push(tracks[0].label);
    retained.push(tracks[0].retained);
    const total = Object.values(tracks[0].face.emotion).reduce((left, right) => left + right);
    assert.equal(total, 100);
  }
  assert.deepEqual(labels, ["happy", "happy", "happy", null, "sad"]);
  assert.deepEqual(retained, [false, false, true, false, false]);
});

test("camera policy keeps uncertainty and transition state separate by person", () => {
  const initial = stabilizeCameraFaces([face(10, 50, 50), face(160, 10, 90)], [], CAMERA_RESULT_POLICY);
  assert.deepEqual(initial.map(({ label }) => label), [null, "sad"]);
  const switched = stabilizeCameraFaces([face(162, 100, 0), face(12, 90, 10)], initial, CAMERA_RESULT_POLICY);
  assert.deepEqual(switched.map(({ label }) => label), ["happy", "happy"]);
  const arrived = stabilizeCameraFaces([face(280, 49, 51)], switched, CAMERA_RESULT_POLICY);
  assert.equal(arrived[0].history.length, 1);
  assert.equal(arrived[0].label, null);
});
