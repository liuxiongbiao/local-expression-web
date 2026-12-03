"""Exercise the camera page in Chromium with a synthetic stream and a local API."""

import argparse
import base64
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import httpx
from PIL import Image
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().with_name("fixtures")
SIMULATED_CAMERA = """
async (constraints) => {
  const fixture = window.cameraTest;
  fixture.constraints = constraints;
  const image = new Image();
  const loaded = new Promise((resolve, reject) => {
    image.onload = resolve;
    image.onerror = reject;
  });
  image.src = fixture.image;
  await loaded;
  const source = document.createElement("canvas");
  source.width = fixture.width;
  source.height = fixture.height;
  const context = source.getContext("2d");
  const stream = source.captureStream(10);
  const track = stream.getVideoTracks()[0];
  fixture.track = track;
  const paint = () => {
    context.drawImage(image, 0, 0);
    track.requestFrame();
  };
  paint();
  const interval = setInterval(() => {
    if (track.readyState === "ended") clearInterval(interval);
    else paint();
  }, 100);
  return stream;
}
"""

CONTROLLED_API = """
const nativeFetch = window.fetch.bind(window);
window.fetch = (url, options) => {
  if (!String(url).endsWith("/emotion")) return nativeFetch(url, options);
  const test = window.cameraTest;
  const next = test.sequence[test.requests.length] ?? test.sequence[0];
  const request = { at: performance.now(), done: false, aborted: false, source: options.body.get("source") };
  test.requests.push(request);
  test.active += 1;
  test.peak = Math.max(test.peak, test.active);
  return new Promise((resolve, reject) => {
    const finish = () => {
      test.active -= 1;
      request.done = true;
      options.signal.removeEventListener("abort", abort);
    };
    const abort = () => {
      clearTimeout(timer);
      finish();
      request.aborted = true;
      reject(new DOMException("Aborted", "AbortError"));
    };
    const timer = setTimeout(() => {
      finish();
      resolve(new Response(JSON.stringify({
        image_width: 640, image_height: 360, results: next.faces,
      }), { headers: { "content-type": "application/json" } }));
      setTimeout(() => {
        request.label = document.querySelector("#dominant-emotion").textContent;
        request.faceCount = document.querySelector("#face-picker").children.length;
      }, 45);
    }, next.delay ?? 20);
    options.signal.addEventListener("abort", abort, { once: true });
  });
};
const watch = () => {
  const target = document.querySelector("#dominant-emotion");
  new MutationObserver(() => {
    window.cameraTest.labels.push({ label: target.textContent, at: performance.now() });
  }).observe(target, { childList: true });
};
document.addEventListener("DOMContentLoaded", watch, { once: true });
"""


def input_frame(path: Path, frame_index: int = 0) -> dict:
    video = cv2.VideoCapture(str(path))
    try:
        if frame_index and not video.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            raise ValueError(f"Could not seek to fixture frame {frame_index}")
        ok, frame = video.read()
        if not ok:
            raise ValueError(f"Could not read the camera fixture {path}")
    finally:
        video.release()
    height, width = frame.shape[:2]
    ok, data = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError("Could not encode the camera fixture")
    return {
        "image": "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
        "width": width,
        "height": height,
        "active": 0,
        "peak": 0,
        "requests": [],
        "labels": [],
    }


def face(x, label):
    scores = dict.fromkeys(("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"), 0)
    scores[label] = 100
    return {"region": {"x": x, "y": 70, "w": 125, "h": 160}, "emotion": scores, "dominant_emotion": label}


def open_camera(browser, url, fixture, *, controlled=False, responses=None, baseline=False):
    page = browser.new_page(viewport={"width": 1120, "height": 820})
    if responses is not None:
        def collect(response):
            if response.url.endswith("/api/emotion") and response.ok:
                responses.append(response)

        page.on("response", collect)
    page.add_init_script(
        f"window.cameraTest = {json.dumps(fixture)}; "
        f"navigator.mediaDevices.getUserMedia = {SIMULATED_CAMERA};"
        + (CONTROLLED_API if controlled else ""),
    )
    path = "/camera?smoothing=baseline" if baseline else "/camera"
    page.goto(url + path)
    page.locator("#start-camera").click()
    expect(page.locator("#capture-size")).to_have_text("1280 × 720")
    requested = page.evaluate("cameraTest.constraints")
    assert requested["audio"] is False and requested["video"]["width"] == {"ideal": 1280}
    assert requested["video"]["height"] == {"ideal": 720}
    return page


def live_uploads(browser, url, fixture):
    responses = []
    page = open_camera(browser, url, fixture, responses=responses)
    measured = []
    try:
        for edge, dimensions in [(640, "640 × 360"), (960, "960 × 540")]:
            page.locator("#frame-size").select_option(str(edge))
            expect(page.locator("#upload-size")).to_have_text(dimensions)
            expect(page.locator("#request-duration")).to_have_text(re.compile(r"\d+ ms"))
            expect(page.locator("#dominant-emotion")).to_have_text("高兴")
            # A response for the previous resolution can finish during a switch.
            results = [response.json() for response in responses]
            matching = [result for result in results if result["image_width"] == edge]
            assert matching, (edge, results)
            faces = matching[-1]["results"]
            assert len(faces) == 1 and len(faces[0]["emotion"]) == 7, faces
            measured.append({
                "size": dimensions,
                "jpeg": page.locator("#upload-bytes").inner_text(),
                "latency": page.locator("#request-duration").inner_text(),
            })
    finally:
        page.close()
    return measured


def lifecycle(browser, url, fixture, *, baseline=False):
    happy, sad = face(70, "happy"), face(70, "sad")
    right_sad, right_neutral = face(310, "sad"), face(310, "neutral")
    fixture["sequence"] = [
        *[{"faces": [happy, right_sad]}] * 3,
        {"faces": [sad]},
        *[{"faces": [happy, right_neutral]}] * 3,
        *[{"faces": [sad]}] * 3,
        {"faces": []},
        {"faces": [happy]},
        {"faces": [sad], "delay": 1850},
        {"faces": [happy], "delay": 120},
        {"faces": [sad], "delay": 5000},
    ]
    page = open_camera(browser, url, fixture, controlled=True, baseline=baseline)
    try:
        expect(page.locator("#dominant-emotion")).to_have_text("高兴")
        expect(page.locator("#face-picker button")).to_have_count(2)
        alpha = "(x) => document.querySelector('#camera-overlay').getContext('2d').getImageData(x, 115, 1, 1).data[3]"
        assert page.evaluate(alpha, 445) > 0
        page.locator("#mirror-preview").uncheck()
        assert page.evaluate(alpha, 70) > 0
        assert page.evaluate(alpha, 445) == 0

        page.wait_for_function("cameraTest.requests.length >= 13")
        expect(page.locator("#score-content")).to_be_hidden(timeout=1450)
        assert not page.evaluate("cameraTest.requests[12].done")
        page.wait_for_function("cameraTest.requests.length >= 15")
        requests, labels, peak = page.evaluate("[cameraTest.requests, cameraTest.labels, cameraTest.peak]")
        assert all(request["source"] == "camera" for request in requests)
        assert [requests[index]["label"] for index in (3, 7, 8, 10, 11, 12, 13)] == [
            "高兴", "高兴", "悲伤", "", "高兴", "", "高兴",
        ], requests
        assert requests[3]["faceCount"] == 0 and requests[4]["faceCount"] == 2, requests
        latency = next(event["at"] - requests[7]["at"] for event in labels
                       if event["at"] >= requests[7]["at"] and event["label"] == "悲伤")
        intervals = [right["at"] - left["at"] for left, right in zip(requests, requests[1:])]
        assert peak == 1 and min(intervals) >= 499, requests

        page.locator("#stop-camera").click()
        page.wait_for_function("cameraTest.requests[14].aborted")
        expect(page.locator("#camera-state")).to_have_text("已关闭")
        expect(page.locator("#score-content")).to_be_hidden()
        assert page.evaluate("cameraTest.track.readyState") == "ended"
        assert page.evaluate("document.querySelector('#camera-video').srcObject") is None

        page.locator("#start-camera").click()
        expect(page.locator("#dominant-emotion")).to_have_text("高兴")
        page.evaluate("window.dispatchEvent(new Event('pagehide'))")
        expect(page.locator("#camera-state")).to_have_text("已关闭")
        assert page.evaluate("cameraTest.track.readyState") == "ended"
        return {
            "minimum_send_interval_ms": round(min(intervals), 1),
            "peak_concurrent_requests": peak,
            "controlled_label_change_ms": round(latency, 1),
        }
    finally:
        page.close()


def uncertain_camera_scores(browser, url, fixture):
    near_tie = face(70, "happy")
    near_tie["emotion"].update(happy=49, sad=48, neutral=3)
    fixture["sequence"] = [{"faces": [near_tie]}]
    page = open_camera(browser, url, fixture, controlled=True)
    try:
        expect(page.locator("#dominant-emotion")).to_have_text("表情不明确")
        expect(page.locator("#dominant-score")).to_have_text("")
        expect(page.locator("#score-list li")).to_have_count(7)
        alpha = page.evaluate("""() => document.querySelector('#camera-overlay')
            .getContext('2d').getImageData(445, 115, 1, 1).data[3]""")
        assert alpha > 0
    finally:
        page.close()


def check_split_models(url):
    image = (FIXTURES / "pair.png").read_bytes()
    with httpx.Client(base_url=url, trust_env=False, timeout=10) as client:
        def upload(source=None):
            response = client.post("/api/emotion", data={"source": source} if source else None,
                                   files={"img": ("pair.png", image)})
            return response.raise_for_status().json()["results"]

        photos = upload("photo")
        camera = upload("camera")
        assert len(photos) == len(camera) == 2
        assert upload() == photos
        assert [face["region"] for face in photos] == [face["region"] for face in camera]
        assert all(photo["emotion"] != frame["emotion"] for photo, frame in zip(photos, camera, strict=True))


def expect_two_faces_and_boxes(page, canvas_id):
    buttons = page.locator("#face-picker button")
    expect(buttons).to_have_count(2)
    for index in (0, 1):
        buttons.nth(index).click()
        expect(page.locator("#face-name")).to_have_text(f"人脸 {index + 1}")
        expect(page.locator("#score-list li")).to_have_count(7)
    colors = page.evaluate("""(id) => {
      const canvas = document.getElementById(id);
      const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
      let green = 0, purple = 0;
      for (let p = 0; p < data.length; p += 4) {
        if (data[p+3] !== 255) continue;
        if (data[p] === 131 && data[p+1] === 230 && data[p+2] === 193) green++;
        if (data[p] === 194 && data[p+1] === 173 && data[p+2] === 255) purple++;
      }
      return [green, purple];
    }""", canvas_id)
    assert min(colors) > 20, (canvas_id, colors)


def live_pair(browser, url, fixture):
    page = open_camera(browser, url, fixture)
    try:
        expect_two_faces_and_boxes(page, "camera-overlay")
    finally:
        page.close()


def photo_page(browser, url, screenshot: Path | None = None):
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    try:
        page.goto(url + "/")
        page.locator("#image-file").set_input_files(FIXTURES / "single.png")
        page.locator("#analyze-image").click()
        expect(page.locator("#face-name")).to_have_text("人脸 1")
        expect(page.locator("#score-list li")).to_have_count(7)

        page.locator("#image-file").set_input_files(FIXTURES / "pair.png")
        page.locator("#analyze-image").click()
        expect_two_faces_and_boxes(page, "result-canvas")
        if screenshot is not None:
            page.screenshot(path=screenshot, full_page=True, animations="disabled")
        expected = page.locator("#result-canvas").evaluate("(canvas) => [canvas.width, canvas.height]")
        for value, extension, image_format in (("png", ".png", "PNG"), ("jpeg", ".jpg", "JPEG")):
            page.locator("#download-format").select_option(value)
            with page.expect_download() as pending:
                page.locator("#download-image").click()
            download = pending.value
            assert download.suggested_filename.endswith(extension)
            with Image.open(download.path()) as image:
                assert image.format == image_format and list(image.size) == expected, image
    finally:
        page.close()


def photo_timeout(browser, url):
    page = browser.new_page()
    try:
        page.add_init_script("""(() => {
          let waitForTimeout = true;
          const schedule = window.setTimeout.bind(window);
          window.setTimeout = (callback, delay, ...args) => {
            return schedule(callback, delay === 30000 && waitForTimeout ? 40 : delay, ...args);
          };
          const nativeFetch = window.fetch.bind(window);
          window.fetch = (url, options) => {
            if (url !== "api/emotion" || !waitForTimeout) return nativeFetch(url, options);
            waitForTimeout = false;
            return new Promise((_, reject) => {
              options.signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
            });
          };
        })()""")
        page.goto(url + "/")
        page.locator("#image-file").set_input_files(FIXTURES / "single.png")
        button = page.locator("#analyze-image")
        button.click()
        expect(page.locator("#status")).to_have_text("识别请求超时，请重试。")
        expect(button).to_be_enabled()
        button.click()
        expect(page.locator("#dominant-emotion")).to_have_text("高兴")
        expect(page.locator("#score-list li")).to_have_count(7)
    finally:
        page.close()


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--chromium", type=Path)
    parser.add_argument("--pair-frame", type=int, help="Frame index for an optional two-face API check")
    parser.add_argument("--compare-smoothing", action="store_true", help="Replay the controlled sequence with both rules")
    parser.add_argument("--expect-split-models", action="store_true", help="Check that the two upload sources use different models")
    parser.add_argument("--screenshot", type=Path, help="Save the photo page after processing the two-face fixture")
    args = parser.parse_args()
    fixture = input_frame(args.video)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [sys.executable, "-B", "-m", "uvicorn", "webapp.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        with httpx.Client(base_url=url, trust_env=False, timeout=1) as client:
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    if client.get("/healthz").status_code == 200:
                        break
                except httpx.RequestError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("The local camera test API did not start")
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=args.chromium)
            try:
                print(json.dumps({"real_api": live_uploads(browser, url, fixture)}, ensure_ascii=False), flush=True)
                if args.pair_frame is not None:
                    live_pair(browser, url, input_frame(args.video, args.pair_frame))
                    print("Camera two-face scores and boxes OK", flush=True)
                print(json.dumps({"controlled_api": lifecycle(browser, url, fixture)}, ensure_ascii=False), flush=True)
                if args.compare_smoothing:
                    baseline = lifecycle(browser, url, fixture, baseline=True)
                    print(json.dumps({"controlled_baseline": baseline}, ensure_ascii=False), flush=True)
                uncertain_camera_scores(browser, url, fixture)
                print("Camera uncertainty, face box and seven scores OK", flush=True)
                if args.expect_split_models:
                    check_split_models(url)
                    print("Photo and camera classifiers are distinct, omitted source uses photo", flush=True)
                photo_page(browser, url, args.screenshot)
                print("Photo scores, boxes and PNG/JPEG downloads OK", flush=True)
                photo_timeout(browser, url)
                print("Photo timeout and retry OK", flush=True)
            finally:
                browser.close()
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    cli()
