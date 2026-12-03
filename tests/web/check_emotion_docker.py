"""Verify the public model cache and detector switching in an isolated Linux Compose project."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().with_name("fixtures")
LABELS = {"angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"}
CONTAINER_REQUEST = r"""
import sys
from urllib.request import Request, urlopen

base = 'http://127.0.0.1:8000'
path = sys.argv[1]
if path == '/api/emotion':
    source = sys.argv[2].encode('ascii')
    image = sys.stdin.buffer.read()
    content = (b'--deepface-multipart\r\n'
               b'Content-Disposition: form-data; name="source"\r\n\r\n'
               + source + b'\r\n--deepface-multipart\r\n'
               b'Content-Disposition: form-data; name="img"; filename="sample"\r\n'
               b'Content-Type: application/octet-stream\r\n\r\n'
               + image + b'\r\n--deepface-multipart--\r\n')
    request = Request(base + path, data=content,
                      headers={'Content-Type': 'multipart/form-data; boundary=deepface-multipart'})
    with urlopen(request, timeout=30) as response:
        sys.stdout.buffer.write(response.read())
else:
    with urlopen(base + path, timeout=10) as response:
        print(response.headers.get_content_type())
        sys.stdout.flush()
        sys.stdout.buffer.write(response.read())
"""


def check_results(result, expected):
    faces = sorted(result["results"], key=lambda face: (face["region"]["x"], face["region"]["y"]))
    assert len(faces) == expected, result
    assert result["image_width"] > 0 and result["image_height"] > 0, result
    for face in faces:
        assert face["dominant_emotion"] in LABELS and set(face["emotion"]) == LABELS, face
        assert abs(sum(face["emotion"].values()) - 100) < 1e-3, face
        assert face["region"]["w"] > 0 and face["region"]["h"] > 0, face
    return faces


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", default="local", help="Tag already built by docker compose build app")
    parser.add_argument("--distant-frame", type=Path, help="Known distant-face fixture for checking alignment switching")
    args = parser.parse_args()
    project = f"local-expression-web-check-{os.getpid()}"
    compose = ["docker", "compose", "--project-name", project, "-f", str(ROOT / "deploy/compose.yml")]
    env = {
        **os.environ,
        "DEEPFACE_SITE_ADDRESS": "localhost",
        "DEEPFACE_RELEASE": args.release,
        "DEEPFACE_FACE_DETECTOR": "yunet",
        "DEEPFACE_YUNET_SCORE_THRESHOLD": "0.85",
        "DEEPFACE_YUNET_DETECT_BEFORE_ALIGN": "1",
        "DEEPFACE_YUNET_REFINE_INPUT": "1",
        "DEEPFACE_EMOTION_MODEL": "",
        "DEEPFACE_PHOTO_EMOTION_MODEL": "",
        "DEEPFACE_CAMERA_EMOTION_MODEL": "",
    }

    def run(*args, body=None):
        process = subprocess.run(compose + list(args), input=body, cwd=ROOT, env=env, capture_output=True, timeout=125)
        if process.returncode != 0:
            raise RuntimeError(process.stderr.decode("utf-8", errors="replace"))
        return process.stdout

    def request(path, body=None, source="photo"):
        return run("exec", "-T", "app", "python", "-c", CONTAINER_REQUEST, path, source, body=body)

    samples = [
        ("single", (FIXTURES / "single.png").read_bytes(), 1),
        ("pair", (FIXTURES / "pair.png").read_bytes(), 2),
        ("blank", (FIXTURES / "blank.png").read_bytes(), 0),
    ]

    checked = []
    try:
        for detector in ("yunet", "opencv", "yunet"):
            env["DEEPFACE_FACE_DETECTOR"] = detector
            run("up", "-d", "--no-build", "--wait", "--wait-timeout", "90", "app")
            assert json.loads(request("/healthz").split(b"\n", 1)[1]) == {"status": "ready"}
            report = {
                label: check_results(json.loads(request("/api/emotion", body)), count)
                for label, body, count in samples
            }
            for label, body, count in samples:
                camera = check_results(json.loads(request("/api/emotion", body, "camera")), count)
                assert camera == report[label], (detector, label, camera)
            checked.append(report)
            print(detector, {label: len(faces) for label, faces in report.items()}, flush=True)
        original, alternative, rolled_back = checked
        assert original == rolled_back, "Rollback result differs from the initial YuNet result"
        assert original["single"][0]["region"] != alternative["single"][0]["region"]
        assert b'id="image-file"' in request("/")
        assert b'id="camera-video"' in request("/camera")
        assert request("/assets/camera-results.mjs").splitlines()[0] in {b"text/javascript", b"application/javascript"}
        for model in ("yunet", "mobilefacenet"):
            run("exec", "-T", "app", "test", "-s", f"/app/webapp/third_party/opencv-zoo-{model}/LICENSE")
        weights = run("exec", "-T", "app", "ls", "/home/deepface/.deepface/weights").decode().splitlines()
        assert sorted(weights) == [
            "face_detection_yunet_2023mar.onnx",
            "facial_expression_recognition_mobilefacenet_2022july.onnx",
        ], weights
        if args.distant_frame:
            frame = args.distant_frame.read_bytes()
            env["DEEPFACE_YUNET_REFINE_INPUT"] = "0"
            counts = []
            for enabled, expected in (("0", 0), ("1", 1), ("0", 0)):
                env["DEEPFACE_YUNET_DETECT_BEFORE_ALIGN"] = enabled
                run("up", "-d", "--no-build", "--wait", "--wait-timeout", "90", "app")
                faces = check_results(json.loads(request("/api/emotion", frame)), expected)
                counts.append(len(faces))
            print("Distant frame, legacy / detect first / legacy:", counts, flush=True)
        platform = run("exec", "-T", "app", "uname", "-sm").decode().strip()
        network = subprocess.check_output(
            ["docker", "network", "inspect", f"{project}_backend", "--format", "{{.Internal}}"],
            cwd=ROOT, text=True,
        ).strip()
        assert network == "true", network
        print(f"{platform}, internal network, only public model weights, YuNet result restored")
    finally:
        run("down")


if __name__ == "__main__":
    cli()
