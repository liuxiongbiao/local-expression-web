"""Build a standalone application source archive for a personal GitHub repository."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "local-expression-web"
PUBLIC_FILES = (
    ".github/ISSUE_TEMPLATE/01-report-bug.yaml",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/pull_request_template.md",
    ".github/workflows/web-tests.yml",
    ".gitignore",
    "CITATION.cff",
    "LICENSE",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "benchmarks/emotion/README.md",
    "camera_demo.py",
    "image_demo.py",
    "requirements_web.txt",
    "requirements_web_test.txt",
    "deploy/.env.example",
    "deploy/Dockerfile",
    "deploy/Dockerfile.dockerignore",
    "deploy/README.md",
    "docs/demo-photo.png",
    "scripts/export_expression_web.py",
    "tests/web/fixtures/README.md",
    "tests/web/fixtures/blank.png",
    "tests/web/fixtures/pair.png",
    "tests/web/fixtures/single.png",
    "webapp/third_party/opencv-zoo-mobilefacenet/LICENSE",
    "webapp/third_party/opencv-zoo-yunet/LICENSE",
)
SOURCE_PATTERNS = (
    "benchmarks/emotion/*.py",
    "benchmarks/emotion/*.mjs",
    "benchmarks/emotion/annotations.example.json",
    "deploy/*.yml",
    "deploy/*.txt",
    "deploy/Caddyfile",
    "deploy/access/*.caddy",
    "tests/web/*.py",
    "tests/web/*.test.mjs",
    "webapp/*.py",
    "webapp/public/*.html",
    "webapp/public/assets/*.css",
    "webapp/public/assets/*.js",
    "webapp/public/assets/*.mjs",
)


def export(output: Path) -> int:
    """Archive reviewed source and fixtures without bringing the upstream Git history."""
    paths = {ROOT / name for name in PUBLIC_FILES}
    for pattern in SOURCE_PATTERNS:
        paths.update(ROOT.glob(pattern))

    invalid = [path for path in sorted(paths) if not path.is_file() or path.resolve() != path]
    if invalid:
        raise ValueError(f"Missing or redirected release input: {invalid[0]}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, Path(PROJECT) / path.relative_to(ROOT))
    return len(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / f"{PROJECT}.zip")
    args = parser.parse_args()
    count = export(args.output.resolve())
    print(f"{count} files written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
