#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PPStructureV3


IGNORE_LABELS = {
    "number",
    "header",
    "footer",
    "header_image",
    "footer_image",
    "aside_text",
    "seal",
}

TITLE_LABELS = {
    "doc_title",
    "paragraph_title",
    "title",
}

IMAGE_LABELS = {
    "image",
    "chart",
}

FORMULA_LABELS = {
    "formula",
    "equation",
    "equation_isolated",
    "equation_inline",
}


@dataclass
class ExportStats:
    pages: int = 0
    images: int = 0
    tables: int = 0
    formulas: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OmniDocBench-oriented PPStructureV3 exporter with optional official evaluation."
    )
    parser.add_argument(
        "--input-dir",
        default="OmniDocBench-main/demo_data/omnidocbench_demo/images",
        help="Folder containing page images.",
    )
    parser.add_argument(
        "--output-dir",
        default="omnidocbench_ppstructurev3_end2end_output",
        help="Folder for exported markdown files.",
    )
    parser.add_argument(
        "--omnidocbench-root",
        default="OmniDocBench-main",
        help="OmniDocBench repository root, used for optional evaluation.",
    )
    parser.add_argument(
        "--gt-json",
        default="OmniDocBench-main/demo_data/omnidocbench_demo/OmniDocBench_demo.json",
        help="Ground-truth json used by OmniDocBench official evaluation.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process the first N images. 0 means all.",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove the existing output directory before export.",
    )
    parser.add_argument(
        "--save-debug",
        action="store_true",
        help="Write one debug json per page with normalized block data.",
    )
    parser.add_argument(
        "--run-eval",
        action="store_true",
        help="Run OmniDocBench official end2end evaluation after export.",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def clean_html_table(html: str) -> str:
    html = normalize_text(html)
    html = re.sub(r"</?(?:html|body)>", "", html, flags=re.IGNORECASE)
    html = html.strip()
    if not html.startswith("<table") and "<table" in html:
        html = html[html.index("<table") :]
    return html


def ensure_formula_block(text: str) -> str:
    text = normalize_text(text)
    if not text:
        return ""
    if text.startswith("$$") and text.endswith("$$"):
        return text
    if text.startswith(r"\[") and text.endswith(r"\]"):
        return text
    return f"$$\n{text}\n$$"


def split_non_empty_lines(text: str) -> list[str]:
    return [line for line in normalize_text(text).split("\n") if line]


def looks_like_slide_page(blocks: list[dict]) -> bool:
    kept_blocks = [block for block in blocks if block["label"] not in IGNORE_LABELS]
    if not kept_blocks:
        return False
    if any(block["label"] in {"table"} | FORMULA_LABELS for block in kept_blocks):
        return False

    title_count = sum(1 for block in kept_blocks if block["label"] in TITLE_LABELS)
    text_blocks = [
        block
        for block in kept_blocks
        if block["label"] == "text" and block["content"] and len(block["content"]) <= 120
    ]
    if title_count == 0 or len(text_blocks) < 4 or len(kept_blocks) > 12:
        return False

    x_positions = [block["bbox"][0] for block in text_blocks]
    return max(x_positions) - min(x_positions) >= 60


def render_slide_text(block: dict, base_indent: int) -> str:
    text = normalize_text(block["content"])
    if not text:
        return ""
    if re.match(r"^[-*•]\s+", text):
        return text
    prefix = "\t - " if block["bbox"][0] >= base_indent + 60 else "- "
    return prefix + text.lstrip("-*• ").strip()


def save_block_image(block_obj, stem: str, block_index: int, image_dir: Path) -> str | None:
    image_payload = getattr(block_obj, "image", None)
    if not isinstance(image_payload, dict):
        return None
    image = image_payload.get("img")
    if image is None:
        return None
    ext = ".jpg"
    rel_name = f"{stem}_{block_index}{ext}"
    image_path = image_dir / rel_name
    image.save(image_path)
    return f"./imgs/{rel_name}"


def collect_blocks(page_result) -> list[dict]:
    blocks: list[dict] = []
    for block in page_result["parsing_res_list"]:
        item = block.to_dict()
        item["content"] = item.get("content") or ""
        item["_obj"] = block
        blocks.append(item)
    return blocks


def render_page(
    page_result,
    stem: str,
    output_dir: Path,
    save_debug: bool,
    stats: ExportStats,
) -> None:
    image_dir = output_dir / "imgs"
    image_dir.mkdir(parents=True, exist_ok=True)

    blocks = collect_blocks(page_result)
    slide_mode = looks_like_slide_page(blocks)
    slide_texts = [block for block in blocks if block["label"] == "text" and block["content"]]
    slide_base_indent = min((block["bbox"][0] for block in slide_texts), default=0)

    parts: list[str] = []
    debug_blocks: list[dict] = []

    for block in blocks:
        label = block["label"]
        content = block["content"]
        bbox = block["bbox"]
        rendered = ""

        if save_debug:
            debug_blocks.append(
                {
                    "label": label,
                    "order_index": block.get("order_index"),
                    "order_label": block.get("order_label"),
                    "bbox": bbox,
                    "content": normalize_text(content)[:2000],
                }
            )

        if label in IGNORE_LABELS:
            continue

        if label in TITLE_LABELS:
            title_lines = split_non_empty_lines(content)
            if slide_mode:
                rendered = "\n\n".join(f"# - {line.lstrip('-*• ').strip()}" for line in title_lines)
            else:
                rendered = "\n\n".join(f"# {line.lstrip('# ').strip()}" for line in title_lines)
        elif label == "figure_title":
            rendered = "\n\n".join(split_non_empty_lines(content))
        elif label == "table":
            html = clean_html_table(content)
            if html:
                stats.tables += 1
                rendered = html
        elif label in IMAGE_LABELS:
            image_ref = save_block_image(block["_obj"], stem, block["index"], image_dir)
            if image_ref:
                stats.images += 1
                rendered = f"![]({image_ref})"
        elif label in FORMULA_LABELS:
            formula = ensure_formula_block(content)
            if formula:
                stats.formulas += 1
                rendered = formula
        elif label == "text":
            if slide_mode:
                rendered = render_slide_text(block, slide_base_indent)
            else:
                rendered = "\n".join(split_non_empty_lines(content))
        else:
            rendered = "\n".join(split_non_empty_lines(content))

        rendered = rendered.strip("\r\n ")
        if rendered:
            parts.append(rendered)

    markdown = "\n\n".join(parts).strip() + "\n"
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)
    (output_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")

    if save_debug:
        (output_dir / f"{stem}.debug.json").write_text(
            json.dumps(debug_blocks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    stats.pages += 1


def export_markdown(
    input_dir: Path,
    output_dir: Path,
    limit: int,
    clean_output: bool,
    save_debug: bool,
) -> ExportStats:
    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "imgs").mkdir(parents=True, exist_ok=True)

    pipeline = PPStructureV3()
    image_paths = sorted(
        path
        for path in input_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if limit > 0:
        image_paths = image_paths[:limit]

    stats = ExportStats()
    for image_path in image_paths:
        results = list(
            pipeline.predict(
                str(image_path),
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        )
        if not results:
            continue
        render_page(
            page_result=results[0],
            stem=image_path.stem,
            output_dir=output_dir,
            save_debug=save_debug,
            stats=stats,
        )
    return stats


def build_eval_config(output_dir: Path, gt_json: Path) -> str:
    return (
        "end2end_eval:\n"
        "  metrics:\n"
        "    text_block:\n"
        "      metric:\n"
        "        - Edit_dist\n"
        "    display_formula:\n"
        "      metric:\n"
        "        - Edit_dist\n"
        "        - CDM_plain\n"
        "    table:\n"
        "      metric:\n"
        "        - TEDS\n"
        "        - Edit_dist\n"
        "    reading_order:\n"
        "      metric:\n"
        "        - Edit_dist\n"
        "  dataset:\n"
        "    dataset_name: end2end_dataset\n"
        "    ground_truth:\n"
        f"      data_path: {gt_json.resolve().as_posix()}\n"
        "    prediction:\n"
        f"      data_path: {output_dir.resolve().as_posix()}\n"
        "    match_method: quick_match\n"
    )


def run_official_eval(omnidocbench_root: Path, output_dir: Path, gt_json: Path) -> Path:
    config_path = output_dir / "_omnidocbench_eval.yaml"
    config_path.write_text(build_eval_config(output_dir, gt_json), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    subprocess.run(
        [sys.executable, "pdf_validation.py", "-c", str(config_path.resolve())],
        cwd=omnidocbench_root,
        env=env,
        check=True,
    )

    metric_result = (
        omnidocbench_root
        / "result"
        / f"{output_dir.name}_quick_match_metric_result.json"
    )
    return metric_result


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    omnidocbench_root = Path(args.omnidocbench_root)
    gt_json = Path(args.gt_json)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    stats = export_markdown(
        input_dir=input_dir,
        output_dir=output_dir,
        limit=args.limit,
        clean_output=args.clean_output,
        save_debug=args.save_debug,
    )

    print(
        json.dumps(
            {
                "name": "omnidocbench_ppstructurev3_end2end",
                "output_dir": str(output_dir.resolve()),
                "pages": stats.pages,
                "images": stats.images,
                "tables": stats.tables,
                "formulas": stats.formulas,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.run_eval:
        metric_result = run_official_eval(
            omnidocbench_root=omnidocbench_root,
            output_dir=output_dir,
            gt_json=gt_json,
        )
        print(f"metric_result={metric_result.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
