from __future__ import annotations

import argparse
import html
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PPStructureV3


DOC_TITLE_LABELS = {"doc_title"}
TITLE_LABELS = {
    "paragraph_title",
    "abstract_title",
    "reference_title",
    "content_title",
}
BODY_LABELS = {"text", "abstract", "reference", "content"}
CAPTION_LABELS = {
    "figure_title",
    "table_title",
    "chart_title",
    "figure_table_chart_title",
    "vision_footnote",
}
VISUAL_LABELS = {"image", "figure", "table", "chart", "flowchart", "seal"}
NOISE_LABELS = {
    "header",
    "header_image",
    "footer",
    "footer_image",
    "aside_text",
    "number",
}
FORMULA_NUMBER_LABELS = {"formula_number"}
KEEPABLE_EMPTY_LABELS = VISUAL_LABELS | {"formula"}

CHINESE_NUMERALS = "一二三四五六七八九十百千万零"


@dataclass(slots=True)
class PageBlock:
    label: str
    content: str
    bbox: tuple[int, int, int, int]
    order: int | None
    image_path: str | None = None
    image_obj: Any = None

    @property
    def has_image(self) -> bool:
        return self.image_path is not None and self.image_obj is not None


@dataclass(slots=True)
class PageData:
    page_index: int
    width: int | None
    height: int | None
    raw_markdown: str
    blocks: list[PageBlock]


@dataclass(slots=True)
class ConversionConfig:
    output_dir: Path
    use_table_recognition: bool = True
    use_formula_recognition: bool = True
    use_chart_recognition: bool = True
    table_mode: str = "image"
    skip_toc_pages: bool = True
    save_debug_json: bool = True
    max_pages: int | None = None
    dropped_labels: set[str] = field(default_factory=lambda: set(NOISE_LABELS))


@dataclass(slots=True)
class ConversionResult:
    markdown_path: Path
    debug_path: Path | None
    pages_total: int
    pages_kept: int


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ").replace("\xa0", " ")


def clean_escaped_text(text: str) -> str:
    return (
        text.replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace('\\"', '"')
        .replace("\\'", "'")
    )


def collapse_extra_blank_lines(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    return f"{text}\n" if text else ""


def strip_html_tags(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<img[^>]*>", "[图片]", text, flags=re.I)
    text = re.sub(r"</?(div|span|p|html|body|thead|tbody|strong|b|em|i)[^>]*>", "", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text, flags=re.S)
    text = html.unescape(text)
    text = normalize_newlines(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def clean_block_text(text: str) -> str:
    text = normalize_newlines(clean_escaped_text(text or ""))
    text = text.strip()
    if not text:
        return ""
    if "<" in text and ">" in text and "<table" not in text.lower():
        text = strip_html_tags(text)
    text = text.replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def needs_space_between(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        return True
    if left[-1] in ",:;)]}" and right[0].isascii() and right[0].isalnum():
        return True
    return False


def smart_join(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    if left.endswith("-") and right[:1].isascii() and right[:1].isalnum():
        return f"{left[:-1]}{right}"
    joiner = " " if needs_space_between(left, right) else ""
    return f"{left}{joiner}{right}"


def is_list_like(line: str) -> bool:
    return bool(
        re.match(r"^[-*]\s+", line)
        or re.match(r"^\d+[.)、]\s+", line)
        or re.match(rf"^[{CHINESE_NUMERALS}]+、\s*", line)
    )


def merge_wrapped_lines(lines: list[str]) -> str:
    merged: list[str] = []
    current = ""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                merged.append(current)
                current = ""
            continue
        if is_list_like(stripped):
            if current:
                merged.append(current)
                current = ""
            merged.append(stripped)
            continue
        current = stripped if not current else smart_join(current, stripped)
    if current:
        merged.append(current)
    return "\n".join(merged)


def normalize_body_text(text: str) -> str:
    text = clean_block_text(text)
    if not text:
        return ""
    paragraphs = []
    for chunk in re.split(r"\n{2,}", text):
        lines = [line.strip() for line in chunk.splitlines() if line.strip()]
        if not lines:
            continue
        paragraphs.append(merge_wrapped_lines(lines))
    return "\n\n".join(paragraphs).strip()


def normalize_table_html(table_html: str) -> str:
    table_html = normalize_newlines(table_html)
    table_html = re.sub(r"</?(html|body)[^>]*>", "", table_html, flags=re.I)
    table_html = re.sub(r">\s+<", "><", table_html)
    return table_html.strip()


def pad_rows(rows: list[list[str]]) -> list[list[str]]:
    max_cols = max((len(row) for row in rows), default=0)
    return [row + [""] * (max_cols - len(row)) for row in rows]


def is_trivial_rows(rows: list[list[str]]) -> bool:
    flattened = [cell.strip() for row in rows for cell in row if cell.strip()]
    if not flattened:
        return True
    if len(rows) == 1 and len(flattened) <= 2:
        return True
    return False


def html_table_to_markdown(table_html: str) -> str:
    table_html = normalize_table_html(table_html)
    if re.search(r"\b(rowspan|colspan)\s*=", table_html, flags=re.I):
        return table_html

    row_matches = re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, flags=re.I | re.S)
    rows: list[list[str]] = []
    header_flags: list[bool] = []

    for row_html in row_matches:
        cell_matches = re.findall(r"<(t[dh])[^>]*>(.*?)</t[dh]>", row_html, flags=re.I | re.S)
        if not cell_matches:
            continue
        header_flags.append(all(cell_type.lower() == "th" for cell_type, _ in cell_matches))
        rows.append([strip_html_tags(cell).replace("|", "\\|") for _, cell in cell_matches])

    if not rows:
        return strip_html_tags(table_html)
    if is_trivial_rows(rows):
        return ""

    rows = pad_rows(rows)
    header = rows[0]
    body = rows[1:]
    if len(rows) > 1 and not header_flags[0] and sum(bool(cell) for cell in rows[0]) < sum(bool(cell) for cell in rows[1]):
        header = [f"列{i + 1}" for i in range(len(rows[0]))]
        body = rows

    markdown_lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    markdown_lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(markdown_lines)


def is_pipe_table_text(text: str) -> bool:
    lines = [line.strip() for line in clean_block_text(text).splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    return sum(1 for line in lines if "|" in line) >= 2


def pipe_table_to_markdown(text: str) -> str:
    rows = []
    for line in clean_block_text(text).splitlines():
        stripped = line.strip().strip("|")
        if not stripped:
            continue
        if "|" not in stripped:
            continue
        rows.append([cell.strip().replace("|", "\\|") for cell in stripped.split("|")])

    if not rows or is_trivial_rows(rows):
        return clean_block_text(text)

    rows = pad_rows(rows)
    header = rows[0]
    body = rows[1:]
    markdown_lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    markdown_lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(markdown_lines)


def standardize_caption_line(line: str, default_kind: str | None = None) -> str:
    line = clean_block_text(line)
    if not line:
        return ""

    inferred_kind = infer_caption_kind(line, default_kind)
    patterns = [
        (r"^(?:图|fig(?:ure)?)\s*([0-9]+(?:[.\-][0-9]+)*)\s*[:：. ]?\s*(.+)$", "图"),
        (r"^(?:表|table)\s*([0-9]+(?:[.\-][0-9]+)*)\s*[:：. ]?\s*(.+)$", "表"),
        (r"^(?:图表|chart)\s*([0-9]+(?:[.\-][0-9]+)*)\s*[:：. ]?\s*(.+)$", "图表"),
    ]
    lowered = line.lower()
    for pattern, kind in patterns:
        match = re.match(pattern, lowered, flags=re.I)
        if match:
            number = match.group(1).replace("-", ".")
            title = line[match.start(2) :].strip(" .。")
            return f"> {kind} {number}：{title}"

    if inferred_kind:
        return f"> {inferred_kind}：{line}"
    return f"> 说明：{line}"


def standardize_source_line(line: str) -> str:
    line = clean_block_text(line)
    match = re.match(r"^(数据来源|资料来源|来源)\s*[:：]?\s*(.+)$", line)
    if not match:
        return line
    return f"> {match.group(1)}：{match.group(2).strip()}"


def normalize_caption_blocks(text: str) -> str:
    lines = text.split("\n")
    normalized: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            normalized.append("")
            continue
        if re.match(r"^(数据来源|资料来源|来源)\s*[:：]?", line):
            normalized.append(standardize_source_line(line))
            continue
        if re.match(r"^(图|表|图表|Figure|Fig\.?|Table|Chart)\s*\d", line, flags=re.I):
            normalized.append(standardize_caption_line(line))
            continue
        normalized.append(raw_line)
    return "\n".join(normalized)


def infer_caption_kind(text: str, fallback: str | None = None) -> str | None:
    text = clean_block_text(text)
    if not text:
        return fallback
    if re.search(r"(?:^|[^A-Za-z])(表|table)(?:\s|[0-9A-Za-z．.、：:])", text, flags=re.I):
        return "表"
    if re.search(r"(?:^|[^A-Za-z])(图|fig(?:ure)?|chart)(?:\s|[0-9A-Za-z．.、：:])", text, flags=re.I):
        return "图"
    if any(keyword in text for keyword in ("趋势图", "结构图", "流程图", "示意图", "折线图", "柱状图", "饼图")):
        return "图"
    if any(keyword in text for keyword in ("明细表", "对照表", "统计表", "汇总表")):
        return "表"
    return fallback


def is_source_text(text: str) -> bool:
    return bool(re.match(r"^(数据来源|资料来源|来源)\s*[:：]?", clean_block_text(text)))


def is_caption_text(text: str) -> bool:
    text = clean_block_text(text)
    if not text or len(text) > 80:
        return False
    if re.match(r"^(图|表|图表|Figure|Fig\.?|Table|Chart)\s*\d", text, flags=re.I):
        return True
    return infer_caption_kind(text) is not None and ("图" in text or "表" in text)


def looks_like_heading(line: str) -> bool:
    line = clean_block_text(line)
    if not line or len(line) > 80:
        return False
    if line.startswith("|") or line.startswith(">") or "[图片]" in line:
        return False
    if re.search(r"[=+\-*/^{}\\]", line) and len(line) < 40:
        return False
    if line.endswith(("。", "；", ";")):
        return False
    return bool(
        re.match(rf"^第[{CHINESE_NUMERALS}0-9]+[章节篇部分]\s*", line)
        or re.match(rf"^[{CHINESE_NUMERALS}]+、\s*", line)
        or re.match(rf"^（[{CHINESE_NUMERALS}]+）\s*", line)
        or re.match(r"^\d+(?:\.\d+){0,3}[.)、．]?\s+", line)
    )


def infer_heading_level(text: str, label: str) -> int:
    text = clean_block_text(text)
    if label in DOC_TITLE_LABELS:
        return 1
    if label in {"abstract_title", "reference_title", "content_title"}:
        return 2
    if re.match(rf"^第[{CHINESE_NUMERALS}0-9]+[章节篇部分]\s*", text):
        return 2
    if re.match(rf"^[{CHINESE_NUMERALS}]+、\s*", text):
        return 2
    if re.match(rf"^（[{CHINESE_NUMERALS}]+）\s*", text):
        return 3
    match = re.match(r"^(\d+(?:\.\d+){0,5})[.)、．]?\s+", text)
    if match:
        depth = match.group(1).count(".")
        return min(6, 2 + depth)
    return 3 if label in TITLE_LABELS else 4


def render_heading(text: str, label: str) -> str:
    text = clean_block_text(text)
    if not text:
        return ""
    level = infer_heading_level(text, label)
    return f"{'#' * level} {text}"


def render_abstract_or_reference(text: str, heading: str) -> str:
    text = normalize_body_text(text)
    if not text:
        return ""
    pattern = rf"^(?:{heading})[:：]?\s*"
    content = re.sub(pattern, "", text, count=1)
    return f"## {heading}\n\n{content.strip()}" if content.strip() else f"## {heading}"


def render_visual_block(block: PageBlock) -> str:
    parts: list[str] = []
    if block.image_path:
        parts.append(f"![](<{block.image_path}>)")

    content = clean_block_text(block.content)
    if block.label in {"chart", "flowchart"} and content:
        if "<table" in content.lower():
            table_md = html_table_to_markdown(content)
            if table_md:
                parts.append(table_md)
        elif is_pipe_table_text(content):
            parts.append(pipe_table_to_markdown(content))
    if block.label == "seal" and content:
        parts.append(f"> 印章识别：{content}")
    return "\n\n".join(part for part in parts if part).strip()


def render_table_block(block: PageBlock, config: ConversionConfig) -> str:
    content = clean_escaped_text(normalize_newlines(block.content or "")).strip()
    image_markdown = f"![](<{block.image_path}>)" if block.image_path else ""

    if config.table_mode == "image":
        return image_markdown

    if "<table" in content.lower():
        table_md = html_table_to_markdown(content)
        table_html = normalize_table_html(content)
        if config.table_mode == "html":
            return table_html or image_markdown
        if config.table_mode == "hybrid":
            if re.search(r"\b(rowspan|colspan)\s*=", table_html, flags=re.I):
                return "\n\n".join(part for part in [image_markdown, table_html] if part)
            return "\n\n".join(part for part in [image_markdown, table_md or table_html] if part)
        if table_md:
            return table_md
        return image_markdown or table_html
    if content:
        cleaned = normalize_body_text(strip_html_tags(content) if "<" in content and ">" in content else content)
        if cleaned:
            return cleaned
    if block.image_path:
        return image_markdown
    return ""


def render_formula_block(block: PageBlock) -> str:
    formula = clean_block_text(block.content)
    if formula:
        formula = formula.strip("$")
        return f"$$\n{formula}\n$$"
    if block.image_path:
        return f"![](<{block.image_path}>)"
    return ""


def render_algorithm_block(text: str) -> str:
    text = normalize_body_text(text)
    if not text:
        return ""
    return f"```text\n{text}\n```"


def render_caption_block(block: PageBlock) -> str:
    text = clean_block_text(block.content)
    if not text:
        return ""
    if block.label == "table_title":
        return standardize_caption_line(text, default_kind="表")
    if block.label in {"figure_title", "chart_title", "figure_table_chart_title"}:
        return standardize_caption_line(text, default_kind="图")
    return standardize_caption_line(text)


def render_footnote(text: str) -> str:
    text = normalize_body_text(text)
    if not text:
        return ""
    if is_source_text(text):
        return standardize_source_line(text)
    if is_caption_text(text):
        return standardize_caption_line(text)
    return f"> 注：{text}"


def render_block(block: PageBlock, config: ConversionConfig) -> str:
    if block.label in DOC_TITLE_LABELS | TITLE_LABELS:
        return render_heading(block.content, block.label)

    if block.label == "abstract":
        return render_abstract_or_reference(block.content, "摘要")

    if block.label == "reference":
        return render_abstract_or_reference(block.content, "参考文献")

    if block.label == "algorithm":
        return render_algorithm_block(block.content)

    if block.label == "formula":
        return render_formula_block(block)

    if block.label in FORMULA_NUMBER_LABELS:
        text = clean_block_text(block.content)
        return f"> 公式编号：{text}" if text else ""

    if block.label == "table":
        return render_table_block(block, config)

    if block.label in VISUAL_LABELS:
        return render_visual_block(block)

    if block.label in CAPTION_LABELS:
        return render_caption_block(block) if block.label != "vision_footnote" else render_footnote(block.content)

    if block.label == "footnote":
        return render_footnote(block.content)

    if block.label in BODY_LABELS:
        text = normalize_body_text(block.content)
        if is_source_text(text):
            return standardize_source_line(text)
        if is_caption_text(text):
            return standardize_caption_line(text)
        if block.label == "content" and looks_like_toc_text(text):
            return f"## 目录\n\n{text}"
        return text

    text = normalize_body_text(block.content)
    if is_source_text(text):
        return standardize_source_line(text)
    if is_caption_text(text):
        return standardize_caption_line(text)
    if looks_like_heading(text):
        return render_heading(text, "paragraph_title")
    return text


def sort_blocks(blocks: list[PageBlock]) -> list[PageBlock]:
    return sorted(
        blocks,
        key=lambda block: (
            block.order is None,
            block.order if block.order is not None else 10**9,
            block.bbox[1],
            block.bbox[0],
        ),
    )


def remove_page_number_lines(text: str) -> str:
    cleaned = []
    for line in text.split("\n"):
        stripped = line.strip()
        if re.fullmatch(r"[-–—]?\s*\d{1,4}\s*[-–—]?", stripped):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def split_stuck_headings(text: str) -> str:
    return re.sub(r"([^\n])(\s*#{2,6}\s+)", r"\1\n\n\2", text)


def normalize_heading_lines(text: str) -> str:
    lines = text.split("\n")
    normalized: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            normalized.append("")
            continue
        if re.match(r"^#{1,6}\s+", line):
            normalized.append(line)
            continue
        if "|" in line:
            normalized.append(raw_line)
            continue
        if looks_like_heading(line):
            normalized.append(render_heading(line, "paragraph_title"))
            continue
        normalized.append(raw_line)
    return "\n".join(normalized)


def add_spacing_around_special_blocks(text: str) -> str:
    out: list[str] = []
    lines = text.split("\n")
    for line in lines:
        stripped = line.strip()
        is_special = bool(re.match(r"^#{1,6}\s+", stripped)) or stripped.startswith("> ") or stripped.startswith("| ")
        if is_special and out and out[-1].strip():
            out.append("")
        out.append(stripped if is_special else line)
    return "\n".join(out)


def post_clean_markdown(text: str) -> str:
    text = normalize_newlines(text)
    text = clean_escaped_text(text)
    text = split_stuck_headings(text)
    text = remove_page_number_lines(text)
    text = normalize_caption_blocks(text)
    text = normalize_heading_lines(text)
    text = add_spacing_around_special_blocks(text)
    return collapse_extra_blank_lines(text)


def looks_like_toc_text(text: str) -> bool:
    if not text:
        return False
    score = 0
    head = text[:200]
    if "目录" in head or "contents" in head.lower():
        score += 3
    if len(re.findall(r"\.{2,}\s*\d+", text)) >= 3:
        score += 3
    if len(re.findall(rf"[{CHINESE_NUMERALS}]+、", text)) >= 4:
        score += 2
    if len(re.findall(r"^\s*\d+(?:\.\d+)*\s+\S+", text, flags=re.M)) >= 4:
        score += 1
    return score >= 5


def is_toc_page(page: PageData) -> bool:
    raw_text = clean_block_text(page.raw_markdown)
    if raw_text and looks_like_toc_text(raw_text):
        return True

    body_lines = [clean_block_text(block.content) for block in page.blocks if block.content]
    page_text = "\n".join(line for line in body_lines if line)
    if looks_like_toc_text(page_text):
        return True

    label_counter = Counter(block.label for block in page.blocks)
    return label_counter.get("content", 0) > 0 and label_counter.get("paragraph_title", 0) > 0 and looks_like_toc_text(page_text)


def extract_page_data(result: Any) -> PageData:
    markdown_info = result.markdown if hasattr(result, "markdown") else {}
    blocks: list[PageBlock] = []

    for raw_block in result["parsing_res_list"]:
        image_meta = getattr(raw_block, "image", None) or {}
        blocks.append(
            PageBlock(
                label=str(getattr(raw_block, "label", "")),
                content=str(getattr(raw_block, "content", "") or ""),
                bbox=tuple(int(v) for v in getattr(raw_block, "bbox", [0, 0, 0, 0])),
                order=getattr(raw_block, "order_index", None),
                image_path=image_meta.get("path"),
                image_obj=image_meta.get("img"),
            )
        )

    return PageData(
        page_index=int(result["page_index"]),
        width=result.get("width"),
        height=result.get("height"),
        raw_markdown=markdown_info.get("markdown_texts", "") if isinstance(markdown_info, dict) else "",
        blocks=blocks,
    )


def should_keep_block(block: PageBlock, config: ConversionConfig) -> bool:
    if block.label in config.dropped_labels:
        return False
    if block.label in KEEPABLE_EMPTY_LABELS and block.has_image:
        return True
    return bool(clean_block_text(block.content))


def save_block_images(pages: list[PageData], output_dir: Path) -> None:
    for page in pages:
        for block in page.blocks:
            if not block.has_image:
                continue
            image_path = output_dir / block.image_path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            block.image_obj.save(image_path)


def render_page(page: PageData, config: ConversionConfig) -> str:
    rendered_blocks = []
    for block in sort_blocks(page.blocks):
        if not should_keep_block(block, config):
            continue
        rendered = render_block(block, config).strip()
        if rendered:
            rendered_blocks.append(rendered)
    return collapse_extra_blank_lines("\n\n".join(rendered_blocks))


def build_document_markdown(pages: list[PageData], config: ConversionConfig) -> str:
    kept_pages: list[str] = []
    for page in pages:
        if config.skip_toc_pages and is_toc_page(page):
            continue
        rendered_page = render_page(page, config)
        if rendered_page:
            kept_pages.append(rendered_page.strip())
    return post_clean_markdown("\n\n".join(kept_pages))


def build_debug_payload(pages: list[PageData], config: ConversionConfig) -> dict[str, Any]:
    debug_pages = []
    for page in pages:
        debug_pages.append(
            {
                "page_index": page.page_index,
                "width": page.width,
                "height": page.height,
                "is_toc_page": is_toc_page(page),
                "labels": Counter(block.label for block in page.blocks),
                "blocks": [
                    {
                        "label": block.label,
                        "order": block.order,
                        "bbox": block.bbox,
                        "image_path": block.image_path,
                        "content": clean_block_text(block.content),
                    }
                    for block in sort_blocks(page.blocks)
                ],
            }
        )
    return {
        "config": {
            "use_table_recognition": config.use_table_recognition,
            "use_formula_recognition": config.use_formula_recognition,
            "use_chart_recognition": config.use_chart_recognition,
            "table_mode": config.table_mode,
            "skip_toc_pages": config.skip_toc_pages,
            "max_pages": config.max_pages,
            "dropped_labels": sorted(config.dropped_labels),
        },
        "pages": debug_pages,
    }


def pdf_to_robust_markdown(pdf_path: Path, config: ConversionConfig) -> ConversionResult:
    pdf_path = pdf_path.expanduser().resolve()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = PPStructureV3(
        use_table_recognition=config.use_table_recognition,
        use_formula_recognition=config.use_formula_recognition,
        use_chart_recognition=config.use_chart_recognition,
    )

    pages: list[PageData] = []
    for index, result in enumerate(pipeline.predict_iter(str(pdf_path), format_block_content=False)):
        if config.max_pages is not None and index >= config.max_pages:
            break
        pages.append(extract_page_data(result))

    markdown_text = build_document_markdown(pages, config)
    markdown_path = config.output_dir / f"{pdf_path.stem}_robust.md"
    markdown_path.write_text(markdown_text, encoding="utf-8")

    save_block_images(pages, config.output_dir)

    debug_path = None
    if config.save_debug_json:
        debug_path = config.output_dir / f"{pdf_path.stem}_debug.json"
        debug_payload = build_debug_payload(pages, config)
        debug_path.write_text(json.dumps(debug_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    pages_kept = sum(1 for page in pages if not (config.skip_toc_pages and is_toc_page(page)))
    return ConversionResult(
        markdown_path=markdown_path,
        debug_path=debug_path,
        pages_total=len(pages),
        pages_kept=pages_kept,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="把 PDF 重建成更适合 RAG / chunking / 检索的 Markdown。",
    )
    parser.add_argument("pdf", type=Path, help="输入 PDF 路径")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("pp_output"), help="输出目录")
    parser.add_argument("--max-pages", type=int, default=None, help="仅处理前 N 页，便于调试")
    parser.add_argument(
        "--table-mode",
        choices=["image", "html", "markdown", "hybrid"],
        default="image",
        help="表格输出模式：image 保持原样，html 保留原始表格，markdown 转成 Markdown，hybrid 同时保留图片和结构化文本",
    )
    parser.add_argument("--keep-toc", action="store_true", help="保留目录页")
    parser.add_argument("--no-debug-json", action="store_true", help="不输出调试 JSON")
    parser.add_argument("--no-table-recognition", action="store_true", help="关闭表格识别")
    parser.add_argument("--no-formula-recognition", action="store_true", help="关闭公式识别")
    parser.add_argument("--no-chart-recognition", action="store_true", help="关闭图表识别")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = ConversionConfig(
        output_dir=args.output_dir,
        use_table_recognition=not args.no_table_recognition,
        use_formula_recognition=not args.no_formula_recognition,
        use_chart_recognition=not args.no_chart_recognition,
        table_mode=args.table_mode,
        skip_toc_pages=not args.keep_toc,
        save_debug_json=not args.no_debug_json,
        max_pages=args.max_pages,
    )

    result = pdf_to_robust_markdown(args.pdf, config)
    print(f"Markdown: {result.markdown_path}")
    if result.debug_path:
        print(f"Debug JSON: {result.debug_path}")
    print(f"Pages kept: {result.pages_kept}/{result.pages_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
