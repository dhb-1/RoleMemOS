"""将结果报告 Markdown 转为 Word 文档（python-docx，含表格、代码块、标题）。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


def set_cjk_font(run, name="Microsoft YaHei", size=None, bold=None, color=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def add_inline(par, text, size=10.0, base_bold=False, color=None):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = par.add_run(part[2:-2])
            set_cjk_font(r, size=size, bold=True, color=color)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            r = par.add_run(part[1:-1])
            set_cjk_font(r, name="Consolas", size=size - 0.5, bold=base_bold,
                         color=color or (0x1F, 0x3A, 0x5F))
        else:
            r = par.add_run(part)
            set_cjk_font(r, size=size, bold=base_bold, color=color)


def set_cell_bg(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_table(doc, rows: list[list[str]]):
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j in range(ncols):
            cell = table.cell(i, j)
            text = row[j] if j < len(row) else ""
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            add_inline(p, text, size=8.5, base_bold=(i == 0),
                       color=None if i > 0 else (0x1F, 0x3A, 0x5F))
            if i == 0:
                set_cell_bg(cell, "DCE6F1")
    doc.add_paragraph()


def parse_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def is_sep_row(line: str) -> bool:
    s = line.strip()
    return bool(re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?", s))


def convert(md_path: Path, docx_path: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Pt(60)
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):
            i += 1
            code = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run("\n".join(code))
            set_cjk_font(r, name="Consolas", size=8.5, color=(0x33, 0x33, 0x33))
            continue
        if s.startswith("|") and i + 1 < n and is_sep_row(lines[i + 1]):
            rows = [parse_table_row(s)]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(parse_table_row(lines[i]))
                i += 1
            add_table(doc, rows)
            continue
        if re.fullmatch(r"-{3,}", s):
            p = doc.add_paragraph()
            pPr = p._p.get_or_add_pPr()
            pbdr = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:color"), "BFBFBF")
            pbdr.append(bottom)
            pPr.append(pbdr)
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            level = len(m.group(1))
            text = m.group(2)
            p = doc.add_paragraph()
            sizes = {1: 18, 2: 14, 3: 11.5, 4: 10.5}
            p.paragraph_format.space_before = Pt(10 if level <= 2 else 6)
            p.paragraph_format.space_after = Pt(4)
            if level == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(p, text, size=sizes[level], base_bold=True,
                       color=(0x1F, 0x3A, 0x5F) if level <= 2 else (0x20, 0x20, 0x20))
            i += 1
            continue
        if s.startswith(">"):
            text = s.lstrip("> ").strip()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(14)
            p.paragraph_format.space_after = Pt(4)
            add_inline(p, text, size=9.5, color=(0x55, 0x55, 0x55))
            i += 1
            continue
        mb = re.match(r"^([-*])\s+(.*)$", s)
        if mb:
            indent = (len(line) - len(line.lstrip(" "))) // 2
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(18 + indent * 14)
            p.paragraph_format.first_line_indent = Pt(-12)
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, ("• " if indent == 0 else "◦ ") + mb.group(2), size=10.0)
            i += 1
            continue
        mn = re.match(r"^(\d+)\.\s+(.*)$", s)
        if mn:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(18)
            p.paragraph_format.first_line_indent = Pt(-14)
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, f"{mn.group(1)}. {mn.group(2)}", size=10.0)
            i += 1
            continue
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        add_inline(p, s, size=10.0)
        i += 1
    doc.save(str(docx_path))
    return docx_path


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("RoleMemOS_批量评测结果报告.md")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".docx")
    out = convert(src, dst)
    print(f"wrote {out} ({out.stat().st_size} bytes)")
