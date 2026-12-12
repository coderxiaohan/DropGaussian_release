#!/usr/bin/env python3
"""Typeset the reviewed plain-text defense speech without changing its wording."""
import re
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'article/midterm/15页精简版/中期答辩_十分钟讲稿.txt'


def set_font(style, size, bold=False, color='243347'):
    style.font.name = 'Microsoft YaHei'
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    fonts.set(qn('w:eastAsia'), 'Microsoft YaHei')


def main():
    text = SOURCE.read_text(encoding='utf-8')
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    durations = [int(s) for s in re.findall(r'建议用时：(\d+) 秒', text)]
    assert len(durations) == 15 and sum(durations) == 600
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.7)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.header_distance = sec.footer_distance = Cm(.8)
    normal = doc.styles['Normal']
    set_font(normal, 11)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.widow_control = True
    set_font(doc.styles['Title'], 19, True, '082B66')
    set_font(doc.styles['Heading 1'], 13, True, '082B66')
    doc.styles['Heading 1'].paragraph_format.space_before = Pt(13)
    doc.styles['Heading 1'].paragraph_format.space_after = Pt(4)
    doc.styles['Heading 1'].paragraph_format.keep_with_next = True
    reminder = False
    for i, line in enumerate(lines):
        if i == 0:
            p = doc.add_paragraph(line, 'Title')
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif re.match(r'第 \d+ 页｜', line) or line in ('使用说明', '试讲提醒（不朗读）'):
            p = doc.add_paragraph(line, 'Heading 1')
            reminder = line == '试讲提醒（不朗读）'
        else:
            p = doc.add_paragraph(line)
            if line.startswith('建议用时：'):
                p.paragraph_format.keep_with_next = True
                for run in p.runs:
                    run.font.size = Pt(10)
                    run.font.bold = True
                    run.font.color.rgb = RGBColor.from_string('306CAA')
            elif line.startswith('['):
                p.paragraph_format.keep_with_next = True
                for run in p.runs:
                    run.font.size = Pt(9)
                    run.font.color.rgb = RGBColor.from_string('66758A')
            elif i in (1, 2) or reminder:
                for run in p.runs:
                    run.font.size = Pt(9)
                    run.font.color.rgb = RGBColor.from_string('66758A')
            else:
                p.paragraph_format.first_line_indent = Pt(22)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = footer.add_run('中期答辩讲稿  ·  ')
    r.font.name, r.font.size = 'Microsoft YaHei', Pt(9)
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    doc.core_properties.title = '硕士学位论文中期答辩十分钟讲稿'
    doc.core_properties.author = '吴晓涵'
    doc.core_properties.subject = '对应最新版15页图文版答辩PPT；包含逐页时间和指图提示'
    output = SOURCE.with_suffix('.docx')
    doc.save(output)
    restored = Document(output)
    assert [p.text for p in restored.paragraphs] == lines
    with ZipFile(output) as z:
        assert z.testzip() is None
    spoken = text.split('试讲提醒（不朗读）')[0]
    parts = re.split(r'第 (\d+) 页｜', spoken)
    chars = 0
    for i in range(1, len(parts), 2):
        body = parts[i+1].split('\n\n', 1)[1]
        body = re.sub(r'\[[^\]]*\]', '', body)
        chars += len(re.findall(r'[\u4e00-\u9fffA-Za-z0-9]', body))
    print(f'Output: {output}\nSlides: 15\nSuggested duration: {sum(durations)} seconds\nSpoken characters (including acronyms): {chars}\nText preserved exactly.')


if __name__ == '__main__':
    main()
