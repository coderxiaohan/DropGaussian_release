#!/usr/bin/env python3
"""Replace only row three on the latest deck's future-work slide."""
import hashlib
import json
import shutil
from zipfile import ZipFile

from pptx import Presentation
from pptx.util import Inches

import build_midterm_compact as c


REPLACEMENTS = {
    '论文完善': 'CUDA 渲染优化',
    '实验材料与论证链条需系统整理。': '重复渲染与贡献统计开销待降低。',
    '统一实验记录和可视化，完成论文撰写与修改。':
        '探索专用贡献统计与中间结果复用，验证数值一致性、耗时和显存。',
}
NEW_NOTES = (
    '后续安排精简为三项。第一，利用等点数初始化与固定剪枝候选规则的保护开关实验区分机制贡献。'
    '第二，补充分场景分析和统一硬件下的收敛、耗时与FPS测量，不以点数减少替代加速证据。'
    '第三，针对多视角诊断中的重复渲染和反向贡献统计，探索专用CUDA统计内核与可共享中间结果复用，'
    '评估数值一致性、训练耗时和峰值显存。该项为后续研究计划，不宣称已经实现加速；'
    '复用需保持相机、高斯状态和统计语义一致。'
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    target = c.OUT / (c.NAME + '_图文版.pptx')
    prs = Presentation(target)
    assert len(prs.slides) == 15
    slide = prs.slides[13]
    targets = [s for s in slide.shapes if s.has_text_frame and s.text in REPLACEMENTS]
    assert len(targets) == 3
    target_ids = {s.shape_id for s in targets}
    untouched_slides = {str(i+1): digest(s._element.xml.encode())
                        for i, s in enumerate(prs.slides) if i != 13}
    untouched_shapes = {s.shape_id: digest(s._element.xml.encode())
                        for s in slide.shapes if s.shape_id not in target_ids}
    old_notes = slide.notes_slide.notes_text_frame.text
    backup = c.OUT / 'backups' / (target.stem + '_before_cuda_plan_' + digest(target.read_bytes())[:10] + '.pptx')
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        shutil.copy2(target, backup)
    for s in targets:
        old = s.text
        assert len(s.text_frame.paragraphs) == 1
        assert len(s.text_frame.paragraphs[0].runs) == 1
        s.text_frame.paragraphs[0].runs[0].text = REPLACEMENTS[old]
        if old == '论文完善':
            s.width = Inches(3.25)
    slide.notes_slide.notes_text_frame.text = NEW_NOTES
    prs.save(target)
    restored = Presentation(target)
    for number, value in untouched_slides.items():
        assert digest(restored.slides[int(number)-1]._element.xml.encode()) == value
    for s in restored.slides[13].shapes:
        if s.shape_id in untouched_shapes:
            assert digest(s._element.xml.encode()) == untouched_shapes[s.shape_id]
    assert restored.slides[13].notes_slide.notes_text_frame.text == NEW_NOTES
    with ZipFile(target) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
    manifest_path = c.OUT / 'manifest_visual.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['latest_revision_pages'] = [14]
    manifest['unchanged_slide_xml'] = untouched_slides
    for entry in manifest['slide_outline']:
        if entry['page'] == 14:
            entry['notes'] = NEW_NOTES
    report = {
        'updated_page': 14, 'changed_text_shapes': 3,
        'backup': str(backup.relative_to(c.ROOT)),
        'unchanged_other_slides': len(untouched_slides),
        'unchanged_other_shapes_on_page': len(untouched_shapes),
        'future_research_only': True, 'replacements': REPLACEMENTS,
    }
    manifest['cuda_plan_revision'] = report
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    notes_path = c.OUT / '逐页讲稿_15页图文版.txt'
    notes_text = notes_path.read_text()
    assert notes_text.count(old_notes) == 1
    notes_path.write_text(notes_text.replace(old_notes, NEW_NOTES))
    (c.OUT / 'cuda_plan_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
