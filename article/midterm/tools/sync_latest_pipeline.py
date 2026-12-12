#!/usr/bin/env python3
"""Replace only the complete editable pipeline in the latest defense decks."""
import hashlib
import json
import shutil
from zipfile import ZipFile

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches

import build_midterm as b
import build_midterm_compact as c


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(slide):
    return digest(slide._element.xml.encode())


def sync(path, page, source):
    prs = Presentation(path)
    slide = prs.slides[page - 1]
    groups = [s for s in slide.shapes if s.shape_type == MSO_SHAPE_TYPE.GROUP]
    assert len(groups) == 1 and groups[0].name.startswith('Complete original pipeline')
    old = groups[0]
    old_element = old._element
    parent, index = old_element.getparent(), old_element.getparent().index(old_element)
    dest = tuple(v / Inches(1) for v in (old.left, old.top, old.width, old.height))
    other_slides = {str(i + 1): fingerprint(s) for i, s in enumerate(prs.slides) if i != page - 1}
    other_shapes = {s.shape_id: digest(s._element.xml.encode()) for s in slide.shapes if s is not old
                    and s.shape_id != old.shape_id}
    old_notes = slide.notes_slide.notes_text_frame.text
    backup = c.OUT / 'backups' / (path.stem + '_before_pipeline_sync_' + digest(path.read_bytes())[:10] + '.pptx')
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    parent.remove(old_element)
    group = b.transplant(source.slides[0], slide, rect=(0, 0, 32, 18), dest=dest,
                         name=f'Complete original pipeline — {len(source.slides[0].shapes)} editable objects')
    parent.remove(group._element)
    parent.insert(index, group._element)
    assert len(group.shapes) == len(source.slides[0].shapes)
    prs.save(path)
    restored = Presentation(path)
    for number, value in other_slides.items():
        assert fingerprint(restored.slides[int(number) - 1]) == value, number
    updated_slide = restored.slides[page - 1]
    assert updated_slide.notes_slide.notes_text_frame.text == old_notes
    for s in updated_slide.shapes:
        if s.shape_id in other_shapes:
            assert digest(s._element.xml.encode()) == other_shapes[s.shape_id]
    updated = next(s for s in updated_slide.shapes if s.shape_type == MSO_SHAPE_TYPE.GROUP)
    for a, z in zip(source.slides[0].shapes, updated.shapes):
        assert a.name == z.name and a.shape_type == z.shape_type
        if a.has_text_frame:
            assert a.text == z.text
        if a.shape_type == MSO_SHAPE_TYPE.PICTURE:
            assert digest(a.image.blob) == digest(z.image.blob)
        if a.shape_type == MSO_SHAPE_TYPE.LINE:
            assert abs(z.line.width - int(a.line.width * dest[2] / 32)) <= 1
    for sl in restored.slides:
        ids = [n.get('id') for n in sl._element.iter() if n.tag.endswith('}cNvPr')]
        assert len(ids) == len(set(ids))
        for node in sl._element.iter():
            if node.tag.endswith(('}stCxn', '}endCxn')):
                assert node.get('id') in ids
    with ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
    return {
        'output': str(path.relative_to(b.ROOT)), 'updated_page': page,
        'backup': str(backup.relative_to(b.ROOT)), 'source_sha256': digest(b.PIPELINE.read_bytes()),
        'native_pipeline_objects': len(updated.shapes),
        'unchanged_slide_xml': other_slides,
        'other_shapes_and_notes_preserved': True,
        'images_and_scaled_line_widths_verified': True,
    }


def main():
    source = Presentation(b.PIPELINE)
    target = c.OUT / (c.NAME + '_图文版.pptx')
    reports = [sync(target, 3, source), sync(c.OUT / '完整流程图_带抬头.pptx', 1, source)]
    manifest_path = c.OUT / 'manifest_visual.json'
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest['sources']:
        if entry['path'] == str(b.PIPELINE.relative_to(b.ROOT)):
            entry['sha256'] = reports[0]['source_sha256']
    manifest['latest_revision_pages'] = [3]
    manifest['unchanged_slide_xml'] = reports[0]['unchanged_slide_xml']
    manifest['full_pipeline_native_objects'] = reports[0]['native_pipeline_objects']
    manifest['pipeline_sync_revision'] = reports
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (c.OUT / 'pipeline_sync_verification.json').write_text(json.dumps(reports, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps([{k: v for k, v in r.items() if k != 'unchanged_slide_xml'} for r in reports], ensure_ascii=False))


if __name__ == '__main__':
    main()
