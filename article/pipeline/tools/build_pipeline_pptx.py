#!/usr/bin/env python3
"""Redraw pipeline_v3 as a native editable PowerPoint with real Fern assets.

Run with python-pptx and Pillow. Pictures stay individually replaceable; all
panels, labels, mathematical text, connectors and mechanism glyphs are shapes.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[3]
FIGURES = ROOT / "article/pipeline_figures"
ASSETS = ROOT / "article/pipeline/fern_llff3"
EXTRA = ROOT / "article/pipeline/pptx_assets"
NAME = "geometry_complement_egd_dpp_pipeline_v3_fern_editable"
W, H, DPI = 1920, 1080, 60
INK, GRAY, BLUE, ORANGE = "243347", "66758A", "2378D3", "EA8A22"
PURPLE, GREEN, RED = "8C39D9", "13856F", "CF4545"
SERIF, SANS = "DejaVu Serif", "DejaVu Sans"
FLOW_LINE_WIDTH_MULTIPLIER = 1.8
NON_FLOW_LINE_PREFIXES = (
    "DPP_selection_heading_rule", "DPP_schematic_protection_shield",
    "DPP_shield_check", "Editable_filter_icon",
)


def px(value):
    return Inches(value / DPI)


def rgb(value):
    return RGBColor.from_string(value.lstrip("#"))


class Figure:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = px(W), px(H)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.assets = []
        self.elements = []
        self.anchors = []
        self.connections = []

    def record(self, shape, name, box, kind):
        shape.name = name
        # Override template/theme shadows, keeping the paper figure flat.
        sppr = shape._element.find("{http://schemas.openxmlformats.org/drawingml/2006/presentationDrawing}spPr")
        if sppr is None:
            sppr = shape._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}spPr")
        if sppr is not None:
            sppr.append(OxmlElement("a:effectLst"))
        style = shape._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}style")
        if style is not None:
            shape._element.remove(style)
        self.elements.append({"name": name, "kind": kind, "box_px": list(box)})
        return shape

    def box(self, x, y, w, h, fill="FFFFFF", stroke="AAB5C3", radius=True,
            width=1, name="panel", dashed=False):
        shape = self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                            px(x), px(y), px(w), px(h))
        if radius:
            shape.adjustments[0] = min(0.10, 16 / min(w, h))
        if fill:
            shape.fill.solid()
            shape.fill.fore_color.rgb = rgb(fill)
        else:
            shape.fill.background()
        if stroke:
            shape.line.color.rgb = rgb(stroke)
            shape.line.width = Pt(width)
            if dashed:
                dash = OxmlElement("a:prstDash")
                dash.set("val", "dash")
                shape.line._get_or_add_ln().append(dash)
        else:
            shape.line.fill.background()
        self.anchors.append((shape, x, y, w, h))
        return self.record(shape, name, (x, y, w, h), "shape")

    def text(self, text, x, y, w, h, size=18, bold=False, color=INK, align="center",
             italic=False, serif=False, name=None):
        shape = self.slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
        tf = shape.text_frame
        tf.clear()
        tf.margin_left = tf.margin_right = px(2)
        tf.margin_top = tf.margin_bottom = 0
        # Fit deliberate line breaks using the same locally available fonts.
        # Disable arbitrary word wrapping (e.g. Gaussia/ns or MVSAnywher/e).
        family = "DejaVuSerif" if serif else "DejaVuSans"
        suffix = ("-BoldItalic" if serif else "-BoldOblique") if bold and italic else "-Bold" if bold else ("-Italic" if serif else "-Oblique") if italic else ""
        font_path = f"/usr/share/fonts/truetype/dejavu/{family}{suffix}.ttf"
        metric = ImageFont.truetype(font_path, round(size * 8))
        lines = text.split("\n")
        widest = max(metric.getlength(line) / 8 for line in lines)
        effective = min(size, size * (w-6) / max(widest * 1.035, 1), (h-1)/(len(lines)*1.12))
        tf.word_wrap = False
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for index, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
            p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
            p.space_before = p.space_after = Pt(0)
            p.line_spacing = 1.06
            run = p.add_run()
            run.text = line
            run.font.name = SERIF if serif else SANS
            run.font.size = Pt(effective * 72 / DPI)
            run.font.bold, run.font.italic = bold, italic
            run.font.color.rgb = rgb(color)
        return self.record(shape, name or text.replace("\n", " / ")[:65], (x, y, w, h), "editable_text")

    def line(self, points, color=INK, width=1.7, dashed=False, arrow=True, name="connector"):
        if not name.startswith(NON_FLOW_LINE_PREFIXES):
            width = round(width * FLOW_LINE_WIDTH_MULTIPLIER, 2)
        for index, (a, b) in enumerate(zip(points, points[1:])):
            shape = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(a[0]), px(a[1]), px(b[0]), px(b[1]))
            shape.line.color.rgb = rgb(color)
            shape.line.width = Pt(width)
            ln = shape.line._get_or_add_ln()
            if dashed:
                dash = OxmlElement("a:prstDash")
                dash.set("val", "dash")
                ln.append(dash)
            if arrow and index == len(points) - 2:
                end = OxmlElement("a:tailEnd")
                end.set("type", "triangle")
                end.set("w", "med")
                end.set("len", "med")
                ln.append(end)
            self.record(shape, f"{name}_{index}", (min(a[0], b[0]), min(a[1], b[1]), abs(b[0]-a[0]), abs(b[1]-a[1])), "connector")
            self.connections.append((shape, a, b))

    def picture(self, path, x, y, w, h, name, border=False):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as im:
            iw, ih = im.size
        factor = min(w/iw, h/ih)
        dw, dh = iw*factor, ih*factor
        sx, sy = x+(w-dw)/2, y+(h-dh)/2
        shape = self.slide.shapes.add_picture(str(path), px(sx), px(sy), width=px(dw), height=px(dh))
        self.record(shape, name, (sx, sy, dw, dh), "embedded_picture")
        shape._element.nvPicPr.cNvPr.set("descr", str(path.relative_to(ROOT)))
        if border:
            self.box(sx, sy, dw, dh, fill=None, stroke="D2DBE7", radius=True, width=.5, name=f"{name}_frame")
        self.assets.append({"shape": name, "path": str(path.relative_to(ROOT)),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "original_pixels": [iw, ih], "crop": "none"})
        return shape

    def ellipse(self, x, y, w=32, h=18, color="C7DAEF", stroke="6B8CB2", angle=-25, name="schematic_Gaussian"):
        shape = self.slide.shapes.add_shape(MSO_SHAPE.OVAL, px(x), px(y), px(w), px(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(color)
        shape.line.color.rgb = rgb(stroke)
        shape.line.width = Pt(1.3)
        shape.rotation = angle
        # Ovals have a different connection-site enumeration than rectangles;
        # keep their short connectors geometrically fixed and independently editable.
        return self.record(shape, name, (x, y, w, h), "schematic_ellipse")

    def circle_label(self, text, x, y, d=38, size=18):
        s = self.ellipse(x, y, d, d, "FFFFFF", INK, 0, text+"_node")
        self.text(text, x, y, d, d, size, True)
        return s

    def camera_icon(self, x, y):
        self.box(x, y+5, 24, 16, None, GRAY, radius=True, width=.9, name="camera_pose_icon")
        self.ellipse(x+8, y+8, 10, 10, "FFFFFF", GRAY, 0, "camera_lens")
        self.box(x+4, y, 10, 5, "FFFFFF", GRAY, radius=True, width=.9)

    def cluster(self, x, y, scale=1, protected=False):
        layout = [(0,18),(25,9),(49,17),(17,34),(45,36),(65,2),(71,29)]
        for dx, dy in layout:
            self.ellipse(x+dx*scale,y+dy*scale,31*scale,17*scale,
                         stroke=PURPLE if protected else "6B8CB2")

    def save(self):
        bound = 0
        for connector, start, end in self.connections:
            for point, is_begin in ((start, True),(end, False)):
                matches = []
                for target, x, y, w, h in self.anchors:
                    for index, anchor in enumerate(((x+w/2,y),(x,y+h/2),(x+w/2,y+h),(x+w,y+h/2))):
                        distance = math.dist(point, anchor)
                        if distance <= 0.8:
                            matches.append((w*h,distance,target,index))
                if matches:
                    _,_,target,index = min(matches, key=lambda item: item[:2])
                    (connector.begin_connect if is_begin else connector.end_connect)(target,index)
                    bound += 1
        notes = self.slide.notes_slide.notes_text_frame
        notes.text = (
            "Editable redraw of geometry_complement_egd_dpp_pipeline_v3.png.\n"
            "All text, panels, connectors, logical gates and ellipses are native PowerPoint objects. "
            "Photographs, depth maps, error maps and point-center projections are separate real Fern image assets.\n"
            "Panel (a): inputs IMG_4027/4036/4045; held-out outputs IMG_4026/4034. Current Gaussian centers and Render+loss both illustrate the original final model at iteration 10000. "
            "The base geometry is a precomputed inherited COLMAP-dense asset; current-training-view reconstruction provenance is unverified.\n"
            "The overview groups EGD and following native cleanup in one node. DPP is marked Scheduled only; "
            "the non-pruning-event bypass is omitted for clarity, not removed from training. One state-return route is shown to Current Gaussians. "
            "The upper purple lane carries the same-event protection mask, "
            "not Gaussian state. The detailed EGD panel keeps cleanup explicit.\n"
            "Panel (b): RGB/error pictures illustrate the final model at iteration 10000; "
            "they are not recorded Gaussian support-vote or actual densification masks. Ellipses and per-view ratio bars are mechanism schematics. "
            "EGD ratio bars compare high-error contribution share q against high-error image-area share rho for the same Gaussian. "
            "Bar lengths are illustrative, not measured fractions. Visibility, positive total contribution and numerical epsilon are omitted from the compact schematic.\n"
            "Panel (c): real error/point images come from an independent iteration-8000 replay with the recorded initialization/configuration, "
            "not an exact historical checkpoint recovery. The view-loss aggregation still uses all distinct training views; one view is illustrated.\n"
            "All RGB-L1 error illustrations use turbo and the same linear [0, pooled P99] display scale, "
            "pooled over three R4 views and both R5 replay stages. Saturation changes display only; "
            "raw arrays, algorithm thresholds and masks are untouched. See pptx_assets/manifest_error_heatmaps.json.\n"
            "Same-event protection applies to clone parents+children and split children surviving native cleanup. "
            "The purple dashed line carries a protection mask, not additional Gaussians. Native cleanup is unchanged.\n"
            "The compact bottom labels Densified lineage and Same-event protection refer to this exact surviving lineage. "
            "The four filled/empty mask cells are a schematic Boolean-mask icon, not an actual event record or population statistic. "
            "Only unprotected candidates are removed; protection is valid only for the current density event.\n"
            "Panel (c) uses schematic stacked-view, score-bar and shield icons. "
            "Their shapes/heights are not measured scores, populations, or error magnitudes. "
            "The actual candidate/deleted point-set images remain unchanged.\n"
            "R5 replay: 140005 before, 120440 after; 19567 candidates; 56 protected; only 2 candidate/protected overlaps; 19565 deleted. "
            "Images do not establish an immediate quality improvement or final generalization benefit.\n"
            "Full provenance: article/pipeline/README.md and fern_llff3 manifests."
        )
        self.prs.core_properties.title = "Geometry-complementary initialization and multi-view density control"
        self.prs.core_properties.subject = "Editable pipeline figure with real LLFF Fern assets"
        self.prs.core_properties.author = ""
        self.prs.save(FIGURES / f"{NAME}.pptx")
        manifest = {"reference": "article/pipeline_figures/geometry_complement_egd_dpp_pipeline_v3.png",
                    "output": str((FIGURES / f"{NAME}.pptx").relative_to(ROOT)),
                    "slide_count": 1, "slide_canvas": [W, H], "slide_inches": [W/DPI,H/DPI],
                    "all_text_and_connections_editable": True, "full_reference_image_embedded": False,
                    "images_are_embedded_not_external_links": True,
                    "mechanism_ellipses_are_schematic": True,
                    "font_names": [SANS,SERIF], "assets": self.assets, "elements": self.elements}
        manifest["bound_connector_endpoints"] = bound
        manifest["connector_editing"] = "Node-center ports are attached where geometrically exact; multi-segment routes and junctions remain independently editable."
        (FIGURES / f"{NAME}.assets.json").write_text(json.dumps(manifest, indent=2)+"\n")
        print(json.dumps({"pptx": str(FIGURES / f"{NAME}.pptx"),
                          "native_elements": len(self.elements), "embedded_picture_placements": len(self.assets)}, indent=2))


def draw_egd_support_evidence(f):
    """Compact native-shape evidence diagram, not measured per-view statistics."""
    f.text("View support",300,686,158,27,20,True,name="EGD_support_heading")
    f.text("High-error fractions",300,715,158,18,12,color=GRAY,
           name="EGD_support_fraction_context")
    for view,y,q_width in [(1,742,77),(2,830,66)]:
        f.box(300,y,158,44,"F4FAF8",None,name=f"EGD_support_view{view}_row")
        f.text(f"View {view}",301,y+4,48,36,12,True,
               name=f"EGD_support_view{view}_label")
        for symbol,offset,bar_width,color in [("q",7,q_width,GREEN),("ρ",25,34,"AAB5C3")]:
            f.text(symbol,350,y+offset-4,17,16,12,color=INK,
                   name=f"EGD_support_view{view}_{symbol}_label")
            f.box(371,y+offset,bar_width,8,color,None,
                  name=f"EGD_support_view{view}_{symbol}_bar")
    f.text("q: Gaussian contribution\nρ: image area",300,791,158,32,11.5,color=INK,
           name="EGD_support_ratio_legend")
    f.text("q > ρ",300,877,158,21,17,color=PURPLE,
           name="EGD_support_vote_rule")
    f.text("≥ 2 votes",300,899,158,18,16,True,color=GREEN,
           name="EGD_support_aggregation")


def draw_compact_protection_link(f):
    """Show only the densified lineage and its same-event metadata mask."""
    f.box(399,1000,340,51,"FDF8FF",PURPLE,name="Surviving_lineage_definition")
    for i,(x,y) in enumerate([(414,1020),(438,1016),(461,1023)]):
        f.ellipse(x,y,27,15,"EBDDF8",PURPLE,
                  name=f"Protection_lineage_schematic_{i}")
    f.text("Densified lineage",496,1007,231,37,20,True,
           name="Protection_lineage_label")
    f.box(1248,1000,350,51,"FAF4FF",PURPLE,name="DPP_same_event_protection_mask")
    for i,filled in enumerate([True,False,True,False]):
        f.box(1263+i*13,1018,10,15,PURPLE if filled else "FFFFFF",PURPLE,
              width=.8,name=f"Protection_mask_schematic_{i}")
    f.text("Same-event protection",1324,1007,262,37,20,True,
           name="Protection_mask_label")
    f.line([(739,1025),(1248,1025)],PURPLE,1.5,True,name="EGD_to_DPP_mask")
    f.line([(1598,1025),(1753,1025),(1753,936)],PURPLE,1.5,True,name="Mask_to_exclusion")


OVERVIEW_DENSITY_ROUTES = {
    "Current_to_EGD": [(1184,333),(1184,433)],
    "Late_DPP_branch": [(1275,460),(1517,460)],
    "Density_state_feedback": [(1645,460),(1660,460),(1660,521),(1078,521),(1078,343),(1144,343),(1144,333)],
    "Overview_same_event_mask": [(1245,433),(1245,409),(1581,409),(1581,433)],
}


def draw_scheduled_dpp_label(f):
    f.text("DPP (c)",1522,435,118,27,21,True,name="Density_DPP_label")
    f.text("Scheduled only",1522,463,118,19,13,name="Density_schedule_label")


def draw_overview_density_control(f):
    """Separate the mask lane, conditional update path and common return."""
    f.box(1095,350,581,167,"F0E5FA","FFFFFF",name="Density_control")
    f.text("Multi-view density control",1120,355,531,29,24,True,serif=True,
           name="Density_control_heading")
    f.text("Periodic",1100,409,77,19,13,italic=True,
           name="Density_periodic_label")
    f.box(1121,433,154,54,"E9D7FA","896AA3",name="EGD_overview")
    f.text("EGD (b)",1126,435,144,26,21,True,name="Density_EGD_label")
    f.text("+ native cleanup",1126,461,144,21,14,name="Density_cleanup_label")
    f.box(1517,433,128,54,"DEF6E9","6D998C",name="DPP_overview")
    draw_scheduled_dpp_label(f)
    for name,points in OVERVIEW_DENSITY_ROUTES.items():
        if name == "Overview_same_event_mask":
            f.line(points,PURPLE,1.4,True,name=name)
        else:
            f.line(points,name=name)
    f.text("Same-event protection",1248,386,292,19,15,color=PURPLE,
           name="Density_protection_label")


def main():
    f = Figure()
    heatmap_manifest = json.loads((EXTRA / "manifest_error_heatmaps.json").read_text())
    error_upper = heatmap_manifest["color_interval"][1]
    # Panel backgrounds and headings: match the reference's 3-panel composition.
    f.box(12,12,1896,539,"FFFFFF","536274",width=1.1,dashed=True,name="A_overall_panel")
    f.box(12,570,930,496,"F7F1FC","536274",width=1.1,dashed=True,name="B_EGD_panel")
    f.box(960,570,948,496,"F2FCF7","536274",width=1.1,dashed=True,name="C_DPP_panel")
    f.box(22,581,910,49,"EBDDF8",None,name="B_heading_band")
    f.box(970,581,928,49,"DDF5E8",None,name="C_heading_band")
    f.text("(a) Overall pipeline",30,24,630,42,34,True,align="left",serif=True)
    f.text("(b) EGD: Error-Guided Densification",32,587,887,36,29,True,align="left",serif=True)
    f.text("(c) DPP: Densification-Protected Pruning",980,587,905,36,28,True,align="left",serif=True)
    f.box(1500,24,387,41,"FFFFFF","B6C1CF",name="legend")
    f.ellipse(1514,37,12,12,BLUE,BLUE,0)
    f.text("Base",1534,31,64,25,18,align="left")
    f.ellipse(1610,37,12,12,ORANGE,ORANGE,0)
    f.text("MVS",1630,31,61,25,18,align="left")
    f.text("❄",1705,28,32,30,26,color=BLUE)
    f.text("Frozen",1744,31,115,25,18,align="left")

    # Sparse training inputs: embedded, never reconstructed or generated.
    f.box(26,114,158,415,"F5F7FA","B1BDCB",name="Sparse_inputs")
    f.text("Sparse views\n+ poses",35,124,139,54,22,True)
    for name,y in [("IMG_4027",199),("IMG_4036",304),("IMG_4045",409)]:
        f.picture(ASSETS/f"R1_inputs/{name}_training_rgb.png",36,y,114,86,f"Input_{name}",True)
        f.camera_icon(154,y+33)
        f.text(name,36,y+87,114,17,12,color=GRAY)

    # One-time geometric complement; do not assert current-view base reconstruction.
    f.box(204,114,736,415,"ECF6FF","80ACCF",name="GCI_module")
    f.text("Geometry-complementary initialization",220,125,702,35,27,True,serif=True)
    f.text("Once, before training",365,163,418,25,18,italic=True)
    f.box(225,199,244,127,"FFFFFF","9FADBC",name="Precomputed_base")
    f.text("Precomputed base\ngeometry",233,204,228,44,19,True)
    f.picture(ASSETS/"R2_geometry/base_projection_IMG_4036_compact.png",243,249,208,68,"Base_geometry")
    f.text("Preserve",584,210,151,30,22,italic=True)
    f.circle_label("+",868,248,43,32)
    f.line([(469,269),(868,269)],name="Preserve_base")
    f.line([(911,269),(949,269)],name="Merged_initialization")

    f.box(225,351,244,160,"FFFFFF","9FADBC",name="Frozen_MVSAnywhere")
    f.text("❄",236,360,29,29,24,color=BLUE)
    f.text("MVSAnywhere",266,358,190,32,23,True)
    for i,name in enumerate(["IMG_4027","IMG_4036"]):
        f.picture(ASSETS/f"R3_mvs_prior/{name}_mvs_depth.png",236+i*74,403,69,65,f"Cached_MVS_depth_{name}")
    f.picture(ASSETS/"R3_mvs_prior/candidate_cloud_projection_IMG_4036_compact.png",384,403,74,65,"MVS_candidate_pool")
    f.text("Depths + candidates",233,477,228,25,18)
    f.line([(184,434),(225,434)],name="Inputs_to_MVS")

    f.box(502,351,155,160,"FFFFFF","9FADBC",name="Depth_support")
    f.text("Depth\nsupport",509,358,141,46,21,True)
    f.picture(ASSETS/"R3_mvs_prior/IMG_4027_mvs_depth.png",512,415,59,49,"Depth_support_view1")
    f.picture(ASSETS/"R3_mvs_prior/IMG_4036_mvs_depth.png",580,415,59,49,"Depth_support_view2")
    f.text("≥ 2 views",510,477,140,25,20,italic=True)
    f.line([(469,434),(502,434)],name="MVS_to_support")
    f.box(689,351,165,160,"FFFFFF","9FADBC",name="Coverage_sampling")
    f.text("Coverage-aware\nsampling",695,358,153,46,19,True)
    f.picture(ASSETS/"R2_geometry/mvs_projection_IMG_4036_compact.png",705,410,133,64,"Coverage_selected_points")
    f.text("Fill uncovered regions",694,480,155,23,14,italic=True)
    f.line([(657,434),(689,434)],name="Support_to_coverage")
    f.line([(469,303),(773,303),(773,351)],name="Base_defines_coverage")
    f.line([(854,434),(889,434),(889,291)],name="Complement_to_merge")
    f.text("Initial\nGaussians",945,201,103,51,20,True)
    f.picture(ASSETS/"R2_geometry/combined_projection_IMG_4036_compact.png",951,272,95,95,"Initial_Gaussian_centers")

    # Optimization and separate conditional density-update return.
    f.box(1064,114,632,415,"F6F7FA","9CA7B5",name="Optimization")
    f.text("Optimization",1169,127,418,38,31,True,serif=True)
    f.box(1110,213,148,120,"FFFFFF","A8B3C1",name="Current_Gaussians")
    f.text("Current\nGaussians",1117,218,134,43,20,True)
    f.picture(EXTRA/"final_point_centers_IMG_4036.png",1124,264,121,64,"Current_gaussian_centers_final10000")
    f.line([(1046,303),(1110,303)],name="Initialization_to_current")
    f.box(1286,213,237,120,"FFF3E4","B9AB99",name="Render_loss")
    f.text("Render + loss",1294,220,220,29,22,True)
    f.picture(ASSETS/"R4_errors/IMG_4036_render_iter10000.png",1296,257,98,69,"Rendered_training_image")
    f.picture(ASSETS/"R4_errors/IMG_4036_gt.png",1412,257,98,69,"GT_training_image")
    f.line([(1397,290),(1409,290)],width=1.2,name="Render_vs_GT")
    f.box(1549,242,121,68,"FFF0D8","BBAA93",name="Optimizer_update")
    f.text("Parameter\nupdate",1555,249,109,54,20,True)
    f.line([(1258,275),(1286,275)],name="Current_to_render")
    f.line([(1523,275),(1549,275)],name="Loss_to_update")
    f.line([(1609,242),(1609,182),(1184,182),(1184,213)],name="Parameter_feedback")
    f.text("Training-image supervision",570,63,650,27,22,True,serif=True)
    f.line([(104,114),(104,94),(1714,94),(1714,200),(1490,200),(1490,213)],
           width=1.2,dashed=True,name="Training_supervision")

    draw_overview_density_control(f)

    f.text("Novel\nviews",1742,131,148,56,26,True,serif=True)
    f.line([(1696,291),(1744,291)],name="After_training_output")
    f.text("After\ntraining",1698,244,50,42,13,italic=True)
    f.picture(ASSETS/"R6_novel_views/test_00000_IMG_4026_render_iter10000.png",1752,202,137,103,"Novel_view_IMG_4026",True)
    f.picture(ASSETS/"R6_novel_views/test_00001_IMG_4034_render_iter10000.png",1752,347,137,103,"Novel_view_IMG_4034",True)
    f.text("Held-out views",1748,463,145,22,15,color=GRAY)
    f.text("Point-cloud views show centers; ellipse glyphs below illustrate operations.",384,528,1180,19,12,color=GRAY)

    # EGD detail. Real errors are final-model illustrations, not event measurements.
    f.text("Final-model error examples · iteration 10,000 · dropout OFF",36,638,884,25,15,color=GRAY)
    f.box(30,677,243,270,"FFFFFF","B7A7C7",name="EGD_error_support")
    f.text("Multi-view error support",35,685,233,30,19,True)
    for i,name in enumerate(["IMG_4027","IMG_4036"]):
        y=728+i*88
        f.picture(ASSETS/f"R4_errors/{name}_gt.png",42,y,96,72,f"EGD_training_{name}",True)
        f.picture(EXTRA/f"r4_{name}_error_turbo.png",155,y,96,72,f"EGD_error_{name}",True)
        f.line([(140,y+36),(153,y+36)],width=1,name=f"EGD_error_comparison_{i}")
    f.text("Training RGB       RGB L1 error",36,894,230,20,12,color=GRAY)
    f.text("Shared scale\npooled P99",42,913,101,29,12,color=GRAY)
    f.picture(EXTRA/"error_shared_colorbar_turbo.png",155,916,96,7,"EGD_RGB_L1_colorbar")
    f.text("0",146,927,23,14,11,color=GRAY)
    f.text(f"≥{error_upper:.4f}",198,927,63,14,11,color=GRAY)
    f.box(293,677,172,242,"FFFFFF","B7A7C7",name="EGD_normalized_contribution")
    draw_egd_support_evidence(f)
    f.line([(273,764),(293,764)],name="EGD_vote_view1")
    f.line([(273,852),(293,852)],name="EGD_vote_view2")
    f.circle_label("AND",489,801,40,13)
    f.line([(465,821),(489,821)],name="Vote_condition")
    f.box(306,940,142,48,"FFFFFF","A699B4",name="Native_gradient_gate")
    f.text("Gradient\ncondition",310,943,134,42,18,True)
    f.line([(448,964),(509,964),(509,841)],name="Gradient_to_AND")
    f.box(548,799,57,45,"FFFFFF","A699B4",name="Scale_gate")
    f.text("Scale",551,806,51,30,17)
    f.line([(529,821),(548,821)],name="AND_to_scale")

    f.box(631,689,186,124,"FFFFFF","A699B4",name="Clone_detail")
    f.text("Small → Clone",638,696,172,28,19,True)
    f.ellipse(650,748,37,21)
    f.line([(691,757),(723,757)],name="Clone_operation")
    f.ellipse(728,746,34,19)
    f.ellipse(773,749,28,16)
    f.text("Keep parent",641,778,166,24,18,italic=True)
    f.box(631,841,186,124,"FFFFFF","A699B4",name="Split_detail")
    f.text("Large → Split",638,848,172,28,19,True)
    f.ellipse(647,900,43,24)
    f.text("×",677,917,21,21,24,True,color=RED)
    f.line([(694,908),(723,908)],name="Split_operation")
    f.ellipse(729,901,30,17)
    f.ellipse(773,905,27,15)
    f.text("Replace parent",638,930,172,27,18,italic=True)
    f.line([(605,821),(617,821),(617,751),(631,751)],name="Scale_to_clone")
    f.line([(617,821),(617,903),(631,903)],name="Scale_to_split")
    f.box(836,794,86,55,"FFFFFF","A699B4",name="EGD_native_cleanup")
    f.text("Native\ncleanup",840,799,78,45,17)
    f.line([(817,751),(825,751),(825,821),(836,821)],name="Clone_to_cleanup")
    f.line([(817,903),(825,903),(825,821)],arrow=False,name="Split_to_cleanup")
    f.text("Updated\nGaussians",831,869,95,42,16,True)
    f.cluster(838,914,.80)
    f.line([(879,849),(879,866)],name="EGD_updated_state")
    f.line([(922,821),(929,821),(929,984),(569,984),(569,1000)],PURPLE,1.4,name="Cleanup_to_lineage_mask")

    # DPP detail. Use only replay-8000 observations here, not R4 final errors.
    f.text("Late pruning events only · replayed example at iteration 8,000",984,638,898,25,15,color=GRAY)
    f.text("After EGD\n+ cleanup",977,697,110,43,18,True,italic=True)
    f.picture(EXTRA/"r5_point_before.png",977,753,110,92,"DPP_input_centers")
    f.box(1110,682,243,161,"FFFFFF","9FB9AD",name="DPP_error_score_input")
    f.text("Training-view error maps",1117,689,229,28,19,True)
    f.picture(EXTRA/"r5_error_before_turbo.png",1123,723,119,88,"DPP_real_replay_error")
    f.text("Pixel counts\n× view loss",1246,737,99,57,17,italic=True)
    f.text("One view shown\nRGB L1 · shared",1245,799,103,30,11,color=GRAY)
    f.picture(EXTRA/"error_shared_colorbar_turbo.png",1123,814,119,7,"DPP_RGB_L1_colorbar")
    f.text("0",1115,825,23,14,11,color=GRAY)
    f.text(f"≥{error_upper:.4f}",1188,825,63,14,11,color=GRAY)
    f.line([(1087,799),(1097,799),(1097,758),(1110,758)],name="State_to_DPP_errors")
    # Enlarge the sparse right-hand area with explanatory native icons.
    # Icons are mechanism schematics, never fabricated measured distributions.
    f.box(1368,690,104,147,"FFF8EF","B7A68E",name="DPP_aggregate")
    for i in range(3):
        ix, iy = 1383+i*9, 709+i*9
        f.box(ix,iy,42,31,"EFF5FC","8DA6BC",radius=True,width=.8,
              name=f"DPP_schematic_view_card_{i}")
        f.box(ix+5,iy+7,12,6,"9BC5E8",None,radius=True,
              name=f"DPP_schematic_view_patch_{i}")
    f.text("Σ",1437,738,28,30,27,True,color=GRAY,name="DPP_view_aggregation_symbol")
    f.text("Sum views\n+ normalize",1373,779,94,47,17)
    f.box(1488,690,72,147,"FFF1DC","B7A68E",name="DPP_high_score")
    f.text("High\nscore",1492,699,64,43,18,True)
    for i, height in enumerate((18,31,43,59)):
        f.box(1496+i*16,809-height,10,height,
              ["D7E0E8","B8C9DB","E9B574","E88B48"][i],None,radius=True,
              name=f"DPP_schematic_score_bar_{i}")
    f.text("schematic",1490,815,68,16,11,color=GRAY)
    f.line([(1353,758),(1368,758)],name="DPP_error_aggregate")
    f.line([(1472,758),(1488,758)],name="DPP_high_score_branch")
    f.box(1215,860,243,76,"FFFFFF","9FB9AD",name="DPP_low_opacity")
    f.text("Low opacity",1222,866,229,25,20,True)
    for x in [1237,1282,1327,1372]:
        f.ellipse(x,905,34,17,"E6EDF6","9FB6D1")
    f.line([(1097,799),(1097,898),(1215,898)],name="State_to_low_opacity")
    f.circle_label("OR",1504,878,40,17)
    f.line([(1524,837),(1524,878)],name="High_score_to_OR")
    f.line([(1458,898),(1504,898)],name="Low_opacity_to_OR")

    f.text("Protection-aware selection",1600,694,299,32,21,True,color=GREEN)
    f.line([(1608,734),(1893,734)],color="BEDBCB",width=1,arrow=False,
           name="DPP_selection_heading_rule")
    f.box(1573,750,112,186,"FFFFFF","9FB9AD",name="DPP_candidates")
    f.text("Candidates",1577,758,104,27,17,True)
    f.picture(EXTRA/"r5_candidates.png",1579,800,100,100,"DPP_actual_candidate_centers")
    f.text("Observed set",1577,907,104,18,12,color=GRAY)
    f.line([(1544,898),(1557,898),(1557,843),(1573,843)],name="OR_to_candidates")

    f.box(1710,750,87,186,"FAF4FF","AF89D1",name="DPP_exclude_protected")
    f.text("Exclude\nprotected",1714,758,79,45,16,True)
    # Native shield + check identifies protection, not a second Gaussian stream.
    f.line([(1753,815),(1774,823),(1771,847),(1753,860),(1735,847),(1732,823),(1753,815)],
           PURPLE,1.8,arrow=False,name="DPP_schematic_protection_shield")
    f.line([(1742,836),(1750,844),(1765,828)],PURPLE,2.1,arrow=False,
           name="DPP_shield_check")
    f.line([(1728,884),(1779,884),(1762,903),(1762,921),(1745,921),(1745,903),(1728,884)],
           width=1.2,arrow=False,name="Editable_filter_icon")
    f.line([(1685,843),(1710,843)],name="Candidates_to_filter")

    f.text("Prune\nunprotected\ncandidates",1803,750,96,55,16,True)
    f.picture(EXTRA/"r5_pruned.png",1806,812,89,84,"DPP_actual_pruned_centers")
    f.line([(1797,843),(1806,843)],name="Filter_to_pruned")
    f.text("Icons: schematic · Point sets: observed",1360,944,420,20,12,color=GRAY)

    # Protection is a metadata/mask connection, never a second Gaussian flow.
    draw_compact_protection_link(f)
    f.save()


if __name__ == "__main__":
    main()
