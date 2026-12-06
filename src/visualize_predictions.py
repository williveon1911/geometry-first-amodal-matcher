"""Render two-view predictions for visual evaluation, graded against GT when available.

Every scene of the split is rendered by default; use --limit / --worst / --only / --outputs to produce less.

Examples:
  python3 src/visualize_predictions.py --split val
  python3 src/visualize_predictions.py --split val --pred outputs/val_predictions_geometry.json
  python3 src/visualize_predictions.py --split val --worst 20 --outputs errors
  python3 src/visualize_predictions.py --split val --only scene_001006 scene_001038
  python3 src/visualize_predictions.py --split test --limit 30

Output, one folder per run (wiped and rewritten every time so nothing stale is left behind):
  outputs/visualizations/<run name>/
    README.txt    legend, overall numbers and the command that produced the folder
    summary.csv   one row per scene, worst association F1 first when GT is available
    scenes/       full view of every rendered scene: <pair_id>.jpg
    errors/       only the mistakes, for scenes that have any (needs GT)
    ranked/       the scenes/ images again, file names prefixed with rank and F1, worst first (needs GT)
    overview/     contact sheets of 20 thumbnails per page, in summary.csv order
The run name defaults to the prediction file name, plus _worstN / _firstN / _selected when only part of the
split is rendered.

With GT, every record is graded with the official evaluator's IoU matching:
  green          correct pair (both boxes hit the same GT object)
  red            wrong pair (boxes hit different GT objects) or a box that hits no GT
  orange         one-sided record (box in one view only)
  cyan dashed    where the true partner of a red/orange box actually is
  magenta dashed GT box that no prediction detected
Without GT, each record gets its own color, identical in both views, and a line joins its two boxes.
"""
from __future__ import annotations

import argparse
import colorsys
import csv
import json
import multiprocessing as mp
import os
import shlex
import shutil
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release"
sys.path.insert(0, str(RELEASE / "tools"))
from evaluate import collect, match_detections  # noqa: E402

SCALE = 2
GAP = 16
HEADER = 76
PANEL = 440
LABEL_SIZE = 17
THUMBS_PER_PAGE, THUMB_COLS, THUMB_W = 20, 4, 640
GREEN, RED, ORANGE, PARTNER, MISSED = (0, 200, 0), (235, 20, 20), (255, 150, 0), (0, 190, 255), (230, 0, 230)
KIND_COLOR = {"correct": GREEN, "wrong": RED, "one-sided": ORANGE}
OUTPUTS = ("scenes", "errors", "ranked", "overview")
OPTS: dict = {}  # filled in main() and inherited by the forked render workers


@lru_cache(maxsize=None)
def font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def palette(i):
    r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.9, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def text_color(fill):
    return "black" if 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2] > 110 else "white"


def fmt_f1(f1):
    return "n/a" if f1 is None else f"{f1:.3f}"


def to_canvas(box, offset_x):
    x1, y1, x2, y2 = [float(v) * SCALE for v in box]
    return x1 + offset_x, y1 + HEADER, x2 + offset_x, y2 + HEADER


def center(xy):
    return (xy[0] + xy[2]) / 2, (xy[1] + xy[3]) / 2


def dashed_rect(draw, xy, color, width=3, dash=10):
    x1, y1, x2, y2 = xy
    for a, b, horizontal, fixed in ((x1, x2, True, y1), (x1, x2, True, y2), (y1, y2, False, x1), (y1, y2, False, x2)):
        t = a
        while t < b:
            e = min(t + dash, b)
            draw.line((t, fixed, e, fixed) if horizontal else (fixed, t, fixed, e), fill=color, width=width)
            t += dash * 2


class Labels:
    """Collects the box labels of one view and places them so they do not cover each other."""

    def __init__(self, bounds):
        self.bounds = bounds
        self.placed = []

    def add(self, draw, box, text, color):
        f = font(LABEL_SIZE)
        w, h = draw.textlength(text, font=f) + 8, LABEL_SIZE + 6
        bx1, by1, bx2, by2 = self.bounds
        x1, y1, _, y2 = box
        x = min(max(x1, bx1), bx2 - w)
        ys = [y1 - h, y1, y2, y2 - h] + [y1 - h * k for k in range(2, 5)] + [y2 + h * k for k in range(1, 4)]
        rects = [(xx, y, xx + w, y + h) for y in ys for xx in (x, min(x + w + 4, bx2 - w))]
        inside = [r for r in rects if r[1] >= by1 and r[3] <= by2]
        free = [r for r in inside if not any(overlaps(r, p[0]) for p in self.placed)]
        rect = (free or inside or rects)[0]
        self.placed.append((rect, text, color))

    def draw(self, draw):
        for rect, text, color in self.placed:
            draw.rectangle(rect, fill=color, outline="black")
            draw.text((rect[0] + 4, rect[1] + 2), text, fill=text_color(color), font=font(LABEL_SIZE))


def overlaps(r, s):
    return r[0] < s[2] and s[0] < r[2] and r[1] < s[3] and s[1] < r[3]


def grade(pair_id, records, gt_records):
    """Return per-record (kind, GT hit in A, GT hit in B) plus the GT boxes nobody detected."""
    mapping = match_detections(collect({pair_id: records}), collect({pair_id: gt_records}), 0.5)
    status = []
    for i, rec in enumerate(records):
        ga, gb = mapping.get((pair_id, "a", i)), mapping.get((pair_id, "b", i))
        if rec["bbox_a"] is None or rec["bbox_b"] is None:
            status.append(("one-sided", ga, gb))
        elif ga is not None and ga == gb:
            status.append(("correct", ga, gb))
        else:
            status.append(("wrong", ga, gb))
    hit = {(view, g) for (_, view, _), g in mapping.items()}
    missed = [(view, i, rec[f"bbox_{view}"]) for i, rec in enumerate(gt_records) for view in ("a", "b")
              if rec[f"bbox_{view}"] is not None and (view, i) not in hit]
    return status, missed


def scene_stats(records, gt_records, status, missed):
    if gt_records is None:
        paired = sum(r["bbox_a"] is not None and r["bbox_b"] is not None for r in records)
        return {"pred_records": len(records), "paired": paired, "one_sided": len(records) - paired}
    ok = sum(s[0] == "correct" for s in status)
    bad = sum(s[0] == "wrong" for s in status)
    n_gt = sum(r["bbox_a"] is not None and r["bbox_b"] is not None for r in gt_records)
    return {"assoc_f1": 2 * ok / (2 * ok + bad + n_gt - ok) if n_gt + bad else None,
            "correct": ok, "gt_pairs": n_gt, "wrong": bad,
            "one_sided": sum(s[0] == "one-sided" for s in status), "missed_gt_boxes": len(missed),
            "pred_records": len(records), "gt_records": len(gt_records),
            "count_error": len(records) - len(gt_records)}


def has_errors(stats):
    return stats["wrong"] + stats["one_sided"] + stats["missed_gt_boxes"] > 0


def gt_tag(g):
    return "no GT" if g is None else f"GT{g}"


def draw_legend(draw, x, y, graded):
    if graded:
        items = [(GREEN, False, "correct pair"), (RED, False, "wrong pair / box hits no GT"),
                 (ORANGE, False, "one-sided"), (PARTNER, True, "true partner of a red/orange box"),
                 (MISSED, True, "undetected GT box")]
    else:
        items = [(palette(0), False, "one color per predicted record, same color in A and B = paired")]
    f = font(16)
    for color, dashed, text in items:
        box = (x, y + 2, x + 28, y + 18)
        if dashed:
            dashed_rect(draw, box, color, 3, 5)
        else:
            draw.rectangle(box, outline=color, width=4)
        draw.text((x + 36, y), text, fill=(60, 60, 60), font=f)
        x += 36 + draw.textlength(text, font=f) + 28


def panel_lines(records, status, missed, stats, graded, errors_only):
    lines = []
    if graded:
        lines += [("SCENE", "head"),
                  (("Association F1", fmt_f1(stats["assoc_f1"])), "kv"),
                  (("Correct pairs", f"{stats['correct']} / {stats['gt_pairs']} GT"), "kv"),
                  (("Wrong pairs", str(stats["wrong"])), "kv"),
                  (("One-sided records", str(stats["one_sided"])), "kv"),
                  (("Missed GT boxes", str(stats["missed_gt_boxes"])), "kv"),
                  (("Records", f"{stats['pred_records']} pred / {stats['gt_records']} GT"), "kv"),
                  ("", "text"), ("MISTAKES", "head")]
        mistakes = [i for i, s in enumerate(status) if s[0] != "correct"]
        for i in mistakes:
            kind, ga, gb = status[i]
            if kind == "one-sided":
                side = "a" if records[i]["bbox_a"] is not None else "b"
                tag = gt_tag(ga if side == "a" else gb)
                lines.append((f"P{i}  one-sided   {side.upper()} only = {tag}", ORANGE))
            else:
                what = "wrong link" if ga is not None and gb is not None else "no-GT box"
                lines.append((f"P{i}  {what}   A={gt_tag(ga)}  B={gt_tag(gb)}", RED))
        for view, g, _ in missed:
            lines.append((f"GT{g}  missed in view {view.upper()}", MISSED))
        if not mistakes and not missed:
            lines.append(("none", GREEN))
        correct = [f"P{i}" for i, s in enumerate(status) if s[0] == "correct"]
        if correct:
            lines += [("", "text"), ("CORRECT" + ("  (hidden in this view)" if errors_only else ""), "head")]
            row = ""
            for tag in correct:
                if len(row) + len(tag) > 30:
                    lines.append((row, "text"))
                    row = ""
                row += tag + "  "
            lines.append((row, "text"))
    else:
        lines += [("SCENE  (no GT)", "head"),
                  (("Predicted records", str(stats["pred_records"])), "kv"),
                  (("Paired (A and B)", str(stats["paired"])), "kv"),
                  (("One-sided", str(stats["one_sided"])), "kv")]
        one_sided = [i for i, r in enumerate(records) if r["bbox_a"] is None or r["bbox_b"] is None]
        if one_sided:
            lines += [("", "text"), ("ONE-SIDED", "head")]
            lines += [(f"P{i}  {'A' if records[i]['bbox_a'] is not None else 'B'} only", "text") for i in one_sided]
    return lines


def draw_panel(draw, x, y, bottom, lines):
    for k, (content, style) in enumerate(lines):
        if y > bottom - 50:
            draw.text((x, y), f"... {len(lines) - k} more lines", fill=(90, 90, 90), font=font(17))
            return
        if style == "head":
            draw.text((x, y + 6), content, fill="black", font=font(19))
            draw.line((x, y + 32, x + PANEL - 40, y + 32), fill=(180, 180, 180), width=2)
            y += 40
        elif style == "kv":
            draw.text((x, y), content[0], fill=(70, 70, 70), font=font(17))
            draw.text((x + 230, y), content[1], fill="black", font=font(17))
            y += 26
        else:
            draw.text((x, y), content, fill=(40, 40, 40) if style == "text" else style, font=font(17))
            y += 26


def draw_canvas(pair_id, views, records, gt_records, status, missed, stats, errors_only):
    graded = gt_records is not None
    w = max(im.width for im in views.values()) * SCALE
    h = max(im.height for im in views.values()) * SCALE
    offset = {"a": 0, "b": w + GAP}
    panel_x = 2 * w + 2 * GAP
    canvas = Image.new("RGB", (panel_x + PANEL, h + HEADER), "white")
    for view, im in views.items():
        canvas.paste(im.resize((im.width * SCALE, im.height * SCALE), Image.LANCZOS), (offset[view], HEADER))
    d = ImageDraw.Draw(canvas)
    labels = {v: Labels((offset[v], HEADER, offset[v] + w, HEADER + h)) for v in offset}

    mode = "errors only" if errors_only else "all records"
    title = f"{pair_id}   |   {OPTS['split']}   |   {mode}   |   {OPTS['name']}"
    if graded:
        title = f"{pair_id}   |   assoc F1 {fmt_f1(stats['assoc_f1'])}   |   {OPTS['split']}   |   {mode}   |   {OPTS['name']}"
    d.text((10, 10), title, fill="black", font=font(24))
    draw_legend(d, 10, 46, graded)

    for view, g, box in missed:
        xy = to_canvas(box, offset[view])
        dashed_rect(d, xy, MISSED, 3)
        labels[view].add(d, xy, f"missed GT{g}", MISSED)

    missed_keys = {(view, g) for view, g, _ in missed}
    connectors = []
    order = sorted(range(len(records)), key=lambda i: status[i][0] != "correct")
    for i in order:
        kind, ga, gb = status[i]
        if errors_only and kind == "correct":
            continue
        rec = records[i]
        color = KIND_COLOR.get(kind, palette(i))
        boxes = {v: to_canvas(rec[f"bbox_{v}"], offset[v]) for v in offset if rec[f"bbox_{v}"] is not None}
        for xy in boxes.values():
            d.rectangle(xy, outline=color, width=5 if kind in ("wrong", "one-sided") else 3)
        if len(boxes) == 2 and (OPTS["lines"] == "all" or (OPTS["lines"] == "errors" and kind == "wrong")):
            connectors.append((boxes, color, 4 if kind == "wrong" else 2))
        for v, xy in boxes.items():
            g = ga if v == "a" else gb
            labels[v].add(d, xy, f"P{i}" if kind in ("correct", "unknown") else f"P{i} {gt_tag(g)}", color)
        if kind in ("wrong", "one-sided"):
            for v, g in (("a", ga), ("b", gb)):
                other = "b" if v == "a" else "a"
                if g is None or gt_records[g][f"bbox_{other}"] is None or (other, g) in missed_keys:
                    continue
                xy = to_canvas(gt_records[g][f"bbox_{other}"], offset[other])
                dashed_rect(d, xy, PARTNER, 3)
                labels[other].add(d, xy, f"GT{g} true", PARTNER)

    for boxes, color, width in connectors:
        d.line((*center(boxes["a"]), *center(boxes["b"])), fill=color, width=width)
    for v, lab in labels.items():
        lab.draw(d)
        tag = f"VIEW {v.upper()}"
        tw = d.textlength(tag, font=font(20))
        d.rectangle((offset[v], HEADER, offset[v] + tw + 16, HEADER + 30), fill=(30, 30, 30))
        d.text((offset[v] + 8, HEADER + 4), tag, fill="white", font=font(20))

    d.rectangle((panel_x - GAP // 2, HEADER, panel_x + PANEL, HEADER + h), fill=(246, 246, 246))
    draw_panel(d, panel_x + 12, HEADER + 8, HEADER + h,
               panel_lines(records, status, missed, stats, graded, errors_only))
    return canvas, (0, HEADER, 2 * w + GAP, HEADER + h)


def save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jpg":
        img.save(path, quality=92, subsampling=0)
    else:
        img.save(path)


def render_scene(pair_id):
    o = OPTS
    records = o["pred"][pair_id]
    gt_records = o["gt"][pair_id] if o["gt"] is not None else None
    entry = o["manifest"][pair_id]
    views = {v: Image.open(RELEASE / o["split"] / entry[v]["image"]).convert("RGB") for v in ("a", "b")}
    if gt_records is not None:
        status, missed = grade(pair_id, records, gt_records)
    else:
        status, missed = [("unknown", None, None)] * len(records), []
    stats = scene_stats(records, gt_records, status, missed)
    name = f"{pair_id}.{o['ext']}"
    thumb = None
    if {"scenes", "ranked", "overview"} & o["outputs"]:
        img, views_box = draw_canvas(pair_id, views, records, gt_records, status, missed, stats, False)
        if "scenes" in o["outputs"]:
            save(img, o["run_dir"] / "scenes" / name)
        elif "ranked" in o["outputs"]:
            save(img, o["run_dir"] / "ranked" / name)
        if "overview" in o["outputs"]:
            thumb = img.crop(views_box)
            thumb = thumb.resize((THUMB_W, round(thumb.height * THUMB_W / thumb.width)), Image.LANCZOS)
    if gt_records is not None and "errors" in o["outputs"] and has_errors(stats):
        img, _ = draw_canvas(pair_id, views, records, gt_records, status, missed, stats, True)
        save(img, o["run_dir"] / "errors" / name)
    return {"pair_id": pair_id, **stats}, thumb


def write_overview(run_dir, rows, thumbs, graded, ext):
    th = next(iter(thumbs.values())).height
    cell_w, cell_h, top = THUMB_W + 20, th + 44, 60
    rows_per_page = -(-THUMBS_PER_PAGE // THUMB_COLS)
    pages = [rows[i:i + THUMBS_PER_PAGE] for i in range(0, len(rows), THUMBS_PER_PAGE)]
    for p, page in enumerate(pages, 1):
        sheet = Image.new("RGB", (THUMB_COLS * cell_w + 20, top + rows_per_page * cell_h), "white")
        d = ImageDraw.Draw(sheet)
        order = "worst association F1 first" if graded else "by scene id"
        d.text((20, 16), f"{OPTS['name']}  |  {OPTS['split']}  |  page {p}/{len(pages)}  |  {order}",
               fill="black", font=font(24))
        for k, row in enumerate(page):
            x, y = 20 + (k % THUMB_COLS) * cell_w, top + (k // THUMB_COLS) * cell_h
            if graded:
                f1 = row["assoc_f1"]
                color = GREEN if f1 is None or f1 >= 0.9 else ORANGE if f1 >= 0.7 else RED
                caption = (f"#{row['rank']}  {row['pair_id']}  F1 {fmt_f1(f1)}  "
                           f"wrong {row['wrong']}  1-sided {row['one_sided']}  missed {row['missed_gt_boxes']}")
            else:
                color = (90, 90, 90)
                caption = f"{row['pair_id']}  records {row['pred_records']}  one-sided {row['one_sided']}"
            d.rectangle((x, y + 4, x + 12, y + 24), fill=color)
            d.text((x + 20, y + 4), caption, fill="black", font=font(16))
            sheet.paste(thumbs[row["pair_id"]], (x, y + 32))
        save(sheet, run_dir / "overview" / f"page_{p:02d}.{ext}")
    return len(pages)


def write_readme(run_dir, args, rows, graded, outputs, n_pages):
    total = len(OPTS["manifest"])
    lines = [f"Visualization run: {OPTS['name']}",
             f"Command:      {shlex.join(['python3'] + sys.argv)}",
             f"Predictions:  {args.pred}",
             f"Ground truth: {args.gt if graded else 'none'}",
             f"Scenes:       {len(rows)} of {total} in the {args.split} split", ""]
    if graded:
        ok, bad, n_gt = (sum(r[k] for r in rows) for k in ("correct", "wrong", "gt_pairs"))
        f1 = 2 * ok / (2 * ok + bad + n_gt - ok) if n_gt + bad else None
        perfect = sum(not has_errors(r) for r in rows)
        lines += [f"Association F1 over these scenes: {fmt_f1(f1)}"
                  + ("" if len(rows) == total else "  (subset only, not the official split score)"),
                  f"Correct pairs {ok} / {n_gt} GT, wrong pairs {bad}, "
                  f"one-sided {sum(r['one_sided'] for r in rows)}, missed GT boxes {sum(r['missed_gt_boxes'] for r in rows)}",
                  f"Scenes without any mistake: {perfect} / {len(rows)}", ""]
    folders = {"scenes": "scenes/       full view of every scene (<pair_id>.jpg)",
               "errors": "errors/       only the mistakes, for scenes that have any",
               "ranked": "ranked/       same images as scenes/, named <rank>_f1-<F1>_<pair_id>, worst first",
               "overview": f"overview/     {n_pages} contact sheet page(s), {THUMBS_PER_PAGE} scenes each, summary.csv order"}
    lines += ["Contents:", "  summary.csv   one row per scene" + (", worst association F1 first" if graded else "")]
    lines += [f"  {folders[k]}" for k in OUTPUTS if k in outputs]
    lines += ["", "How to read a scene image:",
              "  Left = view A, right = view B, side panel = per-scene numbers and the list of mistakes.",
              "  P<i> is the index of the record in the prediction file; P<i> in A and P<i> in B is one claimed object."]
    if graded:
        lines += ["  green          correct pair (both boxes hit the same GT object)",
                  "  red            wrong pair; the label shows which GT each box hit (no GT = false positive box)",
                  "  orange         one-sided record (box in one view only)",
                  "  cyan dashed    'GT<g> true': where the partner of a red/orange box really is",
                  "  magenta dashed GT box that no prediction detected",
                  f"  lines          A-B connectors are drawn for: {OPTS['lines']} (change with --lines)"]
    else:
        lines += ["  Each record has its own color; the same color and P<i> label in A and B means the two boxes are paired."]
    (run_dir / "README.txt").write_text("\n".join(lines) + "\n")


def prepare_run_dir(run_dir, out_root):
    if run_dir.exists():
        if run_dir.resolve().parent != out_root.resolve() or not (
                (run_dir / "README.txt").exists() or not any(run_dir.iterdir())):
            raise SystemExit(f"{run_dir} exists and was not created by this script; pick another --name")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--pred", type=Path, default=None,
                   help="prediction JSON (default: outputs/<split>_predictions_graph.json)")
    p.add_argument("--gt", type=Path, default=None,
                   help="GT JSON (default: release/<split>/gt.json if it exists)")
    p.add_argument("--no-gt", action="store_true", help="ignore GT even if it exists")
    p.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "visualizations")
    p.add_argument("--name", default=None, help="run folder name (default: prediction file name + selection suffix)")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--limit", type=int, default=None, help="render only the first N scenes")
    sel.add_argument("--worst", type=int, default=None, help="render only the N scenes with lowest association F1")
    sel.add_argument("--only", nargs="+", default=None, metavar="PAIR_ID", help="render only these scenes")
    p.add_argument("--outputs", nargs="+", choices=OUTPUTS, default=list(OUTPUTS),
                   help="which folders to write (default: all)")
    p.add_argument("--lines", choices=("auto", "all", "errors", "none"), default="auto",
                   help="which A-B connector lines to draw (auto: errors with GT, all without)")
    p.add_argument("--format", choices=("jpg", "png"), default="jpg")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = p.parse_args()

    args.pred = args.pred or ROOT / "outputs" / f"{args.split}_predictions_graph.json"
    default_gt = RELEASE / args.split / "gt.json"
    args.gt = None if args.no_gt else args.gt or (default_gt if default_gt.exists() else None)
    predictions = json.loads(args.pred.read_text())
    gt = json.loads(args.gt.read_text()) if args.gt else None
    graded = gt is not None
    manifest = json.loads((RELEASE / args.split / "manifest.json").read_text())["pairs"]
    outputs = set(args.outputs) - (set() if graded else {"errors", "ranked"})

    ids = sorted(predictions)
    if args.only:
        unknown = [i for i in args.only if i not in predictions]
        if unknown:
            raise SystemExit(f"unknown pair_id(s): {' '.join(unknown)}")
        ids, suffix = args.only, "_selected"
    elif args.worst:
        if not graded:
            raise SystemExit("--worst needs GT")
        def f1_of(pid):
            status, missed = grade(pid, predictions[pid], gt[pid])
            f1 = scene_stats(predictions[pid], gt[pid], status, missed)["assoc_f1"]
            return (1.0 if f1 is None else f1, pid)
        ids, suffix = sorted(ids, key=f1_of)[:args.worst], f"_worst{args.worst}"
    elif args.limit:
        ids, suffix = ids[:args.limit], f"_first{args.limit}"
    else:
        suffix = ""
    name = args.name or args.pred.stem + suffix
    run_dir = args.out_root / name
    prepare_run_dir(run_dir, args.out_root)

    OPTS.update(split=args.split, pred=predictions, gt=gt, manifest=manifest, outputs=outputs, run_dir=run_dir,
                name=name, ext=args.format, lines=args.lines if args.lines != "auto" else ("errors" if graded else "all"))
    results = []
    with mp.get_context("fork").Pool(max(1, args.workers)) as pool:
        for k, res in enumerate(pool.imap(render_scene, ids, chunksize=2), 1):
            results.append(res)
            if k % 20 == 0 or k == len(ids):
                print(f"  rendered {k}/{len(ids)} scenes", flush=True)

    rows = [r for r, _ in results]
    thumbs = {r["pair_id"]: t for r, t in results}
    if graded:
        rows.sort(key=lambda r: (1.0 if r["assoc_f1"] is None else r["assoc_f1"], r["pair_id"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
        if graded:
            row["assoc_f1"] = None if row["assoc_f1"] is None else round(row["assoc_f1"], 4)
    with open(run_dir / "summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["rank"] + [k for k in rows[0] if k != "rank"])
        writer.writeheader()
        writer.writerows(rows)

    if "ranked" in outputs:
        for row in rows:
            src_dir = run_dir / ("scenes" if "scenes" in outputs else "ranked")
            src = src_dir / f"{row['pair_id']}.{args.format}"
            dst = run_dir / "ranked" / f"{row['rank']:03d}_f1-{fmt_f1(row['assoc_f1'])}_{row['pair_id']}.{args.format}"
            dst.parent.mkdir(exist_ok=True)
            if "scenes" in outputs:
                link_or_copy(src, dst)
            else:
                src.rename(dst)
    n_pages = write_overview(run_dir, rows, thumbs, graded, args.format) if "overview" in outputs else 0
    write_readme(run_dir, args, rows, graded, outputs, n_pages)
    print(f"wrote {len(rows)} scenes to {run_dir}  (open README.txt for the legend)")


if __name__ == "__main__":
    main()
