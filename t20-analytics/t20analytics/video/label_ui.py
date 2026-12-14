"""Click-to-label tool for sorting extracted frames into view classes, inside
Google Colab or Jupyter (no drag-and-drop file manager needed).

    from t20analytics.video.label_ui import label_frames
    label_frames("labels")

Shows one frame at a time with a button per class; clicking moves the file into
labels/<class>/ and shows the next frame. Frames in labels/main/ (the pre-sort's
guesses) are shown first so you can confirm or correct them, then _unsorted/.
'undo' moves the last frame back; 'discard' puts it in labels/_discard/
(ignored by training) for blurry or ambiguous frames.
"""
from __future__ import annotations

import shutil
from pathlib import Path

CLASSES = ["main", "field", "closeup", "crowd", "graphics", "other"]
HELP = ("<b>main</b> = pitch camera during a delivery (bowler running in, ball, shot) · "
        "<b>field</b> = outfield / wide / aerial · <b>closeup</b> = players, umpires · "
        "<b>crowd</b> · <b>graphics</b> = full-screen graphics, ball-tracking (DRS) · "
        "<b>other</b> = ads, studio, transitions")


def label_frames(folder: str = "labels", sources=("main", "_unsorted"), width: int = 560):
    import ipywidgets as w
    from IPython.display import display

    root = Path(folder)
    for c in CLASSES + ["_discard"]:
        (root / c).mkdir(parents=True, exist_ok=True)
    files = []
    for s in sources:
        files += sorted((root / s).glob("*.jpg"))
    state = {"i": 0, "history": []}

    img = w.Image(format="jpg", width=width)
    info = w.HTML()
    counts = w.HTML()
    btns = [w.Button(description=c, layout=w.Layout(width="95px")) for c in CLASSES]
    discard = w.Button(description="discard", layout=w.Layout(width="95px"))
    undo = w.Button(description="undo", button_style="warning", layout=w.Layout(width="95px"))

    def refresh_counts():
        counts.value = " · ".join(f"{c}: {len(list((root / c).glob('*.jpg')))}" for c in CLASSES)

    def show():
        refresh_counts()
        if state["i"] >= len(files):
            info.value = "<b>All frames labelled.</b> Now run train_view_classifier.py."
            img.value = b""
            return
        p = files[state["i"]]
        img.value = p.read_bytes()
        info.value = (f"{state['i'] + 1} / {len(files)} &nbsp; <code>{p.name}</code> &nbsp; "
                      f"currently in <b>{p.parent.name}</b>")

    def move(dest):
        if state["i"] >= len(files):
            return
        p = files[state["i"]]
        target = root / dest / p.name
        if p.resolve() != target.resolve():
            shutil.move(str(p), str(target))
        state["history"].append((state["i"], p, target))
        files[state["i"]] = target
        state["i"] += 1
        show()

    def on_undo(_):
        if not state["history"]:
            return
        i, orig, target = state["history"].pop()
        if target.exists() and orig.resolve() != target.resolve():
            shutil.move(str(target), str(orig))
        files[i] = orig
        state["i"] = i
        show()

    for b, c in zip(btns, CLASSES):
        b.on_click(lambda _, c=c: move(c))
    discard.on_click(lambda _: move("_discard"))
    undo.on_click(on_undo)

    display(w.VBox([w.HTML(HELP), info, img, w.HBox(btns + [discard, undo]), counts]))
    show()
    return {"files": files, "state": state, "buttons": dict(zip(CLASSES, btns)),
            "discard": discard, "undo": undo}
