#!/usr/bin/env python3
"""Mark check points by hand: an image viewer that records the pixel coordinates you click.

    python mark_points.py --frames data/set1_frames --out data/checkpoints_set1.json
    python mark_points.py --frames data/set2_frames --out data/checkpoints_set2.json

For each adjacent pair, frame i is shown on the left and frame i+1 on the right.
Click a physical spot (a window corner, the corner of a sign, ...) on the LEFT, then the SAME spot on
the RIGHT. Repeat five times, spreading the points over the region the two frames share.

    use the toolbar's magnifier to zoom in for a precise click, and click it again to leave zoom mode
    u      undo the last click
    n      save this pair and go to the next one (needs 5 complete points)
    q      save and quit

Points are written as {"0-1": [[x, y, x', y'], ...], ...}, (x, y) in frame_000, (x', y') in
frame_001, with pixel centres at integer coordinates. The points come from your clicks only; nothing
here looks at matches, so they stay independent of the algorithm being evaluated.
"""
import argparse, json, os, sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pano.pipeline import imread, list_frames      # noqa: E402

N_POINTS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/set1_frames")
    ap.add_argument("--out", default=None, help="JSON file (default: data/checkpoints_<folder>.json)")
    ap.add_argument("--redo", action="store_true", help="also show pairs that already have 5 points")
    ap.add_argument("--pair", type=int, default=None, help="only this pair index i (frames i, i+1)")
    a = ap.parse_args()
    files = list_frames(a.frames)
    out = a.out or os.path.join("data", "checkpoints_" + os.path.basename(os.path.normpath(a.frames)).replace("_frames", "") + ".json")
    data = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            data = json.load(f)
    pairs = [a.pair] if a.pair is not None else range(len(files) - 1)
    for i in pairs:
        key = f"{i}-{i + 1}"
        if not a.redo and len(data.get(key, [])) >= N_POINTS:
            continue
        pts = mark_pair(files[i], files[i + 1], key)
        if pts is None:                               # quit
            break
        data[key] = pts
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(dict(sorted(data.items(), key=lambda kv: int(kv[0].split("-")[0]))), f, indent=1)
        print(f"saved {key}: {len(pts)} points -> {out}")


def mark_pair(fa, fb, key):
    A = imread(fa)[..., ::-1]
    B = imread(fb)[..., ::-1]
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(16, 6))
    axa.imshow(A); axb.imshow(B)
    axa.set_title(f"{os.path.basename(fa)}  (click here first)")
    axb.set_title(f"{os.path.basename(fb)}  (then the same spot here)")
    fig.suptitle(f"pair {key}: 0/{N_POINTS} points   [u] undo  [n] next  [q] quit")
    state = {"pts": [], "pending": None, "artists": [], "quit": False, "done": False}

    def redraw():
        for art in state["artists"]:
            art.remove()
        state["artists"] = []
        colors = plt.cm.tab10(np.arange(10))
        for k, (x, y, x2, y2) in enumerate(state["pts"]):
            for ax, (u, v) in ((axa, (x, y)), (axb, (x2, y2))):
                state["artists"] += [ax.plot(u, v, "+", ms=14, mew=2, color=colors[k])[0],
                                     ax.text(u + 8, v - 8, str(k + 1), color=colors[k], fontsize=12, weight="bold")]
        if state["pending"] is not None:
            x, y = state["pending"]
            state["artists"].append(axa.plot(x, y, "x", ms=12, mew=2, color="w")[0])
        fig.suptitle(f"pair {key}: {len(state['pts'])}/{N_POINTS} points"
                     + ("  - now click the same spot on the RIGHT" if state["pending"] else "")
                     + "   [u] undo  [n] next  [q] quit")
        fig.canvas.draw_idle()

    def on_click(ev):
        tb = getattr(fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return                                    # zooming / panning, not marking
        if ev.xdata is None or ev.button != 1:
            return
        if ev.inaxes is axa and state["pending"] is None and len(state["pts"]) < N_POINTS:
            state["pending"] = (round(ev.xdata, 1), round(ev.ydata, 1))
        elif ev.inaxes is axb and state["pending"] is not None:
            state["pts"].append([*state["pending"], round(ev.xdata, 1), round(ev.ydata, 1)])
            state["pending"] = None
        redraw()

    def on_key(ev):
        if ev.key == "u":
            if state["pending"] is not None:
                state["pending"] = None
            elif state["pts"]:
                state["pts"].pop()
            redraw()
        elif ev.key == "n":
            if len(state["pts"]) < N_POINTS:
                fig.suptitle(f"pair {key}: need {N_POINTS} points, have {len(state['pts'])}")
                fig.canvas.draw_idle()
                return
            state["done"] = True
            plt.close(fig)
        elif ev.key == "q":
            state["quit"] = True
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.tight_layout()
    plt.show()
    if state["quit"] and len(state["pts"]) < N_POINTS:
        return None
    return state["pts"]


if __name__ == "__main__":
    main()
