"""Experiments E1a-E9 and the final panorama. Each writes to results/<name>/:
    table.csv, table.md   the numbers of the report
    stats.json            every raw number behind the table
    *.png                 figures
"""
import csv, glob, json, os, subprocess, sys, time
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import features as F
from . import pipeline as P
from .match import match
from .homography import ransac, dlt, transfer_error, reprojection_error, iterations_needed, build_A, \
    normalizing_transform, apply
from .chain import chain, orient, canvas, area_stretch, intrinsics, nearest_rotation_homography, rotation_angles
from .warp import warp

ROOT = P.ROOT
sys.path.insert(0, ROOT)
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES   # noqa: E402

E1_RATIO = 0.8          # matcher setting kept fixed for every row of E1a / E1b
CORRECT_TOL = 3.0       # px, for "correct" matches between real adjacent frames (E1a, E2)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def outdir(args, name):
    d = os.path.join(args.out, name)
    os.makedirs(d, exist_ok=True)
    return d


def write_table(d, rows, name="table"):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return "inf" if v > 0 else ("nan" if np.isnan(v) else "-inf")
            return f"{v:.4g}" if abs(v) < 1e4 else f"{v:.0f}"
        return "" if v is None else str(v)
    with open(os.path.join(d, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in keys})
    with open(os.path.join(d, name + ".md"), "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r.get(k)) for k in keys) + " |\n")
    print(f"\n[{os.path.basename(d)}] {name}")
    with open(os.path.join(d, name + ".md"), encoding="utf-8") as f:
        print(f.read())


def frames_of(folder):
    return P.list_frames(folder)


def feats_of(args, files, cfg=None, detector="sift"):
    cfg = cfg or args.cfg
    out = []
    for i, f in enumerate(files):
        t = time.time()
        out.append(P.features(f, cfg, detector, use_cache=not args.no_cache))
        if time.time() - t > 1:
            print(f"  features {os.path.basename(f)} ({detector}): {len(out[-1]['xy'])} key-points, {time.time() - t:.1f}s")
    return out


def best_reference(pair_H, sizes):
    """The frame that, used as the reference, keeps the largest area stretch of any frame lowest.
    With an even number of frames, or uneven spacing, this is the frame nearest the middle of the
    sweep in angle, which the middle index is not always."""
    def worst(ref):
        Hs = chain(pair_H, ref)
        return max(area_stretch(H, *s) for H, s in zip(Hs, sizes))
    return min(range(len(sizes)), key=worst)


def ref_index(args, n, pairs=None, imgs=None):
    if args.ref == "first":
        return 0
    if args.ref == "middle":
        return n // 2
    if args.ref == "best":
        return best_reference([p["H"] for p in pairs], [(im.shape[1], im.shape[0]) for im in imgs])
    return int(args.ref)


def reference_H(args, cps, i, fa, fb):
    """A homography to decide which matches between real frames are correct.

    The true homography of a real pair is unknown. A DLT through the five hand-marked check points is
    NOT good enough: clicks are off by ~2 px, five points barely over-determine eight unknowns, and away
    from the points that homography disagrees with any well-supported one by 3-9 px (median; up to 56 px),
    far more than the 3 px tolerance (see LOG.md, 2026-12-14). So we use the consensus homography of a
    long RANSAC run with the final pipeline, refitted on its ~1000+ inliers, and validate it on the
    check points instead: its check-point error must be at the level of the click noise.
    Returns (H, label, check-point error or None)."""
    pr = P.estimate_pair(fa, fb, ratio=0.75, n_iter=2000, tau=args.tau, seed=0)
    c = cps.get((i, i + 1))
    err = reprojection_error(pr["H"], c) if c is not None and len(c) else None
    return pr["H"], "RANSAC reference (cp-validated)" if err is not None else "RANSAC reference", err


def draw_matches(img_a, img_b, pa, pb, ok, path, max_lines=300):
    a = cv2.cvtColor(img_a, cv2.COLOR_GRAY2BGR) if img_a.ndim == 2 else img_a.copy()
    b = cv2.cvtColor(img_b, cv2.COLOR_GRAY2BGR) if img_b.ndim == 2 else img_b.copy()
    h = max(a.shape[0], b.shape[0])
    canvas_ = np.zeros((h, a.shape[1] + b.shape[1], 3), np.uint8)
    canvas_[:a.shape[0], :a.shape[1]] = a
    canvas_[:b.shape[0], a.shape[1]:] = b
    idx = np.arange(len(pa))
    if len(idx) > max_lines:
        idx = np.random.default_rng(0).choice(idx, max_lines, replace=False)
    for k in idx:
        c = (60, 200, 60) if ok[k] else (40, 40, 230)
        p1 = (int(round(pa[k, 0])), int(round(pa[k, 1])))
        p2 = (int(round(pb[k, 0])) + a.shape[1], int(round(pb[k, 1])))
        cv2.line(canvas_, p1, p2, c, 1, cv2.LINE_AA)
        cv2.circle(canvas_, p1, 3, c, 1); cv2.circle(canvas_, p2, 3, c, 1)
    P.imwrite(path, canvas_)


def need_checkpoints(args, cps, name):
    if not cps:
        print(f"[{name}] needs hand-marked check points: {args.checkpoints} not found. "
              f"Make them with  python mark_points.py --frames {args.frames}")
        return False
    return True


# ------------------------------------------------------------------------------------------------
# E1a: Harris vs SIFT detector, same descriptor
# ------------------------------------------------------------------------------------------------
def e1a(args):
    d = outdir(args, "e1a")
    files = frames_of(args.frames)
    cps = P.load_checkpoints(args.checkpoints)
    rows, stats = [], {}
    fs = {det: feats_of(args, files, detector=det) for det in ("harris", "sift")}
    # adjacent pairs
    for i in range(len(files) - 1):
        Href, src, ref_cp = reference_H(args, cps, i, fs["sift"][i], fs["sift"][i + 1])
        for det in ("harris", "sift"):
            fa, fb = fs[det][i], fs[det][i + 1]
            m, _ = match(fa["desc"], fb["desc"], E1_RATIO)
            ok = transfer_error(Href, fa["xy"][m[:, 0]], fb["xy"][m[:, 1]]) < CORRECT_TOL
            rows.append({"pair": f"{i}-{i + 1}", "detector": det, "kp_a": len(fa["xy"]), "kp_b": len(fb["xy"]),
                         "matches": len(m), "correct": int(ok.sum()), "precision": float(ok.mean()) if len(ok) else 0.0,
                         "truth": src, "truth_cp_err_px": ref_cp})
    # downscaled copies of one frame
    t = args.test_frame if args.test_frame is not None else len(files) // 2
    g = P.imread(files[t], gray=True)
    for det in ("harris", "sift"):
        fa = P.features(g, args.cfg, det, use_cache=not args.no_cache, tag="e1")
        for fct in FACTORS:
            small, T = downscaled_copy(g, fct)
            fb = P.features(small, args.cfg, det, use_cache=not args.no_cache, tag="e1")
            m, _ = match(fa["desc"], fb["desc"], E1_RATIO)
            ok = correct_matches(fa["xy"], fb["xy"], m, T)
            rows.append({"pair": f"frame{t} / {fct}x", "detector": det, "kp_a": len(fa["xy"]), "kp_b": len(fb["xy"]),
                         "matches": len(m), "correct": int(ok.sum()), "precision": float(ok.mean()) if len(ok) else 0.0,
                         "truth": "exact"})
            if fct == 2.0:
                draw_matches(g, small, fa["xy"][m[:, 0]], fb["xy"][m[:, 1]], ok, os.path.join(d, f"matches_{det}_2x.jpg"))
    write_table(d, rows)
    P.save_json(os.path.join(d, "stats.json"), {"rows": rows, "ratio": E1_RATIO, "tol_adjacent": CORRECT_TOL,
                                               "config": dict(args.cfg.key())})
    # figure: correct matches per condition
    conds = sorted({r["pair"] for r in rows}, key=lambda s: (("/" in s), s))
    x = np.arange(len(conds))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k, det in enumerate(("harris", "sift")):
        vals = [next(r for r in rows if r["pair"] == c and r["detector"] == det) for c in conds]
        ax[0].bar(x + (k - 0.5) * 0.4, [v["correct"] for v in vals], 0.4, label=det)
        ax[1].bar(x + (k - 0.5) * 0.4, [v["precision"] for v in vals], 0.4, label=det)
    for a, yl in zip(ax, ("correct matches", "precision")):
        a.set_xticks(x); a.set_xticklabels(conds, rotation=45, ha="right"); a.set_ylabel(yl); a.legend()
    fig.suptitle("E1a: Harris (fixed scale) vs SIFT detector, same descriptor")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e1a.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# E1b: improving SIFT one step at a time, then ablation
# ------------------------------------------------------------------------------------------------
def _score_cfg(args, g, cfg, copies):
    fa = P.features(g, cfg, "sift", use_cache=not args.no_cache, tag="e1")
    out = {}
    for name, (img, T) in copies.items():
        fb = P.features(img, cfg, "sift", use_cache=not args.no_cache, tag="e1")
        m, _ = match(fa["desc"], fb["desc"], E1_RATIO)
        ok = correct_matches(fa["xy"], fb["xy"], m, T)
        out[name] = (int(ok.sum()), float(ok.mean()) if len(ok) else 0.0, len(m))
    out["_kp"] = len(fa["xy"])
    return out


def e1b(args):
    d = outdir(args, "e1b")
    files = frames_of(args.frames)
    t = args.test_frame if args.test_frame is not None else len(files) // 2
    g = P.imread(files[t], gray=True)
    copies = {f"s{f}": downscaled_copy(g, f) for f in FACTORS}
    copies.update({f"r{a}": rotated_copy(g, a) for a in ANGLES})
    order = args.e1b_order.split(",") if args.e1b_order else F.IMPROVEMENT_NAMES
    info = {n: (lab, src) for n, _, lab, src in F.IMPROVEMENTS}
    rows, raw = [], {}

    def row(stage, label, cfg, prev=None):
        t0 = time.time()
        sc = _score_cfg(args, g, cfg, copies)
        r = {"stage": stage, "change": label, "kp": sc["_kp"]}
        tot_c, tot_m = 0, 0
        for k in copies:
            c, p, n = sc[k]
            r[f"{k}_correct"] = c
            r[f"{k}_prec"] = p
            tot_c += c; tot_m += n
        r["total_correct"] = tot_c
        r["total_prec"] = tot_c / max(tot_m, 1)
        if prev is not None:
            r["delta_correct"] = tot_c - prev["total_correct"]
        raw[f"{stage}:{label}"] = sc
        print(f"  {stage:9s} {label:28s} correct {tot_c:5d}  precision {r['total_prec']:.3f}  ({time.time() - t0:.0f}s)")
        return r

    # 1) add one at a time, starting from the lecture version
    cur = F.LECTURE
    prev = row("add", "lecture (baseline)", cur)
    rows.append(prev)
    kept = []
    for n in order:
        cur = F.with_improvements([n], cur)
        r = row("add", f"+ {n}", cur, prev)
        rows.append(r)
        if r["delta_correct"] > 0:
            kept.append(n)
        prev = r
    # 2) ablation: from the final version, remove each improvement
    # the final version is the explicit project choice F.FINAL_IMPROVEMENTS (see features.py);
    # `kept` (positive cumulative delta) is only printed for comparison
    print(f"[e1b] improvements with a positive cumulative delta: {kept}")
    final_names = args.e1b_final.split(",") if args.e1b_final else list(F.FINAL_IMPROVEMENTS)
    final = F.with_improvements(final_names)
    base = row("ablation", "final", final)
    rows.append(base)
    for n in final_names:
        rows.append(row("ablation", f"- {n}", F.without_improvement(final, n), base))
    write_table(d, rows)
    with open(os.path.join(d, "improvements.md"), "w", encoding="utf-8") as f:
        f.write("| improvement | what it changes | source |\n|---|---|---|\n")
        for n in order:
            f.write(f"| {n} | {info[n][0]} | {info[n][1]} |\n")
    P.save_json(os.path.join(d, "stats.json"), {"test_frame": t, "ratio": E1_RATIO, "order": order,
                                               "helped_when_added": kept, "final": final_names, "raw": raw})
    print(f"  improvements that raised the correct matches when added: {kept}")
    print(f"  final version used for the ablation: {final_names}")
    # figure
    add = [r for r in rows if r["stage"] == "add"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    labels = [r["change"] for r in add]
    for k in copies:
        ax[0].plot(range(len(add)), [r[f"{k}_correct"] for r in add], marker="o", label=k)
    ax[0].set_xticks(range(len(add))); ax[0].set_xticklabels(labels, rotation=45, ha="right")
    ax[0].set_ylabel("correct matches"); ax[0].legend(ncol=2, fontsize=8); ax[0].set_title("adding improvements")
    ab = [r for r in rows if r["stage"] == "ablation"]
    ax[1].barh(range(len(ab)), [r["total_correct"] for r in ab], color=["C0"] + ["C3"] * (len(ab) - 1))
    ax[1].set_yticks(range(len(ab))); ax[1].set_yticklabels([r["change"] for r in ab])
    ax[1].invert_yaxis(); ax[1].set_xlabel("total correct matches"); ax[1].set_title("ablation from the final version")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e1b.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# E2: ratio test
# ------------------------------------------------------------------------------------------------
def e2(args):
    d = outdir(args, "e2")
    files = frames_of(args.frames)
    feats = feats_of(args, files)
    cps = P.load_checkpoints(args.checkpoints)
    rows, stats = [], []
    ratios = [None, 0.6, 0.75, 0.9]
    all_r, all_ok = [], []
    for i in range(len(files) - 1):
        fa, fb = feats[i], feats[i + 1]
        Href, src, ref_cp = reference_H(args, cps, i, fa, fb)
        m0, r0 = match(fa["desc"], fb["desc"], None)
        ok0 = transfer_error(Href, fa["xy"][m0[:, 0]], fb["xy"][m0[:, 1]]) < CORRECT_TOL
        all_r.append(r0); all_ok.append(ok0)
        for ratio in ratios:
            m, _ = match(fa["desc"], fb["desc"], ratio)
            p, q = fa["xy"][m[:, 0]], fb["xy"][m[:, 1]]
            correct = transfer_error(Href, p, q) < CORRECT_TOL
            runs = [ransac(p, q, n_iter=args.iters, tau=args.tau, rng=s) for s in range(args.runs)]
            inl = np.array([r["n_inliers"] for r in runs])
            first = np.array([r["first_good_iter"] for r in runs])
            w = inl.mean() / max(len(m), 1)
            cp = [reprojection_error(r["H"], cps[(i, i + 1)]) for r in runs if r["H"] is not None] if (i, i + 1) in cps else []
            rows.append({"pair": f"{i}-{i + 1}", "ratio": "off" if ratio is None else ratio, "matches": len(m),
                         "correct": int(correct.sum()), "inliers": float(inl.mean()), "inlier_ratio": w,
                         "N_needed(p=.99)": iterations_needed(w), "iters_to_95%best": float(first.mean()),
                         "cp_err_px": float(np.mean(cp)) if cp else None, "truth": src, "truth_cp_err_px": ref_cp})
    # mean over pairs
    summ = []
    for ratio in ratios:
        rs = [r for r in rows if r["ratio"] == ("off" if ratio is None else ratio)]
        summ.append({"ratio": rs[0]["ratio"], "matches": np.mean([r["matches"] for r in rs]),
                     "correct": np.mean([r["correct"] for r in rs]), "inliers": np.mean([r["inliers"] for r in rs]),
                     "inlier_ratio": np.mean([r["inlier_ratio"] for r in rs]),
                     "N_needed(p=.99)": np.median([r["N_needed(p=.99)"] for r in rs]),
                     "iters_to_95%best": np.mean([r["iters_to_95%best"] for r in rs]),
                     "cp_err_px": np.mean([r["cp_err_px"] for r in rs if r["cp_err_px"] is not None])
                     if any(r["cp_err_px"] is not None for r in rs) else None})
    write_table(d, rows, "table_pairs")
    write_table(d, summ)
    P.save_json(os.path.join(d, "stats.json"), {"pairs": rows, "summary": summ, "iters": args.iters,
                                               "tau": args.tau, "runs": args.runs})
    # figure: distribution of d1/d2 for correct and wrong nearest neighbours (cf. Lowe 2004, Fig. 11)
    r_all, ok_all = np.concatenate(all_r), np.concatenate(all_ok)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(0, 1, 41)
    ax[0].hist(r_all[ok_all], bins, alpha=0.7, label="correct NN", density=True)
    ax[0].hist(r_all[~ok_all], bins, alpha=0.7, label="wrong NN", density=True)
    for t in (0.6, 0.75, 0.9):
        ax[0].axvline(t, color="k", ls="--", lw=0.8)
    ax[0].set_xlabel("d1 / d2"); ax[0].set_ylabel("density"); ax[0].legend()
    ax[0].set_title("distance ratio of correct and wrong nearest neighbours")
    lab = [str(s["ratio"]) for s in summ]
    ax[1].bar(lab, [s["matches"] for s in summ], label="matches")
    ax[1].bar(lab, [s["inliers"] for s in summ], label="RANSAC inliers")
    ax2 = ax[1].twinx()
    ax2.plot(lab, [s["inlier_ratio"] for s in summ], "ko-", label="inlier ratio")
    ax2.set_ylim(0, 1); ax2.set_ylabel("inlier ratio")
    ax[1].set_xlabel("ratio threshold"); ax[1].legend(loc="upper left"); ax[1].set_title("mean over pairs")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e2.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# E3: 4-point model vs refit, with / without normalisation
# ------------------------------------------------------------------------------------------------
def e3(args):
    d = outdir(args, "e3")
    cps = P.load_checkpoints(args.checkpoints)
    if not need_checkpoints(args, cps, "e3"):
        return
    files = frames_of(args.frames)
    feats = feats_of(args, files)
    variants = [("4-point", False, False), ("4-point", False, True), ("refit", True, False), ("refit", True, True)]
    solvers = ["svd", "eig"] if args.solver == "both" else [args.solver]
    rows = []
    for i in range(len(files) - 1):
        if (i, i + 1) not in cps:
            continue
        fa, fb = feats[i], feats[i + 1]
        m, _ = match(fa["desc"], fb["desc"], args.ratio)
        p, q = fa["xy"][m[:, 0]], fb["xy"][m[:, 1]]
        # conditioning of A, with raw and with normalised coordinates
        A_raw = build_A(p[:50], q[:50])
        Tp, Tq = normalizing_transform(p), normalizing_transform(q)
        pn, qn = apply(Tp, p[:50]), apply(Tq, q[:50])
        A_n = build_A(pn, qn)
        cond_raw, cond_n = np.linalg.cond(A_raw), np.linalg.cond(A_n)
        for solver in solvers:
            for name, refit, norm in variants:
                errs, inls = [], []
                for s in range(args.runs):
                    r = ransac(p, q, n_iter=args.iters, tau=args.tau, refit=refit, normalize=norm, solver=solver, rng=s)
                    if r["H"] is None:
                        continue
                    errs.append(reprojection_error(r["H"], cps[(i, i + 1)]))
                    inls.append(r["n_inliers"])
                rows.append({"pair": f"{i}-{i + 1}", "solver": solver, "model": name, "normalized": norm,
                             "cp_err_mean": float(np.mean(errs)), "cp_err_std": float(np.std(errs)),
                             "cp_err_max": float(np.max(errs)), "inliers": float(np.mean(inls)),
                             "cond(A)": cond_n if norm else cond_raw})
    summ = []
    for solver in solvers:
        for name, refit, norm in variants:
            rs = [r for r in rows if r["model"] == name and r["normalized"] == norm and r["solver"] == solver]
            summ.append({"solver": solver, "model": name, "normalized": norm,
                         "cp_err_mean": np.mean([r["cp_err_mean"] for r in rs]),
                         "cp_err_std_over_runs": np.mean([r["cp_err_std"] for r in rs]),
                         "worst_pair": max(rs, key=lambda r: r["cp_err_mean"])["pair"],
                         "median_cond(A)": np.median([r["cond(A)"] for r in rs])})
    write_table(d, rows, "table_pairs")
    write_table(d, summ)
    P.save_json(os.path.join(d, "stats.json"), {"pairs": rows, "summary": summ, "runs": args.runs,
                                               "iters": args.iters, "tau": args.tau, "ratio": args.ratio})
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(rows) / 4 + 4), 4))
    pairs = sorted({r["pair"] for r in rows}, key=lambda s: int(s.split("-")[0]))
    x = np.arange(len(pairs))
    for k, (name, refit, norm) in enumerate(variants):
        v = [next(r for r in rows if r["pair"] == pr and r["model"] == name and r["normalized"] == norm
                  and r["solver"] == solvers[0])["cp_err_mean"] for pr in pairs]
        ax.bar(x + (k - 1.5) * 0.2, v, 0.2, label=f"{name}, {'normalized' if norm else 'raw'}")
    ax.set_xticks(x); ax.set_xticklabels(pairs); ax.set_ylabel("check-point error (px)"); ax.set_yscale("log")
    ax.legend(); ax.set_title(f"E3: reprojection error on hand-marked check points ({solvers[0]})")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e3.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# E4: RANSAC iterations and threshold
# ------------------------------------------------------------------------------------------------
def e4(args):
    d = outdir(args, "e4")
    files = frames_of(args.frames)
    feats = feats_of(args, files)
    cps = P.load_checkpoints(args.checkpoints)
    iters_l, taus = [20, 100, 500], [1.0, 3.0, 10.0]
    rows = []
    for i in range(len(files) - 1):
        fa, fb = feats[i], feats[i + 1]
        m, _ = match(fa["desc"], fb["desc"], args.ratio)
        p, q = fa["xy"][m[:, 0]], fb["xy"][m[:, 1]]
        for it in iters_l:
            for tau in taus:
                inl, inl3, cp = [], [], []
                for s in range(10):
                    r = ransac(p, q, n_iter=it, tau=tau, rng=1000 + s)
                    if r["H"] is None:
                        continue
                    inl.append(r["n_inliers"])
                    inl3.append(int((transfer_error(r["H"], p, q) < 3.0).sum()))
                    if (i, i + 1) in cps:
                        cp.append(reprojection_error(r["H"], cps[(i, i + 1)]))
                rows.append({"pair": f"{i}-{i + 1}", "iters": it, "tau": tau, "matches": len(m),
                             "inliers_mean": float(np.mean(inl)), "inliers_std": float(np.std(inl)), "inliers_var": float(np.var(inl)),
                             "inliers@3px_mean": float(np.mean(inl3)), "inliers@3px_std": float(np.std(inl3)),
                             "cp_err_mean": float(np.mean(cp)) if cp else None,
                             "cp_err_std": float(np.std(cp)) if cp else None})
    summ = []
    for it in iters_l:
        for tau in taus:
            rs = [r for r in rows if r["iters"] == it and r["tau"] == tau]
            has = [r for r in rs if r["cp_err_mean"] is not None]
            summ.append({"iters": it, "tau": tau, "inliers_mean": np.mean([r["inliers_mean"] for r in rs]),
                         "inliers_std(10 runs)": np.mean([r["inliers_std"] for r in rs]),
                         "inliers_var(10 runs)": np.mean([r["inliers_var"] for r in rs]),
                         "inliers@3px_std": np.mean([r["inliers@3px_std"] for r in rs]),
                         "cp_err_mean": np.mean([r["cp_err_mean"] for r in has]) if has else None,
                         "cp_err_std(10 runs)": np.mean([r["cp_err_std"] for r in has]) if has else None})
    write_table(d, rows, "table_pairs")
    write_table(d, summ)
    P.save_json(os.path.join(d, "stats.json"), {"pairs": rows, "summary": summ, "ratio": args.ratio})
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, key, title in zip(ax, ("inliers_mean", "inliers_std(10 runs)", "cp_err_mean"),
                             ("mean inliers", "std of inliers over 10 runs", "check-point error (px)")):
        M = np.array([[next(s for s in summ if s["iters"] == it and s["tau"] == tau)[key] or np.nan
                       for tau in taus] for it in iters_l], float)
        im = a.imshow(M, cmap="viridis")
        for (r_, c_), v in np.ndenumerate(M):
            a.text(c_, r_, "-" if np.isnan(v) else f"{v:.3g}", ha="center", va="center", color="w")
        a.set_xticks(range(3)); a.set_xticklabels([f"tau={t:g}" for t in taus])
        a.set_yticks(range(3)); a.set_yticklabels([f"{i} it" for i in iters_l]); a.set_title(title)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle("E4: RANSAC iterations x threshold (mean over pairs)")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e4.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# common: pairwise homographies of the main set
# ------------------------------------------------------------------------------------------------
def main_pairs(args, files=None, feats=None):
    files = files or frames_of(args.frames)
    feats = feats or feats_of(args, files)
    pairs = P.estimate_all(feats, ratio=args.ratio, n_iter=args.iters, tau=args.tau, seed=args.seed)
    return files, feats, pairs


# ------------------------------------------------------------------------------------------------
# E5: forward vs inverse warping, nearest vs bilinear
# ------------------------------------------------------------------------------------------------
def e5(args):
    d = outdir(args, "e5")
    files, feats, pairs = main_pairs(args)
    imgs = [P.imread(f) for f in files]
    ref = ref_index(args, len(files), pairs, imgs)
    sizes = [(im.shape[1], im.shape[0]) for im in imgs]
    Hs = [orient(h, *s) for h, s in zip(chain([p["H"] for p in pairs], ref), sizes)]
    T, wh, clipped = canvas(Hs, sizes, args.max_side)
    rows, crops = [], {}
    methods = [("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear")]
    far = max(range(len(imgs)), key=lambda i: abs(i - ref))       # the most stretched frame
    for method, interp in methods:
        t0 = time.time()
        holes, inside = [], []
        for i, (im, H) in enumerate(zip(imgs, Hs)):
            L = warp(im.astype(np.float32), T @ H, wh, method, interp)
            holes.append(L.holes); inside.append(int(L.inside.sum()))
            if i == far:
                crops[(method, interp)] = L
        # photometric check on the pair (ref, ref+1): frame ref+1 warped into frame ref
        j = ref + 1 if ref + 1 < len(imgs) else ref - 1
        Hj = Hs[j]                                     # frame j -> reference coordinates
        L = warp(imgs[j].astype(np.float32), Hj, (imgs[ref].shape[1], imgs[ref].shape[0]), method, interp)
        a = imgs[ref][L.y0:L.y0 + L.img.shape[0], L.x0:L.x0 + L.img.shape[1]].astype(np.float32)
        mae = float(np.abs(a - L.img)[L.mask].mean()) if L.mask.any() else float("nan")
        rows.append({"method": method, "interp": interp, "holes_total": int(sum(holes)),
                     "holes_%_of_footprint": 100.0 * sum(holes) / max(sum(inside), 1),
                     f"holes_frame{far}(far end)": holes[far], f"holes_frame{ref}(ref)": holes[ref],
                     f"MAE_vs_frame{ref}": mae, "time_s": time.time() - t0})
        for i in range(len(imgs)):
            rows[-1].setdefault("_per_frame", []).append(holes[i])
    per_frame = {f"{r['method']}-{r['interp']}": r.pop("_per_frame") for r in rows}
    stretch = [area_stretch(H, *s) for H, s in zip(Hs, sizes)]
    write_table(d, rows)
    P.save_json(os.path.join(d, "stats.json"), {"rows": rows, "holes_per_frame": per_frame,
                                               "area_stretch": stretch, "ref": ref})
    # figure: holes per frame vs stretch, and zoomed crops of the far frame
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(2, 1, 1)
    for k, v in per_frame.items():
        ax.plot(range(len(v)), v, marker="o", label=k)
    ax.set_xlabel("frame"); ax.set_ylabel("holes (px)"); ax.legend()
    ax2 = ax.twinx(); ax2.plot(range(len(stretch)), stretch, "k--", label="area stretch"); ax2.set_ylabel("area stretch")
    ax.set_title(f"E5: holes per frame (reference {ref}); dashed: area stretch of the frame")
    for k, (mi, L) in enumerate(crops.items()):
        a = fig.add_subplot(2, 4, 5 + k)
        h, w = L.mask.shape
        cy, cx = h // 2, w // 2
        r = 60
        sub = L.img[max(0, cy - r):cy + r, max(0, cx - r):cx + r].copy()
        hole = (L.inside & ~L.mask)[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
        sub[hole] = (255, 0, 255)
        a.imshow(cv2.cvtColor(np.clip(sub, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB), interpolation="nearest")
        a.set_title(f"{mi[0]} / {mi[1]}"); a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e5.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# E6: blending band width
# ------------------------------------------------------------------------------------------------
def e6(args):
    d = outdir(args, "e6")
    files, feats, pairs = main_pairs(args)
    imgs = [P.imread(f) for f in files]
    ref = ref_index(args, len(files), pairs, imgs)
    bands = [0, 10, 50, 200, "full"]
    rows, renders = [], {}
    for b in bands:
        r = P.render(imgs, [p["H"] for p in pairs], ref, band=b, max_side=args.max_side)
        renders[b] = r
        s = r["seams"]
        rows.append({"band": b, "seam_jump_mean": float(np.nanmean([x["seam_jump"] for x in s])),
                     "seam_jump_max": float(np.nanmax([x["seam_jump"] for x in s])),
                     "ghost_px_total": int(sum(x["ghost_px"] for x in s)),
                     "ghost_%_of_overlap": 100.0 * sum(x["ghost_px"] for x in s) / max(sum(x["overlap_px"] for x in s), 1),
                     "overlap_absdiff_mean": float(np.mean([x["mean_absdiff"] for x in s]))})
        P.imwrite(os.path.join(d, f"pano_band_{b}.jpg"), P.crop_to_mask(r["pano"], r["mask"]))
    write_table(d, rows)
    P.save_json(os.path.join(d, "stats.json"), {"rows": rows, "seams": {str(b): renders[b]["seams"] for b in bands}})
    # figure: the same seam crop for every band (the seam with the largest misalignment)
    s0 = renders[0]["seams"]
    k = int(np.argmax([x["mean_absdiff"] for x in s0]))
    cx, cy = int(s0[k]["cx"]), int(s0[k]["cy"])
    r_ = 150
    fig, ax = plt.subplots(1, len(bands), figsize=(4 * len(bands), 4.4))
    for a, b in zip(ax, bands):
        im = renders[b]["pano"]
        sub = im[max(0, cy - r_):cy + r_, max(0, cx - r_):cx + r_]
        a.imshow(cv2.cvtColor(np.clip(sub, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
        a.set_title(f"band = {b}"); a.axis("off")
    fig.suptitle(f"E6: the seam between frames with the largest overlap difference (seam {k})")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e6.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# E7: frame interval
# ------------------------------------------------------------------------------------------------
def _read_summary(folder):
    p = os.path.join(folder, "summary.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _read_manifest(folder):
    p = os.path.join(folder, "manifest.csv")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return {int(r["frame"]): r for r in csv.DictReader(f)}


def _ray_angle_error(H_chain, K, w, h):
    """Accumulated error of a chained H for a camera that only rotates.
    The chain should equal K R K^-1 for some rotation R. Take R* closest to K^-1 H K and compare,
    on a 5x5 grid of the frame, the viewing ray given by the chain with the one given by R*.
    Returns (mean angle in deg, the same in pixels at the focal length, |M - R*|_F, yaw/pitch/roll of R*)."""
    Hr, R, dev = nearest_rotation_homography(H_chain, K)
    gx, gy = np.meshgrid(np.linspace(0.1, 0.9, 5) * w, np.linspace(0.1, 0.9, 5) * h)
    pts = np.c_[gx.ravel(), gy.ravel(), np.ones(25)]
    Kinv = np.linalg.inv(K)
    H = orient(H_chain, w, h)
    r1 = (Kinv @ H @ pts.T).T
    r2 = (R @ Kinv @ pts.T).T
    r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
    r2 /= np.linalg.norm(r2, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((r1 * r2).sum(1), -1, 1)))
    return float(ang.mean()), float(np.radians(ang.mean()) * K[0, 0]), dev, rotation_angles(R)


def e7(args):
    d = outdir(args, "e7")
    intervals = [5, 15, 30, 60]
    folders = {}
    for N in intervals:
        fd = os.path.join(os.path.dirname(os.path.abspath(args.frames)), f"set1_every{N}")
        if not os.path.exists(os.path.join(fd, "summary.json")):
            if not args.video or not os.path.exists(args.video):
                print(f"[e7] {fd} is missing and no --video given; run "
                      f"python extract_frames.py <set1 video> --every {N} -o {fd}")
                return
            # extract_frames.py writes with cv2.imwrite, which silently fails on non-ASCII absolute paths
            # (e.g. "바탕 화면"), so run it from the project folder with relative paths
            subprocess.run([sys.executable, "extract_frames.py", os.path.relpath(args.video, ROOT), "--every", str(N),
                            "--hfov", str(args.hfov), "-o", os.path.relpath(fd, ROOT)]
                           + (["--ffmpeg"] if args.ffmpeg else []), check=True, cwd=ROOT)
            if not glob.glob(os.path.join(fd, "frame_*")):
                raise RuntimeError(f"extract_frames.py saved no frames in {fd}")
        folders[N] = fd
    sums = {N: _read_summary(folders[N]) for N in intervals}
    # the same first and last source frame for every interval: multiples of 60 only
    last_common = min(max(s["src_frame"] for s in sums[N]["saved"]) for N in intervals)
    last_common = (last_common // 60) * 60
    man = _read_manifest(folders[intervals[0]])
    rows, per_pair = [], {}
    for N in intervals:
        saved = [s for s in sums[N]["saved"] if s["src_frame"] <= last_common]
        files = [os.path.join(folders[N], s["file"]) for s in saved]
        feats = feats_of(args, files)
        inl, fails, pairs_H = [], 0, []
        for i in range(len(files) - 1):
            pr = P.estimate_pair(feats[i], feats[i + 1], ratio=args.ratio, n_iter=args.iters, tau=args.tau, seed=args.seed)
            if pr["H"] is None or pr["n_inliers"] < 12:
                fails += 1
            inl.append(pr["n_inliers"])
            pairs_H.append(pr["H"] if pr["H"] is not None else np.eye(3))
        per_pair[N] = inl
        img0 = P.imread(files[0], gray=True)
        h, w = img0.shape
        K = intrinsics(w, h, args.hfov)
        Hs = chain(pairs_H, 0)                         # every frame into the first one
        ang, px, dev, (yaw, pitch, roll) = _ray_angle_error(Hs[-1], K, w, h)
        yaw_manifest = None
        if man is not None:
            yaw_manifest = float(man[last_common]["cum_deg"]) - float(man[0]["cum_deg"])
        rows.append({"every": N, "frames": len(files), "pairs": len(files) - 1, "inliers_mean": float(np.mean(inl)),
                     "inliers_min": int(np.min(inl)), "failed_pairs(<12 inl)": fails,
                     "last_frame_ray_err_deg": ang, "last_frame_ray_err_px": px, "|M-R*|_F": dev,
                     "yaw_chain_deg": float(yaw), "yaw_phasecorr_deg": yaw_manifest,
                     "pitch_deg": float(pitch), "roll_deg": float(roll)})
    write_table(d, rows)
    P.save_json(os.path.join(d, "stats.json"), {"rows": rows, "inliers_per_pair": per_pair,
                                               "last_common_src_frame": last_common, "hfov_assumed": args.hfov})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for N in intervals:
        x = np.arange(len(per_pair[N])) * N
        ax[0].plot(x, per_pair[N], marker=".", label=f"every {N}")
    ax[0].set_xlabel("source frame of the pair"); ax[0].set_ylabel("inliers"); ax[0].set_yscale("log"); ax[0].legend()
    ax[1].bar([str(r["every"]) for r in rows], [r["last_frame_ray_err_px"] for r in rows])
    ax[1].set_xlabel("frame interval"); ax[1].set_ylabel("accumulated error at the last frame (px)")
    fig.suptitle("E7: frame interval")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e7.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# E8: reference frame
# ------------------------------------------------------------------------------------------------
def e8(args):
    d = outdir(args, "e8")
    files, feats, pairs = main_pairs(args)
    imgs = [P.imread(f) for f in files]
    sizes = [(im.shape[1], im.shape[0]) for im in imgs]
    rows, prev = [], {}
    best = best_reference([p["H"] for p in pairs], sizes)
    refs = [("first", 0), ("middle", len(files) // 2)] + ([("best", best)] if best not in (0, len(files) // 2) else [])
    fig, ax = plt.subplots(len(refs) + 1, 1, figsize=(12, 4 + 3.5 * len(refs)),
                           gridspec_kw={"height_ratios": [1] + [2] * len(refs)})
    for name, ref in refs:
        Hs = [orient(h, *s) for h, s in zip(chain([p["H"] for p in pairs], ref), sizes)]
        st = [area_stretch(H, *s) for H, s in zip(Hs, sizes)]
        horizon = bool(np.isinf(st).any())
        # a frame that reaches the horizon has no finite canvas; report inf instead of a sampled size
        _, wh, _ = canvas(Hs, sizes, max_side=1e9)
        T2, wh2, clipped2 = canvas(Hs, sizes, max_side=args.max_side)
        cw, ch = (float("inf"), float("inf")) if horizon else wh
        rows.append({"reference": f"{name} ({ref})", "stretch_first_frame": st[0], "stretch_last_frame": st[-1],
                     "stretch_max": max(st), "canvas_w": cw, "canvas_h": ch,
                     "canvas_Mpx": cw * ch / 1e6, "frame_reaches_horizon": horizon,
                     "canvas_cut_at_max_side": bool(clipped2)})
        ax[0].plot(range(len(st)), np.minimum(st, 50), marker="o", label=f"reference = {name}")
        prev[name] = P.render(imgs, [p["H"] for p in pairs], ref, band="full", scale=args.preview_scale,
                              max_side=args.max_side * args.preview_scale)
        P.imwrite(os.path.join(d, f"pano_ref_{name}.jpg"), P.crop_to_mask(prev[name]["pano"], prev[name]["mask"]))
    ax[0].set_xlabel("frame"); ax[0].set_ylabel("area stretch (capped at 50)"); ax[0].set_yscale("log"); ax[0].legend()
    for a, (name, _) in zip(ax[1:], refs):
        im = P.crop_to_mask(prev[name]["pano"], prev[name]["mask"])
        a.imshow(cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); a.axis("off")
        a.set_title(f"reference = {name} (preview at {args.preview_scale}x)")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e8.png"), dpi=150); plt.close(fig)
    write_table(d, rows)
    P.save_json(os.path.join(d, "stats.json"), {"rows": rows})


# ------------------------------------------------------------------------------------------------
# E9: parallax (Set 2)
# ------------------------------------------------------------------------------------------------
def e9(args):
    d = outdir(args, "e9")
    files = frames_of(args.frames2)
    feats = feats_of(args, files)
    imgs = [P.imread(f) for f in files]
    cps = P.load_checkpoints(args.checkpoints2)
    rows, pairs = [], []
    for i in range(len(files) - 1):
        fa, fb = feats[i], feats[i + 1]
        pr = P.estimate_pair(fa, fb, ratio=args.ratio, n_iter=args.iters, tau=args.tau, seed=args.seed)
        pairs.append(pr)
        p, q, inl = pr["p"], pr["q"], pr["inliers"]
        # a second dominant plane among the outliers = evidence that one homography is not enough
        out_idx = np.nonzero(~inl)[0]
        r2 = ransac(p[out_idx], q[out_idx], n_iter=args.iters, tau=args.tau, rng=args.seed) if len(out_idx) >= 8 else None
        n2 = r2["n_inliers"] if r2 and r2["H"] is not None else 0
        res = transfer_error(pr["H"], p, q)
        disp = np.linalg.norm(q - p, axis=1)
        cp = reprojection_error(pr["H"], cps[(i, i + 1)]) if (i, i + 1) in cps else None
        rows.append({"pair": f"{i}-{i + 1}", "matches": pr["n_matches"], "inliers(H1)": pr["n_inliers"],
                     "inlier_ratio": pr["inlier_ratio"], "inliers(H2 on outliers)": n2,
                     "median_residual_px": float(np.median(res)),
                     "disp_inliers_px": float(np.median(disp[inl])) if inl.any() else None,
                     "disp_outliers_px": float(np.median(disp[~inl])) if (~inl).any() else None,
                     "cp_err_px": cp})
        lab = np.zeros(len(p), int)                     # 0 outlier, 1 plane 1, 2 plane 2
        lab[inl] = 1
        if r2 and r2["H"] is not None:
            lab[out_idx[r2["inliers"]]] = 2
        if i == 0 or i == len(files) // 2 - 1:
            _plot_e9_pair(imgs[i], imgs[i + 1], p, q, lab, res, os.path.join(d, f"pair_{i}-{i + 1}.png"))
    write_table(d, rows)
    P.save_json(os.path.join(d, "stats.json"), {"rows": rows})
    try:
        r = P.render(imgs, [p["H"] for p in pairs], len(files) // 2, band="full", max_side=args.max_side)
        P.imwrite(os.path.join(d, "pano_set2.jpg"), P.crop_to_mask(r["pano"], r["mask"]))
    except Exception as e:                              # failing is part of the result
        print(f"[e9] rendering Set 2 failed: {e}")


def _plot_e9_pair(a, b, p, q, lab, res, path):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].imshow(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
    cols = {0: "red", 1: "lime", 2: "cyan"}
    names = {0: "outlier", 1: "inlier of H1 (dominant plane)", 2: "inlier of H2 (second plane)"}
    for k in (0, 1, 2):
        m = lab == k
        if m.any():
            ax[0].quiver(p[m, 0], p[m, 1], q[m, 0] - p[m, 0], q[m, 1] - p[m, 1], color=cols[k], angles="xy",
                         scale_units="xy", scale=1, width=0.002, label=names[k])
    ax[0].legend(loc="lower right", fontsize=8); ax[0].axis("off"); ax[0].set_title("matches: displacement to the next frame")
    sc = ax[1].scatter(p[:, 0], p[:, 1], c=np.minimum(res, 50), s=6, cmap="inferno")
    ax[1].set_xlim(0, a.shape[1]); ax[1].set_ylim(a.shape[0], 0); ax[1].set_aspect("equal")
    fig.colorbar(sc, ax=ax[1], label="|H1 p - q| (px, capped at 50)")
    ax[1].set_title("residual of the dominant homography")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# final panorama
# ------------------------------------------------------------------------------------------------
def pano(args):
    d = outdir(args, "pano")
    files, feats, pairs = main_pairs(args)
    imgs = [P.imread(f) for f in files]
    ref = ref_index(args, len(files), pairs, imgs)
    band = args.band if args.band == "full" else int(args.band)
    r = P.render(imgs, [p["H"] for p in pairs], ref, args.warp, args.interp, band, max_side=args.max_side)
    out = P.crop_to_mask(r["pano"], r["mask"])
    P.imwrite(os.path.join(d, "panorama.jpg"), out)
    cps = P.load_checkpoints(args.checkpoints)
    rows = [{"pair": f"{i}-{i + 1}", "matches": pr["n_matches"], "inliers": pr["n_inliers"],
             "inlier_ratio": pr["inlier_ratio"],
             "cp_err_px": reprojection_error(pr["H"], cps[(i, i + 1)]) if (i, i + 1) in cps else None}
            for i, pr in enumerate(pairs)]
    write_table(d, rows)
    P.save_json(os.path.join(d, "stats.json"), {"rows": rows, "ref": ref, "canvas": r["canvas_wh"],
                                               "seams": r["seams"], "H_pairs": [p["H"] for p in pairs],
                                               "settings": {"ratio": args.ratio, "iters": args.iters, "tau": args.tau,
                                                            "warp": args.warp, "interp": args.interp, "band": band,
                                                            "sift": dict(args.cfg.key())}})
    print(f"panorama: {out.shape[1]}x{out.shape[0]} -> {os.path.join(d, 'panorama.jpg')}")


ALL = {"e1a": e1a, "e1b": e1b, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "e8": e8,
       "e9": e9, "pano": pano}
