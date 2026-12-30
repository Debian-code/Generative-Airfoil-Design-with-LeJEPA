"""Label the cleaned airfoils with real XFOIL runs (run this on your own computer).

Needs: XFOIL installed and callable, plus
    pip install numpy

Input : airfoil_dataset.npz  (from make_labels.py: cleaned shapes + NeuralFoil labels)
Output: xfoil_labels.npz     (same layout as the NeuralFoil labels, so you can compare)

Usage examples
    python xfoil_labels.py                       # all Re in RE_LIST, all CPU cores
    python xfoil_labels.py --re 1e6              # only the main condition (~4x faster)
    python xfoil_labels.py --xfoil "C:/XFOIL6.99/xfoil.exe" --workers 6
    python xfoil_labels.py --limit 20            # quick test on 20 airfoils

Progress is saved to xfoil_partial.npz every 10 sweeps; rerunning resumes from it.
    python xfoil_labels.py --debug               # one case with XFOIL output shown

Second pass on the points that did not converge (fills NaN only, never overwrites a converged point;
the first-pass file is kept as xfoil_labels_pass1.npz, progress in xfoil_retry_partial.npz):
    python xfoil_labels.py --retry --max-iter 100 --sub-step 0.25 --panels 200 --timeout 300
"""

import argparse
import multiprocessing as mp
import os
import time
import warnings

import numpy as np

RE_LIST = [2e5, 5e5, 1e6, 3e6]
ALPHA = np.arange(-4.0, 13.0, 1.0)              # stop at 12 deg: post-stall points rarely converge
MACH = 0.0
N_CRIT = 9.0
CL_DESIGN = 0.5
N_STATIONS = 32                                  # Cp/Cf stations per surface
X_STATIONS = (np.arange(N_STATIONS) + 0.5) / N_STATIONS   # same x/c as NeuralFoil

XFOIL_COMMAND = "xfoil"                           # set by --xfoil
TIMEOUT = 120                                     # seconds per sweep, set by --timeout
SUB_STEP = 0.5                                    # internal sweep step [deg], set by --sub-step
MAX_ITER = 40                                     # Newton iterations per angle, set by --max-iter
N_PANELS = 279                                    # XFOIL panel nodes, set by --panels



# ---------------------------------------------------------------------------
# Our own XFOIL driver. AeroSandbox's wrapper adds a "CINC" option whose extra
# columns the Windows build of XFOIL 6.99 writes without header names, which
# breaks its parser. We send the commands ourselves and parse robustly.
# ---------------------------------------------------------------------------
def _keystrokes(alphas_up, alphas_down, Re, max_iter):
    k = ["plop", "g", "w 0.05", "",                 # graphics off
         "load airfoil.dat",
         "ppar", f"n {N_PANELS}", "", "", "",       # XFOIL's own paneling
         "oper", f"v {Re:.8g}", f"m {MACH:.8g}", f"iter {max_iter}"]
    if N_CRIT != 9:
        k += ["vpar", f"n {N_CRIT:.8g}", ""]
    k += ["pacc", "polar.txt", ""]
    label_angles = set(np.round(ALPHA, 3))

    def point(a):
        k.append(f"a {a:.4f}")
        if round(a, 3) in label_angles:             # Cp/Cf only where we store labels
            k.append(f"dump dump_{a:+08.3f}.txt")

    for a in alphas_up:
        point(a)
    if alphas_down:
        k += ["init"]                               # fresh boundary layer for the 2nd branch
    for a in alphas_down:
        point(a)
    k += ["pacc", "", "", "quit"]
    return "\n".join(k) + "\n"


def parse_polar(text):
    """Return {alpha, CL, CD, CDp, CM, Top_Xtr, Bot_Xtr}. Copes with the extra
    Cpmin/XCpmin columns some XFOIL builds write without a header."""
    lines = text.splitlines()
    header, rows = None, []
    for i, line in enumerate(lines):
        if line.count("-") >= 30:                       # the dashed separator line
            header = lines[i - 1].split() if header is None else header
            for row in lines[i + 1:]:
                parts = row.split()
                if not parts:
                    continue
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    continue
            break
    if header is None:
        raise RuntimeError("no polar table in XFOIL output")
    out = {k: [] for k in ["alpha", "CL", "CD", "CDp", "CM", "Top_Xtr", "Bot_Xtr"]}
    for r in rows:
        if len(r) < 7:
            continue
        if "Top_Itr" in header or len(r) == len(header):  # standard layout
            top, bot = r[header.index("Top_Xtr")], r[header.index("Bot_Xtr")]
        else:                                             # Cpmin, XCpmin inserted after CM
            top, bot = r[7], r[8]
        for k, v in zip(["alpha", "CL", "CD", "CDp", "CM"], r[:5]):
            out[k].append(v)
        out["Top_Xtr"].append(top)
        out["Bot_Xtr"].append(bot)
    out = {k: np.array(v) for k, v in out.items()}
    _, first = np.unique(np.round(out["alpha"], 3), return_index=True)   # drop repeated angles
    return {k: v[np.sort(first)] for k, v in out.items()}


def read_dump(path):
    """XFOIL boundary-layer dump: s x y Ue/Vinf Dstar Theta Cf H ..."""
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            try:
                rows.append([float(p) for p in parts[:8]])
            except ValueError:
                continue
    a = np.array([r for r in rows if len(r) == 8])
    return {"x": a[:, 1], "Cp": 1.0 - a[:, 3] ** 2, "cf": a[:, 6]}   # Mach 0


def run_xfoil(coords, Re, max_iter, timeout, command, keep_dir=None, verbose=False, targets=None):
    """Run one alpha sweep. Returns (polar dict, {alpha: dump dict}, timed_out).
    targets: the label angles actually needed (default: all of ALPHA); each branch stops at the
    furthest one, and a branch with no target is skipped."""
    import subprocess
    import tempfile

    # Small steps let each point start from the previous solution, which converges far
    # better than 1 deg jumps. The negative branch restarts at +1 deg (a cold start at
    # 0 deg often fails) and walks down. Only angles in ALPHA are stored as labels.
    step = SUB_STEP
    targets = ALPHA if targets is None else np.asarray(targets)
    up, down = targets[targets > 0], targets[targets <= 0]
    alphas_up = list(np.arange(step, up.max() + 1e-9, step)) if len(up) else []
    alphas_down = list(np.arange(1.0, down.min() - 1e-9, -step)) if len(down) else []
    with tempfile.TemporaryDirectory() as tmp:
        work = keep_dir or tmp
        os.makedirs(work, exist_ok=True)
        for name in os.listdir(work):                 # XFOIL appends to an existing polar file
            if name == "polar.txt" or name.startswith("dump_"):
                os.remove(os.path.join(work, name))
        with open(os.path.join(work, "airfoil.dat"), "w") as f:
            f.write("airfoil\n")
            for x, y in coords:
                f.write(f"{x:.8f} {y:.8f}\n")
        proc = subprocess.Popen(command, cwd=work, stdin=subprocess.PIPE,
                                stdout=None if verbose else subprocess.DEVNULL,
                                stderr=None if verbose else subprocess.DEVNULL, text=True)
        timed_out = False
        try:
            proc.communicate(_keystrokes(alphas_up, alphas_down, Re, max_iter), timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            timed_out = True
        polar_path = os.path.join(work, "polar.txt")
        if not os.path.exists(polar_path):
            raise RuntimeError("XFOIL wrote no polar file")
        with open(polar_path) as f:
            polar = parse_polar(f.read())
        dumps = {}
        for a in polar["alpha"]:
            p = os.path.join(work, f"dump_{a:+08.3f}.txt")
            if os.path.exists(p):
                try:
                    dumps[round(float(a), 3)] = read_dump(p)
                except Exception:
                    pass
    return polar, dumps, timed_out


def surface_distribution(bl, key):
    """Split XFOIL's dump (TE -> upper -> LE -> lower -> TE -> wake) into the two
    surfaces and interpolate `key` (Cp or cf) at X_STATIONS."""
    x = np.asarray(bl["x"])
    v = np.asarray(bl[key])
    i_le = int(np.argmin(x[: len(x) // 2 + len(x) // 4]))      # leading edge node
    up_x, up_v = x[: i_le + 1][::-1], v[: i_le + 1][::-1]      # LE -> TE
    lo_x, lo_v = x[i_le:], v[i_le:]
    x_te = max(x[0], 1.0)
    on_body = lo_x <= x_te + 1e-4                              # the wake lies behind the TE
    stop = np.argmin(on_body) if not on_body.all() else len(lo_x)
    lo_x, lo_v = lo_x[:stop], lo_v[:stop]
    return np.interp(X_STATIONS, up_x, up_v), np.interp(X_STATIONS, lo_x, lo_v)


def run_one(task):
    """One XFOIL alpha sweep for one airfoil at one Reynolds number."""
    idx, r, coords, Re, targets = task
    n_a = len(ALPHA)
    res = {k: np.full(n_a, np.nan) for k in ["CL", "CD", "CM", "xtr_top", "xtr_bot"]}
    for k in ["Cp_upper", "Cp_lower", "Cf_upper", "Cf_lower"]:
        res[k] = np.full((n_a, N_STATIONS), np.nan)
    res["timed_out"] = False
    try:
        polar, dumps, res["timed_out"] = run_xfoil(coords, Re, MAX_ITER, TIMEOUT, XFOIL_COMMAND,
                                                   targets=targets)
    except Exception as err:                  # whole sweep failed: everything stays NaN
        res["error"] = f"{type(err).__name__}: {err}"[:400]
        return idx, r, res

    for j, a in enumerate(polar["alpha"]):
        k = int(np.argmin(np.abs(ALPHA - a)))
        if abs(ALPHA[k] - a) > 1e-3:
            continue
        res["CL"][k], res["CD"][k], res["CM"][k] = polar["CL"][j], polar["CD"][j], polar["CM"][j]
        res["xtr_top"][k], res["xtr_bot"][k] = polar["Top_Xtr"][j], polar["Bot_Xtr"][j]
        bl = dumps.get(round(float(a), 3))
        if bl is not None:
            try:
                res["Cp_upper"][k], res["Cp_lower"][k] = surface_distribution(bl, "Cp")
                res["Cf_upper"][k], res["Cf_lower"][k] = surface_distribution(bl, "cf")
            except Exception:
                pass
    return idx, r, res


def summary_labels(cl_all, cd_all, cm_all):
    """Same summary labels as make_labels.py: CLmax, best L/D, values at CL_DESIGN."""
    names = ["CLmax", "LDmax", "alpha_LDmax", "alpha_design", "CD_design", "CM_design", "LD_design"]
    s = {k: np.full(cl_all.shape[:2], np.nan) for k in names}
    for i in range(cl_all.shape[0]):
        for r in range(cl_all.shape[1]):
            ok = np.isfinite(cl_all[i, r]) & np.isfinite(cd_all[i, r])
            if ok.sum() < 3:
                continue
            a, cl, cd, cm = ALPHA[ok], cl_all[i, r][ok], cd_all[i, r][ok], cm_all[i, r][ok]
            ld = cl / cd
            s["CLmax"][i, r] = cl.max()
            s["LDmax"][i, r] = ld.max()
            s["alpha_LDmax"][i, r] = a[np.argmax(ld)]
            top = int(np.argmax(cl))                       # rising part of the lift curve
            c_up, a_up = cl[: top + 1], a[: top + 1]
            if len(c_up) >= 2 and c_up.min() <= CL_DESIGN <= c_up.max():
                order = np.argsort(c_up)
                a_d = np.interp(CL_DESIGN, c_up[order], a_up[order])
                s["alpha_design"][i, r] = a_d
                s["CD_design"][i, r] = np.interp(a_d, a, cd)
                s["CM_design"][i, r] = np.interp(a_d, a, cm)
                s["LD_design"][i, r] = CL_DESIGN / s["CD_design"][i, r]
    return s


def save_checkpoint(path, **arrays):
    """Write to a temp file and swap it in, so an interruption never leaves a corrupt checkpoint."""
    tmp = path.replace(".npz", ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    for attempt in range(10):             # a progress reader may hold the file open for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(1)
    os.replace(tmp, path)


def init_worker(cmd, timeout, max_iter, sub_step, n_panels):
    global XFOIL_COMMAND, TIMEOUT, MAX_ITER, SUB_STEP, N_PANELS
    XFOIL_COMMAND, TIMEOUT, MAX_ITER, SUB_STEP, N_PANELS = cmd, timeout, max_iter, sub_step, n_panels


def debug_one(data_file, cmd):
    """Run one easy case with XFOIL's output visible, to see whether it hangs."""
    data = np.load(data_file)
    names = list(data["names"])
    i = names.index("e387") if "e387" in names else 0
    folder = os.path.abspath("xfoil_debug")
    os.makedirs(folder, exist_ok=True)
    print(f"debug: {names[i]}, Re = 1e6, files kept in {folder}")
    t0 = time.time()
    try:
        polar, dumps, timed_out = run_xfoil(data["coords"][i], 1e6, MAX_ITER, 120, cmd,
                                            keep_dir=folder, verbose=True)
    except Exception:
        import traceback
        traceback.print_exc()
        print(f"\ndebug: failed; XFOIL's input and output files are in {folder}")
        return
    print(f"\ndebug: {time.time() - t0:.1f} s, timed out: {timed_out}")
    print("converged angles:", polar["alpha"])
    print("CL:", np.round(polar["CL"], 3))
    print("CD:", np.round(polar["CD"], 5))
    print("Top_Xtr:", np.round(polar["Top_Xtr"], 3), " Bot_Xtr:", np.round(polar["Bot_Xtr"], 3))
    print(f"Cp/Cf distributions read for {len(dumps)} angles")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/airfoil_dataset.npz")
    p.add_argument("--out", default="data/xfoil_labels.npz")
    p.add_argument("--xfoil", default="xfoil", help="path to the XFOIL executable")
    p.add_argument("--re", type=float, nargs="*", default=RE_LIST)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--limit", type=int, default=None, help="only the first N airfoils")
    p.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds per sweep")
    p.add_argument("--max-iter", type=int, default=MAX_ITER, help="XFOIL iterations per angle")
    p.add_argument("--sub-step", type=float, default=SUB_STEP, help="internal sweep step [deg]")
    p.add_argument("--panels", type=int, default=N_PANELS, help="XFOIL panel nodes")
    p.add_argument("--retry", action="store_true",
                   help="rerun only the sweeps of --out that have non-converged angles, and fill those")
    p.add_argument("--debug", action="store_true", help="run one case with XFOIL output shown")
    args = p.parse_args()

    if args.debug:
        debug_one(args.data, args.xfoil)
        return

    data = np.load(args.data)
    coords, names = data["coords"], data["names"]
    if args.limit:
        coords, names = coords[: args.limit], names[: args.limit]
    re_list = np.array(args.re)
    N, R, A = len(coords), len(re_list), len(ALPHA)

    keys2 = ["CL", "CD", "CM", "xtr_top", "xtr_bot"]
    keys3 = ["Cp_upper", "Cp_lower", "Cf_upper", "Cf_lower"]
    store = {k: np.full((N, R, A), np.nan) for k in keys2}
    store.update({k: np.full((N, R, A, N_STATIONS), np.nan) for k in keys3})
    done = np.zeros((N, R), dtype=bool)

    partial = "xfoil_partial.npz"
    if args.retry:                                      # start from the first pass: complete sweeps are done
        first = np.load(args.out)
        assert first["CL"].shape == store["CL"].shape and np.allclose(first["Re"], re_list), \
            f"{args.out} does not match --data / --re / --limit"
        for k in keys2 + keys3:
            store[k] = first[k].copy()
        done = np.isfinite(store["CL"]).all(-1)
        pass1 = args.out.replace(".npz", "_pass1.npz")
        if not os.path.exists(pass1):
            import shutil
            shutil.copyfile(args.out, pass1)
            print(f"first-pass labels kept as {pass1}")
        partial = "xfoil_retry_partial.npz"
    converged_before = np.isfinite(store["CL"]).mean()

    if os.path.exists(partial):                         # resume an interrupted run
        old = np.load(partial)
        if old["done"].shape == done.shape and np.allclose(old["Re"], re_list):
            done = old["done"]
            for k in keys2 + keys3:
                store[k] = old[k]
            print(f"resuming: {done.sum()} / {done.size} sweeps already done")

    def targets(i, r):                                  # first pass: every angle; retry: the missing ones
        return ALPHA[~np.isfinite(store["CL"][i, r])] if args.retry else None

    tasks = [(i, r, coords[i], re_list[r], targets(i, r))
             for i in range(N) for r in range(R) if not done[i, r]]
    print(f"{len(tasks)} XFOIL sweeps to run on {args.workers} workers")

    t0, n_timeouts, errors = time.time(), 0, {}
    init = (args.xfoil, args.timeout, args.max_iter, args.sub_step, args.panels)

    def _process_result(n, i, r, res):
        if args.retry:                                  # fill only the angles that were missing
            new = ~np.isfinite(store["CL"][i, r]) & np.isfinite(res["CL"])
            for k in keys2 + keys3:
                store[k][i, r][new] = res[k][new]
        else:
            for k in keys2 + keys3:
                store[k][i, r] = res[k]
        done[i, r] = True
        delta = int(bool(res.get("timed_out", False)))
        if "error" in res:
            first_time = res["error"] not in errors
            errors[res["error"]] = errors.get(res["error"], 0) + 1
            if first_time:
                print(f"\nXFOIL error (airfoil {names[i]}, Re {re_list[r]:.0e}):\n  {res['error']}\n",
                      flush=True)
        if n % 10 == 0 or n == len(tasks):
            save_checkpoint(partial, done=done, Re=re_list, **store)
            rate = (time.time() - t0) / n
            print(f"{n}/{len(tasks)} sweeps, {n_timeouts} timed out, "
                  f"~{rate * (len(tasks) - n) / 60:.0f} min left", flush=True)
        return delta

    if args.workers <= 1:
        init_worker(*init)
        for n, task in enumerate(tasks, 1):
            i, r, res = run_one(task)
            n_timeouts += _process_result(n, i, r, res)
    else:
        with mp.Pool(args.workers, initializer=init_worker, initargs=init) as pool:
            for n, (i, r, res) in enumerate(pool.imap_unordered(run_one, tasks), 1):
                n_timeouts += _process_result(n, i, r, res)

    out = {"names": names, "coords": coords, "Re": re_list, "alpha": ALPHA,
           "mach": MACH, "n_crit": N_CRIT, "CL_design": CL_DESIGN, "x_stations": X_STATIONS}
    out.update(store)
    out.update(summary_labels(store["CL"], store["CD"], store["CM"]))
    np.savez_compressed(args.out, **out)
    if args.retry and os.path.exists(partial):          # pass complete: a later --retry starts a new pass
        os.remove(partial)

    if errors:
        print(f"{sum(errors.values())} sweeps failed with an error; most common:")
        for msg, count in sorted(errors.items(), key=lambda kv: -kv[1])[:3]:
            print(f"  [{count}x] {msg}")
    converged = np.isfinite(store["CL"]).mean()
    print(f"saved {args.out}; {100 * converged:.1f}% of (airfoil, Re, alpha) points converged"
          f" (was {100 * converged_before:.1f}% before this run)")


if __name__ == "__main__":
    main()