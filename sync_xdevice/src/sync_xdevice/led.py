"""Find the blue LEDs of the e-lighter in a video and measure how much the picture lags the sound. No AI model.

    sync-xdevice-lag VIDEO TONE_START TONE_STOP [--search 0.35] [--out evidence.jpg]
    from sync_xdevice.led import find;  r = find(video, tone_start, tone_stop)

A tool of its own: lining up the rigs does not use it. It needs ffmpeg and `uv sync --extra led`. On sessions it had never seen
it found 2 of 9 presses (sun, weak battery and hidden lighters); it answers "not found" rather than guess.

TONE_START / TONE_STOP: when the lighter's tone starts and stops on the camera's OWN sound track (s, good to ~10 ms).
Lag = picture time - sound time. Negative: the picture shows it before the sound.

The rule: exactly ONE LED is lit during the press, several from the release on, and before it either none or several.
 1. every frame -> map of small spots of pure blue (red = green, much less than blue; cloth and mats have more green than red),
    plus the white core inside such a spot
 2. follow every strong spot through the frames; its 'amount of blue' in a small box is a curve over time
 3. a curve fits when it changes (down or up) at the start, is steady, and jumps UP at the stop, with the length of the tone
 4. compare the best spot with the best one elsewhere in the picture and with the same search at wrong times
"""
import sys, re, json, argparse, subprocess, tempfile, numpy as np
try:
    import cv2
except ImportError:
    cv2 = None           # reported by main()

SCORE_MIN = 3.0      # smallest accepted score (see fit)
RATIO_MIN = 1.3      # and this many times better than anything else
SHARP     = 20., 40.  # sharpness of the spot during the press: below the first it does not count, from the second on fully
TONE_ERR  = 0.010    # s, how well the tone's edges are known
BLUR      = 1.3      # pixels of the half-size GoPro picture
FLOOR     = 15.      # blueness that does not count (cloth, mats)
ZOOMS     = 2, 6     # the picture is made this many times smaller
NEAR      = 0.6      # how much the next frame's spot may be further away (larger = freer)
SIDE      = 0.20     # s, how much of the curve before the start and after the stop is looked at
WRONG     = 0.80     # s, shift used for the search at wrong times


# ---------------------------------------------------------------- reading frames
def probe(f):
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "format=start_time:stream=width,height", "-of", "json", f], capture_output=True, text=True, check=True).stdout)
    return p["streams"][0]["width"], p["streams"][0]["height"], float(p["format"].get("start_time") or 0)

def frames(f, t0, t1, vf, w, h):
    """Frames between t0 and t1 with their real times in the file (missing frames stay missing)."""
    start = probe(f)[2]                                       # ffmpeg's -ss counts from the first time stamp of the file
    log = tempfile.TemporaryFile("w+")
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "info", "-nostats", "-ss", f"{max(0, t0 - start - 1e-3):.4f}", "-copyts",
        "-i", f, "-an", "-vf", vf + ",showinfo", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE, stderr=log, bufsize=w * h * 3)
    times, n = [], 0
    try:
        while True:
            b = p.stdout.read(w * h * 3)
            if len(b) < w * h * 3: return
            if n >= len(times):
                log.seek(0); times = [float(x) for x in re.findall(r"pts_time:\s*([0-9.]+)", log.read())]
            if times[n] > t1: return
            yield times[n], np.frombuffer(b, np.uint8).reshape(h, w, 3)
            n += 1
    finally: p.kill(); p.wait(); log.close()


# ---------------------------------------------------------------- 1. map of small pure-blue spots
def spots(im, s):
    """im: half-size picture; s: picture width relative to a GoPro. Large blue areas are removed, small spots stay."""
    I = im.astype(np.float32); B, G, R = I[..., 0], I[..., 1], I[..., 2]
    k = int(15 * s) * 2 + 1
    e = np.clip(B - np.maximum(G, R) - np.abs(G - R), 0, 255)
    e = np.clip(e - cv2.medianBlur(e.astype(np.uint8), k) - 3, 0, None)
    core = np.clip(B - cv2.medianBlur(im[..., 0].copy(), k), 0, None)   # brighter than the surroundings...
    near = cv2.dilate(cv2.GaussianBlur(e, (0, 0), 1.0), np.ones((5, 5)))
    return e + np.minimum(core, 2 * near)                               # ...counts only next to pure blue

def load(f, t0, t1):
    """Per frame and per zoom: map of sharp points (to follow a spot) and amount of blue in a box around every pixel.
    Zoom 2 is for a lighter at the usual distance, zoom 6 for one held close to the camera (LEDs three times larger)."""
    W, H, _ = probe(f); s = W / 2704; box = int(12 * s) * 2 + 1
    t, maps, last, dropped = [], {z: ([], []) for z in ZOOMS}, None, 0
    for a, im in frames(f, t0, t1, f"scale={W // 2}:{H // 2}:flags=area", W // 2, H // 2):
        small = im[::3, ::3].astype(np.int16)
        if last is not None and np.abs(small - last).mean() < 0.02: dropped += 1; continue   # repeated frame: says nothing new
        last = small; t.append(a)
        for z, (S, M) in maps.items():
            d = spots(im if z == 2 else cv2.resize(im, (W // z, H // z), interpolation=cv2.INTER_AREA), s)
            S.append(np.clip(cv2.GaussianBlur(d, (0, 0), BLUR * s) - cv2.GaussianBlur(d, (0, 0), 6 * s), 0, None).astype(np.float16))
            M.append((cv2.boxFilter(np.clip(d - FLOOR, 0, None), -1, (box, box), normalize=False, borderType=cv2.BORDER_CONSTANT) / s**2).astype(np.float32))
    return np.array(t), maps, s, dropped


# ---------------------------------------------------------------- 2. follow spots
def follow(S, M, t, i0, xy, s):
    """Follow many spots at once from frame i0 in both directions. Returns positions (n, frames, 2) and curves (4, n, frames):
    amount of blue, sharpness of the spot, and the amount of blue at the same place one frame earlier and one frame later."""
    n, F = len(xy), len(t); h, w = S[0].shape; P = np.zeros((n, F, 2), np.int32); C = np.zeros((4, n, F), np.float32); m = np.arange(n)
    for step in (1, -1):
        c = xy.copy(); ref = S[i0][c[:, 1], c[:, 0]].astype(np.float32); seen = np.full(n, t[i0]); i = i0
        while 0 <= i < F:
            gap = abs(t[i] - t[i - step]) if i != i0 else 0; lost = np.abs(t[i] - seen) > gap + 1e-3
            r = int(np.clip(0.6 * w * gap, 14 * s, 90 * s))                              # fastest hand seen: 0.6 picture widths per s; the lit LED walks along the row
            g = np.arange(-r, r + 1); dx, dy = [v.ravel() for v in np.meshgrid(g, g)]; dist = np.hypot(dx, dy).astype(np.float32)
            x = np.clip(c[:, :1] + dx, 0, w - 1); y = np.clip(c[:, 1:] + dy, 0, h - 1); v = S[i][y, x].astype(np.float32)
            k = np.argmax(v / (1 + dist / (NEAR * r)), 1); v = v[m, k]
            close = dist[k] < np.minimum(4 * s + 0.05 * w * np.abs(t[i] - seen), 20 * s)
            ok = np.where(lost, close & (v > 0.6 * ref), np.where(close, v > 0.35 * ref, v > 0.6 * ref))   # dark: stay there, the LED must come back close by
            c = np.where(ok[:, None], np.c_[x[m, k], y[m, k]], c); ref = np.where(ok, 0.8 * ref + 0.2 * v, ref); seen = np.where(ok, t[i], seen)
            X, Y = c.T; P[:, i] = c; C[:, :, i] = M[i][Y, X], S[i][Y, X], M[max(i - 1, 0)][Y, X], M[min(i + 1, F - 1)][Y, X]; i += step
    return P, C

def candidates(S, M, t, s, every, top=150):
    """Strongest spots of a frame every `every` seconds, each followed through all frames; spots already followed are skipped."""
    P = np.zeros((0, len(t), 2), np.int32); C = np.zeros((4, 0, len(t)), np.float32); d = int(8 * s) * 2 + 1
    for a in np.arange(t[0] + SIDE, t[-1] - SIDE, every):
        i = int(np.argmin(np.abs(t - a))); f = S[i].astype(np.float32); y, x = np.nonzero((f == cv2.dilate(f, np.ones((d, d)))) & (f > 4))
        o = np.argsort(-f[y, x])[:top]; xy = np.c_[x[o], y[o]].astype(np.int32)
        if len(P) and len(xy): xy = xy[np.abs(xy[:, None] - P[None, :, i]).max(2).min(1) > 3 * s]
        if len(xy): p, c = follow(S, M, t, i, xy, s); P = np.concatenate([P, p]); C = np.concatenate([C, c], 1)
    return P, C


# ---------------------------------------------------------------- 3. does the curve fit the rule?
def fit(C, t, ts, te, search):
    """Best score per spot and its edge frames i (first of the press) and j (first after it).
    Curves in log2, so 1 = twice as much blue. Score = smaller of the two steps / scatter of the curve,
    reduced when the spot is not sharp during the press (an LED is a sharp bright point, a fold in blue cloth is not)."""
    L, _, B, A = np.log2(C + 150.); V = C[1]; n = len(L); best = np.full(n, -9.); I = np.zeros(n, int); J = np.zeros(n, int)
    dt = np.median(np.diff(t)); med = lambda k: np.median(L[:, k], 1); off = lambda k, m: np.mean(np.minimum(np.abs(L[:, k] - m[:, None]), 1.), 1)
    for i in np.flatnonzero((t > ts - search) & (t <= ts + search + dt)):
        pre = np.flatnonzero((t >= t[i] - SIDE) & (t < t[i] - 1e-4))
        for j in np.flatnonzero(np.abs(t - t[i] - (te - ts)) <= 1.5 * dt + TONE_ERR):                    # the press must be as long as the tone
            on = np.arange(i + 1, j); post = np.flatnonzero((t >= t[j] - 1e-4) & (t < t[j] + 0.6 * SIDE))   # frame i can be the all-LED flash
            if len(on) < 2 or len(pre) < 2 or len(post) < 2: continue
            on1, on2 = on[t[on] <= t[on[0]] + SIDE], on[t[on] >= t[on[-1]] - SIDE]                       # level near each edge: light and angle change slowly
            a, b, b2, c = med(pre), med(on1), med(on2), med(post)
            scatter = 0.12 + (off(pre, a) + off(on1, b) + off(on2, b2) + off(post, c)) / 4 + 0.2 * np.abs(b - b2)
            z = np.minimum(np.minimum(np.abs(a - b), c - b2), 2.) / scatter
            # the frames right at the edges must already be on their own side, else a neighbouring i or j is better
            up = np.where(a > b, 1, -1); mid, half = (a + b) / 2, (b2 + c) / 2
            z -= ((L[:, i - 1] - mid) * up < 0) * 1. + ((L[:, i] - mid) * up > 0) + (L[:, j] < half) + (L[:, j - 1] > half)
            # and the steps must be there at a fixed place, not only because the search moved to something else
            same = ((B[:, i] - mid) * up > 0) & (np.abs(L[:, i] - B[:, i]) > 0.35 * np.abs(a - b)) & (A[:, j - 1] > half) & (A[:, j - 1] - L[:, j - 1] > 0.35 * (c - b2))
            z = np.where(same, z, 0.4 * z) * np.clip((np.median(V[:, on], 1) - SHARP[0]) / (SHARP[1] - SHARP[0]), 0, 1)
            z = np.where(np.minimum(b, b2) > np.log2(150 + 250.), z, -9.)                                # one LED must be visible at all
            u = z > best; best[u] = z[u]; I[u] = i; J[u] = j
    return best, I, J


def point_of_light(video, t, path, on, zoom):
    """Full-size pixels at the spot in up to 5 frames of the press: brightest blue near the centre, and how much of the crop is blue (%).
    An LED has an overexposed core and fills little; cloth, reflections and sun spots in the water do not."""
    W, H, _ = probe(video); h = int(30 * W / 2704 * zoom / 2); v = []
    for q in on[np.linspace(0, len(on) - 1, min(5, len(on))).astype(int)]:
        _, im = next(frames(video, t[q], t[q] + 0.2, "null", W, H)); x, y = [int(np.clip(c, h, n - h)) for c, n in zip(path[q], (W, H))]
        c = im[y - h:y + h, x - h:x + h].astype(np.float32); B, G, R = c[..., 0], c[..., 1], c[..., 2]; e = B - np.maximum(G, R) - np.abs(G - R); m = h // 2
        v.append((B[m:-m, m:-m].max(), 100 * (e > e.max() / 2).mean()))
    return np.median(v, 0)


# ---------------------------------------------------------------- the finder
def find(video, tone_start, tone_stop, search=0.35, out=None):
    ts, te = tone_start, tone_stop; pad = WRONG + search + SIDE + 0.1
    t, maps, s, dropped = load(video, ts - pad, te + pad)
    r = dict(video=video, tone_start=ts, tone_stop=te, found=False, why="", frames=len(t), repeated_frames=dropped)
    if len(t) < 8: r["why"] = "too few frames"; return r
    dt = float(np.median(np.diff(t))); hits = []; wrong = 0.
    for z, (S, M) in maps.items():
        P, C = candidates(S, M, t, s, min(0.25, max(0.08, (te - ts) / 2)))
        if not len(P): continue
        hits.append((P * z, C[0], C[1]) + fit(C, t, ts, te, search) + (np.full(len(P), z),))
        wrong = max([wrong] + [float(fit(C, t, ts + d, te + d, search)[0].max()) for d in (-WRONG, WRONG)])   # the press assumed at a wrong time
    if not hits: r["why"] = "no blue spots"; return r
    best = max(hits, key=lambda h: h[3].max()); k = int(np.argmax(best[3])); path, Q, V, score, i, j, zoom = [x[k] for x in best]; i, j, score = int(i), int(j), float(score)
    if score <= 0: r["why"] = "nothing fits"; return r
    other = 0.                                                                                               # best spot elsewhere in the picture
    for P, _, _, z, _, _, _ in hits:
        far = np.abs(P[:, i:j + 1] - path[i:j + 1]).max(2).min(1) > 80 * s
        if far.any(): other = max(other, float(z[far].max()))
    ratio = score / max(other, wrong, 1.)
    L = np.log2(Q + 150.); lit = np.median(L[max(0, i - 4):i]) > np.median(L[i + 1:j])                       # several LEDs before the press?
    # The change happened between the last frame before it and the first frame showing it. When several LEDs were
    # already lit, the one-frame flash of all LEDs at the start looks like 'several', so the start can be one frame earlier.
    a = (t[max(0, i - 1 - int(lit))] - ts, t[i] - ts); b = (t[j - 1] - te, t[j] - te)
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    lag, err = ((lo + hi) / 2, (hi - lo) / 2) if lo <= hi else ((a[0] + a[1] + b[0] + b[1]) / 4, (lo - hi) / 2 + dt / 2)
    r.update(lag=float(lag), uncertainty=float(np.hypot(err, TONE_ERR)), start_lo=float(a[0]), start_hi=float(a[1]), stop_lo=float(b[0]), stop_hi=float(b[1]),
        first_led_frame=float(t[i]), first_several_frame=float(t[j]), led_phase=float(t[j] - t[i]), tone_length=te - ts, frame_step=dt,
        before="several" if lit else "none", x=int(path[i, 0]), y=int(path[i, 1]), score=score, score_elsewhere=other, score_wrong_time=wrong, ratio=ratio)
    on = np.arange(i + 1, j); S = maps[int(zoom)][0]; x, y = path[i] // zoom; d = int(25 * s)
    core, area = point_of_light(video, t, path, on, zoom); jump_up = float(np.median(L[(t >= t[j] - 1e-4) & (t < t[j] + 0.6 * SIDE)]) - np.median(L[on[t[on] >= t[j - 1] - SIDE]]))
    lit_nearby = float(S[i - 1][max(0, y - d):y + d + 1, max(0, x - d):x + d + 1].max()) / max(float(np.median(V[on])), 1.)
    jump = float(max(np.abs(path[q] - path[q - 1]).max() for q in (i + 1, i + 2, j)) / s)                     # in GoPro pixels
    r.update(jump_at_edges=jump, core=float(core), area_percent=float(area), step_at_stop=jump_up, lit_nearby_before=lit_nearby)
    if score < SCORE_MIN: r["why"] = f"score {score:.1f} below {SCORE_MIN}"
    elif ratio < RATIO_MIN: r["why"] = f"only {ratio:.2f} times better than elsewhere or at wrong times"
    elif lo - hi > 2 * TONE_ERR: r["why"] = f"start and stop give different lags ({np.mean(a):+.3f}, {np.mean(b):+.3f})"
    elif core < 240 or area > 15: r["why"] = f"not a point of light (blue {core:.0f}, area {area:.0f} %)"
    elif jump_up < 1: r["why"] = "too little more light after the stop"
    elif not lit and lit_nearby > 0.7: r["why"] = "another LED of the row was already lit just before the start"
    elif jump > 60: r["why"] = "the spot jumps to another place at the start or stop"
    else: r["found"] = True
    if out: evidence(r, out, t, path, Q, i, j)
    return r


# ---------------------------------------------------------------- evidence picture
def evidence(r, out, t, P, Q, i, j, half=45, n=5):
    """Whole picture with the place marked, the frames around both edges (real pixels, enlarged), and the curve."""
    W, H, _ = probe(r["video"]); half = int(half * W / 2704); rows = []
    for name, k in (("START", i), ("STOP", j)):
        idx = [q for q in range(k - n, k + n - 1) if 0 <= q < len(t)]; F = dict(frames(r["video"], t[idx[0]], t[idx[-1]] + 1e-3, "null", W, H)); row = []
        for q in idx:
            im = F[min(F, key=lambda v: abs(v - t[q]))]; x, y = [int(np.clip(c, half, m - half)) for c, m in zip(P[q], (W, H))]
            c = cv2.resize(im[y - half:y + half, x - half:x + half], (216, 216), interpolation=cv2.INTER_NEAREST)
            phase, col = ("before", (150, 150, 150)) if q < i else ("press", (0, 255, 255)) if q < j else ("after", (255, 160, 60))
            cv2.rectangle(c, (0, 0), (135, 19), (0, 0, 0), -1); cv2.putText(c, f"{t[q]:.3f} {phase}", (4, 14), 0, .45, col, 1, cv2.LINE_AA)
            row.append(cv2.copyMakeBorder(c, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=col))
            if q == i and name == "START": whole = im.copy(); cv2.circle(whole, (x, y), W // 40, (0, 255, 255), W // 400)
        while len(row) < 2 * n - 1: row.append(np.zeros_like(row[0]))
        rows.append(np.hstack(row))
    w = rows[0].shape[1]; hh = 330; whole = cv2.resize(whole, (int(W * hh / H), hh), interpolation=cv2.INTER_AREA)
    g = np.full((hh, w - whole.shape[1], 3), 255, np.uint8); X = lambda a: int(10 + (a - t[0]) / (t[-1] - t[0]) * (g.shape[1] - 20)); top = max(Q.max(), 1)
    Y = lambda v: int(hh - 25 - v / top * (hh - 80))
    cv2.rectangle(g, (X(r["tone_start"]), 50), (X(r["tone_stop"]), hh - 25), (200, 235, 200), -1)
    cv2.polylines(g, [np.array([(X(a), Y(v)) for a, v in zip(t, Q)], np.int32)], False, (200, 60, 0), 2, cv2.LINE_AA)
    for k in (i, j): cv2.line(g, (X(t[k]), 50), (X(t[k]), hh - 25), (0, 0, 220), 1)
    txt = [("FOUND" if r["found"] else "NOT FOUND: " + r["why"]) + f"   lag {r['lag']:+.3f} +- {r['uncertainty']:.3f} s   score {r['score']:.1f}, elsewhere {r['score_elsewhere']:.1f}, wrong time {r['score_wrong_time']:.1f}",
           "amount of blue at that place; green: tone on the camera's sound; red: LED edges"]
    for q, l in enumerate(txt): cv2.putText(g, l, (8, 18 + 20 * q), 0, .46, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(out, np.vstack([np.hstack([whole, g])] + rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(arguments=None):
    ap = argparse.ArgumentParser("sync-xdevice-lag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("tone_start", type=float); ap.add_argument("tone_stop", type=float)
    ap.add_argument("--search", type=float, default=0.35); ap.add_argument("--out")
    a = ap.parse_args(arguments)
    if cv2 is None: sys.exit("sync-xdevice-lag needs OpenCV: uv sync --extra led")
    r = find(a.video, a.tone_start, a.tone_stop, a.search, a.out)
    print(json.dumps(r, indent=1))
    return 0 if r["found"] else 1


if __name__ == "__main__":
    sys.exit(main())
