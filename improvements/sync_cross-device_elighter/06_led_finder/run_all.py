"""Run the LED finder on every local press whose tone time on the camera's own sound is known. Writes results.csv and evidence/*.jpg.
Tone times come from the hydrophones: recorder time -> camera sound by matching the sound itself (GoPro) or the wired 3 kHz start tone (old device).
usage: run_all.py [NAME ...]"""
import sys, os, csv, glob
import led_finder as L
HERE = os.path.dirname(os.path.abspath(__file__)); U = "/media/spin/anas2/data/calf/upload/"; T = U + "TT-shape/TDA_06022026/"; D = U + "TT-shape/7males/03. 16_12_2026/Acoustics/"; N = U + "sync_cross-device/"; C = "/media/spin/anas2/data/calf/Clicktest/clicker_20260209/"
# name: camera, video, tone start, tone stop, what the case was used for ("tuned": settings were chosen on it, "partly": its first run was blind, rules were changed after it, "blind": never used)
CASES = {
 "2025-10-17_A":     ("A",   U + "Single_dolphin_target/17_10_2025_GGR/01.mp4", 33.906, 36.394, "partly"),
 "2025-10-24_A":     ("A",   U + "Double_4males_24_10_2025/New_acoustics_Double_4males_24_10_2025/01.mp4", 30.121, 30.908, "partly"),
 "2025-10-24_Old":   ("Old", U + "Double_4males_24_10_2025/Old_acoustics/20251024_10.39.02_log.mkv", 44.223, 45.011, "partly"),
 "2025-11-26_A":     ("A",   U + "Three-way/Three-way_3males_26_11_2025/Acoustics/New_device/GoPro/01.mp4", 46.613, 47.578, "partly"),
 "2025-11-26_Old":   ("Old", U + "Three-way/Three-way_3males_26_11_2025/Acoustics/Old_device/20251126_14.09.29_log.mkv", 35.985, 36.950, "partly"),
 "2025-12-05_A":     ("A",   U + "Two-way/Two-way_2males_05_12_2025/New_device/GoPro/1.mp4", 19.464, 20.426, "partly"),
 "2025-12-05_Old":   ("Old", U + "Two-way/Two-way_2males_05_12_2025/Old_device/20251205_10.11.45_log.mkv", 25.722, 26.684, "partly"),
 "2026-02-06_A":     ("A",   T + "A/GH011569.MP4", 14.882, 15.985, "tuned"),
 "2026-02-06_B":     ("B",   T + "B/GH010059.MP4", 14.791, 15.897, "tuned"),
 "2026-02-06_Old":   ("Old", T + "Old/20260206_10.49.47_log.mkv", 15.016, 16.119, "tuned"),
 "2026-02-09_A":     ("A",   C + "A/GH011574.MP4", 22.107, 22.709, "partly"),
 "2026-02-09_B":     ("B",   C + "B/GH010064.MP4", 22.211, 22.810, "partly"),
 "2026-03-05_A":     ("A",   N + "2026-03-05*/A/*20.4-*.mkv", 23.432, 24.402, "blind"),
 "2026-03-05_B":     ("B",   N + "2026-03-05*/B/*21-35*.mkv", 23.971, 24.940, "blind"),
 "2026-03-05_Old":   ("Old", N + "2026-03-05*/Old_device/*30.4-*.mkv", 33.065, 34.035, "blind"),
 "2026-08-12_A":     ("A",   N + "2026-08-12*/A/*57.4-*.mkv", 60.383, 62.158, "blind"),
 "2026-08-12_B":     ("B",   N + "2026-08-12*/B/*57.4-*.mkv", 60.381, 62.156, "blind"),
 "2026-08-12_Old":   ("Old", N + "2026-08-12*/Old_device/*78.5-*.mkv", 81.862, 83.637, "blind"),
 "2026-10-07_A":     ("A",   U + "Ball-Ball/5females_07102026/GH011982.MP4", 18.332, 19.736, "partly"),
 "2026-11-24_A":     ("A",   N + "2026-11-24*/A/*29.6-*.mkv", 32.643, 34.270, "blind"),
 "2026-11-24_B":     ("B",   N + "2026-11-24*/B/*29.6-*.mkv", 32.593, 34.220, "blind"),
 "2026-11-24_Old":   ("Old", N + "2026-11-24*/Old_device/*61.1-*.mkv", 64.102, 65.729, "blind"),
 "2026-12-16_A":     ("A",   D + "New_device/A/GH012161.MP4", 21.547, 23.012, "tuned"),
 "2026-12-16_B":     ("B",   D + "New_device/B/GH010222.MP4", 20.967, 22.433, "tuned"),
 "2026-12-16_Old":   ("Old", D + "Old_device/20261214_15.33.43_log.mkv", 60.251, 61.717, "tuned"),
 "2026-12-16_A_end1":   ("A",   D + "New_device/A/GH042161.MP4", 199.035, 199.235, "tuned"),
 "2026-12-16_B_end1":   ("B",   D + "New_device/B/GH040222.MP4", 198.464, 198.664, "tuned"),
 "2026-12-16_Old_end1": ("Old", D + "Old_device/20261214_16.03.47_log.mkv", 28.477, 28.677, "tuned"),
 "2026-12-16_A_end2":   ("A",   D + "New_device/A/GH042161.MP4", 204.705, 204.905, "partly"),
 "2026-12-16_B_end2":   ("B",   D + "New_device/B/GH040222.MP4", 204.134, 204.334, "partly"),
 "2026-12-16_Old_end2": ("Old", D + "Old_device/20261214_16.03.47_log.mkv", 34.147, 34.347, "partly"),
 "2026-12-23_A":     ("A",   N + "2026-12-23*/A/*23.6-*.mkv", 26.633, 29.025, "blind"),
 "2026-12-23_B":     ("B",   N + "2026-12-23*/B/*23.6-*.mkv", 26.593, 28.985, "blind"),
}
COLS = "name,camera,used_for,found,lag,uncertainty,start_lo,start_hi,stop_lo,stop_hi,tone_start,tone_stop,first_led_frame,first_several_frame,led_phase,tone_length,frame_step,before,x,y,score,score_elsewhere,score_wrong_time,core,area_percent,step_at_stop,jump_at_edges,repeated_frames,why,video".split(",")
if __name__ == "__main__":
    os.makedirs(HERE + "/evidence", exist_ok=True); rows = []
    for name in sys.argv[1:] or CASES:
        cam, video, a, b, use = CASES[name]; video = glob.glob(video)[0] if "*" in video else video
        r = L.find(video, a, b, out=f"{HERE}/evidence/{name}.jpg"); r.update(name=name, camera=cam, used_for=use)
        rows.append({c: f"{r[c]:.4f}" if isinstance(r.get(c), float) else r.get(c, "") for c in COLS})
        print(f"{name:20s} {use:7s} {'FOUND' if r['found'] else 'not found'}  lag {r.get('lag', float('nan')):+.3f} +- {r.get('uncertainty', float('nan')):.3f}  phase - tone {r.get('led_phase', 0) - (b - a):+.3f}  {r['why']}", flush=True)
    if len(sys.argv) == 1:
        with open(HERE + "/results.csv", "w", newline="") as f: w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
