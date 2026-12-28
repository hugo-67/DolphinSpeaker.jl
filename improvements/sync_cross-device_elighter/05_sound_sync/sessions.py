"""Local sessions used for testing: rig -> list of recordings (each a list of files without a gap)."""
import glob, os, re
C=os.environ.get("CALF_DATA","/media/spin/anas2/data/calf")+"/"; U=C+"upload/"                # the data drive; only read, never written
g=lambda p:sorted(glob.glob(p)); esc=glob.escape
def zoom(d): return [g(esc(d)+"/[0-9]*_0*.WAV")]
def old(d):
    f=g(esc(d)+"/20*_log*.flac"); m=g(esc(d)+"/20*_log*.mat")
    if f: return [[x] for x in f]
    k={}; [k.setdefault(os.path.basename(x)[:17],[]).append(x) for x in m]; return [v for _,v in sorted(k.items())]
S={
"2026-12-16":dict(A=zoom(U+"TT-shape/7males/03. 16_12_2026/Acoustics/New_device/A"),B=zoom(U+"TT-shape/7males/03. 16_12_2026/Acoustics/New_device/B"),Old=old(U+"TT-shape/7males/03. 16_12_2026/Acoustics/Old_device")),
"2026-02-06":dict(A=zoom(U+"TT-shape/TDA_06022026/A"),B=zoom(U+"TT-shape/TDA_06022026/B"),Old=old(U+"TT-shape/TDA_06022026/Old")),
"2025-12-05":dict(A=zoom(U+"Two-way/Two-way_2males_05_12_2025/New_device/Recorder"),Old=old(U+"Two-way/Two-way_2males_05_12_2025/Old_device")),
"2025-11-26":dict(A=zoom(U+"Three-way/Three-way_3males_26_11_2025/Acoustics/New_device/Recorder"),Old=old(U+"Three-way/Three-way_3males_26_11_2025/Acoustics/Old_device")),
"2025-10-24":dict(A=zoom(U+"Double_4males_24_10_2025/New_acoustics_Double_4males_24_10_2025"),Old=old(U+"Double_4males_24_10_2025/Old_acoustics")),
"2025-10-06":dict(A=zoom(U+"Two-way/Two-way_2males_06_10_2025/New_device"),Old=old(U+"Two-way/Two-way_2males_06_10_2025/Old_device")),
"2025-09-30":dict(A=zoom(U+"Two-way/Two-way_2males_30_09_2025/New device/Recorder"),Old=old(U+"Two-way/Two-way_2males_30_09_2025/Old device")),
"2026-02-09":dict(A=zoom(C+"Clicktest/clicker_20260209/A"),B=zoom(C+"Clicktest/clicker_20260209/B")),
"2026-12-03a":dict(A=zoom(U+"clicker_20261203/Clicker_test/A_B_Off_Off/A"),B=zoom(U+"clicker_20261203/Clicker_test/A_B_Off_Off/B")),
"2026-12-03b":dict(A=zoom(U+"clicker_20261203/Clicker_test/A_B_Boost_On/A"),B=zoom(U+"clicker_20261203/Clicker_test/A_B_Boost_On/B")),
"2026-11-25":dict(A=zoom(U+"clicker_20261125/A/2.Off"),B=zoom(U+"clicker_20261125/B/2.Off")),
}
name_s=lambda f:(lambda m:int(m[1])*3600+int(m[2])*60+int(m[3]))(re.search(r"_(\d\d)\.(\d\d)\.(\d\d)_",os.path.basename(f)))
if __name__=="__main__":
    for k,v in S.items(): print(k,{r:[len(x) for x in l] for r,l in v.items()},f"{sum(os.path.getsize(f) for l in v.values() for x in l for f in x)/1e9:.1f} GB")
