include("run_example.jl")
set_device__ophk_acoustic_D3()
include("run_multitdoa.jl")   # run_contiguous_folders_multitdoa: one webui CSV per TDOA method (Impulse1-6), see reviews/plans/multitdoa-webui-csvs_2026-10-22.md

#~ old
folder = "/media/spin/anas2/data/calf/upload/Two-way/Two-way_2males_06_10_2025/New_device"
res_dir = "/media/spin/anas2/data/calf/upload/results/tmp_20261007/Two-way_2males_06_10_2025_nooverlay2"
res = run_contiguous_folders(folder; res_dir = res_dir, flag_overlayvideo=false)

#~ new
folder = "/media/spin/anas2/data/calf/upload/Two-way/Two-way_2males_06_10_2025/New_device"
res_dir = "/media/spin/anas2/data/calf/upload/results/results_20261112/Two-way_2males_06_10_2025_multitdoa"
# all audio files of the folder (0001-0003) are processed as one contiguous set
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)

## TT-shape TDA 06022026
folder = "/media/spin/anas/data/calf/upload/TT-shape/TDA_06022026/B"
res_dir = "/media/spin/anas2/data/calf/upload/results/results_20261112/TT-shape_TDA_06022026/SpyB"
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)

folder = "/media/spin/anas/data/calf/upload/TT-shape/TDA_06022026/A"
res_dir = "/media/spin/anas2/data/calf/upload/results/results_20261112/TT-shape_TDA_06022026/SpyA"
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)

#~ new, run batch folders
# folder = "/media/spin/anas/data/calf/upload/Single_dolphin_target"
folder = "/media/spin/anas/data/calf/upload/Single_dolphin_target/13_11_2026_Tutti"
folders = readdir(folder; join=true) |> filter(isdir)

res = "/media/spin/anas/data/calf/upload/results/Single_dolphin_target"
for fol in folders
    @info "Processing folder: $fol"
    run_contiguous_folders_multitdoa(fol; res_dir = res)
end

### normal 
folder = "/media/spin/anas/data/calf/upload/Two-way/Two-way_2males_30_09_2025/New device"
res_dir = "/media/spin/anas/data/calf/upload/results/results_$(Dates.format(Dates.now(), "yyyymmdd_HHMMSS"))"
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)

## tw
folder = "/media/spin/anas/data/calf/upload/FOP/16_11_2026_1"
res_dir = "/media/spin/anas/data/calf/upload/results/FOP"
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)

folder = "/media/spin/anas/data/calf/upload/FOP/17_11_2026_1"
res_dir = "/media/spin/anas/data/calf/upload/results/FOP"
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)

folder = "/media/spin/anas/data/calf/upload/FOP/17_11_2026_2"
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)

## GoPro settings
folder = "/media/spin/anas/data/calf/upload/gopro_setting/Hypersmooth_Off"
res_dir = "/media/spin/anas/data/calf/upload/results/gopro_setting"
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)

folder = "/media/spin/anas/data/calf/upload/gopro_setting/Hypersmooth_On"
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)

folder = "/media/spin/anas/data/calf/upload/gopro_setting/Hypersmooth_Boost"
res = run_contiguous_folders_multitdoa(folder; res_dir = res_dir, closure_max = 1.0)
