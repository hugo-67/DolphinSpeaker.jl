# Dolphin Speaker Localization
<!--- 
[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://juliaci.github.io/PkgTemplates.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://juliaci.github.io/PkgTemplates.jl/dev)
[![CI](https://github.com/JuliaCI/PkgTemplates.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/JuliaCI/PkgTemplates.jl/actions/workflows/CI.yml?query=branch%3Amaster)
[![Codecov](https://codecov.io/gh/JuliaCI/PkgTemplates.jl/branch/master/graph/badge.svg?token=WsGRSymBmZ)](https://codecov.io/gh/JuliaCI/PkgTemplates.jl)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/invenia/BlueStyle)
[![ColPrac: Contributor Guide on Collaborative Practices for Community Packages](https://img.shields.io/badge/ColPrac-Contributor%20Guide-blueviolet)](https://github.com/SciML/ColPrac)

**PkgTemplates creates new Julia packages in an easy, repeatable, and customizable way.**
--->
## 1. Installation
### Install Julia runtime:  
https://julialang.org/downloads/  
https://julialang.org/downloads/platform

### Install this software with the Julia package manager [Pkg](https://pkgdocs.julialang.org/), just like any other registered Julia package:
1. start Julia software
1. Press "]" key
1.
```
add https://github.com/AbelHo/DolphinSpeaker.jl#temp_commit
```

3. to include transparency for signal strength display:
```
add https://github.com/norpadon/ImageDraw.jl#norpadon/opacity
```  

4. to go back to normal mode, press "backspace"

## 2. Update software
1. Press "]" key
2.
```
update
```
<div style="page-break-after: always;"></div>

## 3. Usage
### 3.1 Initialize
```
using DolphinSpeaker
```

### 4. Data Processing

#### 4.1 Convert .mat to .flac audio file
Format:
```
mat2flac(input_folderpath; outfilepath=output_folderpath)
```
Example:
```
mat2flac("/Users/abel/Documents/data/calf/Clicktest/20190913"; outfilepath="/Users/abel/Documents/data/calf/Clicktest/20190913/flac")
```

#### 4.2 Convert .bin to .flac audio file
Assumes Sampling Rate of _500kHz_ and _Float64/double_ precision data .bin binary file. 
Usage same as all the ```mat2flac``` examples, just change the command to ```bin2flac(...)``` & ```bin2flac_check(...)``` instead

#### 4.3 Change Audio File Metadata
Execute these commands to change the metadata parameter before running flac conversion
```
DolphinSpeaker.FILE_device_ID = "ophk_acoustic_D1.2.0"
```
```
DolphinSpeaker.FILE_location_ID = "MMBRC_pool2"
```
```
DolphinSpeaker.FILE_gain_setting = "0011"
```
<div style="page-break-after: always;"></div>

##### 4.3.1 Example Audio File with Metadata
![example_audio-metadata.jpg](img/example_audio-metadata.jpg)

<div style="page-break-after: always;"></div>

#### 4.4 Process and overlay one set of video and acoustic recording, provided to results directory/folder
format:
```
process_one_set(vidfname, aufname, res_dir)
```
Example:
```
process_one_set("/Users/abel/Documents/data/calf/Clicktest/20231129/20231129_15.20.54_log.mkv", "/Users/abel/Documents/data/calf/Clicktest/20231129/20231129_15.20.54_log.flac", "/Users/abel/Documents/data_res/calf/temp/test_laptop")
```

#### 4.5 Process entire folder automatically
##### All devices of a session, or of many sessions
Finds the recordings of the GoPro rigs (A, B) and the old device below a folder, and never writes to the data folder. See [docs/session_runner.md](docs/session_runner.md). How camera and recorder are synchronized, what each output file holds and how to build a viewer on them: [docs/sync_guide.md](docs/sync_guide.md). To put several rigs of a session on one clock, run `src/sync_rigs.jl` the same way, or the Python package [sync_xdevice/](sync_xdevice/README.md); both write [this format](docs/session_sync_format.md).
```
julia --project=. --threads=auto src/runners.jl "/path/to/session" "/path/to/results" --dry-run
julia --project=. --threads=auto src/runners.jl "/path/to/session" "/path/to/results"
```

##### Old Device
format:
```
process_folder(foldername; outfolder=res_dir)
```
Example:
```
process_folder("/Users/abel/Documents/data/calf/Clicktest/20231129"; outfolder="/Users/abel/Documents/data_res/calf/temp")
```
![process_folder](img/process_folder.jpg)
<div style="page-break-after: always;"></div>

##### New Device
Change setting for new device(D3):
```
set_device__ophk_acoustic_D3()
```
Clicker-calibrated D3 devices A/B (see [docs/clicker_calibration.md](docs/clicker_calibration.md)):
```
set_device__ophk_acoustic_D3_clicker_A()   # or set_device__ophk_acoustic_D3_clicker_B()
```

Process data:
```
run_contiguous_folders("/folder/path"; res_dir = "/result/folder/path")
```

Process data in batch:
```
folder_list = ["/parent/folder/path1", "/parent/folder/path2", "/parent/folder/path3"]
run_contiguous_folders(folder_list; res_dir = "/result/parent/folder/path")
```

###### Additional Functionalities:  
1. Detection marker settings, eg: red and 0.5 alpha transparency -> default_color="red@0.5"  
```
run_contiguous_folders("/folder/path"; res_dir = "/result/folder/path", default_color="red@0.5")
``` 

2. when not set, the color will depends on the sound frequency content, it can be set by specifying rgb_bands in frequency bands(Hz):  
```
rgb_bands=[[1000,30000], [30000,60000], [60000,96000]]
```

3. Add spectrogram visualization:
```
run_contiguous_folders("/path/to/data/folder"; res_dir="/path/to/results", flag_spectro=true)
```


### 5. Advance
#### 5.1 Display conversion error results clearly
```
mat2flac_check(input_folderpath; outfilepath=output_folderpath)
```

#### 5.2 Delete original input files(if conversion error is negligible)
```
mat2flac_check(input_folderpath; outfilepath=output_folderpath, remove_original=true)
```

#### 5.3 Convert to flac and output to the same filepath as input_folder
```
mat2flac_check(input_folderpath; outfilepath=:inplace)
```
1. Convert to flac and output to the same filepath as input_folder
2. Delete original input files(if conversion error is negligible)
```
mat2flac_check(input_folderpath; outfilepath=:inplace, remove_original=true)
```

#### 5.4 Changing Parameters
click threshold(eg: 4, default is 9):
```
DolphinSpeaker.impulsive_autothreshold_median_ratio = 4
```
frequency filter(eg: filtering to use only 5000Hz ~ 180,000Hz):
```
DolphinSpeaker.impulsive_band_pass = [5000, 180_000]
```

change settings for clicker detection:
```
DolphinSpeaker.set_device__hk_clicker()
```

change hydrophone location:  
eg: hydrophones at [-1;0;0], [0;-1;0], [1;0;0], where [x;y;z] is the x,y,z coordinates of each hydrophone
```
DolphinSpeaker.rx_vect = [[-1;0;0] [0;-1;0] [1;0;0]]
```

change camera field of view:  
eg: camera has a field of view of 80° in the x-axis and 40° in the y-axis
```
 DolphinSpeaker.fov_angle = [80; 40]
```

#### 5.5 Spectrogram visualization

This release adds an optional scrolling spectrogram visualization that can be generated and stacked under the annotated video output. It uses FFmpeg's `showspectrum` filter to produce a color spectrogram synchronized with the audio.

Requirements
- A working `ffmpeg`/`ffprobe` on PATH (the package uses them via FFMPEG.jl / system fallback).

Simple (one-line) usage
```
using DolphinSpeaker
run_contiguous_folders("/path/to/data/folder"; res_dir="/path/to/results", flag_spectro=true)
```
This will: 1) create the spectrogram video for the recorded audio, 2) create the overlaid video with detection boxes, and 3) combine them (main video above, spectrogram strip below) into the final muxed output saved in the results folder.

Detailed / full-feature usage

- Enable and configure spectrogram height (pixels):
```
run_contiguous_folders("/path/to/data"; res_dir="/path/to/results", flag_spectro=true, spectro_height=200)
```

- Create the spectrogram manually (useful for debugging or custom workflows):
```
using DolphinSpeaker
audlist = ["/path/to/rec1.flac", "/path/to/rec2.flac"]
spectro_out = "/path/to/results/session_spectro.mp4"
# delays should match the video->audio sync offset (seconds)
create_spectro_video(audlist, spectro_out; delays=0.0, vid_width=1920, vid_fps=30.0, spectro_height=200, channel=1)
```

- Combine an already-created overlaid video with an existing spectrogram video (manual combine):
```
# newvidname = overlaid video (video-only or with internal audio)
# audlist is the audio(s) used for muxing
combine_vidau("/path/to/overlaid_video.mkv", audlist; vidau_syncdiff=0.0, spectro_vidpath="/path/to/session_spectro.mp4")
```

Tips and verification
- If you want to quickly verify the stacked output, extract a frame with ffmpeg:
```bash
ffmpeg -ss 00:02:00 -i /path/to/final_combined_normalized-audio.mp4 -frames:v 1 verify_frame.png
```
- If spectrogram frames look stretched or have the wrong width/fps, pass matching `vid_width` and `vid_fps` to `create_spectro_video` so the spectrogram matches the main video width and frame rate.

If you want this documented as a short example script in the repository, tell me where you'd like it and I can add one under `examples/`.


