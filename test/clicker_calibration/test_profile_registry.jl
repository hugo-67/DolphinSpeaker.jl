# Profile registry (T14): installed files and hashes, selection by (device, mode, date), errors, warnings, and the
# :auto paths of with_clicker_calibration_2 / run_contiguous_folders_calibrated with a stubbed lens-info function.
# No real video is read.
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/test_profile_registry.jl
using Test, Dates
if !isdefined(@__MODULE__,:ClickerCalibration)
    include(joinpath(@__DIR__,"../../src/clicker_calibration/ClickerCalibration.jl"))
end

# The legacy include chain (localization.jl -> config.jl -> preset_bridge_2.jl) with the media helpers stubbed.
module RegistryRunnerTest
using LinearAlgebra, Statistics, Dates
fname2dt_zoomf6(path)=nothing
include(joinpath(@__DIR__,"../../src/localization.jl"))

const CREATION=Ref{Union{String,Nothing}}(nothing)
const SEEN=Ref{Any}(nothing)
readdir_all(dir;kwargs...)=readdir(dir;join=true)
split_vid_au(folder;readdir_func=readdir)=([joinpath(folder,"GH010001.MP4"),joinpath(folder,"GH020001.MP4")],[joinpath(folder,"a.WAV")])
get_media_info(path)=Dict("streams"=>[Dict("codec_type"=>"video","width"=>2704,"height"=>1520)],
    "format"=>Dict("tags"=>CREATION[]===nothing ? Dict() : Dict("creation_time"=>CREATION[])))
function run_contiguous_folders_2(folder;res_dir,sync,flag_return,kwargs...)
    SEEN[]=active_clicker_calibration()
    return (res_dir2=joinpath(res_dir,basename(folder)),)
end
end

# T30e: the registry tests read a committed snapshot (fixtures/registry_snapshot, the registry as of 089feaa), not the
# live registry, so a real install into src/clicker_calibration/calibrations/ does not change what they expect. The
# live registry gets the light check below, which holds for any future install. default_registry_path_v2 is pointed
# at the snapshot for this file only (also in the bridge's own copy of the module) and restored at the end.
registry_snapshot_dir=joinpath(@__DIR__,"fixtures","registry_snapshot")
live_registry_v2=ClickerCalibration.default_registry_path_v2()

@testset "live registry is valid" begin
    C=ClickerCalibration
    E=C.registry_entries_v2_1(dirname(live_registry_v2))        # 1.0 and 2.1 registries (schemas checked on load)
    @test !isempty(E)
    for x in E
        @test isfile(x.path)
        @test isfile(x.path) && C.sha256_file(x.path)==x.lifted["sha256"]
        if !C.registry_entry_active_v2_1(x)                       # superseded: by an entry that exists
            @test any(y->y.lifted["file"]==x.lifted["superseded_by"],E)
        end
    end
    @test isempty(C.registry_overlaps_v2_1(E))                  # at most one active entry per selection key and date
    for e in C.load_registry_v2(live_registry_v2)                # 1.0 profiles load and agree with their entries
        p=C.load_calibration_2(joinpath(dirname(live_registry_v2),e["file"]);device=e["device"])
        @test p["eis_mode"]==e["eis_mode"] && p["zfov_deg"]==e["zfov_deg"] && p["camera_identity"]["CASN"]==e["CASN"]
    end
end

RegistryRunnerTest._ensure_clicker_module()
registry_modules=(ClickerCalibration,RegistryRunnerTest.ClickerCalibration)
registry_live_paths=[M.default_registry_path_v2() for M in registry_modules]
for M in registry_modules
    Core.eval(M,:(default_registry_path_v2()=$(joinpath(registry_snapshot_dir,"registry_v2.json"))))
end

@testset "profile registry" begin
C=ClickerCalibration
caldir=registry_snapshot_dir
registry=C.default_registry_path_v2()
@test registry==joinpath(registry_snapshot_dir,"registry_v2.json")
entries=C.load_registry_v2()
casn=Dict("A"=>"C3441325988007","B"=>"C3441327549773")
zfov=Dict("N/A"=>148.27685546875,"HS EIS"=>138.0339813232422,"HS Boost"=>122.11277770996094)
slug=Dict("N/A"=>"off","HS EIS"=>"hs_eis","HS Boost"=>"hs_boost")
REMOUNT="B remount date between 2026-02 and 2026-11 unknown (rotation differs by 3.1-3.6 deg)"
pick(device,mode,date;kw...)=C.select_profile_v2(device;eis_mode=mode,zfov_deg=zfov[mode],casn=casn[device],recording_date=date,kw...)
message(f)=try f(); "" catch err sprint(showerror,err) end

@testset "registry matches the installed files" begin
    files=sort(filter(f->endswith(f,"_v2.json") && f!="registry_v2.json",readdir(caldir)))
    @test sort([e["file"] for e in entries])==files && length(files)==8
    for e in entries
        path=joinpath(caldir,e["file"])
        @test C.sha256_file(path)==e["sha256"]
        p=C.load_calibration_2(path;device=e["device"])
        @test p["eis_mode"]==e["eis_mode"] && p["zfov_deg"]==e["zfov_deg"] && p["camera_identity"]["CASN"]==e["CASN"]==casn[e["device"]]
        @test p["valid_from"]==e["valid_from"] && p["valid_until"]==e["valid_until"]
        # the registry may downgrade a fitted profile (acceptance_v1, status_source set), never upgrade one
        expected=startswith(p["fit_status"],"provisional") ? "provisional" : "fitted"
        @test e["status"]==expected || (e["status"]=="provisional" && haskey(e,"status_source"))
        @test (e["status"]=="provisional") == (e["device"]=="B" || haskey(e,"status_source"))
        @test !isempty(e["note"])
        @test haskey(p,"image_circle")==(e["eis_mode"]=="N/A")
        if e["device"]=="B"
            @test startswith(p["mount_note"],REMOUNT)
            @test occursin("provisional: A lens shape until B checkerboard",p["mount_note"])==startswith(e["file"],"clicker_20261125")
        else
            @test !haskey(p,"mount_note")
        end
        if startswith(e["file"],"clicker_20261125")
            @test e["valid_from"]=="2026-11-25" && e["valid_until"]===nothing
            source=joinpath(@__DIR__,"../..",get(e,"source",""))
            if isfile(source)   # calibration_runs/ is git-ignored: checked where the run outputs exist
                @test C.sha256_file(source)==e["source_sha256"]
                a=C.read_json(source); b=C.read_json(path); delete!(b,"mount_note")
                @test a==b
            end
        else
            @test e["valid_until"]=="2026-11-24" && e["valid_from"]==(e["device"]=="A" ? "2025-09-01" : "2026-02-01")
        end
    end
    # one profile at most per (device, mode) on any date
    for a in entries, b in entries
        a["file"]<b["file"] && a["device"]==b["device"] && a["eis_mode"]==b["eis_mode"] || continue
        first_,second=sort([a,b];by=e->e["valid_from"])
        @test first_["valid_until"]!==nothing && Date(first_["valid_until"])<Date(second["valid_from"])
    end
end

@testset "selection per (device, mode)" begin
    for device in ("A","B"), mode in ("N/A","HS EIS","HS Boost")
        path,entry,warnings=pick(device,mode,Date(2027,3,1))
        @test basename(path)=="clicker_20261125_$(device)_$(slug[mode])_v2.json" && isfile(path)
        @test entry["device"]==device && entry["eis_mode"]==mode
        @test isempty(warnings)==(entry["status"]=="fitted")   # provisional entries always warn
    end
    @test basename(pick("A","HS Boost",Date(2026,2,9)).path)=="clicker_20260209_A_v2.json"
    @test basename(pick("B","HS EIS",Date(2026,2,9)).path)=="clicker_20260209_B_v2.json"
    # "Off" and "N/A" are the same mode; the ZFOV tolerance is 0.01 deg; casn is optional; ISO strings and DateTime work
    for name in ("Off","off","N/A","N")
        @test basename(C.select_profile_v2(:A;eis_mode=name,zfov_deg=148.277,recording_date="2026-11-26T10:00:00Z").path)=="clicker_20261125_A_off_v2.json"
    end
    @test basename(C.select_profile_v2("A";eis_mode="HS Boost",zfov_deg=122.113+0.009,recording_date=DateTime(2026,11,26,3)).path)=="clicker_20261125_A_hs_boost_v2.json"
end

@testset "date switch at 2026-11-25" begin
    for (device,mode) in (("A","HS Boost"),("B","HS EIS"))
        @test basename(pick(device,mode,Date(2026,11,24)).path)=="clicker_20260209_$(device)_v2.json"
        @test basename(pick(device,mode,Date(2026,11,25)).path)=="clicker_20261125_$(device)_$(slug[mode])_v2.json"
    end
end

@testset "errors: no match, ambiguous, bad input" begin
    for f in (()->pick("A","N/A",Date(2026,11,24)),                 # before the only Off era
              ()->pick("B","HS Boost",Date(2026,2,9)),
              ()->pick("A","HS Boost",Date(2025,8,31)),
              ()->C.select_profile_v2("A";eis_mode="HS Boost",zfov_deg=122.113+0.02,recording_date=Date(2026,12,1)),
              ()->C.select_profile_v2("A";eis_mode="HS Boost",zfov_deg=122.113,casn=casn["B"],recording_date=Date(2026,12,1)),
              ()->C.select_profile_v2("A";eis_mode="HyperSmooth",zfov_deg=122.113,recording_date=Date(2026,12,1)))
        @test_throws ErrorException f()
        m=message(f)
        @test occursin("No installed v2 profile matches",m) && occursin("calibration_path=",m)
        @test all(occursin(e["file"],m) for e in entries)
    end
    mktempdir() do dir
        e=only(e for e in entries if e["file"]=="clicker_20261125_A_off_v2.json")
        cp(joinpath(caldir,e["file"]),joinpath(dir,e["file"]))
        reg=joinpath(dir,"registry_v2.json")
        write_registry(list)=C.write_json(reg,Dict("schema_version"=>"clicker-profile-registry/1.0","profiles"=>list))
        write_registry([e,e])
        f=()->pick("A","N/A",Date(2026,12,1);registry_path=reg)
        @test_throws ErrorException f()
        @test occursin("2 installed v2 profiles match",message(f)) && occursin("ambiguous",message(f)) && occursin("calibration_path=",message(f))
        write_registry([e]); @test pick("A","N/A",Date(2026,12,1);registry_path=reg).path==joinpath(dir,e["file"])
        open(io->write(io,"\n"),joinpath(dir,e["file"]),"a")
        @test occursin("differs from the sha256",message(f))
        rm(joinpath(dir,e["file"])); @test occursin("missing file",message(f))
        write_registry([delete!(copy(e),"sha256")]); @test occursin("missing sha256",message(f))
    end
    @test_throws ArgumentError C.select_profile_v2("C";eis_mode="Off",zfov_deg=148.277,recording_date=Date(2026,12,1))
    @test_throws ArgumentError C.select_profile_v2("A";eis_mode=nothing,zfov_deg=148.277,recording_date=Date(2026,12,1))
    @test_throws ArgumentError C.select_profile_v2("A";eis_mode="Off",zfov_deg=nothing,recording_date=Date(2026,12,1))
    @test_throws ArgumentError C.select_profile_v2("A";eis_mode="Off",zfov_deg=148.277,recording_date=nothing)
    @test_throws ArgumentError C.select_profile_v2("A";eis_mode="Off",zfov_deg=148.277,recording_date="yesterday")
end

@testset "warnings" begin
    w=pick("B","HS Boost",Date(2027,3,1)).warnings
    @test length(w)==2 && occursin("is provisional",w[1]) && occursin("mount note: "*REMOUNT,w[2]) && occursin("until B checkerboard",w[2])
    w=pick("B","HS EIS",Date(2026,6,1)).warnings
    @test length(w)==2 && occursin(REMOUNT,w[2]) && !occursin("until B checkerboard",w[2])
    edge(w)=filter(x->occursin("days from the",x),w)
    @test isempty(pick("A","HS Boost",Date(2026,6,1)).warnings)
    @test occursin("30 days from the valid_from",only(edge(pick("A","HS Boost",Date(2026,12,25)).warnings)))
    @test isempty(edge(pick("A","HS Boost",Date(2026,12,26)).warnings))   # no edge warning (the provisional one remains)
    @test occursin("valid_until",only(edge(pick("A","HS Boost",Date(2026,10,25)).warnings)))   # 30 days before 11-24
    @test isempty(pick("A","HS Boost",Date(2026,10,24)).warnings)
    @test occursin("valid_from edge (2025-09-01)",only(edge(pick("A","HS Boost",Date(2025,9,1)).warnings)))
    @test length(pick("B","N/A",Date(2026,11,26)).warnings)==3
end

L=RegistryRunnerTest
L._ensure_clicker_module()
LC=L.ClickerCalibration
const_info=Ref{Any}(nothing)
# stands in for reading the GoPro settings, in the bridge's own copy of the module
Core.eval(LC,:(_v2_gpmf_lens_infos(videos::AbstractVector{<:AbstractString})=
    Union{Dict{String,Any},Nothing}[$const_info[] for _ in videos]))
info(;eis="HS Boost",z=zfov["HS Boost"],serial=casn["A"],eise=eis=="N/A" ? "N" : "Y")=
    Dict{String,Any}("VFOV"=>"S","ZFOV"=>z,"CASN"=>serial,"udta_gpmf"=>Dict("EISA"=>[eis],"EISE"=>[eise]))
rotation(path)=C.read_json(path)["rotation_array_to_camera"]

@testset "with_clicker_calibration_2 :auto" begin
    active()=L.active_clicker_calibration()
    got=L.with_clicker_calibration_2("A";calibration_path=:auto,eis_mode="Off",zfov_deg=148.277,recording_date=Date(2027,1,15)) do
        active()["rotation_array_to_camera"]
    end
    @test got==rotation(joinpath(caldir,"clicker_20261125_A_off_v2.json")) && active()===nothing
    @test_logs (:warn,r"is provisional") (:warn,r"mount note") match_mode=:any L.with_clicker_calibration_2(()->nothing,"B";
        calibration_path=:auto,eis_mode="HS EIS",zfov_deg=138.034,casn=casn["B"],recording_date="2026-02-09")
    @test_throws ErrorException L.with_clicker_calibration_2(()->nothing,"A";calibration_path=:auto,eis_mode="Off",zfov_deg=148.277,recording_date=Date(2026,2,9))
    @test_throws ArgumentError L.with_clicker_calibration_2(()->nothing,"A";calibration_path=:auto)
    @test_throws ArgumentError L.with_clicker_calibration_2(()->nothing,"A";eis_mode="Off")          # only with :auto
    @test active()===nothing
    # the default stays default_v2_path
    @test L.with_clicker_calibration_2(()->active()["rotation_array_to_camera"],"A")==rotation(L.default_v2_path("A"))
end

@testset "runner :auto with stubbed lens info" begin
    mktempdir() do dir
        folder=mkpath(joinpath(dir,"rec")); res=joinpath(dir,"res")
        used=joinpath(res,"rec","calibration_used.json")
        run_it(device="A";kw...)=L.run_contiguous_folders_calibrated(folder,device;res_dir=res,kw...)
        const_info[]=info(); L.CREATION[]="2026-11-26T10:00:00.000000Z"
        run_it()
        r=C.read_json(used); s=r["profile_selection"]
        @test r["status"]=="completed" && basename(r["calibration_path"])=="clicker_20261125_A_hs_boost_v2.json"
        @test r["profile_sha256"]==s["entry"]["sha256"] && s["mode"]=="auto" && s["registry_sha256"]==C.sha256_file(registry)
        @test occursin("only installed profile",s["reason"]) && occursin("2026-11-26 (creation_time)",s["reason"])
        @test s["inputs"]["eis_mode"]=="HS Boost" && s["inputs"]["casn"]==casn["A"] && s["inputs"]["date_source"]=="creation_time"
        @test length(filter(x->occursin("days from the",x),s["warnings"]))==1 && r["warnings"]==s["warnings"] && r["in_validity_window"]===true   # 1 day from valid_from (+ provisional)
        @test L.SEEN[]["rotation_array_to_camera"]==rotation(r["calibration_path"]) && L.active_clicker_calibration()===nothing
        # same folder, earlier date: the Feb era
        L.CREATION[]="2026-02-09T10:00:00.000000Z"; run_it()
        @test basename(C.read_json(used)["calibration_path"])=="clicker_20260209_A_v2.json"
        # B, stabilisation Off: image circle profile active, provisional and mount warnings recorded
        const_info[]=info(eis="N/A",z=zfov["N/A"],serial=casn["B"]); L.CREATION[]="2027-02-01T10:00:00.000000Z"
        run_it("B")
        r=C.read_json(used)
        @test basename(r["calibration_path"])=="clicker_20261125_B_off_v2.json" && haskey(L.SEEN[],"image_circle")
        @test any(occursin("provisional",w) for w in r["warnings"]) && any(occursin("remount",w) for w in r["warnings"])
        # no creation_time: the file mtime is used and said so (the stub files must exist for mtime)
        foreach(f->touch(joinpath(folder,f)),("GH010001.MP4","GH020001.MP4"))
        const_info[]=info(); L.CREATION[]=nothing
        if today()>=Date(2025,9,1)
            run_it()
            r=C.read_json(used)
            @test r["profile_selection"]["inputs"]["date_source"]=="file_mtime" && any(occursin("file mtime",w) for w in r["warnings"])
        end
        # failures happen before anything is written
        rm(res;recursive=true)
        L.CREATION[]="2026-02-09T10:00:00.000000Z"; const_info[]=info(eis="N/A",z=zfov["N/A"])
        @test_throws ErrorException run_it()
        const_info[]=nothing
        @test_throws ErrorException run_it()
        const_info[]=delete!(info(),"ZFOV")
        @test_throws ErrorException run_it()
        @test !ispath(res) && L.active_clicker_calibration()===nothing
        # an explicit path behaves as before: no selection, the profile's own checks apply
        const_info[]=info(); L.CREATION[]="2026-11-26T10:00:00.000000Z"
        run_it(calibration_path=L.default_v2_path("A"))
        r=C.read_json(used)
        @test !haskey(r,"profile_selection") && basename(r["calibration_path"])=="clicker_20260209_A_v2.json"
        @test r["in_validity_window"]===false && any(occursin("outside the profile validity window",w) for w in r["warnings"])
        const_info[]=info(eis="HS EIS",z=zfov["HS EIS"])
        @test_throws ErrorException run_it(calibration_path=L.default_v2_path("A"))
    end
end
end

for (M,path) in zip(registry_modules,registry_live_paths)       # the live registry path again, for the other test files
    Core.eval(M,:(default_registry_path_v2()=$path))
end
@test ClickerCalibration.default_registry_path_v2()==live_registry_v2
