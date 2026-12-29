# v2 profile loader, lens-aware projection, video identity checks and scoped activation.
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/test_v2_calibration.jl
using Test, Random, LinearAlgebra, Dates
include(joinpath(@__DIR__,"v2_common.jl"))
if !isdefined(@__MODULE__,:ClickerCalibration)
    include(joinpath(V2_REPO_ROOT,"src","clicker_calibration","ClickerCalibration.jl"))
end
const C=ClickerCalibration
module V2ActivationLegacy
using LinearAlgebra, Statistics, Dates
fname2dt_zoomf6(path)=nothing
include(joinpath(@__DIR__,"..","..","src","localization.jl"))
end
const L=V2ActivationLegacy
const FIX=V2_FIXTURES
fixA=joinpath(FIX,"clicker_v2_fixture_A.json"); fixB=joinpath(FIX,"clicker_v2_fixture_B.json")
const GLOBALS=(:c,:default_c,:default_getTDOA_func,:default_window,:imsize,:fov_angle,:FILE_device_ID,:impulsive_band_pass,:rx_vect,:ref_channel,:window_impulsive,:dist_impulsive)
snap(M)=Dict(n=>getglobal(M,n) for n in GLOBALS)
restored(M,s)=M.active_clicker_calibration()===nothing && all(getglobal(M,n)===v for (n,v) in s)
raw(path)=C.read_json(path)
function bad(mut;path=fixA)
    d=raw(path); mut(d); C.validate_calibration_2(d)
end

@testset "v2 calibration" begin
@testset "loader" begin
    A=C.load_calibration_2(fixA;device="A"); B=C.load_calibration_2(fixB;device=:B)
    @test A isa C.CalibrationV2 && A isa AbstractDict{String,Any}
    @test A["device"]=="A" && B["device"]=="B" && length(A)==length(raw(fixA)) && haskey(A,"lens") && get(A,"nope",7)==7
    @test sort(collect(keys(A)))==sort(collect(keys(raw(fixA)))) && !isempty(collect(values(A))) && length(collect(A))==length(A)
    @test_throws ErrorException C.load_calibration_2(fixA;device="B")
    @test_throws ErrorException bad(d->d["schema_version"]="clicker-physical-calibration/1.0")
    @test_throws ErrorException bad(d->d["method"]="gcc")
    @test_throws ErrorException bad(d->d["relative_delay_offsets_s"]=[1e-9,0.0,0.0])
    @test_throws ErrorException bad(d->d["rotation_array_to_camera"]=[[1.,0,0],[0,-1.,0],[0,0,1.]])
    @test_throws ErrorException bad(d->d["rotation_euler_xyz_rad"]=[0.3,0.0,0.0])
    @test_throws ErrorException bad(d->d["sound_speed_m_s"]=1700)
    @test_throws ErrorException bad(d->d["sound_speed_role"]="fit")
    @test_throws ErrorException bad(d->d["geometry_m"][1][1]+=1e-3)
    @test_throws ErrorException bad(d->d["lens"]["family"]="rectilinear")
    @test_throws ErrorException bad(d->(d["lens"]["family"]="fisheye"))                       # missing k1..k4
    @test_throws ErrorException bad(d->(d["lens"]["family"]="superview";d["lens"]["params"]=Dict("inner_family"=>"pinhole")))
    @test_throws ErrorException bad(d->d["valid_from"]="not-a-date")
    @test_throws ErrorException bad(d->(d["valid_from"]="2026-03-01";d["valid_until"]="2026-02-01"))
    @test_throws ErrorException bad(d->delete!(d,"camera_chain"))
    @test_throws ErrorException bad(d->d["model_ladder_choice"]="M9")
    @test_throws ErrorException bad(d->d["width"]=0)
    @test_throws ErrorException bad(d->d["camera"]["fx"]=-1.0)
    @test_throws ErrorException bad(d->d["estimator_spec"]=Dict("method"=>"gcc"))
    good=raw(fixA); good["lens"]=Dict("family"=>"fisheye","source"=>"x","params"=>Dict(k=>(k in("fx","fy") ? 900.0 : 0.0) for k in("fx","fy","cx","cy","k1","k2","k3","k4")))
    @test C.validate_calibration_2(good) isa C.CalibrationV2
    sv=raw(fixA); sv["lens"]=Dict("family"=>"superview","source"=>"x","params"=>Dict("inner_family"=>"pinhole","inner"=>Dict("fx"=>1.0,"fy"=>1.0,"cx"=>0.0,"cy"=>0.0),"sensor_width_px"=>2027,"remap_coeffs"=>[1.0,0.1]))
    @test C.validate_calibration_2(sv) isa C.CalibrationV2
end

@testset "projection: pinhole bit-equal, other families stub, unproject" begin
    rng=MersenneTwister(4)
    for k1k2 in ((0.0,0.0),(0.05,-0.01))
        d=raw(fixA); d["camera"]["k1"],d["camera"]["k2"]=k1k2
        d["rotation_euler_xyz_rad"]=[0.02,-0.03,0.01]; d["rotation_array_to_camera"]=[collect(r) for r in eachrow(C._pf_rotation([0.02,-0.03,0.01]))]
        v2=C.validate_calibration_2(d); plain=Dict{String,Any}(d)
        for _ in 1:2000
            u=randn(rng,3); u./=norm(u); i=rand(rng)<0.3
            @test isequal(C._pf_project_direction(v2,u),invoke(C._pf_project_direction,Tuple{Any,Any},plain,u))
        end
        @test isequal(C._pf_project_direction(v2,[NaN,0,1]),C._pf_project_direction(plain,[NaN,0,1]))
        @test isequal(C._pf_project_direction(v2,[0,0,-1.0]),C._pf_project_direction(plain,[0,0,-1.0]))
        ang=randn(rng,50,2).*0.3
        @test isequal(C.project_angles(v2,ang),C.project_angles(plain,ang))
    end
    cam=Dict("fx"=>1500.0,"fy"=>1480.0,"cx"=>1351.5,"cy"=>759.5,"k1"=>0.08,"k2"=>-0.02)
    for (xn,yn) in ((0.1,-0.2),(0.5,0.3),(-0.7,0.1))
        x,y=C._v2_lens_project(Val(:pinhole),cam,xn,yn)
        @test all(isapprox.(C._v2_lens_unproject(Val(:pinhole),cam,x,y),(xn,yn);atol=1e-12))
    end
    @test_throws ArgumentError C._v2_lens_project(Val(:nonexistent_family),Dict(),0.1,0.1)    # generic fallback
    @test_throws ArgumentError C._v2_lens_unproject(Val(:nonexistent_family),Dict(),1.0,1.0)
    if !hasmethod(C._v2_lens_project,Tuple{Val{:fisheye},Any,Any,Any})
        fe=raw(fixA); fe["lens"]=Dict("family"=>"fisheye","source"=>"x","params"=>Dict(k=>(k in("fx","fy") ? 900.0 : 0.0) for k in("fx","fy","cx","cy","k1","k2","k3","k4")))
        err=try C.project_angles(C.validate_calibration_2(fe),[0.0 0.0]); nothing catch e; e end
        @test err isa ArgumentError && occursin("lens family not implemented yet",err.msg)
    else
        @info "fisheye method already provided (T3); stub check skipped"
    end
end

@testset "video checks" begin
    A=C.load_calibration_2(fixA); B=C.load_calibration_2(fixB)
    @test A["zfov_deg"]==122.113 && B["zfov_deg"]==138.034 && A["camera_identity"]["CASN"]=="C3441325988007" && B["camera_identity"]["CASN"]=="C3441327549773" && A["lens_mode"]=="S"
    infoA(;V="S",Z=122.113,CASN="C3441325988007",E="HS Boost")=Dict{String,Any}("VFOV"=>V,"ZFOV"=>Z,"CASN"=>CASN,"udta_gpmf"=>Dict("EISA"=>[E]))
    @test_throws ErrorException C._v2_validate_video(A;width=3840,height=2160)
    r=C._v2_validate_video(A;width=2704,height=1520,lens_infos=[infoA(),infoA(Z=122.1135)])
    @test r.lens.lens_mode==["S"] && r.lens.casn==["C3441325988007"] && isempty(r.warnings) && r.lens.zfov_deg==[122.113,122.1135]
    @test_throws ErrorException C._v2_validate_video(A;width=2704,height=1520,lens_infos=[infoA(V="W")])
    @test_throws ErrorException C._v2_validate_video(A;width=2704,height=1520,lens_infos=[infoA(),infoA(Z=138.034)])   # B-2026-02 lens on A / any chapter
    @test_throws ErrorException C._v2_validate_video(B;width=2704,height=1520,lens_infos=[infoA(Z=122.113,CASN="C3441327549773")])  # B profile on 2026-11 clips (ZFOV 122.113)
    @test_throws ErrorException C._v2_validate_video(A;width=2704,height=1520,lens_infos=[infoA(CASN="C3441327549773")])         # serial mismatch
    @test_throws ErrorException C._v2_validate_video(A;width=2704,height=1520,lens_infos=[infoA(),infoA(E="HS EIS")])             # stabilization mode mismatch, second chapter
    @test A["eis_mode"]=="HS Boost" && B["eis_mode"]=="HS EIS" && r.lens.eis_mode==["HS Boost"] && r.lens.profile_eis_mode=="HS Boost"
    noeis=Dict{String,Any}("VFOV"=>"S","ZFOV"=>122.113,"CASN"=>"C3441325988007")
    @test_logs (:warn,r"unknown") C._v2_validate_video(A;width=2704,height=1520,lens_infos=[noeis])          # EISA unknown: warn
    @test C._v2_eisa(Dict("EISA"=>["HS EIS"]))=="HS EIS" && C._v2_eisa(nothing)===nothing
    @test_throws ErrorException bad(d->d["eis_mode"]=5)
    d=raw(fixA); delete!(d,"eis_mode"); @test C.validate_calibration_2(d) isa C.CalibrationV2     # optional
    @test C._v2_validate_video(B;width=2704,height=1520,lens_infos=[infoA(Z=138.034,CASN="C3441327549773",E="HS EIS")]).warnings==String[]
    @test_logs (:warn,r"lens identity .* unknown") C._v2_validate_video(A;width=2704,height=1520,lens_infos=[nothing])
    @test_logs (:warn,r"lens identity .* unknown") C._v2_validate_video(A;width=2704,height=1520)
    d=raw(fixA); d["valid_until"]="2026-06-01"; V=C.validate_calibration_2(d)
    @test_logs (:warn,r"outside the profile validity window") C._v2_validate_video(V;width=2704,height=1520,lens_infos=[infoA()],recording_date=Date(2026,11,13))
    @test C._v2_validate_video(V;width=2704,height=1520,lens_infos=[infoA()],recording_date=Date(2026,3,1)).in_validity_window===true
    @test C._v2_recording_date("/nonexistent/x.mp4";creation_time="2026-02-09T10:00:00.000000Z")==Date(2026,2,9)
    @test (C._v2_git_commit() isa Union{Nothing,String})
    @test only(C._v2_gpmf_lens_infos(["/nonexistent/x.mp4"])) isa Union{Nothing,Dict}
    @test_throws ErrorException bad(d->d["camera_identity"]=Dict("CASN"=>5))
    @test_throws ErrorException bad(d->d["zfov_deg"]=-1)
    @test_throws ErrorException bad(d->delete!(d,"camera_identity"))
end

@testset "scoped activation" begin
    L._ensure_clicker_module(); LC=L.ClickerCalibration   # the module the bridge lazily loads is its own copy
    geometry=LC.clicker_geometry(); fs=192000.0; rx=permutedims(geometry)
    before=snap(L)
    @test L.CLICKER_SITE_SOUND_SPEED_M_S==1530.0 && LC.CLICKER_SITE_SOUND_SPEED_M_S==1530.0
    @test L.default_v2_path("A")==normpath(joinpath(V2_REPO_ROOT,"src/clicker_calibration/calibrations/clicker_20260209_A_v2.json")) ||
          endswith(L.default_v2_path(:A),"clicker_20260209_A_v2.json")
    tdoas=[2.0 -1.5 0.0; 0.0 0.0 0.0; -3.0 4.0 0.0]
    for (device,path) in (("A",fixA),("B",fixB))
        L.with_clicker_calibration_2(device;calibration_path=path) do
            cal=L.active_clicker_calibration()
            @test cal isa LC.CalibrationV2 && cal["device"]==device && cal["sound_speed_m_s"]==1530.0
            @test L.c==1530.0 && L.default_c==1530.0 && L.ref_channel==3 && L.imsize==(1520,2704)
            @test L.FILE_device_ID=="ophk_acoustic_D3_$(device)2"
            @test L.impulsive_band_pass==[5000,Inf] && L.window_impulsive==(-50:50)          # dolphin preset
            @test L.default_getTDOA_func!==L._clicker_tdoas
            @test L.fov_angle[1]≈rad2deg(2atan(2704/(2*1500.0))) && L.fov_angle[2]≈rad2deg(2atan(1520/(2*1500.0)))
            ang=L.tdoa2dir(tdoas,rx,fs)
            direct=LC.project_tdoas(cal,tdoas;fs=fs)
            expected=hcat(getproperty.(direct,:x),getproperty.(direct,:y))
            @test L.angle2px(ang)≈expected atol=1e-9
            @test L._v2_active_status(device,1530.0).ok && !L._v2_active_status(device,1500.0).ok
        end
        @test restored(L,before)
    end
    # clicker preset
    L.with_clicker_calibration_2("A";calibration_path=fixA,detection=:clicker) do
        @test L.impulsive_band_pass==[1000,Inf] && L.window_impulsive==(-300:700)
    end
    @test restored(L,before)
    # c override takes effect (projection, tdoa2dir, globals) and does not leak
    L.with_clicker_calibration_2("A";calibration_path=fixA,c_m_s=1480.0) do
        cal=L.active_clicker_calibration()
        @test cal["sound_speed_m_s"]==1480.0 && cal["sound_speed_fit_m_s"]==1530.0 && L.c==1480.0 && L.default_c==1480.0
        ang=L.tdoa2dir(tdoas,rx,fs)
        base=LC.load_calibration_2(fixA); cmp=LC._v2_with_sound_speed(base,1480.0)
        expected=hcat(getproperty.(LC.project_tdoas(cmp,tdoas;fs=fs),:x),getproperty.(LC.project_tdoas(cmp,tdoas;fs=fs),:y))
        @test L.angle2px(ang)≈expected atol=1e-9
        at1530=hcat(getproperty.(LC.project_tdoas(base,tdoas;fs=fs),:x),getproperty.(LC.project_tdoas(base,tdoas;fs=fs),:y))
        @test !isapprox(L.angle2px(ang),at1530;atol=1.0)
    end
    @test restored(L,before)
    @test_throws ArgumentError L.with_clicker_calibration_2(()->nothing,"A";calibration_path=fixA,c_m_s=1300.0)
    @test_throws ArgumentError L.with_clicker_calibration_2(()->nothing,"C";calibration_path=fixA)
    @test_throws ArgumentError L.with_clicker_calibration_2(()->nothing,"A";calibration_path=fixA,detection=:x)
    @test_throws ErrorException L.with_clicker_calibration_2(()->nothing,"B";calibration_path=fixA)       # wrong device: nothing changes
    @test_throws Exception L.with_clicker_calibration_2(()->nothing,"A";calibration_path="/nonexistent.json")
    @test restored(L,before)
    @test L.with_clicker_calibration_2(()->42,:A;calibration_path=fixA)==42
    # exception safety and nesting
    @test_throws ErrorException L.with_clicker_calibration_2("A";calibration_path=fixA) do
        error("boom")
    end
    @test restored(L,before)
    L.with_clicker_calibration_2("A";calibration_path=fixA) do
        L.with_clicker_calibration_2("B";calibration_path=fixB,c_m_s=1500.0) do
            @test L.active_clicker_calibration()["device"]=="B" && L.c==1500.0
        end
        @test L.active_clicker_calibration()["device"]=="A" && L.c==1530.0
        L.set_device__ophk_acoustic_D3()   # an explicit set_device inside switches the calibration off, detectably
        @test L.active_clicker_calibration()===nothing && !L._v2_active_status("A",1530.0).ok
    end
    # custom estimator
    myest(data,peaks;kwargs...)=zeros(length(peaks),3)
    L.with_clicker_calibration_2("A";calibration_path=fixA,tdoa_estimator=myest) do
        @test L.default_getTDOA_func===myest
    end
    @test restored(L,before)
    # a v1 setter followed by the v2 block must not call the v1 estimator
    L.set_device__ophk_acoustic_D3_clicker_A()
    @test L.default_getTDOA_func===L._clicker_tdoas
    v1=L.active_clicker_calibration(); uncal=L.CLICKER_UNCALIBRATED_TDOA
    v1state=snap(L)
    L.with_clicker_calibration_2("B";calibration_path=fixB) do
        @test L.default_getTDOA_func!==L._clicker_tdoas && L.default_getTDOA_func===uncal
        @test L.active_clicker_calibration()["schema_version"]=="clicker-physical-calibration/2.0"
        @test L._v2_active_status("B",1530.0).ok
    end
    @test L.active_clicker_calibration()===v1 && all(getglobal(L,n)===v for (n,v) in v1state)   # v1 state fully restored
    @test L.default_getTDOA_func===L._clicker_tdoas
end
end
