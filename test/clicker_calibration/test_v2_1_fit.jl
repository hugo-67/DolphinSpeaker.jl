# test-minutes: 8
# T20 generic fit entry fit_constrained_v2_1_session (fit_v2_1.jl) on synthetic session directories:
#   (1) a 4-channel tetrahedral (non-planar) array with a non-GoPro pinhole camera, no IORI: R and f are recovered;
#   (2) a 5-channel planar array with the same camera;
#   (3) the D3 preset reproduces fit_constrained_v2_session exactly on the same directory;
#   (4) refusals (2-channel and collinear rigs, unsupported lens prior, wrong setting/rig, out_dir reuse).
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/test_v2_1_fit.jl
using Test, Random, LinearAlgebra, Statistics, CSV, DataFrames, JSON
include(joinpath(@__DIR__,"v2_common.jl"))
if !isdefined(@__MODULE__,:ClickerCalibration)
    include(joinpath(V2_REPO_ROOT,"src","clicker_calibration","ClickerCalibration.jl"))
end
const C=ClickerCalibration
const TETRA_RIG=joinpath(V2_FIXTURES,"rig_tetra_testcam.json")
const PIN_PRIOR=joinpath(V2_FIXTURES,"intrinsics_pinhole_synthetic_1920x1080.json")
const SV_PRIOR=joinpath(V2_FIXTURES,"intrinsics_superview2d_synthetic.json")

function preregistrations(dir)
    paths=[joinpath(dir,"preregistration_v$(v).json") for v in 1:6]
    C.preregister_constrained_v2(paths[1];reason="synthetic test")
    for v in 2:6
        C.preregister_constrained_v2_amendment(paths[v];protocol_version=v,supersedes=paths[v-1],reason="synthetic test",
            amendments=["a"],disclosures=["d"],declared_before="y")
    end
    return paths
end

"""A sealed synthetic session for `rig` (Dict): clicks seen through `lens` at mounting `R`; exact far-field delays plus
noise (gcc 0.12, srp 0.3 samples); 6% acoustic outliers with a large closure. `iori=true` writes identity IORI."""
function build_session(dir,rig;lens,R,W,H,fs,c,n=320,rng=MersenneTwister(7),device="TC",iori=false,session_extra=Dict{String,Any}())
    mkpath(dir);am=C.rig_array(rig);N=length(am.ids);P=am.positions;ref=am.reference
    rows=[];ann=[];est=Dict("gcc"=>[],"srp"=>[]);io=[]
    k=0
    while k<n
        x=60+rand(rng)*(W-120);y=60+rand(rng)*(H-120)
        v,ok=C._cf_pixel_ray(lens,x,y);ok || continue
        u=R'*v
        (am.kind===:planar && dot(u,am.normal)<0.05) && continue
        k+=1;t=1.0+k*600/n;id="$device-syn-s$(k)";frame="$device-syn-f$(k)"
        d=[-(dot(P[i,:].-P[ref,:],u))/c*fs for i in 1:N]
        outlier=rand(rng)<0.06
        if outlier
            w=normalize(u.+0.5 .*randn(rng,3));am.kind===:planar && (w=normalize(w.+(1.0-dot(w,am.normal)).*am.normal))
            d=[-(dot(P[i,:].-P[ref,:],w))/c*fs for i in 1:N]
        end
        noise(s)=[i==ref ? 0.0 : s*randn(rng) for i in 1:N]
        gcc=d.+noise(0.12);srp=d.+noise(0.3)
        row=Dict{Symbol,Any}(:event_id=>id,:device=>device,:frame_id=>frame,:width=>W,:height=>H,:fs=>fs,:recording_time_s=>t,:sync_status=>"mapped",
            :gcc_closure_samples=>outlier ? 0.6+rand(rng) : 0.3rand(rng),:video_file=>"/syn/V0001.MP4",:frame_pts_s=>t,:snippet_sha256=>bytes2hex(rand(rng,UInt8,32)))
        for i in 1:N; row[Symbol("minmax2_d$i")]=i==ref ? 0.0 : round(gcc[i]); end
        push!(rows,(;row...))
        push!(ann,(frame_id=frame,x=x+4randn(rng),y=y+4randn(rng),visibility=rand(rng)<0.05 ? "absent" : "visible",medium="underwater",uncertainty_px=30.0))
        push!(est["gcc"],gcc);push!(est["srp"],srp)
        push!(io,(event_id=id,frame_id=frame,video_file="/syn/V0001.MP4",frame_pts_s=t,iori_w=1.0,iori_x=0.0,iori_y=0.0,iori_z=0.0,status="ok"))
    end
    events=DataFrame(rows);CSV.write(joinpath(dir,"events.csv"),events)
    C.p2_write_split(dir,events)
    CSV.write(joinpath(dir,"annotations.csv"),DataFrame(ann));CSV.write(joinpath(dir,"frames.csv"),DataFrame(frame_id=[a.frame_id for a in ann]))
    C.write_json(joinpath(dir,"annotations.complete.json"),Dict("frames_sha256"=>C.sha256_file(joinpath(dir,"frames.csv")),
        "annotations_sha256"=>C.sha256_file(joinpath(dir,"annotations.csv"))))
    split=C.read_json(joinpath(dir,"split.json"));lab=Dict{String,String}()
    foreach(i->lab[i]="train",split["train_event_ids"]);foreach(i->lab[i]="heldout",split["heldout_event_ids"])
    review=[]
    for method in ("gcc","srp"), (j,r) in enumerate(rows)
        e=Dict{Symbol,Any}(:event_id=>r.event_id,:frame_id=>r.frame_id,:method=>method,:fs=>fs,:split=>get(lab,r.event_id,"purged"),
            :estimator_valid=>true,:estimator_status=>"ok",:srp_score=>NaN,:snippet_sha256=>r.snippet_sha256,:sync_status=>"mapped")
        for i in 1:N; e[Symbol("d$i")]=est[method][j][i]; end
        push!(review,(;e...))
    end
    CSV.write(joinpath(dir,"estimator_review.csv"),DataFrame(review))
    iori && CSV.write(joinpath(dir,"event_iori.csv"),DataFrame(io))
    C.write_json(joinpath(dir,"session.json"),merge(Dict{String,Any}("device"=>device,"recording_date"=>"2026-02-01"),session_extra))
    return dir
end

testcam_identity()=Dict{String,Any}("rig_id"=>"testcam_tetra","container"=>Dict{String,Any}("make"=>"TestMaker","model"=>"TC-1","serial"=>"TC1-0001",
    "width"=>1920,"height"=>1080,"fps"=>30.0,"codec"=>"h264"))

v2_scratch() do work
    pre=preregistrations(work);prereg4,prereg5=pre[4],pre[5]
    W,H=1920,1080;fs=96000.0;c=1530.0
    base=C._cf_lens_prior_from_intrinsics(PIN_PRIOR;width=W,height=H)
    lens_true=C._cf_scaled_lens(base,1.05,nothing);R_true=C._pf_rotation([0.06,-0.04,0.03])
    rig=C.load_rig(TETRA_RIG)

    @testset "tetrahedral 4-channel array, non-GoPro pinhole camera" begin
        s=build_session(joinpath(work,"tetra"),rig;lens=lens_true,R=R_true,W=W,H=H,fs=fs,c=c,session_extra=testcam_identity())
        t=time();r=C.fit_constrained_v2_1_session(s;rig=TETRA_RIG,out_dir=joinpath(work,"fit_tetra"),preregistration=prereg4,lens_prior=PIN_PRIOR)
        dep=C._cf_fit_from_dict(r["deployment_fit"]);m=r["metrics"]
        println("tetra fit ",round(time()-t;digits=1)," s: ",r["selected"]," rotation error ",round(rad2deg(C._cf_rotation_distance(dep.R,R_true));digits=3),
            " deg, focal scale ",round(C._cf_lens_focal(dep.lens)/C._cf_lens_focal(base);digits=4)," held-out ",round(m["heldout_reused_training_only"]["median_deg"];digits=3),
            " baseline ",round(m["heldout_uncalibrated_baseline"]["median_deg"];digits=3))
        @test r["rig_id"]=="testcam_tetra" && r["setting_id"]=="p1080_30" && r["eis_convention"]=="none"
        @test rad2deg(C._cf_rotation_distance(dep.R,R_true))<0.5
        @test r["selected"][1:2]=="M1" && abs(C._cf_lens_focal(dep.lens)/C._cf_lens_focal(base)-1.05)<0.01
        @test m["heldout_reused_training_only"]["median_deg"]<1.5<m["heldout_uncalibrated_baseline"]["median_deg"]
        prof=C.load_calibration_2_1(joinpath(work,"fit_tetra","calibration_v2_1.json"))
        @test prof["schema_version"]==C.CLICKER_V2_1_SCHEMA && prof["device"]===nothing && prof["array"]["planar"]==false
        @test prof["camera_identity"]["source"]=="container" && C.camera_key_2_1(prof["camera_identity"])=="TC1-0001"
        @test prof["valid_from"]=="2026-02-01" && size(C._pf_matrix(prof["geometry_m"]))==(4,3)
        @test C.read_json(joinpath(work,"fit_tetra","selection.json"))["eis_selection"]["applicable"]==false
        # the written profile projects the synthetic delays near the annotations (runtime path)
        # (GCC review delays: minmax2 is rounded to whole samples, a few degrees on this 0.2 m array at 96 kHz)
        rv=CSV.read(joinpath(s,"estimator_review.csv"),DataFrame;stringtype=String);rv=rv[rv.method.=="gcc",:]
        an=CSV.read(joinpath(s,"annotations.csv"),DataFrame;stringtype=String)
        D=Matrix{Float64}(rv[:,["d$i" for i in 1:4]]);pr=C.project_tdoas_2_1(prof,D;fs=fs)
        err=[hypot(pr.x[i]-an.x[i],pr.y[i]-an.y[i]) for i in eachindex(pr.x) if pr.valid[i] && an.visibility[i]=="visible"]
        @test length(err)>250 && median(err)<40
        # transfer: its own profile on the same session
        r2=C.fit_constrained_v2_1_session(s;rig=TETRA_RIG,out_dir=joinpath(work,"fit_tetra2"),preregistration=prereg5,lens_prior=PIN_PRIOR,
            transfer_profiles=[joinpath(work,"fit_tetra","calibration_v2_1.json")],event_gate=:primary)
        @test r2["event_gate"]["rule"]=="closure_only_no_partner_rig" && r2["event_gate"]["n_pass"]<r2["event_gate"]["n_eligible"]
        @test r2["metrics"]["transfer"][1]["rotation_vs_this_session_deg"]<0.5
    end

    @testset "5-channel planar array" begin
        P=hcat(0.15 .* cosd.(0:72:288),0.15 .* sind.(0:72:288),zeros(5))
        rig5=deepcopy(C.read_json(TETRA_RIG));rig5["rig_id"]="testcam_penta";rig5["array"]["array_id"]="penta_0p15";rig5["array"]["reference"]="p5"
        rig5["array"]["sensors"]=[Dict("id"=>"p$i","position_m"=>P[i,:],"recorder_channel"=>i) for i in 1:5];rig5["array"]["recorder"]["n_channels"]=5
        rig5=C.validate_rig(rig5)
        s=build_session(joinpath(work,"penta"),rig5;lens=lens_true,R=R_true,W=W,H=H,fs=fs,c=c,session_extra=merge(testcam_identity(),Dict("rig_id"=>"testcam_penta")))
        r=C.fit_constrained_v2_1_session(s;rig=rig5,out_dir=joinpath(work,"fit_penta"),preregistration=prereg4,lens_prior=PIN_PRIOR,setting_id="p1080_30")
        dep=C._cf_fit_from_dict(r["deployment_fit"])
        println("penta fit: ",r["selected"]," rotation error ",round(rad2deg(C._cf_rotation_distance(dep.R,R_true));digits=3)," deg")
        @test rad2deg(C._cf_rotation_distance(dep.R,R_true))<0.5
        @test abs(C._cf_lens_focal(dep.lens)/C._cf_lens_focal(base)-1.05)<0.015
        prof=C.read_json(joinpath(work,"fit_penta","calibration_v2_1.json"))
        @test prof["array"]["planar"]==true && prof["reference_channel"]==5 && length(prof["relative_delay_offsets_s"])==5
    end

    @testset "D3 preset reproduces fit_constrained_v2_session" begin
        Wd,Hd=2704,1520;based=C._cf_lens_prior_from_intrinsics(SV_PRIOR;width=Wd,height=Hd)
        lt=C._cf_scaled_lens(based,1.04,nothing);Rt=C._pf_rotation([0.03,-0.02,0.04])
        rigA=C.load_rig(C.rig_preset_path("A"))
        s=build_session(joinpath(work,"d3"),rigA;lens=lt,R=Rt,W=Wd,H=Hd,fs=192000.0,c=1530.0,n=260,device="A",iori=true,
            session_extra=Dict{String,Any}("eis_mode"=>"HS EIS","zfov_deg"=>138.0339813232422,"CASN"=>"C3441325988007","lens_mode"=>"S",
                "recorder_files"=>[Dict("bext_date"=>"2026-11-25")],"chapters"=>[Dict("LINF"=>"LBO1010802400657")]))
        for (gate,pr) in ((:none,prereg4),(:primary,prereg5))
            old=C.fit_constrained_v2_session(s;device="A",out_dir=joinpath(work,"d3_old_$gate"),preregistration=pr,lens_prior=SV_PRIOR,event_gate=gate)
            new=C.fit_constrained_v2_1_session(s;rig=C.rig_preset_path("A"),out_dir=joinpath(work,"d3_new_$gate"),preregistration=pr,lens_prior=SV_PRIOR,event_gate=gate)
            @test old["selected"]==new["selected"] && old["eis_convention"]==new["eis_convention"]
            @test old["deployment_fit"]["rotation_array_to_camera"]==new["deployment_fit"]["rotation_array_to_camera"]
            @test old["deployment_fit"]["focal_px"]==new["deployment_fit"]["focal_px"]
            for key in ("heldout_reused_training_only","heldout_d3_baseline","deployment_in_sample","d3_baseline_in_sample")
                @test old["metrics"][key]["median_deg"]==new["metrics"][key]["median_deg"]
            end
            oc=C.read_json(joinpath(work,"d3_old_$gate","calibration_v2.json"));nc=C.read_json(joinpath(work,"d3_new_$gate","calibration_v2_1.json"))
            @test oc["rotation_array_to_camera"]==nc["rotation_array_to_camera"] && oc["camera"]==nc["camera"] && oc["lens"]["params"]==nc["lens"]["params"]
            @test nc["rig_id"]=="gopro_d3_A" && nc["device"]=="A" && nc["setting_id"]=="hs_eis" && nc["camera_identity"]["gpmf"]["CASN"]=="C3441325988007"
        end
    end

    @testset "refusals" begin
        raw=C.read_json(TETRA_RIG)
        two=deepcopy(raw);two["array"]["sensors"]=two["array"]["sensors"][1:2]
        e=try C.fit_constrained_v2_1_session(joinpath(work,"tetra");rig=two,out_dir=joinpath(work,"x1"),preregistration=prereg4,lens_prior=PIN_PRIOR) catch x x end
        @test e isa ArgumentError && occursin("At least 3",e.msg)
        line=deepcopy(raw);for (i,s) in enumerate(line["array"]["sensors"]); s["position_m"]=[0.05i,0.0,0.0]; end
        e=try C.fit_constrained_v2_1_session(joinpath(work,"tetra");rig=line,out_dir=joinpath(work,"x2"),preregistration=prereg4,lens_prior=PIN_PRIOR) catch x x end
        @test e isa ArgumentError && occursin("one line",e.msg)
        # (brown_conrady is fittable since T29; an unknown family is still refused)
        bc=joinpath(work,"bc_prior.json");j=C.read_json(PIN_PRIOR);j["model"]["family"]="orthographic";C.write_json(bc,j)
        e=try C.fit_constrained_v2_1_session(joinpath(work,"tetra");rig=TETRA_RIG,out_dir=joinpath(work,"x3"),preregistration=prereg4,lens_prior=bc) catch x x end
        @test e isa ErrorException && occursin("does not support the lens family",e.msg)
        @test_throws ErrorException C.fit_constrained_v2_1_session(joinpath(work,"tetra");rig=TETRA_RIG,out_dir=joinpath(work,"x4"),preregistration=prereg4,lens_prior=PIN_PRIOR,setting_id="p720_99")
        @test_throws Exception C.fit_constrained_v2_1_session(joinpath(work,"penta");rig=TETRA_RIG,out_dir=joinpath(work,"x5"),preregistration=prereg4,lens_prior=PIN_PRIOR)   # session for another rig
        @test_throws ErrorException C.fit_constrained_v2_1_session(joinpath(work,"tetra");rig=TETRA_RIG,out_dir=joinpath(work,"fit_tetra"),preregistration=prereg4,lens_prior=PIN_PRIOR) # out_dir used
        @test_throws Exception C.fit_constrained_v2_1_session(joinpath(work,"d3");rig=TETRA_RIG,out_dir=joinpath(work,"x6"),preregistration=prereg4,lens_prior=PIN_PRIOR)   # 3 delay columns, 4 sensors
    end
end
