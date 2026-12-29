# test-minutes: 3
# T29 (review group B, reviews/plans/calibrate-rig-generic-rigs-2026-12-01.md) on synthetic data:
#   M02 degenerate delays; the generic protocol / preregistration; the generic fit (I03 estimators + gate, I05 circle,
#   I06 camera identity, I08 sound speed, brown_conrady M1) on a tetrahedron and on an XZ-plane triangle with a front
#   hint; rig.json sync_tone / per_recording checks; the sync tone and per-recording sync on ffmpeg-made media.
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/test_t29_generic.jl
using Test, Random, LinearAlgebra, Statistics, CSV, DataFrames, JSON
include(joinpath(@__DIR__,"v2_common.jl"))
if !isdefined(@__MODULE__,:ClickerCalibration)
    include(joinpath(V2_REPO_ROOT,"src","clicker_calibration","ClickerCalibration.jl"))
end
const C=ClickerCalibration
const GENERIC_PREREG=joinpath(V2_REPO_ROOT,"calibration_records","preregistration","preregistration_generic_v3.json")   # the default (phase 2)
const GENERIC_PREREG_V2=joinpath(V2_REPO_ROOT,"calibration_records","preregistration","preregistration_generic_v2.json")
const GENERIC_PREREG_V1=joinpath(V2_REPO_ROOT,"calibration_records","preregistration","preregistration_generic_v1.json")
const V6_PREREG=joinpath(V2_REPO_ROOT,"calibration_records","preregistration","preregistration_v6.json")

"""A sealed session of `rig` WITHOUT srp rows (as generic preparation writes it): exact far-field delays at `c`, GCC noise
0.12 samples, 6% acoustic outliers with a large GCC closure; events carry gcc_d* and gcc_closure_samples."""
function t29_session(dir,rig;lens,R,W,H,fs,c,n=240,rng=MersenneTwister(11),device="GEN",session_extra=Dict{String,Any}())
    mkpath(dir);am=C.rig_array(rig);N=length(am.ids);P=am.positions;ref=am.reference
    rows=[];ann=[];gccs=[]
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
        gcc=d.+[i==ref ? 0.0 : 0.12randn(rng) for i in 1:N]
        row=Dict{Symbol,Any}(:event_id=>id,:device=>device,:frame_id=>frame,:width=>W,:height=>H,:fs=>fs,:recording_time_s=>t,:sync_status=>"mapped",
            :gcc_closure_samples=>outlier ? 0.6+rand(rng) : 0.3rand(rng),:video_file=>"/syn/V0001.MP4",:frame_pts_s=>t,:snippet_sha256=>bytes2hex(rand(rng,UInt8,32)))
        for i in 1:N; row[Symbol("minmax2_d$i")]=i==ref ? 0.0 : round(gcc[i]); row[Symbol("gcc_d$i")]=gcc[i]; end
        push!(rows,(;row...))
        push!(ann,(frame_id=frame,x=x+4randn(rng),y=y+4randn(rng),visibility=rand(rng)<0.05 ? "absent" : "visible",medium="underwater",uncertainty_px=30.0))
        push!(gccs,gcc)
    end
    events=DataFrame(rows);CSV.write(joinpath(dir,"events.csv"),events)
    C.p2_write_split(dir,events)
    CSV.write(joinpath(dir,"annotations.csv"),DataFrame(ann));CSV.write(joinpath(dir,"frames.csv"),DataFrame(frame_id=[a.frame_id for a in ann]))
    C.write_json(joinpath(dir,"annotations.complete.json"),Dict("frames_sha256"=>C.sha256_file(joinpath(dir,"frames.csv")),
        "annotations_sha256"=>C.sha256_file(joinpath(dir,"annotations.csv"))))
    split=C.read_json(joinpath(dir,"split.json"));lab=Dict{String,String}()
    foreach(i->lab[i]="train",split["train_event_ids"]);foreach(i->lab[i]="heldout",split["heldout_event_ids"])
    review=[]
    for method in ("minmax2","gcc"), (j,r) in enumerate(rows)
        e=Dict{Symbol,Any}(:event_id=>r.event_id,:frame_id=>r.frame_id,:method=>method,:fs=>fs,:split=>get(lab,r.event_id,"purged"),
            :estimator_valid=>true,:estimator_status=>"ok",:srp_score=>NaN,:snippet_sha256=>r.snippet_sha256,:sync_status=>"mapped")
        for i in 1:N; e[Symbol("d$i")]=method=="gcc" ? gccs[j][i] : r[Symbol("minmax2_d$i")]; end
        push!(review,(;e...))
    end
    CSV.write(joinpath(dir,"estimator_review.csv"),DataFrame(review))
    C.write_json(joinpath(dir,"session.json"),merge(Dict{String,Any}("device"=>device,"recording_date"=>"2026-02-01"),session_extra))
    return dir
end

# A generic camera without serial (make/model tags only), stabilisation label from the default
t29_ident()=Dict{String,Any}("source"=>"container","name"=>nothing,"gpmf"=>nothing,
    "container"=>Dict{String,Any}("make"=>"TestMaker","model"=>"TC-1","serial"=>nothing,"width"=>1920,"height"=>1080,"fps"=>30.0,"codec"=>"h264"))
t29_session_extra(rig_id)=Dict{String,Any}("rig_id"=>rig_id,"camera_identity"=>[t29_ident(),t29_ident()],"eis_mode"=>"Off",
    "stabilisation_source"=>["assumed off (no stabilisation metadata)"])

const BC_PARAMS=Dict{String,Any}("fx"=>1300.0,"fy"=>1290.0,"cx"=>950.0,"cy"=>545.0,"k1"=>-0.12,"k2"=>0.03,"k3"=>0.0,"p1"=>0.001,"p2"=>-0.0008)

function t29_ffmpeg(args...)
    run(pipeline(Cmd(["ffmpeg","-v","error","-nostdin","-y",args...]);stdout=devnull))
end

v2_scratch() do work
    @testset "M02: zero delays of a compact non-planar array are refused" begin
        P=0.015 .* [1 1 1;1 -1 -1;-1 1 -1;-1 -1 1]                     # 30 mm tetrahedron (aperture ~0.042 m)
        am=C.ArrayModel(P;reference_index=1)
        @test C._am_norm_tol(am,1530.0,1/48000)>=1                      # the tolerance alone would accept |v| = 0
        r=C.delays_to_direction(am,zeros(4);c=1530.0,fs=48000.0)
        @test r.status=="impossible_tdoa" && !r.valid && all(isnan,r.u)
        q=C.click_quality(am,zeros(4);c=1530.0,fs=48000.0); @test q.status=="impossible_tdoa"
    end

    @testset "generic protocol and its preregistration" begin
        pre=C.read_json(GENERIC_PREREG_V1)
        @test pre["protocol"]==C._cf_json_normal(C.constrained_v2_protocol_generic_v1())
        @test C._cf21_protocol_kind(pre["protocol"])===:generic && C._cf21_protocol_kind(C.read_json(V6_PREREG)["protocol"])===:d3
        g=pre["protocol"]["generic"]
        @test g["event_gate"]["closure_threshold_samples"]==0.5 && g["event_gate"]["residual_threshold_samples"]==1.0
        @test g["model_ladder"]["focal_scale_bounds"]==[0.8,1.25] && occursin("within 5%",g["lens_family_selection"]["rule"])
        @test_throws ErrorException C._cf21_protocol_kind(Dict("version"=>"x"))
        # generic-2 (phase 2 amendment): the file holds the constant; only the version, the amends note and the lens-family
        # rule differ from generic-1; brown_conrady fx != fy becomes a candidate for non-GoPro cameras, fx = fy first
        pre2=C.read_json(GENERIC_PREREG_V2)
        P2=C._cf_json_normal(C.constrained_v2_protocol_generic_v2()); P1=pre["protocol"]
        @test pre2["protocol"]==P2 && pre2["amends"]=="preregistration_generic_v1.json" && C._cf21_protocol_kind(P2)===:generic
        @test P2["version"]==C.GENERIC_PROTOCOL_VERSION_2 && P1["version"]==C.GENERIC_PROTOCOL_VERSION
        @test sort(collect(keys(P2)))==sort(collect(keys(P1))) && all(k->k=="version" || P2[k]==P1[k], setdiff(keys(P1),["generic"]))
        @test setdiff(keys(P2["generic"]),keys(P1["generic"]))==Set(["amends"]) &&
            all(k->k=="lens_family_selection" || P2["generic"][k]==P1["generic"][k], keys(P1["generic"]))
        L=P2["generic"]["lens_family_selection"]
        @test occursin("within 5%",L["rule"]) && occursin("brown_conrady (fx = fy) < brown_conrady (fx != fy",L["rule"]) &&
            occursin("GPMF",L["gopro_rule"]) && L["no_camera_rule"]==P1["generic"]["lens_family_selection"]["no_camera_rule"]
        @test_throws ErrorException C.preregister_generic_v2(GENERIC_PREREG_V1;declared_before="x",reason="y")   # a different file is refused
        @test C.preregister_generic_v2(GENERIC_PREREG_V2;declared_before="x",reason="y")==pre2                    # identical: unchanged
        # generic-3: the closure gate is a TIME (0.5 sample at 192 kHz); only event_gate and the version/amends differ from v2
        pre3=C.read_json(GENERIC_PREREG); P3=C._cf_json_normal(C.constrained_v2_protocol_generic_v3())
        @test pre3["protocol"]==P3 && pre3["amends"]=="preregistration_generic_v2.json" && C._cf21_protocol_kind(P3)===:generic
        @test P3["version"]==C.GENERIC_PROTOCOL_VERSION_3 && all(k->k=="version" || P3[k]==P2[k], setdiff(keys(P2),["generic"]))
        @test all(k->k in ("event_gate","amends") || P3["generic"][k]==P2["generic"][k], keys(P2["generic"]))
        E3=P3["generic"]["event_gate"]; E2=P2["generic"]["event_gate"]
        @test !haskey(E3,"closure_threshold_samples") && E3["closure_threshold_s"]==0.5/192000 && E3["residual_threshold_samples"]==1.0
        @test C._cf21_closure_threshold_samples(E3,192000)≈0.5 && C._cf21_closure_threshold_samples(E3,500000)≈500000*0.5/192000 &&
            C._cf21_closure_threshold_samples(E2,500000)==0.5                                                  # v2: samples at any rate
        @test occursin("closure_threshold_s",E3["rule"]) && !occursin("closure_threshold_samples",E3["rule"])
        @test_throws ErrorException C.preregister_generic_v3(GENERIC_PREREG_V2;declared_before="x",reason="y")
        @test C.preregister_generic_v3(GENERIC_PREREG;declared_before="x",reason="y")==pre3
    end

    @testset "rig.json: sync tone and per-recording mode" begin
        raw=C.read_json(joinpath(V2_FIXTURES,"rig_tetra_testcam.json"))
        r=deepcopy(raw);r["sync"]=Dict("method"=>"sync_tone","recorder_channel"=>4); r["array"]["recorder"]["n_channels"]=5
        e=try C.validate_rig(r) catch x x end; @test e isa ArgumentError && occursin("also a hydrophone",e.msg)   # channel 4 is t4
        r["sync"]["recorder_channel"]=5; r["sync"]["band_hz"]=[2900,3100]; r["sync"]["mode"]="per_recording"
        @test C.validate_rig(r)["sync"]["mode"]=="per_recording"
        r["sync"]["recorder_channel"]=6; @test_throws ArgumentError C.validate_rig(r)
        r["sync"]=Dict("method"=>"sync_tone"); @test_throws ArgumentError C.validate_rig(r)
        r["sync"]=Dict("method"=>"camera_audio","mode"=>"sometimes"); @test_throws ArgumentError C.validate_rig(r)
    end

    W,H=1920,1080;fs=96000.0
    bc_prior=joinpath(work,"intrinsics_bc.json")
    C.write_json(bc_prior,Dict("resolution"=>Dict("width"=>W,"height"=>H),"model"=>Dict("family"=>"brown_conrady","params"=>BC_PARAMS)))
    base=C._cf_lens_prior_from_intrinsics(bc_prior;width=W,height=H)
    lens_true=C._cf_scaled_lens(base,1.03,nothing);R_true=C._pf_rotation([0.05,-0.03,0.04])

    @testset "generic fit: tetrahedron, no serial, brown_conrady, rig sound speed, no SRP, generic gate" begin
        rig=C.read_json(joinpath(V2_FIXTURES,"rig_tetra_testcam.json"))
        rig["rig_id"]="gen_tetra";rig["camera"]["match"]=Dict("make"=>"TestMaker","model"=>"TC-1");rig["sound_speed_m_s"]=1450.0
        rig=C.validate_rig(rig)
        s=t29_session(joinpath(work,"tetra"),rig;lens=lens_true,R=R_true,W=W,H=H,fs=fs,c=1450.0,session_extra=t29_session_extra("gen_tetra"))
        r=C.fit_constrained_v2_1_session(s;rig=rig,out_dir=joinpath(work,"fit_tetra"),preregistration=GENERIC_PREREG,lens_prior=bc_prior,
            setting_id="p1080_30",event_gate=:primary)
        dep=C._cf_fit_from_dict(r["deployment_fit"]);sel=C.read_json(joinpath(work,"fit_tetra","selection.json"))
        err=rad2deg(C._cf_rotation_distance(dep.R,R_true))
        println("T29 generic tetra: ",r["selected"]," rotation error ",round(err;digits=3)," deg, focal ",round(dep.focal_scale;digits=4),
            ", gate ",r["event_gate"]["n_pass"],"/",r["event_gate"]["n_eligible"])
        @test endswith(r["selected"],"/gcc") && sel["inputs"]["estimators_available"]==["gcc"]
        @test all(k->endswith(k,"/gcc"),keys(sel["candidates"])) && sel["inputs"]["protocol_kind"]=="generic"
        @test r["event_gate"]["protocol"]==C.GENERIC_PROTOCOL_VERSION_3 &&
            r["event_gate"]["closure_threshold_s"]==0.5/192000 && r["event_gate"]["closure_threshold_samples"]≈fs*0.5/192000 && r["event_gate"]["n_fail_closure"]>0 && r["event_gate"]["residual_applies"]
        # the tail-guard rule may keep M0 (its p90 is within the tie tolerance); M1 itself must find the focal factor
        @test err<0.5 && sel["candidates"]["M1/gcc"]["equal_block_mean_median_deg"]<sel["candidates"]["M0/gcc"]["equal_block_mean_median_deg"]
        @test r["selected"]=="M0/gcc" || abs(dep.focal_scale-1.03)<0.015
        prof=C.load_calibration_2_1(joinpath(work,"fit_tetra","calibration_v2_1.json"))
        @test prof["sound_speed_m_s"]==1450.0 && prof["provenance"]["sound_speed"]["source"]=="rig.json sound_speed_m_s"
        @test prof["lens"]["family"]=="brown_conrady" && prof["provenance"]["image_circle_required"]==false
        @test occursin("assumed off",prof["provenance"]["stabilisation_source"])
        key="TestMaker|TC-1|TestCam 1"
        @test C.camera_key_2_1(prof["camera_identity"])==key && C._acc_camera_key(prof)==key
        board=Dict("camera_identity"=>Dict{String,Any}("CASN"=>nothing,"LINF"=>nothing,"source"=>"container","name"=>"TestCam 1",
            "container"=>t29_ident()["container"]))
        @test C._acc_camera_key(board)==key                              # the lens file of the same camera
        @test r["metrics"]["baseline_kind"]=="identity mounting through the prior lens, c = 1450.0 m/s"
        @test [x["sound_speed_m_s"] for x in r["metrics"]["c_sensitivity"]]≈1450.0 .* [0.98,1.0,1.02]
        # a speed measured for the take wins over the rig's
        r2=C.fit_constrained_v2_1_session(s;rig=rig,out_dir=joinpath(work,"fit_tetra_c"),preregistration=GENERIC_PREREG,lens_prior=bc_prior,
            setting_id="p1080_30",event_gate=:primary,sound_speed_m_s=1460.0)
        p2=C.read_json(joinpath(work,"fit_tetra_c","calibration_v2_1.json"))
        @test p2["sound_speed_m_s"]==1460.0 && startswith(p2["provenance"]["sound_speed"]["source"],"measured")
        # the D3 protocols keep their fixed speed
        e=try C.fit_constrained_v2_1_session(s;rig=rig,out_dir=joinpath(work,"fit_tetra_d3"),preregistration=V6_PREREG,lens_prior=bc_prior,
            setting_id="p1080_30",sound_speed_m_s=1460.0) catch x x end
        @test e isa ErrorException && occursin("fixes the sound speed",e.msg)
        # chapters of two different cameras in one session are refused
        bad=t29_session_extra("gen_tetra");bad["camera_identity"][2]["container"]["model"]="TC-2"
        s3=t29_session(joinpath(work,"tetra_two_cams"),rig;lens=lens_true,R=R_true,W=W,H=H,fs=fs,c=1450.0,n=120,session_extra=bad)
        e=try C.fit_constrained_v2_1_session(s3;rig=rig,out_dir=joinpath(work,"fit_two"),preregistration=GENERIC_PREREG,lens_prior=bc_prior,setting_id="p1080_30") catch x x end
        @test e isa ErrorException && occursin("different cameras",e.msg)
    end

    @testset "generic fit: XZ-plane triangle with a front hint (closure gate, N = 3)" begin
        rig=C.read_json(joinpath(V2_FIXTURES,"rig_tetra_testcam.json"))
        rig["rig_id"]="gen_xz";rig["camera"]["match"]=Dict("make"=>"TestMaker","model"=>"TC-1");rig["sound_speed_m_s"]=1500.0
        rig["array"]["sensors"]=[Dict("id"=>"a","position_m"=>[0.2,0.0,0.0],"recorder_channel"=>1),
            Dict("id"=>"b","position_m"=>[-0.1,0.0,0.17],"recorder_channel"=>2),Dict("id"=>"c","position_m"=>[-0.1,0.0,-0.17],"recorder_channel"=>3)]
        rig["array"]["reference"]="c";rig["array"]["front_hint"]=[0.0,-1.0,0.0];rig["array"]["recorder"]["n_channels"]=3
        rig=C.validate_rig(rig);am=C.rig_array(rig)
        @test am.kind===:planar && am.normal≈[0.0,-1.0,0.0]
        s=t29_session(joinpath(work,"xz"),rig;lens=lens_true,R=R_true,W=W,H=H,fs=fs,c=1500.0,session_extra=t29_session_extra("gen_xz"))
        r=C.fit_constrained_v2_1_session(s;rig=rig,out_dir=joinpath(work,"fit_xz"),preregistration=GENERIC_PREREG_V1,lens_prior=bc_prior,   # generic-1 stays valid
            setting_id="p1080_30",event_gate=:primary)
        dep=C._cf_fit_from_dict(r["deployment_fit"]);err=rad2deg(C._cf_rotation_distance(dep.R,R_true))
        println("T29 generic XZ triangle: ",r["selected"]," rotation error ",round(err;digits=3)," deg")
        @test r["event_gate"]["residual_applies"]==false && r["event_gate"]["n_fail_closure"]>0 && err<0.6
    end

    @testset "sync tone and per-recording sync (ffmpeg-made media)" begin
        d=joinpath(work,"media");mkpath(d)
        tone(t0)="0.01*(random(0)-0.5)+if(between(t,$t0,$(t0+0.2)),0.5*sin(2*PI*3000*t),0)"   # with a noise floor, as real sound
        # two pairs; camera: 8 kHz mono sound with the tone at 1.2 s / 0.7 s; recorder: 4 channels, tone on channel 4
        for (k,(tc,tr)) in enumerate(((1.2,1.5),(0.7,2.1)))
            t29_ffmpeg("-f","lavfi","-i","testsrc=size=160x120:rate=20:duration=6","-f","lavfi","-i","aevalsrc=exprs='$(tone(tc))':s=8000:d=6",
                "-c:v","libx264","-preset","ultrafast","-c:a","pcm_mulaw","-shortest",joinpath(d,"cam$k.mkv"))
            t29_ffmpeg("-f","lavfi","-i","aevalsrc=exprs='0.01*sin(2*PI*900*t)|0|0|$(tone(tr))':s=48000:d=8","-c:a","pcm_s16le",joinpath(d,"rec$k.wav"))
        end
        infos=[C.pg_audio_info(joinpath(d,"rec$k.wav")) for k in 1:2]; videos=[C.pg_video_info(joinpath(d,"cam$k.mkv")) for k in 1:2]
        start=0; for q in infos; q["start_sample"]=start; start+=q["samples"]; end
        tt=0:1/48000:0.5
        @test C.pg_find_trigger_2(sin.(2pi*3000 .* tt) .* (tt .> 0.25),48000;band=(2900,3100))≈0.25 atol=0.006
        @test C.pg_find_trigger_2(1e-3 .* randn(MersenneTwister(1),length(tt)),48000;band=(2900,3100))===nothing   # no tone
        spec=Dict{String,Any}("method"=>"sync_tone","recorder_channel"=>4,"timing"=>"onset")   # the phase-1 rule (v4 default: matched filter, test_t29_v4.jl)
        s1=C.pg_sync_from_tone_2(infos[1:1],videos[1:1],spec;prior=(0.0,100.0,"test"))
        @test s1["status"]=="valid" && s1["method_id"]=="sync_tone" && isapprox(s1["offset_s"],1.2-1.5;atol=0.003)
        s,_=C.pg_sync_session_2(infos[1:1],videos[1:1],spec)            # the dispatcher takes the tone first
        @test s["method_id"]=="sync_tone" && s["status"]=="valid"
        e=C.pg_sync_from_tone_2(infos[1:1],videos[1:1],merge(spec,Dict{String,Any}("recorder_channel"=>1));prior=(0.0,100.0,"test"))
        @test e["status"]=="tone_not_found" && occursin("not found",e["message"])
        # per recording: each pair on its own
        pr,_=C.pg_sync_session_2(infos,videos,merge(spec,Dict{String,Any}("mode"=>"per_recording")))
        @test pr["status"]=="valid" && pr["method_id"]=="per_recording" && length(pr["pieces"])==2
        bases=C._pg_bases(videos); r2=infos[2]["start_sample"]/infos[2]["fs"]
        @test isapprox(C.pg_video_time_2(pr,1.5),1.2;atol=0.003)                       # tone of pair 1
        @test isapprox(C.pg_video_time_2(pr,r2+2.1),bases[2]+0.7;atol=0.003)            # tone of pair 2, in its own piece
        @test C.pg_sync_uncertainty_2(pr,r2+2.1)>0
        bad=deepcopy(infos);pop!(bad)
        @test_throws C.PGRefusal C.pg_sync_per_recording_2(bad,videos,spec)
        # phase 2: the old device plays 3 kHz at the start and 2 kHz near the end; the end tone is a second anchor, so a
        # recorder clock running 300 ppm slow is measured (camera time = (1 + 300e-6) x recorder time + offset)
        tone2(t0,f)="if(between(t,$t0,$(t0+0.2)),0.5*sin(2*PI*$f*t),0)"
        d_ppm=300.0; tre=1.5+109.0/(1+d_ppm*1e-6)
        t29_ffmpeg("-f","lavfi","-i","testsrc=size=160x120:rate=20:duration=115","-f","lavfi",
            "-i","aevalsrc=exprs='0.01*(random(0)-0.5)+$(tone2(1.0,3000))+$(tone2(110.0,2000))':s=8000:d=115",
            "-c:v","libx264","-preset","ultrafast","-c:a","pcm_mulaw","-shortest",joinpath(d,"cam_end.mkv"))
        t29_ffmpeg("-f","lavfi","-i","aevalsrc=exprs='0|0|0|0.01*(random(0)-0.5)+$(tone2(1.5,3000))+$(tone2(tre,2000))':s=48000:d=116",
            "-c:a","flac","-sample_fmt","s16",joinpath(d,"rec_end.flac"))
        ie=[C.pg_audio_info(joinpath(d,"rec_end.flac"))]; ie[1]["start_sample"]=0; ve=[C.pg_video_info(joinpath(d,"cam_end.mkv"))]
        se=merge(spec,Dict{String,Any}("end_band_hz"=>[1900,2100]))
        st=C.pg_sync_from_tone_2(ie,ve,se;prior=(0.0,1000.0,"test"))
        println("T29 end tone: drift ",round(st["drift_ppm"];digits=1)," ppm (true $d_ppm), anchors ",st["n_anchors"])
        @test st["status"]=="valid" && st["n_anchors"]==2 && st["tone"]["end_tone"]["status"]=="found"
        @test abs(st["drift_ppm"]-d_ppm)<40 && isapprox(C.pg_video_time_2(st,tre),110.0;atol=0.003)
        s0=C.pg_sync_from_tone_2(ie,ve,spec;prior=(0.0,1000.0,"test"))                       # without end_band_hz: one anchor
        @test s0["n_anchors"]==1 && !haskey(s0["tone"],"end_tone")
        sx=C.pg_sync_from_tone_2(infos[1:1],videos[1:1],se;prior=(0.0,1000.0,"test"))   # a pair without an end tone: start tone only
        @test sx["status"]=="valid" && sx["n_anchors"]==1 && sx["tone"]["end_tone"]["status"]=="not found in the camera sound"
        # per recording: the pair without an end tone takes the drift measured on the pair with one (+-5 ppm floor)
        ip=[C.pg_audio_info(joinpath(d,"rec_end.flac")),C.pg_audio_info(joinpath(d,"rec1.wav"))]
        ip[1]["start_sample"]=0; ip[2]["start_sample"]=round(Int,ip[1]["duration_s"]*ip[2]["fs"])
        vp=[C.pg_video_info(joinpath(d,"cam_end.mkv")),C.pg_video_info(joinpath(d,"cam1.mkv"))]
        pp,_=C.pg_sync_session_2(ip,vp,merge(se,Dict{String,Any}("mode"=>"per_recording")))
        @test pp["status"]=="valid" && [p["n_anchors"] for p in pp["pieces"]]==[2,1]
        sp=pp["session_drift_prior"]; @test sp["pairs"]==[1] && abs(sp["drift_ppm"]-d_ppm)<40 && 5<=sp["drift_ppm_bound"]<40   # tones 109 s apart: sd ~26 ppm
        p2=pp["pieces"][2]; @test abs(p2["drift_ppm"]-sp["drift_ppm"])<1 && occursin("measured on pair(s) 1",p2["drift_prior"]["source"])
        @test p2["clock_scale_uncertainty"]<100e-6                         # instead of 200e-6 (0 +- 100 ppm)
        @test isapprox(C.pg_video_time_2(pp,ip[2]["start_sample"]/ip[2]["fs"]+1.5),C._pg_bases(vp)[2]+1.2;atol=0.003)
        r=C.read_json(joinpath(V2_FIXTURES,"rig_tetra_testcam.json")); r["array"]["recorder"]["n_channels"]=5
        r["sync"]=Dict("method"=>"sync_tone","recorder_channel"=>5,"end_band_hz"=>[2100,1900]); @test_throws ArgumentError C.validate_rig(r)
        r["sync"]["end_band_hz"]=[1900,2100]; @test C.validate_rig(r)["sync"]["end_band_hz"]==[1900,2100]
    end
end
