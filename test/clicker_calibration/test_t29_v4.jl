# test-minutes: 3
# T29 v4 (calibration_runs/lead_notes/t29_v4.txt) on synthetic data: sync bursts timed with a matched filter (port of
# scripts/flac_video_sync_drift.py), the picture lag in preparation's frame mapping, the generic-4 protocol, the lag
# estimate from the training blocks, the profile's timing block and the two acceptance criteria.
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/test_t29_v4.jl
using Test, Random, LinearAlgebra, Statistics, CSV, DataFrames, JSON
include(joinpath(@__DIR__,"v2_common.jl"))
if !isdefined(@__MODULE__,:ClickerCalibration)
    include(joinpath(V2_REPO_ROOT,"src","clicker_calibration","ClickerCalibration.jl"))
end
const C=ClickerCalibration
const PREREG_V4=joinpath(V2_REPO_ROOT,"calibration_records","preregistration","preregistration_generic_v4.json")
const GENERIC_PREREG_V3=joinpath(V2_REPO_ROOT,"calibration_records","preregistration","preregistration_generic_v3.json")

v4_ffmpeg(args...)=run(pipeline(Cmd(["ffmpeg","-v","error","-nostdin","-y",args...]);stdout=devnull))
v4_hann(a,f;T=0.25,A=0.5)="if(between(t,$a,$(a+T)),$A*pow(sin(PI*(t-$a)/$T),2)*sin(2*PI*$f*t),0)"

"""A moving clicker seen by a camera whose picture lags its sound by `true_lag`; frames chosen at `prep_lag`."""
function v4_lag_session(dir;true_lag=0.24,prep_lag=0.20,n=380,rng=MersenneTwister(5),W=1920,H=1080)
    mkpath(dir); base=C._cf_pinhole_lens(W,H,1400.0); R0=C._pf_rotation([0.05,-0.03,0.04])
    p(t)=(960+600*sin(0.35t),540+300*sin(0.5t+1))
    ray(t)=C._cf_pixel_ray(base,p(t)...)[1]
    pts=collect(0.0:0.05:90.0)
    t=sort(0.5 .+ 0.2 .* (1:n) .+ 0.03 .* randn(rng,n))
    fid(k)="F-f$(k)"
    events=DataFrame(event_id=["E-$i" for i in 1:n],frame_id=String[fid(argmin(abs.(pts .- (ti+prep_lag)))-1) for ti in t],
        video_file=fill("/syn/cam.mkv",n),video_global_time_s=t .+ prep_lag)
    used=unique(events.frame_id); k_of(f)=parse(Int,split(f,"-f")[2])
    frames=DataFrame(frame_id=used,video_file=fill("/syn/cam.mkv",length(used)),video_global_time_s=[pts[k_of(f)+1] for f in used])
    ann=DataFrame(frame_id=used,x=[p(pts[k_of(f)+1]-true_lag)[1]+2randn(rng) for f in used],y=[p(pts[k_of(f)+1]-true_lag)[2]+2randn(rng) for f in used],
        visibility=fill("visible",length(used)))
    held=[i for i in 1:n if mod(floor(Int,t[i]/20),5)==3]
    C.write_json(joinpath(dir,"split.json"),Dict("heldout_event_ids"=>events.event_id[held]))
    CSV.write(joinpath(dir,"frames.csv"),frames); CSV.write(joinpath(dir,"annotations.csv"),ann)
    C.write_json(joinpath(dir,"videos.json"),[Dict("pts"=>pts)])
    U=reduce(hcat,[normalize(R0'*ray(ti) .+ 0.004 .* randn(rng,3)) for ti in t])
    obs=(acoustic_valid=trues(n),event_row=collect(1:n),U=U)
    return (; dir,events,obs,train=setdiff(1:n,held),base,held)
end

"""A sealed generic session of the tetrahedron rig with a MOVING clicker (for the fit's lag estimate): clicks every
0.3 s for 165 s, frames chosen at `prep_lag` after the sound, marks where the clicker was `true_lag` before each frame."""
function v4_fit_session(dir,rig;lens,R,W,H,fs,c,true_lag=0.24,prep_lag=0.207,rng=MersenneTwister(21),device="GEN",lag_record=true)
    mkpath(dir);am=C.rig_array(rig);N=length(am.ids);P=am.positions;ref=am.reference
    p(t)=(960+650*sin(0.21t),540+330*sin(0.29t+1))
    pts=collect(0.0:0.05:170.0); t=collect(1.0:0.3:166.0); n=length(t)
    fk=[argmin(abs.(pts .- (ti+prep_lag)))-1 for ti in t]; fid(k)="$device-f$(k)"
    rows=[];gccs=[]
    for (i,ti) in enumerate(t)
        u=R'*C._cf_pixel_ray(lens,p(ti)...)[1]
        d=[-(dot(P[j,:].-P[ref,:],u))/c*fs for j in 1:N]; gcc=d.+[j==ref ? 0.0 : 0.05randn(rng) for j in 1:N]
        row=Dict{Symbol,Any}(:event_id=>"$device-s$(i)",:device=>device,:frame_id=>fid(fk[i]),:width=>W,:height=>H,:fs=>fs,:recording_time_s=>ti,
            :sync_status=>"mapped",:gcc_closure_samples=>0.05,:video_file=>"/syn/cam.mkv",:frame_pts_s=>pts[fk[i]+1],
            :video_global_time_s=>ti+prep_lag,:snippet_sha256=>bytes2hex(rand(rng,UInt8,32)))
        for j in 1:N; row[Symbol("minmax2_d$j")]=j==ref ? 0.0 : round(gcc[j]); row[Symbol("gcc_d$j")]=gcc[j]; end
        push!(rows,(;row...)); push!(gccs,gcc)
    end
    events=DataFrame(rows);CSV.write(joinpath(dir,"events.csv"),events); C.p2_write_split(dir,events)
    uf=unique(fk)
    mark(k)=(q=p(pts[k+1]-true_lag); C._cf_ray_pixel(lens,C._cf_pixel_ray(lens,q...)[1]))
    CSV.write(joinpath(dir,"annotations.csv"),DataFrame(frame_id=fid.(uf),x=[mark(k)[1]+1.5randn(rng) for k in uf],y=[mark(k)[2]+1.5randn(rng) for k in uf],
        visibility=fill("visible",length(uf)),medium=fill("underwater",length(uf)),uncertainty_px=fill(30.0,length(uf))))
    CSV.write(joinpath(dir,"frames.csv"),DataFrame(frame_id=fid.(uf),video_file=fill("/syn/cam.mkv",length(uf)),video_global_time_s=pts[uf.+1]))
    C.write_json(joinpath(dir,"annotations.complete.json"),Dict("frames_sha256"=>C.sha256_file(joinpath(dir,"frames.csv")),
        "annotations_sha256"=>C.sha256_file(joinpath(dir,"annotations.csv"))))
    C.write_json(joinpath(dir,"videos.json"),[Dict("pts"=>pts)])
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
    ident=Dict{String,Any}("source"=>"container","name"=>nothing,"gpmf"=>nothing,
        "container"=>Dict{String,Any}("make"=>"TestMaker","model"=>"TC-1","serial"=>nothing,"width"=>W,"height"=>H,"fps"=>30.0,"codec"=>"h264"))
    sess=Dict{String,Any}("device"=>device,"recording_date"=>"2026-02-01","rig_id"=>rig["rig_id"],"camera_identity"=>[ident],"eis_mode"=>"Off",
        "stabilisation_source"=>["assumed off (no stabilisation metadata)"])
    lag_record && (sess["video_lag"]=Dict("video_lag_s"=>prep_lag))
    C.write_json(joinpath(dir,"session.json"),sess)
    return dir
end

v2_scratch() do work
    @testset "matched filter: units" begin
        tm=C.pg_mf_template_2(0.25,3000.0); @test length(tm)==5000 && isapprox(abs(tm[2501]),1;atol=1e-3)
        x=zeros(40000); a=12000; x[a+1:a+5000]=real.(tm)                    # template starts at sample a: centre a + 2500
        c=C.pg_mf_centre_2(x,0.0,1.0,tm,0.6)
        @test isapprox(c[1],(a+2500)/20000;atol=1e-6) && c[4]>2.5
        tarr=collect((0:39999)./20000); tarr[8001:end].+=0.5                 # a 0.5 s timestamp gap before the burst
        @test C.pg_mf_centre_2(x,0.0,1.1,tm,0.7;tarr=tarr)[1]≈(a+2500)/20000+0.5 atol=1e-6
        tarr2=collect((0:39999)./20000); tarr2[a+3001:end].+=0.1             # a gap inside the burst: no time
        @test isnan(C.pg_mf_centre_2(x,0.0,0.65,tm,0.3;tarr=tarr2)[1])
        b=C.pg_mf_find_burst_2(x .+ 1e-3 .* randn(MersenneTwister(2),length(x)),0.0,3000.0,Dict{String,Any}())
        @test b.valid && isapprox(b.t0,(a+2500)/20000;atol=0.002) && isapprox(b.T,0.25;atol=0.02) && isapprox(b.f0,3000;atol=1)
        steady=[i>10000 ? sin(2pi*3000*i/20000) : 0.0 for i in 1:40000]      # a sustained tone is not a sync burst
        @test !C.pg_mf_find_burst_2(steady,0.0,3000.0,Dict{String,Any}()).valid
        @test !C.pg_mf_find_burst_2(1e-3 .* randn(MersenneTwister(3),40000),0.0,3000.0,Dict{String,Any}()).valid
    end

    @testset "matched filter: start and end bursts on ffmpeg-made media (hum, clipping, 300 ppm)" begin
        d=joinpath(work,"mf");mkpath(d)
        hum="0.03*sin(2*PI*50*t)+0.02*sin(2*PI*2000*t)+0.02*sin(2*PI*3000*t)+0.01*(random(0)-0.5)"   # hum harmonics on 2 and 3 kHz
        cam="clip($hum+$(v4_hann(1.0,3000;A=0.9))+$(v4_hann(110.0,2000;A=0.9)),-0.6,0.6)"             # clipped, as the camera input
        v4_ffmpeg("-f","lavfi","-i","testsrc=size=160x120:rate=20:duration=115","-f","lavfi","-i","aevalsrc=exprs='$cam':s=8000:d=115",
            "-c:v","libx264","-preset","ultrafast","-c:a","pcm_mulaw","-shortest",joinpath(d,"cam.mkv"))
        ppm=300.0; tre=1.5+109.0/(1+ppm*1e-6)
        v4_ffmpeg("-f","lavfi","-i","aevalsrc=exprs='0|0|0|0.005*(random(0)-0.5)+$(v4_hann(1.5,3000))+$(v4_hann(tre,2000))':s=48000:d=116",
            "-c:a","flac","-sample_fmt","s16",joinpath(d,"rec.flac"))
        info=C.pg_audio_info(joinpath(d,"rec.flac")); info["start_sample"]=0; v=C.pg_video_info(joinpath(d,"cam.mkv"))
        spec=Dict{String,Any}("method"=>"sync_tone","recorder_channel"=>4,"end_band_hz"=>[1900,2100])
        s=C.pg_sync_from_tone_2([info],[v],spec;prior=(0.0,1000.0,"test"))           # matched filter is the default
        println("T29 v4 matched filter: start offset ",round(1e3*s["tone"]["start"]["offset_s"];digits=3)," ms (true -500), drift ",
            round(s["drift_ppm"];digits=2)," ppm (true $ppm)")
        @test s["status"]=="valid" && s["n_anchors"]==2 && s["tone"]["timing"]=="matched_filter" && s["tone"]["end_tone"]["status"]=="found"
        @test abs(s["tone"]["start"]["offset_s"]+0.5)<0.5e-3 && abs(s["drift_ppm"]-ppm)<5
        @test isapprox(C.pg_video_time_2(s,1.625),1.125;atol=0.5e-3) && isapprox(C.pg_video_time_2(s,tre+0.125),110.125;atol=0.5e-3)
        ss,_=C.pg_sync_session_2([info],[v],spec)                                     # the dispatcher takes it too
        @test ss["method_id"]=="sync_tone" && ss["tone"]["timing"]=="matched_filter"
        so=C.pg_sync_from_tone_2([info],[v],merge(spec,Dict{String,Any}("timing"=>"onset"));prior=(0.0,1000.0,"test"))
        @test !haskey(so["tone"],"timing")                                            # the phase-1 rule stays selectable
        @test_throws C.PGRefusal C.pg_sync_from_tone_2([info],[v],merge(spec,Dict{String,Any}("timing"=>"peak"));prior=(0.0,1.0,"t"))
        e=C.pg_sync_from_tone_2([info],[v],merge(spec,Dict{String,Any}("recorder_channel"=>1));prior=(0.0,1000.0,"test"))
        @test e["status"]=="tone_not_found" && occursin("not found on recorder channel 1",e["message"])
        # the generic-4 fit refuses an onset-timed sync_tone session
        dd=joinpath(work,"onset_session");mkpath(dd); C.write_json(joinpath(dd,"synchronization.json"),so)
        rig=Dict{String,Any}("sync"=>Dict("method"=>"sync_tone"))
        @test_throws ErrorException C._cf21_check_sync_timing_2(dd,rig)
        C.write_json(joinpath(dd,"synchronization.json"),Dict("pieces"=>[Dict("tone"=>s["tone"])])); @test C._cf21_check_sync_timing_2(dd,rig)===nothing
    end

    @testset "matched filter: start burst lost, recorder DC level, faint end burst" begin
        d=joinpath(work,"mf_end");mkpath(d)
        noise="0.02*(random(0)-0.5)"
        # the camera has no start burst; the end burst is 0.5 s earlier than on the recorder
        v4_ffmpeg("-f","lavfi","-i","testsrc=size=160x120:rate=20:duration=115","-f","lavfi","-i","aevalsrc=exprs='$noise+$(v4_hann(109.5,2000))':s=8000:d=115",
            "-c:v","libx264","-preset","ultrafast","-c:a","pcm_mulaw","-shortest",joinpath(d,"cam.mkv"))
        v4_ffmpeg("-f","lavfi","-i","aevalsrc=exprs='0|0|0|-0.4+0.005*(random(0)-0.5)+$(v4_hann(1.5,3000,A=0.05))+$(v4_hann(110.0,2000,A=0.05))':s=48000:d=116",
            "-c:a","flac","-sample_fmt","s16",joinpath(d,"rec.flac"))
        info=C.pg_audio_info(joinpath(d,"rec.flac")); info["start_sample"]=0; v=C.pg_video_info(joinpath(d,"cam.mkv"))
        spec=Dict{String,Any}("method"=>"sync_tone","recorder_channel"=>4,"end_band_hz"=>[1900,2100])
        s=C.pg_sync_from_tone_2([info],[v],spec;prior=(0.0,100.0,"test"))
        @test s["status"]=="valid" && s["n_anchors"]==1 && haskey(s["tone"],"start_not_used") && s["tone"]["end_tone"]["status"]=="found"
        @test abs(s["tone"]["end_tone"]["offset_s"]+0.5)<1e-3 && isapprox(C.pg_video_time_2(s,110.125),109.625;atol=1e-3)
        # an end burst below min_mf_snr that still stands alone is used; a stricter faint floor or offset bound refuses it
        strict=merge(spec,Dict{String,Any}("min_mf_snr"=>1e6))
        f=C.pg_sync_from_tone_2([info],[v],strict;prior=(0.0,100.0,"test"))
        @test f["status"]=="valid" && f["tone"]["end_tone"]["faint"]===true
        for extra in ("faint_mf_snr"=>1e6,"faint_max_offset_s"=>0.2)
            r=C.pg_sync_from_tone_2([info],[v],merge(strict,Dict{String,Any}(extra));prior=(0.0,100.0,"test"))
            @test r["status"]=="tone_not_found" && occursin("start sync burst",r["message"])
        end
        @test C.pg_sync_from_tone_2([info],[v],delete!(copy(spec),"end_band_hz");prior=(0.0,100.0,"test"))["status"]=="tone_not_found"
        # a start burst that fails on its own but agrees with the end burst is the first mark; a disagreeing one is not
        for (name,at,n) in (("agree",1.0,2),("disagree",0.4,1))
            v4_ffmpeg("-f","lavfi","-i","testsrc=size=160x120:rate=20:duration=115","-f","lavfi","-i","aevalsrc=exprs='$noise+$(v4_hann(at,3000))+$(v4_hann(109.5,2000))':s=8000:d=115",
                "-c:v","libx264","-preset","ultrafast","-c:a","pcm_mulaw","-shortest",joinpath(d,"$name.mkv"))
            vv=C.pg_video_info(joinpath(d,"$name.mkv"))
            q=C.pg_sync_from_tone_2([info],[vv],merge(spec,Dict{String,Any}("min_mf_snr"=>1e6));prior=(0.0,100.0,"test"))
            @test q["status"]=="valid" && q["n_anchors"]==n && haskey(q["tone"],"start_not_used")==(n==1)
        end
    end

    @testset "rig: camera.video_lag_s and sync.timing" begin
        r=C.read_json(joinpath(V2_FIXTURES,"rig_tetra_testcam.json"))
        r["camera"]["video_lag_s"]=0.207; r["camera"]["video_lag_sd_s"]=0.027; r["camera"]["video_lag_source"]="sync_test 2018"
        @test C.validate_rig(r)["camera"]["video_lag_s"]==0.207
        @test C.pg_video_lag_2(r).video_lag_s==0.207 && C.pg_video_lag_2(r).record["video_lag_sd_s"]==0.027
        @test !C.pg_video_lag_2(C.read_json(joinpath(V2_FIXTURES,"rig_tetra_testcam.json"))).declared
        bad=deepcopy(r); bad["camera"]["video_lag_s"]="0.2"; @test_throws ArgumentError C.validate_rig(bad)
        bad=deepcopy(r); bad["camera"]["video_lag_sd_s"]=-1; @test_throws ArgumentError C.validate_rig(bad)
        bad=deepcopy(r); delete!(bad["camera"],"video_lag_s"); @test_throws ArgumentError C.validate_rig(bad)
        r["array"]["recorder"]["n_channels"]=5; r["sync"]=Dict("method"=>"sync_tone","recorder_channel"=>5,"timing"=>"onset")
        @test C.validate_rig(r)["sync"]["timing"]=="onset"
        r["sync"]["timing"]="peak"; @test_throws ArgumentError C.validate_rig(r)
    end

    @testset "preparation: a click is mapped to the frame shown at its sound time + the lag" begin
        pts=collect(0.0:0.05:9.95)
        videos=[Dict{String,Any}("path"=>"/syn/cam.mkv","pts"=>pts,"duration_s"=>10.0,"audio_start_s"=>0.0,"width"=>64,"height"=>48)]
        sync=Dict{String,Any}("status"=>"valid","method_id"=>"sync_tone","offset_s"=>0.0,"scale"=>1.0,"max_residual_s"=>0.001,"anchor_min_time_s"=>0.0,
            "anchor_max_time_s"=>10.0,"clock_scale_uncertainty"=>0.0,"chapters"=>[Dict("video_file"=>"/syn/cam.mkv","coverage"=>"covered")],
            "chapter_bases"=>[Dict("exact_start_s"=>0.0)])
        cols=[:video_file,:video_time_s,:video_global_time_s,:frame_index,:frame_pts_s,:frame_id,:image_path,:width,:height,:sync_error_s,:sync_status]
        ev()=DataFrame(merge(Dict(:recording_time_s=>Any[1.0,2.31]),Dict(c=>Any[missing,missing] for c in cols)))
        inputs=[Dict("path"=>"/syn/cam.mkv","sha256"=>"ab"^32)]
        e0=ev(); C.pg_map_stage(work,e0,videos,sync,inputs,"dev"); e1=ev(); C.pg_map_stage(work,e1,videos,sync,inputs,"dev";video_lag_s=0.207)
        @test e0.frame_index==[20,46] && e1.frame_index==[24,50] && e1.video_global_time_s≈[1.207,2.517] && e1.frame_id[1]=="dev-abababababab-f24"
    end

    @testset "generic-4 protocol and its preregistration" begin
        P3=C._cf_json_normal(C.constrained_v2_protocol_generic_v3()); P4=C._cf_json_normal(C.constrained_v2_protocol_generic_v4())
        @test P4["version"]==C.GENERIC_PROTOCOL_VERSION_4 && C._cf21_protocol_kind(P4)===:generic
        @test setdiff(keys(P4["generic"]),keys(P3["generic"]))==Set(["sync_tone_timing","video_lag"])
        @test P4["generic"]["event_gate"]==P3["generic"]["event_gate"] && P4["generic"]["lens_family_selection"]==P3["generic"]["lens_family_selection"]
        L=P4["generic"]["video_lag"]; @test L["grid_s"]==Dict("from"=>0.0,"to"=>0.4,"step"=>0.01) && L["min_events"]==20
        f=joinpath(work,"prereg_v4.json"); r=C.preregister_generic_v4(f;declared_before="test",reason="test")
        @test r["protocol"]==P4 && C.preregister_generic_v4(f;declared_before="x",reason="y")["declared_before"]=="test"
        isfile(PREREG_V4) && @test C.read_json(PREREG_V4)["protocol"]==P4        # the committed file holds exactly this protocol
    end

    @testset "lag estimate: training blocks only, the prior as a check, the frame rule" begin
        spec=C._cf_json_normal(C.constrained_v2_protocol_generic_v4())["generic"]["video_lag"]
        s=v4_lag_session(joinpath(work,"lag"))
        est(; prior=0.207,sd=0.027,prep=0.20,sp=spec)=C._cf21_estimate_video_lag_2(s.dir,s.obs,s.train,s.events,s.base,sp;
            prior=prior,prior_sd=sd,prior_source="test",prep_lag=prep)
        r=est()
        println("T29 v4 lag: estimate ",r["estimate_s"]," s (true 0.24) from ",r["n_events"]," of ",r["n_training_events"]," training clicks; C ",
            round(r["criterion_at_estimate_deg"];digits=3)," deg vs ",round(r["criterion_at_prior_grid_deg"];digits=3)," at the prior")
        @test r["status"]=="estimated" && abs(r["estimate_s"]-0.24)<=0.011 && r["within_check"] && r["used_lag_s"]==r["estimate_s"] && !r["frames_off"]
        @test length(r["criterion_median_deg"])==41 && r["n_events"]>=100 && r["frame_interval_s"]≈0.05
        nheld_frames=length(unique(s.events.frame_id[s.held])); @test r["n_track_frames"]<=length(unique(s.events.frame_id))-nheld_frames+5
        f=est(prior=0.05,sd=0.01)                                                     # the prior disagrees: fall back, frames off
        @test f["status"]=="estimated" && !f["within_check"] && f["fallback"] && f["used_lag_s"]==0.05 && f["frames_off"]
        q=est(sp=merge(spec,Dict{String,Any}("min_events"=>10^6)))
        @test q["status"]=="not_estimable" && q["used_lag_s"]==0.207 && q["fallback"]
        # held-out marks never enter: moving every held-out mark leaves the estimate exactly as it is
        ann=CSV.read(joinpath(s.dir,"annotations.csv"),DataFrame); hf=Set(s.events.frame_id[s.held])
        ann.x=[f in hf ? x+500 : x for (f,x) in zip(ann.frame_id,ann.x)]; CSV.write(joinpath(s.dir,"annotations.csv"),ann)
        @test est()["criterion_median_deg"]==r["criterion_median_deg"]
        t=C._cf21_timing_block_2(r,nothing)
        @test t["video_lag_s"]==r["estimate_s"] && t["prior"]["video_lag_s"]==0.207 && t["status"]=="estimated from the clicker training blocks"
        @test C._cf21_timing_block_2(nothing,nothing)===nothing
        @test C._cf21_timing_block_2(nothing,Dict{String,Any}("video_lag_s"=>0.2,"video_lag_sd_s"=>nothing))["status"]=="declared"
        a=C._acc_video_lag_2(r,"x"); @test [c["result"] for c in a]==["pass","pass"]
        a=C._acc_video_lag_2(f,"x"); @test [c["result"] for c in a]==["fail","fail"] && occursin("disagrees",a[1]["reason"])
        a=C._acc_video_lag_2(q,"x"); @test a[1]["result"]=="fail" && occursin("too few",a[1]["reason"])
    end

    @testset "generic-4 fit: lag estimated, recorded in the profile, acceptance; no lag declared: as generic-3" begin
        W,H=1920,1080;fs=96000.0
        bc=Dict{String,Any}("fx"=>1300.0,"fy"=>1290.0,"cx"=>950.0,"cy"=>545.0,"k1"=>-0.12,"k2"=>0.03,"k3"=>0.0,"p1"=>0.001,"p2"=>-0.0008)
        prior_file=joinpath(work,"intrinsics_bc.json")
        C.write_json(prior_file,Dict("resolution"=>Dict("width"=>W,"height"=>H),"model"=>Dict("family"=>"brown_conrady","params"=>bc)))
        base=C._cf_lens_prior_from_intrinsics(prior_file;width=W,height=H)
        lens_true=C._cf_scaled_lens(base,1.03,nothing);R_true=C._pf_rotation([0.05,-0.03,0.04])
        rig=C.read_json(joinpath(V2_FIXTURES,"rig_tetra_testcam.json")); rig["rig_id"]="gen_lag"
        rig["camera"]["match"]=Dict("make"=>"TestMaker","model"=>"TC-1")
        rig["camera"]["settings"]=[Dict("id"=>"p1080_30","label"=>"1080p30","match"=>Dict("width"=>W,"height"=>H,"fps"=>30.0))]
        rig["camera"]["video_lag_s"]=0.207; rig["camera"]["video_lag_sd_s"]=0.027; rig["camera"]["video_lag_source"]="test prior"
        rig=C.validate_rig(rig)
        s=v4_fit_session(joinpath(work,"lagfit"),rig;lens=lens_true,R=R_true,W=W,H=H,fs=fs,c=1500.0)
        p4=joinpath(work,"prereg_v4_fit.json"); C.preregister_generic_v4(p4;declared_before="test",reason="test")
        r=C.fit_constrained_v2_1_session(s;rig=rig,out_dir=joinpath(work,"fit_v4"),preregistration=p4,lens_prior=prior_file,
            setting_id="p1080_30",event_gate=:primary)
        vl=r["metrics"]["video_lag"]; prof=C.load_calibration_2_1(joinpath(work,"fit_v4","calibration_v2_1.json"))
        println("T29 v4 fit: lag ",vl["estimate_s"]," s (true 0.24) from ",vl["n_events"]," training clicks; ",r["selected"])
        @test vl["status"]=="estimated" && abs(vl["estimate_s"]-0.24)<=0.021 && vl["within_check"] && !vl["frames_off"]
        @test prof["timing"]["video_lag_s"]==vl["used_lag_s"] && prof["timing"]["prior"]["video_lag_s"]==0.207 && prof["timing"]["preparation_lag_s"]==0.207
        sel=C.read_json(joinpath(work,"fit_v4","selection.json")); @test sel["video_lag"]["estimate_s"]==vl["estimate_s"]
        held=Set(C.read_json(joinpath(s,"split.json"))["heldout_event_ids"]); @test vl["n_events"]<=vl["n_training_events"]
        acc=C.acceptance_v2(joinpath(work,"fit_v4"); out_path=nothing)
        ids=[c["id"] for c in acc["criteria"]]; @test ids[end-1:end]==["video_lag_check","video_lag_frames"]
        @test all(c->c["result"]=="pass",acc["criteria"][end-1:end])
        # generic-3 with the same rig: no estimate, the declared lag recorded as declared
        r3=C.fit_constrained_v2_1_session(s;rig=rig,out_dir=joinpath(work,"fit_v3"),preregistration=GENERIC_PREREG_V3,lens_prior=prior_file,
            setting_id="p1080_30",event_gate=:primary)
        p3=C.read_json(joinpath(work,"fit_v3","calibration_v2_1.json"))
        @test !haskey(r3["metrics"],"video_lag") && p3["timing"]["status"]=="declared" && p3["timing"]["video_lag_s"]==0.207
        @test length(C.acceptance_v2(joinpath(work,"fit_v3"); out_path=nothing)["criteria"])==5
        # a rig without a lag: generic-4 behaves as generic-3 (no timing, no video_lag metrics)
        rn=deepcopy(rig); for k in ("video_lag_s","video_lag_sd_s","video_lag_source"); delete!(rn["camera"],k); end; rn=C.validate_rig(rn)
        sn=v4_fit_session(joinpath(work,"nolag"),rn;lens=lens_true,R=R_true,W=W,H=H,fs=fs,c=1500.0,lag_record=false)
        rnf=C.fit_constrained_v2_1_session(sn;rig=rn,out_dir=joinpath(work,"fit_nolag"),preregistration=p4,lens_prior=prior_file,
            setting_id="p1080_30",event_gate=:primary)
        @test !haskey(rnf["metrics"],"video_lag") && !haskey(C.read_json(joinpath(work,"fit_nolag","calibration_v2_1.json")),"timing")
    end
end
