# test-minutes: 5
# v2 binding-free session fit (fit_constrained_v2_session) on a synthetic prepare_v2 directory.
#   julia --project=. --startup-file=no --threads=auto test/clicker_calibration/test_v2_session.jl
using Test, Random, LinearAlgebra, Statistics, CSV, DataFrames, JSON
include(joinpath(@__DIR__,"v2_common.jl"))
if !isdefined(@__MODULE__,:ClickerCalibration)
    include(joinpath(V2_REPO_ROOT,"src","clicker_calibration","ClickerCalibration.jl"))
end
const C=ClickerCalibration
const prior=joinpath(V2_FIXTURES,"intrinsics_superview2d_synthetic.json")
W,H=2704,1520;c=1530.0;fs=192000.0
S=C._cf_settings(C._cf_json_normal(C.constrained_v2_protocol_v4()))
geometry=C.clicker_geometry();baseline=geometry[1:2,:].-permutedims(geometry[3,:])
axisangle(a,deg)=(a=a./norm(a);[cosd(deg/2);sind(deg/2).*a])
base=C._cf_lens_prior_from_intrinsics(prior;width=W,height=H)
lens_true=C._cf_scaled_lens(base,1.06,nothing);R_true=C._pf_rotation([0.05,-0.03,0.02])
truth=only(x for x in C._cf_eis_candidates(S.eis) if x.name=="wxyz/s+1/(x,-y,-z)")

# The preregistration chain v1..v5, written fresh by the real writers.
function preregistrations(dir)
    paths=[joinpath(dir,"preregistration_v$(v).json") for v in 1:5]
    C.preregister_constrained_v2(paths[1];reason="synthetic test")
    for v in 2:5
        C.preregister_constrained_v2_amendment(paths[v];protocol_version=v,supersedes=paths[v-1],reason="synthetic test",
            amendments=["a"],disclosures=["d"],declared_before="y")
    end
    return paths
end

function build(dir;rng=MersenneTwister(7),n=300,zfov=138.0339813232422)
    mkpath(dir);rows=[];ann=[];iori=[];est=[]
    k=0
    while length(rows)<n
        x=150+rand(rng)*(W-300);y=120+rand(rng)*(H-240)
        v,ok=C._cf_pixel_ray(lens_true,x,y);ok || continue
        q=axisangle([0.2randn(rng),1.0,0.2randn(rng)],rand(rng)<0.3 ? 2+4rand(rng) : 0.2randn(rng))
        E=truth.T*C._cf_quat_matrix(q)*truth.T'
        u=R_true'*(E'*v);u[3]>0.05 || continue
        k+=1;t=1.0+k*600/n;id="A-syn-s$(k)";frame="A-syn-f$(k)"
        gcc=-(baseline*u)./c .*fs .+ 0.15 .*randn(rng,2);srp=-(baseline*u)./c .*fs .+ 0.4 .*randn(rng,2)
        outlier=rand(rng)<0.08;closure=outlier ? 0.6+rand(rng) : 0.3rand(rng)
        outlier && (w=C._cf_unit([0.6randn(rng),0.6randn(rng),1.0]);gcc=-(baseline*w)./c .*fs)
        push!(rows,(event_id=id,device="A",frame_id=frame,width=W,height=H,fs=fs,recording_time_s=t,sync_status="mapped",
            minmax2_d1=round(gcc[1]),minmax2_d2=round(gcc[2]),minmax2_d3=0.0,gcc_d1=gcc[1],gcc_d2=gcc[2],gcc_d3=0.0,gcc_closure_samples=closure,
            video_file="/calf/syn/GH019999.MP4",frame_pts_s=t,snippet_sha256=bytes2hex(rand(rng,UInt8,32))))
        push!(ann,(frame_id=frame,x=x+6randn(rng),y=y+6randn(rng),visibility=rand(rng)<0.05 ? "absent" : "visible",medium="underwater",uncertainty_px=30.0))
        push!(iori,(event_id=id,frame_id=frame,video_file="/calf/syn/GH019999.MP4",frame_pts_s=t,iori_w=q[1],iori_x=q[2],iori_y=q[3],iori_z=q[4],status="ok"))
        push!(est,(event_id=id,snippet_sha256=last(rows).snippet_sha256,srp_d1=srp[1],srp_d2=srp[2],srp_d3=0.0,srp_valid=true,srp_status="ok",srp_score=0.1))
    end
    events=DataFrame(rows);CSV.write(joinpath(dir,"events.csv"),events)
    C.p2_write_split(dir,events)                                   # fixed before sealing, as T12 does
    CSV.write(joinpath(dir,"annotations.csv"),DataFrame(ann));CSV.write(joinpath(dir,"frames.csv"),DataFrame(frame_id=[a.frame_id for a in ann]))
    C.write_json(joinpath(dir,"annotations.complete.json"),Dict("frames_sha256"=>C.sha256_file(joinpath(dir,"frames.csv")),
        "annotations_sha256"=>C.sha256_file(joinpath(dir,"annotations.csv"))))
    CSV.write(joinpath(dir,"event_estimates_v2.csv"),DataFrame(est));C.p2_write_estimator_review(dir)
    CSV.write(joinpath(dir,"event_iori.csv"),DataFrame(iori))
    C.write_json(joinpath(dir,"session.json"),Dict("device"=>"A","eis_mode"=>"HS EIS","zfov_deg"=>zfov,"CASN"=>"C3441325988007",
        "lens_mode"=>"S","recorder_files"=>[Dict("bext_date"=>"2026-11-25")],"chapters"=>[Dict("LINF"=>"LBO1010802400657","CASN"=>"C3441325988007")]))
    return dir
end

@testset "v2 session fit" begin
v2_scratch() do work
prereg5,prereg,v3=(p=preregistrations(work);(p[5],p[4],p[3]))
session=build(joinpath(work,"session"))
# Transfer profiles: the true mounting (no EIS) and a mounting rotated by 5 degrees.
tdir=joinpath(work,"transfer");mkpath(tdir)
for (name,R) in (("true",R_true),("rot5",C._pf_rotation([0.05+deg2rad(5),-0.03,0.02])))
    C.write_calibration_v2(joinpath(tdir,"A_$(name).json");device="A",rotation=R,lens=lens_true,width=W,height=H,sound_speed_m_s=c,
        model_ladder_choice="M1",metrics=Dict{String,Any}(),provenance=Dict{String,Any}("note"=>"synthetic transfer"),lens_mode="S",zfov_deg=138.034)
end
r=C.fit_constrained_v2_session(session;device="A",out_dir=joinpath(work,"fit"),preregistration=prereg,lens_prior=prior,
    transfer_profiles=[joinpath(tdir,"A_true.json"),joinpath(tdir,"A_rot5.json")])
m=r["metrics"];dep=C._cf_fit_from_dict(r["deployment_fit"])
@testset "binding-free session fit on a synthetic directory" begin
    @test r["selected"] in ("M1/gcc","M1/srp")
    # Only the mapping of the dominant (GoPro y) rotation is identifiable: accept any convention whose E
    # equals the truth's for a pure GoPro-y rotation.
    chosen=only(x for x in C._cf_eis_candidates(S.eis) if x.name==r["eis_convention"]);qy=axisangle([0,1,0],5.0)
    Eof(cand)=(M=cand.T*C._cf_quat_matrix(C._cf_quat_order(qy,cand.order))*cand.T';cand.s==1 ? M : Matrix(M'))
    @test norm(Eof(chosen)-Eof(truth))<1e-9
    @test rad2deg(C._cf_rotation_distance(dep.R,R_true))<0.5
    @test abs(C._cf_lens_focal(dep.lens)/C._cf_lens_focal(base)-1.06)<0.01
    @test m["heldout_reused_training_only"]["median_deg"]<m["heldout_d3_baseline"]["median_deg"]
    @test m["transfer"][1]["all_eligible_ref_v2_deploy_lens"]["median_deg"]<m["transfer"][2]["all_eligible_ref_v2_deploy_lens"]["median_deg"]
    @test 4.0<m["transfer"][2]["rotation_vs_this_session_deg"]<6.0
    sel=C.read_json(joinpath(work,"fit","selection.json"));ev=C.read_json(joinpath(work,"fit","evaluation.json"))
    @test sel["uses_heldout_labels"]===false && ev["selection_sha256"]==C.sha256_file(joinpath(work,"fit","selection.json"))
    prof=C.read_json(joinpath(work,"fit","calibration_v2.json"))
    @test prof["eis_correction"]["applied"]===true && prof["valid_from"]=="2026-11-25" && prof["lens"]["family"]=="superview2d"
    @test prof["relative_delay_offsets_s"]==[0.0,0.0,0.0] && prof["eis_mode"]=="HS EIS"
    v2=C.load_calibration_2(joinpath(work,"fit","calibration_v2.json");device="A")   # full T4 validation (superview2d accepted)
    u=C._cf_unit([0.1,-0.05,1.0]);p=C._pf_project_direction(v2,u)
    @test p.valid && !haskey(prof,"schema_validation")
end

@testset "protocol-5 label-free event gate" begin
    events=CSV.read(joinpath(session,"events.csv"),DataFrame;stringtype=String)
    ids=String.(events.event_id);matched=ids[1:2:end]          # every other event "heard by both rigs"
    CSV.write(joinpath(work,"cross_device_matches.csv"),DataFrame(event_id_a=matched,event_id_b=replace.(matched,"A-"=>"B-"),residual_s=0.0))
    g=C.fit_constrained_v2_session(session;device="A",out_dir=joinpath(work,"fit_gated"),preregistration=prereg5,lens_prior=prior,event_gate=:primary)
    sel=C.read_json(joinpath(work,"fit_gated","selection.json"));gate=sel["event_gate"]
    @test gate["rule"]=="cross_device_match_and_closure" && gate["n_pass"]<gate["n_eligible"]
    @test all(in(Set(matched)),sel["train_event_ids"])           # unmatched events never enter selection
    @test all(id->id in Set(matched),C.read_json(joinpath(work,"fit_gated","evaluation.json"))["heldout_event_ids"])
    rm(joinpath(work,"cross_device_matches.csv"))
    g2=C.fit_constrained_v2_session(session;device="A",out_dir=joinpath(work,"fit_gated2"),preregistration=prereg5,lens_prior=prior,event_gate=:primary)
    @test g2["event_gate"]["rule"]=="closure_only_no_partner_rig"
    @test_throws Exception C.fit_constrained_v2_session(session;device="A",out_dir=joinpath(work,"x6"),preregistration=prereg,lens_prior=prior,event_gate=:primary)
end

@testset "session entry refusals" begin
    @test_throws Exception C.fit_constrained_v2_session(session;device="A",out_dir=joinpath(work,"fit"),preregistration=prereg,lens_prior=prior)   # out_dir used
    @test_throws Exception C.fit_constrained_v2_session(session;device="B",out_dir=joinpath(work,"x1"),preregistration=prereg,lens_prior=prior)   # wrong device
    @test_throws Exception C.fit_constrained_v2_session(session;device="A",out_dir=joinpath(work,"x2"),preregistration=v3,lens_prior=prior)    # protocol < 4
    other=build(joinpath(work,"zfov");zfov=122.113)
    @test_throws Exception C.fit_constrained_v2_session(other;device="A",out_dir=joinpath(work,"x3"),preregistration=prereg,lens_prior=prior)   # ZFOV mismatch
    tampered=build(joinpath(work,"tampered"));split=C.read_json(joinpath(tampered,"split.json"))
    moved=popfirst!(split["train_event_ids"]);push!(split["heldout_event_ids"],moved);C.write_json(joinpath(tampered,"split.json"),split)
    @test_throws Exception C.fit_constrained_v2_session(tampered;device="A",out_dir=joinpath(work,"x4"),preregistration=prereg,lens_prior=prior) # split disagrees
    rm(joinpath(session,"event_iori.csv"));@test_throws Exception C.fit_constrained_v2_session(session;device="A",out_dir=joinpath(work,"x5"),preregistration=prereg,lens_prior=prior)
end
end
end
