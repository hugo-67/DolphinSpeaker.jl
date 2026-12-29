# test-minutes: 8
# T30c: merged multi-session fit fit_constrained_v2_1_sessions_2 (fit_multi_2.jl) on synthetic sealed sessions:
#   (1) two sessions of one rig (tetrahedral array, generic protocol), recorded at different sound speeds, with the SAME
#       mounting: the rotation and focal scale are recovered, held-out is reported overall and per session, blocks are
#       session-qualified, each session keeps its own speed;
#   (2) one session through the merged code equals fit_constrained_v2_1_session (identity);
#   (3) refusals: another camera, another setting/size, another array (mounting), a session before the declared re-mount,
#       missing or non-matching merge rules, the same folder twice;
#   (4) the runner fits a CONFIG with two sessions (and still refuses two sessions without a rig file).
using Test, Random, LinearAlgebra, Statistics, CSV, DataFrames, JSON
include(joinpath(@__DIR__, "v2_common.jl"))
if !isdefined(@__MODULE__, :ClickerCalibration)
    include(joinpath(V2_REPO_ROOT, "src", "clicker_calibration", "ClickerCalibration.jl"))
end
const C = ClickerCalibration
const TETRA_RIG = joinpath(V2_FIXTURES, "rig_tetra_testcam.json")
const PIN_PRIOR = joinpath(V2_FIXTURES, "intrinsics_pinhole_synthetic_1920x1080.json")

"""A sealed synthetic session (as test_v2_1_fit.jl's builder) with its own id `tag`, sound speed `c` and date."""
function t30_session(dir, rig; lens, R, W, H, fs, c, tag, date, n=260, rng=MersenneTwister(7), serial="TC1-0001")
    mkpath(dir); am = C.rig_array(rig); N = length(am.ids); P = am.positions; ref = am.reference
    rows = []; ann = []; est = Dict("gcc" => [], "srp" => []); k = 0
    while k < n
        x = 60 + rand(rng) * (W - 120); y = 60 + rand(rng) * (H - 120)
        v, ok = C._cf_pixel_ray(lens, x, y); ok || continue
        u = R' * v
        k += 1; t = 1.0 + k * 600 / n; id = "TC-$tag-s$(k)"; frame = "TC-$tag-f$(k)"
        d = [-(dot(P[i, :] .- P[ref, :], u)) / c * fs for i in 1:N]
        noise(s) = [i == ref ? 0.0 : s * randn(rng) for i in 1:N]
        gcc = d .+ noise(0.12); srp = d .+ noise(0.3)
        row = Dict{Symbol,Any}(:event_id => id, :device => "TC", :frame_id => frame, :width => W, :height => H, :fs => fs, :recording_time_s => t,
            :sync_status => "mapped", :gcc_closure_samples => 0.3rand(rng), :video_file => "/syn/$tag.MP4", :frame_pts_s => t,
            :snippet_sha256 => bytes2hex(rand(rng, UInt8, 32)))
        for i in 1:N; row[Symbol("minmax2_d$i")] = i == ref ? 0.0 : round(gcc[i]); end
        push!(rows, (; row...))
        push!(ann, (frame_id=frame, x=x + 4randn(rng), y=y + 4randn(rng), visibility="visible", medium="underwater", uncertainty_px=30.0))
        push!(est["gcc"], gcc); push!(est["srp"], srp)
    end
    events = DataFrame(rows); CSV.write(joinpath(dir, "events.csv"), events)
    C.p2_write_split(dir, events)
    CSV.write(joinpath(dir, "annotations.csv"), DataFrame(ann)); CSV.write(joinpath(dir, "frames.csv"), DataFrame(frame_id=[a.frame_id for a in ann]))
    C.write_json(joinpath(dir, "annotations.complete.json"), Dict("frames_sha256" => C.sha256_file(joinpath(dir, "frames.csv")),
        "annotations_sha256" => C.sha256_file(joinpath(dir, "annotations.csv"))))
    split = C.read_json(joinpath(dir, "split.json")); lab = Dict{String,String}()
    foreach(i -> lab[i] = "train", split["train_event_ids"]); foreach(i -> lab[i] = "heldout", split["heldout_event_ids"])
    review = []
    for method in ("gcc", "srp"), (j, r) in enumerate(rows)
        e = Dict{Symbol,Any}(:event_id => r.event_id, :frame_id => r.frame_id, :method => method, :fs => fs, :split => get(lab, r.event_id, "purged"),
            :estimator_valid => true, :estimator_status => "ok", :srp_score => NaN, :snippet_sha256 => r.snippet_sha256, :sync_status => "mapped")
        for i in 1:N; e[Symbol("d$i")] = est[method][j][i]; end
        push!(review, (; e...))
    end
    CSV.write(joinpath(dir, "estimator_review.csv"), DataFrame(review))
    C.write_json(joinpath(dir, "session.json"), Dict{String,Any}("device" => "TC", "recording_date" => date, "rig_id" => "testcam_tetra",
        "container" => Dict{String,Any}("make" => "TestMaker", "model" => "TC-1", "serial" => serial, "width" => W, "height" => H, "fps" => 30.0, "codec" => "h264")))
    return dir
end

"""Merge rules that amend `protocol` (path), in `dir`."""
function t30_rules(dir, protocol)
    p = joinpath(dir, "merge_rules.json")
    C.write_json(p, Dict("schema_version" => C.FM2_MERGE_SCHEMA, "id" => "test", "amends" => [Dict("path" => protocol, "sha256" => C.sha256_file(protocol))]))
    return p
end

v2_scratch() do work
    W, H = 1920, 1080; fs = 96000.0
    base = C._cf_lens_prior_from_intrinsics(PIN_PRIOR; width=W, height=H)
    lens_true = C._cf_scaled_lens(base, 1.05, nothing); R_true = C._pf_rotation([0.06, -0.04, 0.03])
    rig = C.load_rig(TETRA_RIG)
    gen = joinpath(work, "preregistration_generic_v4.json")
    C.preregister_generic_v4(gen; declared_before="synthetic test", reason="synthetic test")
    rules = t30_rules(work, gen)
    s1 = t30_session(joinpath(work, "s1"), rig; lens=lens_true, R=R_true, W=W, H=H, fs=fs, c=1490.0, tag="a", date="2026-11-25", rng=MersenneTwister(11))
    s2 = t30_session(joinpath(work, "s2"), rig; lens=lens_true, R=R_true, W=W, H=H, fs=fs, c=1545.0, tag="b", date="2026-12-03", rng=MersenneTwister(12))

    @testset "two sessions, one mounting, different sound speeds" begin
        r = C.fit_constrained_v2_1_sessions_2([s1, s2]; rig=TETRA_RIG, out_dir=joinpath(work, "merged"), preregistration=gen, lens_prior=PIN_PRIOR,
            merge_rules=rules, sound_speeds_m_s=[1490.0, 1545.0])
        dep = C._cf_fit_from_dict(r["deployment_fit"]); m = r["metrics"]
        err = rad2deg(C._cf_rotation_distance(dep.R, R_true)); fscale = C._cf_lens_focal(dep.lens) / C._cf_lens_focal(base)
        println("merged fit: ", r["selected"], " rotation error ", round(err; digits=3), " deg, focal scale ", round(fscale; digits=4),
            " held-out ", round(m["heldout_reused_training_only"]["median_deg"]; digits=3))
        @test err < 0.5 && r["selected"][1:2] == "M1" && abs(fscale - 1.05) < 0.01
        @test r["merge"]["n_sessions"] == 2 && length(r["sessions"]) == 2
        @test [x["sound_speed_m_s"] for x in r["sessions"]] == [1490.0, 1545.0]
        ev = C.read_json(joinpath(work, "merged", "evaluation.json"))
        @test length(ev["per_session"]) == 2 && all(x -> x["n_heldout"] > 10, ev["per_session"])
        @test all(x -> x["v2_training_only"]["median_deg"] < 1.5, ev["per_session"])
        @test sum(x -> x["n_heldout"], ev["per_session"]) == length(ev["heldout_event_ids"])
        sel = C.read_json(joinpath(work, "merged", "selection.json"))
        @test any(b -> b >= C.FM2_BLOCK_STRIDE, sel["train_blocks"]) && any(b -> b < C.FM2_BLOCK_STRIDE, sel["train_blocks"])
        @test length(sel["inputs"]["sessions"]) == 2 && sel["merge"]["rules"]["sha256"] == C.sha256_file(rules)
        @test all(x -> x["n_folds"] > 0, sel["lobo_per_session"])
        pr = CSV.read(joinpath(work, "merged", "predictions.csv"), DataFrame)
        @test Set(pr.session) == Set([1, 2]) && all(pr.block[pr.session .== 2] .>= C.FM2_BLOCK_STRIDE) && maximum(pr.session_block) < C.FM2_BLOCK_STRIDE
        @test all(x -> x["rotation_vs_merged_deployment_deg"] < 1.0, [s["single_session_fit"] for s in r["sessions"]])
        prof = C.load_calibration_2_1(joinpath(work, "merged", "calibration_v2_1.json"))
        @test prof["valid_from"] == "2026-11-25" && prof["fit_status"] == "fitted_constrained_sessions_merged"
        @test length(prof["provenance"]["sessions"]) == 2
        # the wrong (one) sound speed for both sessions fits worse than each session's own
        r1 = C.fit_constrained_v2_1_sessions_2([s1, s2]; rig=TETRA_RIG, out_dir=joinpath(work, "merged_onec"), preregistration=gen, lens_prior=PIN_PRIOR,
            merge_rules=rules, sound_speeds_m_s=[1545.0, 1545.0])
        @test r1["metrics"]["deployment_in_sample"]["median_deg"] > m["deployment_in_sample"]["median_deg"]
        # transfer: the merged profile on each session
        r2 = C.fit_constrained_v2_1_sessions_2([s1, s2]; rig=TETRA_RIG, out_dir=joinpath(work, "merged_tr"), preregistration=gen, lens_prior=PIN_PRIOR,
            merge_rules=rules, sound_speeds_m_s=[1490.0, 1545.0], transfer_profiles=[joinpath(work, "merged", "calibration_v2_1.json")])
        t = only(r2["metrics"]["transfer"])
        @test length(t["per_session"]) == 2 && t["rotation_vs_this_session_deg"] < 0.1
    end

    @testset "one session: the merged code equals the single-session fit" begin
        a = C.fit_constrained_v2_1_session(s1; rig=TETRA_RIG, out_dir=joinpath(work, "single1"), preregistration=gen, lens_prior=PIN_PRIOR, sound_speed_m_s=1490.0)
        b = C.fit_constrained_v2_1_sessions_2([s1]; rig=TETRA_RIG, out_dir=joinpath(work, "multi1"), preregistration=gen, lens_prior=PIN_PRIOR,
            merge_rules=joinpath(work, "absent.json"), sound_speeds_m_s=[1490.0])       # one session needs no merge rules
        @test a["selected"] == b["selected"] && a["deployment_fit"] == b["deployment_fit"]
        for k in ("heldout_reused_training_only", "heldout_uncalibrated_baseline", "deployment_in_sample", "lobo_equal_block_mean_median_deg",
                  "c_sensitivity", "temporal_consensus_pm3s", "fold_stability")
            @test a["metrics"][k] == b["metrics"][k]
        end
        sa = C.read_json(joinpath(work, "single1", "selection.json")); sb = C.read_json(joinpath(work, "multi1", "selection.json"))
        @test sa["candidates"] == sb["candidates"] && sa["full_training_fit"] == sb["full_training_fit"] && sa["train_blocks"] == sb["train_blocks"]
        pa = CSV.read(joinpath(work, "single1", "predictions.csv"), DataFrame); pb = CSV.read(joinpath(work, "multi1", "predictions.csv"), DataFrame)
        @test isequal(pa, pb[:, names(pa)])
    end

    @testset "refusals" begin
        refuse(dirs, out; kw...) = try
            C.fit_constrained_v2_1_sessions_2(dirs; rig=TETRA_RIG, out_dir=joinpath(work, out), preregistration=gen, lens_prior=PIN_PRIOR,
                merge_rules=rules, kw...); "no error"
        catch e
            sprint(showerror, e)
        end
        other_cam = t30_session(joinpath(work, "cam2"), rig; lens=lens_true, R=R_true, W=W, H=H, fs=fs, c=1530.0, tag="c", date="2026-12-03", serial="TC1-0002")
        @test occursin("different cameras", refuse([s1, other_cam], "x1"))
        small = t30_session(joinpath(work, "small"), rig; lens=lens_true, R=R_true, W=1280, H=720, fs=fs, c=1530.0, tag="d", date="2026-12-03")
        @test refuse([s1, small], "x2") != "no error"
        # a session prepared with another array (rig.json in the session folder): another mounting
        moved = cp(s2, joinpath(work, "moved"))
        r5 = deepcopy(C.read_json(TETRA_RIG)); r5["array"]["sensors"][2]["position_m"] = [0.3, 0.0, 0.0]
        C.write_json(joinpath(moved, "rig.json"), r5)
        @test occursin("another hydrophone array", refuse([s1, moved], "x3"))
        # declared re-mount after the first session
        rm_rig = deepcopy(C.read_json(TETRA_RIG)); rm_rig["mount"] = Dict("remount_declared" => true, "mounted_on" => "2026-12-01")
        rmp = joinpath(work, "rig_remount.json"); C.write_json(rmp, rm_rig)
        e = try C.fit_constrained_v2_1_sessions_2([s1, s2]; rig=rmp, out_dir=joinpath(work, "x4"), preregistration=gen, lens_prior=PIN_PRIOR,
                merge_rules=rules); "no error" catch x sprint(showerror, x) end
        @test occursin("before the re-mount", e)
        @test occursin("merge rules", refuse([s1, s2], "x5"; merge_rules=joinpath(work, "absent.json")))
        other = joinpath(work, "other_protocol.json"); C.preregister_generic_v3(other; declared_before="t", reason="t")
        @test occursin("do not cover", refuse([s1, s2], "x6"; merge_rules=t30_rules(mkpath(joinpath(work, "r3")), other)))
        @test occursin("twice", refuse([s1, s1], "x7"))
    end

    @testset "runner: a CONFIG with two sessions" begin
        m = Module(:T30Runner)
        Core.eval(m, :(const ClickerCalibration = $ClickerCalibration))
        Base.include(m, joinpath(V2_REPO_ROOT, "tools", "run_clicker_fit_install_v2.jl"))
        cfg = Dict("schema_version" => "calibrate_rig/fit_install_config/1", "rig_path" => TETRA_RIG, "rig_id" => "testcam_tetra",
            "setting_id" => "p1080_30", "campaign" => "t30", "campaign_date" => "2026-12-03", "sessions" => [s1, s2],
            "lens_prior" => PIN_PRIOR, "fit_preregistration" => gen, "merge_preregistration" => rules, "sound_speeds_m_s" => [1490.0, 1545.0],
            "out_dir" => joinpath(work, "runner"), "stages" => ["fit"], "event_gate" => "none")
        p = joinpath(work, "cfg.json"); C.write_json(p, cfg)
        log = Base.invokelatest(m.run_fit_install, p)
        @test log["status"] == "done" && occursin("2 sessions together", log["stages"]["fit"]["message"])
        @test isfile(joinpath(work, "runner", "fit", "calibration_v2_1.json"))
        log2 = Base.invokelatest(m.run_fit_install, p)          # same inputs: skipped, not refitted
        @test occursin("skipped", log2["stages"]["fit"]["message"])
        cfg["sessions"] = [s1]; cfg["sound_speeds_m_s"] = [1490.0]; C.write_json(p, cfg)   # another session list: refused in place
        log3 = Base.invokelatest(m.run_fit_install, p)
        @test log3["status"] == "failed" && occursin("list of sessions", log3["message"])
        delete!(cfg, "rig_path"); cfg["sessions"] = [s1, s2]; cfg["sound_speeds_m_s"] = [1490.0, 1545.0]; cfg["out_dir"] = joinpath(work, "runner2"); C.write_json(p, cfg)
        log4 = Base.invokelatest(m.run_fit_install, p)
        @test log4["status"] == "failed" && occursin("rig file", log4["message"])
    end
end
