"""Reproducible D3 clicker calibration; inclusion never starts a workflow."""
module ClickerCalibration
using CSV, DataFrames, JSON, SHA, Dates, Statistics, LinearAlgebra, Random
using Optim, DSP, FFTW, WAV, Peaks, HDF5
include("support.jl")
include("prepare.jl")
include("sync_eligibility.jl")
include("physical_fit.jl")
include("srp_review.jl")
include("method_refinement.jl")
include("workflow.jl")
include("event_projection.jl")
include("full_workflow.jl")
export run_clicker_calibration, prepare_device, fit_device, project_tdoas, project_angles
export load_calibration, request_annotations, render_review, run_estimator_review
export refine_calibration, estimate_method_tdoas
export review_sync_eligibility, render_diagnostics
export prepare_fit_annotation_input
export predeclare_observation_policy
export project_calibration_events
export run_full_clicker_calibration
include("camera_identity.jl")
include("calibration_v2.jl")
export CalibrationV2, load_calibration_2, validate_calibration_2, CLICKER_SITE_SOUND_SPEED_M_S
include("folder_sync.jl")
export fit_folder_sync_affine, video_time_from_recorder
include("constrained_fit.jl")
export fit_constrained_v2, fit_constrained_v2_session, preregister_constrained_v2, preregister_constrained_v2_amendment, constrained_v2_protocol, constrained_v2_protocol_v2, constrained_v2_protocol_v3, constrained_v2_protocol_v4, constrained_v2_protocol_v5, constrained_v2_protocol_v6, write_calibration_v2, calibration_v2_profile
include("array_model.jl")   # T20; before prepare_generic.jl, which uses ArrayModel
include("sound_speed.jl")
export sound_speed_water, sound_speed_mackenzie, sound_speed_fresh
include("prepare_v2.jl")
export prepare_session_v2, prepare_sessions_v2, p2_cross_device_match, p2_write_estimator_review
include("image_circle.jl")
include("profile_registry.jl")
include("calibration_v2_1.jl")
include("profile_registry_v2_1.jl")
include("fit_v2_1.jl")
include("fit_generic_2.jl")    # T29: generic-rig fit protocol (preregistration_generic_v1) and gate
include("fit_multi_2.jl")      # T30c: merged multi-session fit (several sealed sessions, one mounting)
export fit_constrained_v2_1_sessions_2
export constrained_v2_protocol_generic_v1, preregister_generic_v1, constrained_v2_protocol_generic_v2, preregister_generic_v2,
    constrained_v2_protocol_generic_v3, preregister_generic_v3,
    constrained_v2_protocol_generic_v4, preregister_generic_v4
include("pixel_status_2.jl")   # T17: per-click status reasons
include("acceptance_v2.jl")    # T17: pre-registered acceptance criteria
include("install_v2.jl")       # T17: never-overwrite auto-install (needs profile_registry*.jl)
# after array_model.jl: prepare_generic uses ArrayModel
include("prepare_generic.jl")
include("sync_generic_2.jl")    # T29: sync tone and per-recording sync
export prepare_session_generic, prepare_sessions_generic, pg_sync_from_marks, pg_sync_from_offset, pg_write_estimator_review, pg_write_precheck
export ArrayModel, load_rig, validate_rig, rig_array, rig_preset_path, array_from_profile, delays_to_direction, click_quality, angle_gain_deg_per_sample, load_calibration_2_1, validate_calibration_2_1, lift_calibration_2_0, profile_projector, project_tdoas_2_1, project_angles_2_1, write_calibration_v2_1, calibration_v2_1_profile, select_profile_v2_1, load_registry_v2_1, fit_constrained_v2_1_session
end
