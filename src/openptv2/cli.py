#!/usr/bin/env python
"""
Unified command-line interface (CLI) for openptv2.

Exposes subcommands for headless tracking, runtime validation, and launching the GUI.
"""

import sys


def print_help():
    """Print the unified help message."""
    print("=" * 60)
    print("openptv2 Unified Command-Line Interface")
    print("=" * 60)
    print("Usage: openptv <command> [options]")
    print()
    print("Available Commands:")
    print("  track               Run headless batch sequence and tracking processing")
    print(
        "  benchmark-tracking  Run quantitative tracking benchmark & metrics evaluation"
    )
    print("  inspect             Inspect Zarr store data across all pipeline stages")
    print(
        "  validate            Validate the single Cython runtime on bundled test data"
    )
    print("  self-check          Run comprehensive system self-checks & diagnostics")
    print("  gui                 Launch the interactive 3D-PTV GUI")
    print("  list-trackers       List all available trackers with capabilities")
    print(
        "  recommend           Analyse a dataset and recommend a tracker & parameters"
    )
    print(
        "  preview             Run a few frames, rerunning only what a change affects\n"
        "  warmup              Auto-calibrate tracker/params on a frame window before tracking"
    )
    print(
        "  tune-dynamic        Static tracking pass -> flag under-linked steps -> "
        "write per-step overrides"
    )
    print("  benchmark           Generate datasets, sweep params, compare trackers")
    print()
    print("For help on any specific command, run:")
    print("  openptv <command> --help")
    print("=" * 60)


def main():
    """Main CLI entry point."""
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print_help()
        sys.exit(0)

    command = sys.argv[1].lower()

    if command == "track":
        # Headless batch sequence / tracking
        try:
            from openptv2.batch.pyptv_batch import main as batch_main
            from openptv2.batch.pyptv_batch import parse_command_line_args

            # Re-parse sys.argv[2:] using pyptv_batch's parser
            (
                yaml_file,
                first_frame,
                last_frame,
                mode,
                track3d,
                detection,
                correspondence,
                tracking_plugin,
                output,
            ) = parse_command_line_args(sys.argv[2:])
            from openptv2.tracking_setup import tracker_overrides_from_argv

            batch_main(
                yaml_file,
                first_frame,
                last_frame,
                mode=mode,
                track3d=track3d,
                detection_plugin=detection,
                correspondence_plugin=correspondence,
                tracking_plugin=tracking_plugin,
                output=output,
                track_overrides=tracker_overrides_from_argv(sys.argv[2:]),
            )

        except Exception as e:
            print(f"Tracking command failed: {e}")
            sys.exit(1)

    elif command == "preview":
        try:
            from openptv2.batch.preview import main as preview_main

            preview_main(sys.argv[2:])
        except Exception as e:
            print(f"Preview failed: {e}")
            sys.exit(1)

    elif command == "benchmark-tracking":
        try:
            import argparse

            from openptv2.tracking_metrics import (
                generate_synthetic_benchmark_dataset,
            )

            parser = argparse.ArgumentParser(prog="openptv benchmark-tracking")
            parser.add_argument(
                "--flow",
                choices=["vortex", "linear", "burgers"],
                default="vortex",
                help="Synthetic flow field type",
            )
            parser.add_argument(
                "--particles", type=int, default=30, help="Number of particles"
            )
            parser.add_argument(
                "--frames", type=int, default=15, help="Number of frames"
            )
            parser.add_argument(
                "--noise", type=float, default=0.15, help="Spatial noise std dev"
            )
            parser.add_argument(
                "--gaps",
                type=float,
                default=0.10,
                help="Probability of detection dropout / gap per frame",
            )
            parser.add_argument(
                "--spurious",
                type=float,
                default=0.15,
                help="Ratio of false positive ghost noise particles",
            )
            parser.add_argument(
                "--w-vel",
                type=float,
                default=0.0,
                help="Velocity continuity cost weight",
            )
            parser.add_argument(
                "--w-acc", type=float, default=0.0, help="Acceleration cost weight"
            )
            args, _ = parser.parse_known_args(sys.argv[2:])

            from openptv2.tracking_metrics import (
                run_multi_tracker_benchmark,
            )

            print(
                f"--- Running Tracking Benchmark ({args.flow.upper()} flow, {args.particles} particles, {args.frames} frames, noise={args.noise}, gaps={args.gaps}, spurious={args.spurious}) ---"
            )
            true_tracks, frame_blobs = generate_synthetic_benchmark_dataset(
                num_particles=args.particles,
                num_frames=args.frames,
                noise_std=args.noise,
                gap_probability=args.gaps,
                false_positive_ratio=args.spurious,
                flow_type=args.flow,
            )

            results = run_multi_tracker_benchmark(true_tracks, frame_blobs)

            print("=" * 105)
            print(
                f"{'Tracker Engine':<28} | {'Yield':<7} | {'Precision':<9} | {'Mean Length':<11} | {'RMS Error':<9} | {'FPS':<8} | {'Throughput':<12}"
            )
            print("-" * 105)
            for engine_name, m in results.items():
                print(
                    f"{engine_name:<28} | {m.yield_recall * 100:5.1f}% | {m.precision * 100:7.1f}% | {m.mean_track_length:9.2f} fr | {m.rms_position_error:8.4f} | {m.fps:7.1f} | {m.particles_per_sec:10.0f} p/s"
                )
            print("=" * 105)

        except Exception as e:
            print(f"Benchmark failed: {e}")
            sys.exit(1)

    elif command in ("inspect", "peek"):
        try:
            if len(sys.argv) < 3:
                print("Usage: openptv inspect <zarr_path> [--frame FRAME] [--cam CAM]")
                sys.exit(1)
            from openptv2.storage.zarr_store import inspect_zarr_store

            zarr_path = sys.argv[2]
            if "--frame" in sys.argv or "-f" in sys.argv:
                sys.argv = [sys.argv[0]] + sys.argv[2:]
                from openptv2.storage.zarr_store import main_cli

                main_cli()
            else:
                print(inspect_zarr_store(zarr_path))
        except Exception as e:
            print(f"Inspection failed: {e}")
            sys.exit(1)

    elif command == "validate":
        # Engine consistency validation tool
        try:
            # We must trick validate's argparser into parsing sys.argv[2:] instead of sys.argv
            sys.argv = [sys.argv[0]] + sys.argv[2:]
            from openptv2.validate import main as validate_main

            sys.exit(validate_main())

        except Exception as e:
            print(f"Validation command failed: {e}")
            sys.exit(1)

    elif command in ("self-check", "selfcheck", "check"):
        # System self-check and diagnostic suite
        try:
            from openptv2.self_check import main as self_check_main

            sys.exit(self_check_main(sys.argv[2:]))

        except Exception as e:
            print(f"Self-check command failed: {e}")
            sys.exit(1)

    elif command == "gui":
        # Interactive 3D-PTV GUI
        try:
            print("Launching interactive OpenPTV GUI...")
            from openptv2.gui.pyptv_gui import main as gui_main

            gui_main()

        except Exception as e:
            print(f"GUI launch failed: {e}")
            sys.exit(1)

    elif command in ("list-trackers", "list"):
        from openptv2.tracking_registry import (
            TRACKER_REGISTRY,
            print_tracker_detail,
            print_tracker_table,
        )

        if len(sys.argv) >= 3 and sys.argv[2] in ("--show", "-s"):
            name = sys.argv[3] if len(sys.argv) > 3 else ""
            if name:
                from openptv2.tracking_registry import get_tracker_info

                info = get_tracker_info(name)
                if info:
                    print(print_tracker_detail(info.name))
                else:
                    print(f"Unknown tracker: {name!r}")
                    print(f"Available: {', '.join(sorted(TRACKER_REGISTRY))}")
            else:
                print("Usage: openptv list-trackers --show <tracker_name>")
        else:
            print("\nAvailable Trackers:\n")
            print(print_tracker_table())
            print()
            print("For full details: openptv list-trackers --show <name>")

    elif command == "benchmark":
        import argparse

        parser = argparse.ArgumentParser(prog="openptv benchmark")
        sub = parser.add_subparsers(dest="action", required=True)

        p_ds = sub.add_parser("dataset", help="Generate a ground-truth dataset")
        p_ds.add_argument("out_dir")
        p_ds.add_argument("--particles", type=int, default=60)
        p_ds.add_argument("--frames", type=int, default=40)
        p_ds.add_argument("--velocity", type=float, default=1.0)
        p_ds.add_argument("--crossings", type=int, default=0)
        p_ds.add_argument("--entering", type=int, default=0)
        p_ds.add_argument("--leaving", type=int, default=0)
        p_ds.add_argument("--gap", type=float, default=0.05)
        p_ds.add_argument("--noise", type=float, default=0.02)
        p_ds.add_argument("--ghost", type=float, default=0.02)
        p_ds.add_argument("--refract", action="store_true")
        p_ds.add_argument("--seed", type=int, default=42)

        p_sw = sub.add_parser("sweep", help="Sweep a tracking parameter for a tracker")
        p_sw.add_argument("out_dir")
        p_sw.add_argument("--tracker", default="priority_segment_3d")
        p_sw.add_argument(
            "--param",
            default="dvxmax",
            choices=["dvxmax", "dvy", "dvz", "dacc", "angle"],
        )
        p_sw.add_argument(
            "--values", nargs="+", type=float, default=[1.0, 2.0, 4.0, 8.0]
        )
        p_sw.add_argument("--particles", type=int, default=60)
        p_sw.add_argument("--frames", type=int, default=30)
        p_sw.add_argument("--refract", action="store_true")
        p_sw.add_argument("--seed", type=int, default=42)

        p_cp = sub.add_parser("compare", help="Compare trackers on the same data")
        p_cp.add_argument("out_dir")
        p_cp.add_argument("--trackers", nargs="+", default=None)
        p_cp.add_argument("--particles", type=int, default=60)
        p_cp.add_argument("--frames", type=int, default=30)
        p_cp.add_argument("--refract", action="store_true")
        p_cp.add_argument("--seed", type=int, default=42)

        args, _ = parser.parse_known_args(sys.argv[2:])

        try:
            from openptv2.benchmarking.cli_benchmark import (
                cmd_compare,
                cmd_dataset,
                cmd_sweep,
            )

            if args.action == "dataset":
                cmd_dataset(
                    args.out_dir,
                    args.particles,
                    args.frames,
                    args.velocity,
                    args.crossings,
                    args.entering,
                    args.leaving,
                    args.gap,
                    args.noise,
                    args.ghost,
                    args.refract,
                    args.seed,
                )
            elif args.action == "sweep":
                cmd_sweep(
                    args.out_dir,
                    args.tracker,
                    args.param,
                    args.values,
                    args.particles,
                    args.frames,
                    args.refract,
                    args.seed,
                )
            elif args.action == "compare":
                cmd_compare(
                    args.out_dir,
                    args.trackers,
                    args.particles,
                    args.frames,
                    args.refract,
                    args.seed,
                )
        except Exception as e:
            print(f"Benchmark failed: {e}")
            sys.exit(1)

    elif command == "recommend":
        try:
            import argparse

            parser = argparse.ArgumentParser(prog="openptv recommend")
            parser.add_argument(
                "store_dir",
                nargs="?",
                default="res",
                help="Experiment root, res directory, or run.zarr store (default: res)",
            )
            parser.add_argument("--first", type=int, default=None, help="First frame")
            parser.add_argument("--last", type=int, default=None, help="Last frame")
            parser.add_argument(
                "--priority",
                choices=["speed", "accuracy", "default"],
                default="default",
                help="Optimisation priority",
            )
            parser.add_argument(
                "--require-backward",
                action="store_true",
                help="Require backward tracking support",
            )
            parser.add_argument(
                "--force",
                action="store_true",
                help="Show recommendation even if stats are incomplete",
            )
            args, _ = parser.parse_known_args(sys.argv[2:])

            from openptv2.tracking_recommender import (
                print_recommendation,
                recommend_from_files,
            )

            rec = recommend_from_files(
                args.store_dir,
                args.first or 0,
                args.last or 0,
                user_preferences={
                    "priority": args.priority,
                    "require_backward": args.require_backward,
                },
            )
            print(print_recommendation(rec))

        except Exception as e:
            print(f"Recommendation failed: {e}")
            sys.exit(1)

    elif command == "warmup":
        try:
            import argparse
            from pathlib import Path

            parser = argparse.ArgumentParser(prog="openptv warmup")
            parser.add_argument("yaml_file", help="Experiment parameters YAML")
            parser.add_argument(
                "--frames",
                type=int,
                default=25,
                help="Window size in frames, starting at the sequence's first frame (default: 25)",
            )
            parser.add_argument(
                "--max-cycles",
                type=int,
                default=3,
                help="Max tuning cycles (default: 3)",
            )
            parser.add_argument(
                "--write",
                action="store_true",
                help="Write the chosen tracker/params back into the YAML "
                "(otherwise this is a dry run: report only)",
            )
            args, _ = parser.parse_known_args(sys.argv[2:])

            import os

            from openptv2.algorithms.parameters import SequencePar
            from openptv2.batch.pyptv_batch import build_processing_experiment
            from openptv2.pipeline.ptv import _open_run_store
            from openptv2.tracking_warmup import run_warmup, write_result_to_yaml

            yaml_file = Path(args.yaml_file).resolve()
            exp_dir = yaml_file.parent
            prev_cwd = Path.cwd()
            os.chdir(exp_dir)
            try:
                seq_bounds = SequencePar.from_yaml(str(yaml_file))
                exp = build_processing_experiment(
                    yaml_file, seq_bounds.first, seq_bounds.last
                )
                store = _open_run_store(exp)

                result = run_warmup(
                    exp.cpar,
                    exp.vpar,
                    exp.track_par,
                    exp.spar,
                    exp.cals,
                    store,
                    frames=args.frames,
                    max_cycles=args.max_cycles,
                )

                print(
                    f"Warmup window: frames {result.frames[0]}-{result.frames[1]} "
                    f"({result.cycles} cycle(s))"
                )
                print(
                    f"Chosen tracker: {result.tracker}  "
                    f"(engine scores: {result.engine_scores})"
                )
                print(f"Forward/backward agreement: {result.agreement_rate:.1%}")
                print(f"Empirical noise estimate: {result.noise_estimate_mm:.3f} mm")
                print("Tuned track params:")
                for k, v in result.track_par.items():
                    print(f"  {k}: {v}")

                if args.write:
                    write_result_to_yaml(result, yaml_file)
                    print(f"\nWritten back to {yaml_file}")
                else:
                    print("\nDry run (pass --write to persist into the YAML)")
            finally:
                os.chdir(prev_cwd)
        except Exception as e:
            print(f"Warmup failed: {e}")
            sys.exit(1)

    elif command == "tune-dynamic":
        try:
            import argparse
            from pathlib import Path

            parser = argparse.ArgumentParser(prog="openptv tune-dynamic")
            parser.add_argument("yaml_file", help="Experiment parameters YAML (matching must already be in res/run.zarr)")
            parser.add_argument(
                "--window",
                type=int,
                default=5,
                help="Frames each side of a flagged step used for its local bounds (default: 5)",
            )
            parser.add_argument(
                "--threshold",
                type=float,
                default=None,
                help="Link-rate cutoff below which a step is flagged (default: auto, mean - 1 std)",
            )
            parser.add_argument(
                "--out",
                default=None,
                help="Output overrides YAML (default: dynamic_track.yaml next to yaml_file, "
                "or track.dynamic_params_file if set)",
            )
            args, _ = parser.parse_known_args(sys.argv[2:])

            from openptv2.batch.pyptv_batch import main as batch_main
            from openptv2.config.parameter_manager import ParameterManager
            from openptv2.dynamic_tracking import (
                flag_low_quality_steps,
                per_frame_link_rate,
                resolve_dynamic_params_path,
                suggest_step_overrides,
                write_dynamic_params_yaml,
            )

            yaml_file = Path(args.yaml_file).resolve()
            exp_path = yaml_file.parent

            from openptv2.config.parameter_models import require

            pm = ParameterManager()
            pm.from_yaml(yaml_file)
            seq_cfg = require("sequence", pm.parameters.get("sequence"))
            first, last = int(seq_cfg["first"]), int(seq_cfg["last"])
            track_cfg = pm.parameters.get("track", {})

            print(f"Step 1/2: running static tracking pass on {yaml_file} ...")
            batch_main(yaml_file, first, last, mode="tracking")

            from openptv2.storage import RunStore, find_existing_store

            store_path = find_existing_store(exp_path)
            assert store_path is not None, f"no run store under {exp_path}"
            store = RunStore(store_path, mode="r")
            rates = per_frame_link_rate(store, first, last)
            flagged = flag_low_quality_steps(rates, threshold=args.threshold)

            if not flagged:
                print(
                    "No steps fell below the link-rate threshold -- static "
                    "parameters look sufficient across the whole run."
                )
                sys.exit(0)

            print(f"Step 2/2: {len(flagged)} step(s) flagged as under-linked: {flagged}")
            overrides = suggest_step_overrides(
                store, flagged, first, last, window=args.window
            )

            out_path = (
                Path(args.out) if args.out else resolve_dynamic_params_path(track_cfg, exp_path)
            )
            write_dynamic_params_yaml(out_path, overrides)
            print(f"Wrote per-step overrides for {len(overrides)} step(s) to {out_path}")
            print(
                "Review/edit it, then set `track.dynamic_tracking: true` "
                f"in {yaml_file.name}"
                + (
                    f" (and `track.dynamic_params_file: {args.out}`)"
                    if args.out
                    else ""
                )
                + ", and re-run tracking."
            )

        except Exception as e:
            print(f"tune-dynamic command failed: {e}")
            sys.exit(1)

    else:
        print(f"Unknown command: '{command}'")
        print()
        print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
