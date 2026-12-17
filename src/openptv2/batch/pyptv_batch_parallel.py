"""PyPTV_BATCH_PARALLEL: Parallel batch processing for 3D-PTV (http://ptv.origo.ethz.ch)

This module provides parallel batch processing capabilities for PyPTV, allowing users to
process sequences of images without the GUI interface using multiple CPU cores for improved
performance. The frame range is split into chunks that are processed concurrently.

Example:
    Command line usage:
    >>> python pyptv_batch_parallel.py experiments/exp1 10001 11001 4

    Python API usage:
    >>> from .pyptv_batch_parallel import main
    >>> main("experiments/exp1", 10001, 11001, n_processes=4)

The script expects the experiment directory to contain the standard OpenPTV
folder structure with /parameters, /img, /cal, and /res directories.

Notes:
    - Only the sequence step (detection/correspondence) is parallelized
    - Tracking is not parallelized in this implementation
    - Choose n_processes based on available CPU cores
    - Each process operates on a separate chunk of frames
"""

import logging
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, List, Tuple, Union

from openptv2.batch.pyptv_batch import (
    MODES,
    add_stage_arguments,
    build_processing_experiment,
    old_sequence_option,
    resolve_selected_plugins,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ProcessingError(Exception):
    """Custom exception for PyPTV parallel batch processing errors."""

    pass


# AttrDict removed - using direct dictionary access with Experiment object


def run_sequence_chunk(
    yaml_file: Union[str, Path],
    seq_first: int,
    seq_last: int,
    stages: dict | None = None,
    run: Any = None,
) -> Tuple[int, int]:
    """Run sequence processing for a chunk of frames in a separate process.

    The whole chunk is processed in this one process, in memory: images are
    read (and, in splitter mode, split into per-camera views without writing
    anything to disk), detection and stereo matching run, and only the
    per-frame target and rt_is result files are written.

    Args:
        yaml_file: Path to the YAML parameter file
        seq_first: First frame number in the chunk
        seq_last: Last frame number in the chunk
        stages: stage -> plugin name, detection and/or correspondence, in order
            (resolved by the parent from the YAML or the command line)
        run: The parent's run-log entry; the chunk is part of that run and
            logs nothing of its own

    Returns:
        Tuple of (seq_first, seq_last) indicating the processed range

    Raises:
        ProcessingError: If processing fails
    """
    logger.info(
        f"Worker process starting: frames {seq_first} to {seq_last} "
        f"({stages})"
    )

    try:
        yaml_file = Path(yaml_file).resolve()
        exp_path = yaml_file.parent

        # Store original working directory
        original_cwd = Path.cwd()

        # Change to experiment directory
        os.chdir(exp_path)

        proc_exp = build_processing_experiment(yaml_file, seq_first, seq_last)

        # default_naming output files are written relative to cwd
        Path("res").mkdir(exist_ok=True)

        from openptv2.pipeline.run_log import joined_run
        from openptv2.plugins import run_stage_plugin

        with joined_run(run):
            for stage, name in (stages or {"detection": "default", "correspondence": "default"}).items():
                run_stage_plugin(stage, name, proc_exp, exp_path / "plugins")

        logger.info(f"Worker process completed: frames {seq_first} to {seq_last}")
        return (seq_first, seq_last)

    except Exception as e:
        error_msg = f"Chunk processing failed for frames {seq_first}-{seq_last}: {e}"
        logger.error(error_msg)
        raise ProcessingError(error_msg)
    finally:
        # Restore original working directory
        if "original_cwd" in locals():
            os.chdir(original_cwd)


def validate_experiment_directory(exp_path: Path) -> None:
    """Validate that the experiment directory has the required structure.

    Args:
        exp_path: Path to the experiment directory

    Raises:
        ProcessingError: If required directories or files are missing
    """
    if not exp_path.exists():
        raise ProcessingError(f"Experiment directory does not exist: {exp_path}")

    if not exp_path.is_dir():
        raise ProcessingError(f"Path is not a directory: {exp_path}")

    # Check for required subdirectories. openptv2 is YAML-only at runtime, so
    # a legacy "parameters" .par directory is NOT required — parameters come
    # from the experiment YAML.
    required_dirs = ["img", "cal"]
    missing_dirs = []

    for dir_name in required_dirs:
        dir_path = exp_path / dir_name
        if not dir_path.exists():
            missing_dirs.append(dir_name)

    if missing_dirs:
        raise ProcessingError(
            f"Missing required directories in {exp_path}: {', '.join(missing_dirs)}"
        )

    # Require an experiment YAML (parameters_*.yaml), not legacy .par files.
    if not list(exp_path.glob("parameters_*.yaml")):
        raise ProcessingError(
            f"No experiment YAML (parameters_*.yaml) found in {exp_path}. "
            "openptv2 is YAML-only; convert legacy .par folders first with "
            "`python -m openptv2.gui.parameter_util legacy-to-yaml <parameters_dir>`."
        )


def validate_experiment_setup(yaml_file: Path) -> Path:
    """Validate that the YAML file exists and required directories are available.

    Args:
        yaml_file: Path to the YAML parameter file

    Returns:
        Path to the experiment directory (parent of YAML file)

    Raises:
        ProcessingError: If required files or directories are missing
    """
    if not yaml_file.exists():
        raise ProcessingError(f"YAML parameter file does not exist: {yaml_file}")

    if not yaml_file.is_file():
        raise ProcessingError(f"Path is not a file: {yaml_file}")

    if yaml_file.suffix.lower() not in [".yaml", ".yml"]:
        raise ProcessingError(f"File must have .yaml or .yml extension: {yaml_file}")

    # Get experiment directory (parent of YAML file)
    exp_path = yaml_file.parent
    return exp_path


def chunk_ranges(first: int, last: int, n_chunks: int) -> List[Tuple[int, int]]:
    """Split the frame range into n_chunks as evenly as possible.

    Args:
        first: First frame number
        last: Last frame number
        n_chunks: Number of chunks to create

    Returns:
        List of tuples containing (start_frame, end_frame) for each chunk

    Raises:
        ValueError: If parameters are invalid
    """
    if first > last:
        raise ValueError(f"First frame ({first}) must be <= last frame ({last})")

    if n_chunks < 1:
        raise ValueError(f"Number of chunks must be >= 1, got {n_chunks}")

    total_frames = last - first + 1

    if n_chunks > total_frames:
        logger.warning(
            f"Number of chunks ({n_chunks}) is greater than total frames ({total_frames}). "
            f"Using {total_frames} chunks instead."
        )
        n_chunks = total_frames

    chunk_size = total_frames // n_chunks
    remainder = total_frames % n_chunks

    ranges = []
    current_start = first

    for i in range(n_chunks):
        # Add an extra frame to the first 'remainder' chunks to distribute frames evenly
        current_chunk_size = chunk_size + (1 if i < remainder else 0)
        current_end = current_start + current_chunk_size - 1

        ranges.append((current_start, current_end))
        current_start = current_end + 1

    return ranges


def main(
    yaml_file: Union[str, Path],
    first: Union[str, int],
    last: Union[str, int],
    n_processes: int | None = 2,
    mode: str = "both",
    sequence_plugin: str | None = None,
    tracking_plugin: str | None = None,
    track_overrides: dict | None = None,
    detection_plugin: str | None = None,
    correspondence_plugin: str | None = None,
) -> None:
    """Run PyPTV parallel batch processing with modular mode support.

    Args:
        yaml_file: Path to the YAML parameter file (e.g., parameters_Run1.yaml)
        first: First frame number in the sequence
        last: Last frame number in the sequence
        n_processes: Number of parallel processes to use
        mode: Which steps to run: 'both', 'sequence', 'detect', 'match' or 'tracking'
        detection_plugin, correspondence_plugin: None uses the YAML selection
        sequence_plugin: an old combined sequence name, translated to its detection method
        tracking_plugin: Tracking plugin name; None uses the YAML
            ``plugins.selected_tracking`` selection
    Raises:
        ProcessingError: If processing fails
        ValueError: If parameters are invalid
    """
    start_time = time.time()
    try:
        # Validate and convert parameters
        yaml_file = Path(yaml_file).resolve()
        seq_first = int(first)
        seq_last = int(last)
        mode = str(mode).lower()
        if mode not in MODES:
            raise ValueError(f"Invalid mode: {mode}. Must be one of: {', '.join(MODES)}")
        if seq_first > seq_last:
            raise ValueError(
                f"First frame ({seq_first}) must be <= last frame ({seq_last})"
            )
        # Set default number of processes if not specified
        if n_processes is None:
            n_processes = multiprocessing.cpu_count()
            logger.info(f"Using default number of processes: {n_processes} (CPU count)")
        else:
            n_processes = int(n_processes)
        if n_processes < 1:
            raise ValueError(f"Number of processes must be >= 1, got {n_processes}")
        max_processes = multiprocessing.cpu_count()
        if n_processes > max_processes:
            logger.warning(
                f"Requested {n_processes} processes, but only {max_processes} CPUs available. "
                f"Consider using fewer processes for optimal performance."
            )
        logger.info(f"Starting parallel batch processing with YAML file: {yaml_file}")
        logger.info(f"Frame range: {seq_first} to {seq_last}")
        logger.info(f"Number of processes: {n_processes}")
        logger.info(f"Mode: {mode}")
        # Validate YAML file and experiment setup
        exp_path = validate_experiment_setup(yaml_file)
        logger.info(f"Experiment directory: {exp_path}")

        # Resolve the plugin selection once (CLI wins, else the YAML
        # plugins.selected_* saved by the GUI) and pass NAMES to the
        # workers — plugin instances never cross process boundaries.
        # Command-line values that differ from the YAML are written into it
        # first, once, here in the parent -- never by the workers.
        from openptv2.config.overrides import write_overrides
        from openptv2.config.parameter_manager import ParameterManager

        detection_plugin = old_sequence_option(sequence_plugin, detection_plugin, yaml_file)
        overrides = write_overrides(
            yaml_file,
            tracker=tracking_plugin,
            detection_plugin=detection_plugin,
            correspondence_plugin=correspondence_plugin,
            first=seq_first,
            last=seq_last,
            track=track_overrides,
        )
        for key, change in overrides.changes.items():
            logger.info(f"YAML {yaml_file.name}: {key}: {change['old']!r} -> {change['new']!r}")
        for note in overrides.notes:
            logger.info(f"Note: {note}")

        pm = ParameterManager()
        pm.from_yaml(yaml_file)
        names = dict(zip(("detection", "correspondence", "tracking"), resolve_selected_plugins(
            pm, detection_plugin, correspondence_plugin, tracking_plugin)))
        steps = list(MODES[mode])
        matching = {stage: names[stage] for stage in steps if stage != "tracking"}
        logger.info(f"Plugins: {', '.join(f'{s}={names[s]}' for s in steps)}")
        # One run in the run log, written by this process only: the workers'
        # stages join it (fork) and the tracking step's run_batch joins it.
        from openptv2.pipeline.run_log import current_run, logged_run
        from openptv2.storage.run_store import store_target

        with logged_run(
            yaml_file,
            source="batch",
            steps=steps,
            params=pm.parameters,
            frames=(seq_first, seq_last),
            plugins={stage: names[stage] for stage in steps},
            store=store_target(yaml_file),
            execution={"mode": mode, "processes": n_processes},
            overrides=overrides,
        ):
            # Create results directory if it doesn't exist
            res_path = exp_path / "res"
            if not res_path.exists():
                logger.info("Creating 'res' directory")
                res_path.mkdir(parents=True, exist_ok=True)
            # Run sequence step in parallel if requested
            if matching:
                # the tracking results the sequence step makes stale go once,
                # here, before the workers write (decision 13)
                from openptv2.plugins.loader import clear_stale_for_sequence
                from openptv2.storage import RunStore, find_existing_store

                existing = find_existing_store(yaml_file)
                if existing is not None:
                    store = RunStore(existing, mode="a")
                    clear_stale_for_sequence(store, current_run())
                    if "detection" in matching and matching["detection"] != "existing":
                        store.clear_matching(range(seq_first, seq_last + 1))  # once, not in the workers
                else:
                    # Create the store once, here, serially: workers opening
                    # a brand-new store at the same moment race on root/meta
                    # zarr.json creation (Windows PermissionError), which
                    # per-write retries in the workers cannot fully prevent.
                    from openptv2.storage.run_store import store_target

                    RunStore(store_target(yaml_file), mode="a")
                if "detection" in matching and matching["detection"] != "existing":
                    # the median background (masking.median_background) once, here: workers building it at the
                    # same moment would write the same files
                    from openptv2.background import ensure_background

                    ensure_background(pm)
                ranges = chunk_ranges(seq_first, seq_last, n_processes)
                logger.info(f"Frame chunks: {ranges}")
                successful_chunks = 0
                failed_chunks = 0
                # Use 'fork' on Unix-like systems to avoid pytest execution/import issues in spawned processes
                import platform

                start_method = "fork" if platform.system() != "Windows" else "spawn"
                ctx = multiprocessing.get_context(start_method)
                with ProcessPoolExecutor(
                    max_workers=n_processes, mp_context=ctx
                ) as executor:
                    future_to_range = {
                        executor.submit(
                            run_sequence_chunk,
                            yaml_file,
                            chunk_first,
                            chunk_last,
                            matching,
                            current_run(),
                        ): (chunk_first, chunk_last)
                        for chunk_first, chunk_last in ranges
                    }
                    for future in as_completed(future_to_range):
                        chunk_range = future_to_range[future]
                        try:
                            result = future.result()
                            logger.info(
                                f"✓ Completed chunk: frames {result[0]} to {result[1]}"
                            )
                            successful_chunks += 1
                        except Exception as e:
                            logger.error(
                                f"✗ Failed chunk: frames {chunk_range[0]} to {chunk_range[1]} - {e}"
                            )
                            failed_chunks += 1
                total_chunks = len(ranges)
                elapsed_time = time.time() - start_time
                logger.info("Parallel sequence processing completed:")
                logger.info(f"  Total chunks: {total_chunks}")
                logger.info(f"  Successful: {successful_chunks}")
                logger.info(f"  Failed: {failed_chunks}")
                logger.info(f"  Total processing time: {elapsed_time:.2f} seconds")
                if failed_chunks > 0:
                    raise ProcessingError(
                        f"{failed_chunks} out of {total_chunks} chunks failed"
                    )
            # Run tracking step if requested (serial, for now)
            if "tracking" in steps:
                logger.info("Starting tracking step (serial, not parallelized)")
                try:
                    from .pyptv_batch import run_batch

                    run_batch(
                        yaml_file,
                        seq_first,
                        seq_last,
                        mode="tracking",
                        # already written into the YAML above: pass nothing,
                        # or a name resolved from the YAML would be written back
                        # as if the command line had given it
                    )
                    logger.info("Tracking step completed successfully.")
                except Exception as e:
                    logger.error(f"Tracking step failed: {e}")
                    raise ProcessingError(f"Tracking step failed: {e}")
    except (ValueError, ProcessingError) as e:
        logger.error(f"Parallel processing failed: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during parallel processing: {e}")
        raise ProcessingError(f"Unexpected error: {e}")


def parse_command_line_args():
    """Parse and validate command line arguments for pyptv_batch_parallel.py.
    Returns:
        Tuple of (yaml_file_path, first_frame, last_frame, n_processes, mode,
        sequence_plugin, tracking_plugin)
    Raises:
        ValueError: If arguments are invalid
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="PyPTV parallel batch processing. Supports running only sequence, only tracking, or both."
    )
    parser.add_argument("yaml_file", type=str, help="Path to YAML parameter file.")
    parser.add_argument("first_frame", type=int, help="First frame number.")
    parser.add_argument("last_frame", type=int, help="Last frame number.")
    parser.add_argument("n_processes", type=int, help="Number of parallel processes.")
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=list(MODES),
        help="Which steps to run: both (default), sequence, or tracking.",
    )
    add_stage_arguments(parser)
    from openptv2.tracking_setup import add_tracker_arguments

    add_tracker_arguments(parser)    # --tracker, --direction, --holistic-rounds (docs/trackers.md)
    parser.add_argument(
        "--debug-mode",
        action="store_true",
        help="Deprecated compatibility flag. Ignored in the single-engine runtime.",
    )
    args = parser.parse_args()

    if args.debug_mode:
        print(
            "Ignoring legacy debug-mode flag; openptv2 now uses a single "
            "Cython 3 runtime."
        )

    yaml_file = Path(args.yaml_file).resolve()
    first_frame = args.first_frame
    last_frame = args.last_frame
    n_processes = args.n_processes
    mode = args.mode
    return (
        yaml_file,
        first_frame,
        last_frame,
        n_processes,
        mode,
        args.sequence_plugin,
        args.tracking_plugin,
        args.detection,
        args.correspondence,
    )


if __name__ == "__main__":
    """Entry point for command line execution.

    Command line usage:
        python pyptv_batch_parallel.py <yaml_file> <first_frame> <last_frame> <n_processes> [--mode both|sequence|tracking]

    Example:
        python pyptv_batch_parallel.py tests/test_cavity/parameters_Run1.yaml 10000 10004 4 --mode both

    Python API usage:
        from .pyptv_batch_parallel import main
        main("tests/test_cavity/parameters_Run1.yaml", 10000, 10004, n_processes=4, mode="both")
    """
    try:
        logger.info("Starting PyPTV parallel batch processing")
        logger.info(f"Command line arguments: {sys.argv}")
        (
            yaml_file,
            first_frame,
            last_frame,
            n_processes,
            mode,
            sequence_plugin,
            tracking_plugin,
            detection,
            correspondence,
        ) = parse_command_line_args()
        from openptv2.tracking_setup import tracker_overrides_from_argv

        main(
            yaml_file,
            first_frame,
            last_frame,
            n_processes,
            mode,
            sequence_plugin=sequence_plugin,
            tracking_plugin=tracking_plugin,
            detection_plugin=detection,
            correspondence_plugin=correspondence,
            track_overrides=tracker_overrides_from_argv(),
        )
        logger.info("Parallel batch processing completed successfully")
    except (ValueError, ProcessingError) as e:
        logger.error(f"Parallel batch processing failed: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)
