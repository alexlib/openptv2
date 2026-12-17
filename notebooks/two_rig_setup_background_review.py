import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def imports():
    import contextlib
    import io
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return Path, contextlib, io, mo, np, plt


@app.cell
def intro(mo):
    mo.md(r"""
    # Two-rig setup: how good is the median background?

    For each rig, one random frame per camera: the **original** frame, its **median background** (per pixel, the median of 60 frames spread through the whole recording, `openptv2.background`), and the **frame minus the background**. Original and background share one grey scale; the subtracted image is stretched (0 to its 99.9th percentile) because what is left is faint. Press the button for another random frame.
    """)


@app.cell
def rig_inputs(mo):
    _args = mo.cli_args()
    rig_yaml_1 = mo.ui.text(value=str(_args.get("rig1", "")), label="cameras 1-4: parameters YAML", full_width=True)
    rig_yaml_2 = mo.ui.text(value=str(_args.get("rig2", "")), label="cameras 5-8: parameters YAML", full_width=True)
    mo.vstack([mo.md("Start with `marimo edit <this notebook> -- --rig1 <rig 1 YAML> --rig2 <rig 2 YAML>`, "
                     "or paste the two paths here:"), rig_yaml_1, rig_yaml_2])
    return rig_yaml_1, rig_yaml_2


@app.cell
def rigs(Path, mo, rig_yaml_1, rig_yaml_2):
    mo.stop(not (rig_yaml_1.value and rig_yaml_2.value), mo.md("*Give the parameter YAML of both rigs above.*"))
    rigs = {
        "cameras 1-4": Path(rig_yaml_1.value).expanduser().resolve(),
        "cameras 5-8": Path(rig_yaml_2.value).expanduser().resolve(),
    }
    return (rigs,)


@app.cell
def backgrounds(contextlib, io, mo, rigs):
    from openptv2.background import build_backgrounds, recording_frames, subtract_background
    from openptv2.config.parameter_manager import ParameterManager


    def load_rig(yaml_path):
        """The rig's parameters, its median backgrounds (one per camera) and the frames of its recording."""
        pm = ParameterManager()
        with contextlib.redirect_stdout(io.StringIO()):
            pm.from_yaml(yaml_path)
            backgrounds, used = build_backgrounds(pm, log=lambda _m: None)
        return {"pm": pm, "yaml": yaml_path, "backgrounds": backgrounds, "used": used, "frames": recording_frames(pm)}


    with mo.status.spinner("Building the median backgrounds (60 frames per camera, both rigs)..."):
        rig_data = {name: load_rig(path) for name, path in rigs.items()}
    mo.md("  \n".join(f"**{name}**: background from {len(r['used'])} frames of {r['frames'][0]}..{r['frames'][-1]}" for name, r in rig_data.items()))
    return rig_data, subtract_background


@app.cell
def controls(mo):
    new_frame = mo.ui.button(label="Another random frame", value=0, on_click=lambda count: count + 1)
    zoom = mo.ui.dropdown({"whole image": 0, "800 px": 800, "400 px": 400, "200 px": 200}, value="whole image",
                          label="show (zoom: where the bubbles are densest)")
    mo.hstack([new_frame, zoom], justify="start")
    return new_frame, zoom


@app.cell
def pick(contextlib, io, new_frame, np, rig_data):
    from openptv2.pipeline.ptv import _ParamView, read_frame_images


    def read_frame(rig, frame):
        """One frame of every camera of a rig, read as the sequence step reads it (no background, no high-pass)."""
        pm = rig["pm"]
        bases = [b if b == "---" else str(rig["yaml"].parent / b) for b in pm.get_parameter("sequence")["base_name"]]
        view = _ParamView(ptv=pm.get_parameter("ptv") or {}, masking={})
        with contextlib.redirect_stdout(io.StringIO()):
            return [np.asarray(im, np.uint8) for im in read_frame_images(view, bases, len(bases), frame)]


    def pick(rig, rng):
        """A random frame of the recording that every camera can read (a truncated file is skipped)."""
        for _ in range(20):
            frame = int(rng.choice(rig["frames"]))
            try:
                return frame, read_frame(rig, frame)
            except (OSError, ValueError):
                continue
        raise RuntimeError("no readable frame found")


    rng = np.random.default_rng(1000 + new_frame.value)
    picked = {name: pick(rig, rng) for name, rig in rig_data.items()}
    return (picked,)


@app.cell
def review_figure(np, picked, plt, rig_data, subtract_background, zoom):
    from scipy.ndimage import uniform_filter


    def review_figure(name):
        """Per camera: the original frame, its background (same grey scale) and the frame minus the background."""
        rig = rig_data[name]
        frame, images = picked[name]
        first_cam = 1 if name.startswith("cameras 1") else 5
        fig, axs = plt.subplots(len(images), 3, figsize=(15, 4.1 * len(images)))
        for c, (raw, bg) in enumerate(zip(images, rig["backgrounds"], strict=True)):
            sub = subtract_background(raw, bg)
            if zoom.value:
                half = zoom.value // 2
                dense = uniform_filter(sub.astype(np.float32), zoom.value)  # where most light is left: the bubbles
                cy, cx = np.unravel_index(int(np.argmax(dense)), dense.shape)
                y0 = min(max(cy - half, 0), raw.shape[0] - zoom.value)
                x0 = min(max(cx - half, 0), raw.shape[1] - zoom.value)
                sl = (slice(y0, y0 + zoom.value), slice(x0, x0 + zoom.value))
                where = f", x {x0}..{x0 + zoom.value}, y {y0}..{y0 + zoom.value}"
            else:
                sl, where = (slice(None), slice(None)), ""
            lo, hi = np.percentile(raw[sl], [1, 99.5])
            top = max(float(np.percentile(sub[sl], 99.9)), 1.0)
            for col, (img, title, vmin, vmax) in enumerate((
                    (raw, "original", lo, hi), (bg, "median background", lo, hi),
                    (sub, f"original - background (0..{top:.0f})", 0, top))):
                ax = axs[c, col]
                ax.imshow(img[sl], cmap="gray", vmin=vmin, vmax=max(vmax, vmin + 1), interpolation="nearest")
                ax.set_title(f"camera {first_cam + c}, frame {frame}: {title}{where}", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.tight_layout()
        return fig

    return (review_figure,)


@app.cell
def rig_1_4(review_figure):
    review_figure("cameras 1-4")


@app.cell
def rig_5_8(review_figure):
    review_figure("cameras 5-8")


if __name__ == "__main__":
    app.run()
