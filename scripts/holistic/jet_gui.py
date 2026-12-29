"""Local launcher for calibrated 100-frame jet runs and the endpoint diagnostic."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "jet_cal"
RUNS = {
    "Sequence 6 · Holistic": "holistic",
    "Sequence 6 · Conventional": "conventional",
    "Sequence 7 · Holistic": "holistic7",
    "Sequence 7 · Conventional": "sequence7",
}


def check(run):
    import tempfile

    from .jet_check import evaluate, read, summary

    path = ROOT / run
    for f in (ROOT / "joint2").glob("cam*.tif.*"):
        if f.read_bytes() != (path / "cal" / f.name).read_bytes():
            raise ValueError(
                "Camera calibration changed. Verify the run before evaluating."
            )
    raw = read(path)
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        work = Path(tmp)
        for name in ("img", "cal", "parameters_Run1.yaml"):
            (work / name).symlink_to(path / name)
        result = summary(raw)
        result.update(evaluate(work, raw))
        csv = work / "candidates.csv"
        if not csv.exists():
            csv.write_text("frame,x_mm,y_mm,z_mm,u_cam3,v_cam3,hit,contrast\n")
        csv.replace(path / "candidates.csv")
        report = work / "endpoint.json"
        report.write_text(json.dumps(result, indent=2) + "\n")
        report.replace(path / report.name)
    print(json.dumps(result))


def main():
    from PySide6.QtCore import QProcess, QUrl
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QLabel,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    app = QApplication(sys.argv)
    w = QWidget()
    w.setWindowTitle("OpenPTV3 · Jet benchmark")
    w.setMinimumWidth(510)
    layout = QVBoxLayout(w)
    layout.setContentsMargins(22, 22, 22, 22)
    select = QComboBox()
    select.addItems(list(RUNS))
    launch = QPushButton("Open calibrated experiment in OpenPTV2")
    start = QPushButton("Run OpenPTV3 endpoint check")
    stop = QPushButton("Stop check")
    folder = QPushButton("Show experiment folder")
    message = QLabel()
    message.setWordWrap(True)
    for item in [
        QLabel("<h2>Water jet · 15 February 2019</h2>"),
        select,
        launch,
        QLabel(
            "Finish tracking before checking endpoints. This reads the saved tracks.\nCandidates are saved separately and do not change the trajectories."
        ),
        start,
        stop,
        message,
        folder,
    ]:
        layout.addWidget(item)
    proc = QProcess(w)

    def path():
        return ROOT / RUNS[select.currentText()]

    def refresh():
        f = path() / "endpoint.json"
        if not f.exists():
            message.setText("Ready to check 100 frames.")
            return
        d = json.loads(f.read_text())
        message.setText(
            f"Last check · {d['links']:,} links in {d['chains']:,} segments of 5+ frames\n"
            f"Fourth-camera hits   {d['confirmed']} / {d['accepted']} eligible predictions\n"
            f"Shifted control hits   {d['control_hits']} / {2 * d['accepted']}\n"
            "Saved in candidates.csv and endpoint.json"
        )

    def busy(active):
        for b in (launch, start, select):
            b.setEnabled(not active)
        stop.setEnabled(active)

    def run():
        busy(True)
        message.setText("Checking both ends of each track…")
        proc.start(
            sys.executable, ["-m", "scripts.holistic.jet_gui", "--check", path().name]
        )

    def done(code, status):
        busy(False)
        err = bytes(proc.readAllStandardError()).decode(errors="replace")
        proc.readAllStandardOutput()
        if code or status != QProcess.NormalExit:
            message.setText(err[-450:] or "Check stopped.")
        else:
            refresh()

    def open_gui():
        import subprocess

        subprocess.Popen(
            [
                str(Path(sys.executable).with_name("openptv2-gui")),
                str(path() / "parameters_Run1.yaml"),
            ],
            cwd=path(),
        )

    proc.finished.connect(done)
    proc.errorOccurred.connect(
        lambda _: (busy(False), message.setText(proc.errorString()))
    )
    app.aboutToQuit.connect(
        lambda: proc.kill() if proc.state() != QProcess.NotRunning else None
    )
    select.currentIndexChanged.connect(refresh)
    launch.clicked.connect(open_gui)
    start.clicked.connect(run)
    stop.clicked.connect(proc.kill)
    folder.clicked.connect(
        lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(path())))
    )
    busy(False)
    refresh()
    w.show()
    return app.exec()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check" and sys.argv[2] in RUNS.values():
        check(sys.argv[2])
    else:
        sys.exit(main())
