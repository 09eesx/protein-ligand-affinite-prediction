"""
NEO-DOCK Viewer Widget  -  v2
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

try:
    from PyQt5.QtCore import QObject, QThread, QTimer, QUrl, pyqtSignal
    from PyQt5.QtWebEngineWidgets import QWebEngineView
    from PyQt5.QtWidgets import QVBoxLayout, QWidget
    PYQT_VERSION = 5
except ImportError:
    try:
        from PyQt6.QtCore import QObject, QThread, QTimer, QUrl, pyqtSignal
        from PyQt6.QtWebEngineWidgets import QWebEngineView
        from PyQt6.QtWidgets import QVBoxLayout, QWidget
        PYQT_VERSION = 6
    except ImportError:
        raise ImportError(
            "PyQt5 veya PyQt6 kurulu olmali.\n"
            "pip install PyQt5 PyQtWebEngine"
        )

MODULE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = MODULE_DIR.parents[2]
VIEWER_HTML = PROJECT_ROOT / "web" / "public" / "viewer-studio" / "molecular.html"

DEFAULT_STRUCTURE_ROOT = PROJECT_ROOT / "datasets" / "raw" / "PDBbind_v2020_refined" / "refined-set"
DEFAULT_TEST_PT = PROJECT_ROOT / "datasets" / "processed" / "dataset_pdbbind_refined" / "processed_data" / "final" / "pdbbind_refined_dataset.pt"
DEFAULT_TEST_PT_POSE = PROJECT_ROOT / "datasets" / "processed" / "dataset_pdbbind_refined" / "processed_data" / "final_pose" / "pdbbind_refined_dataset.pt"
DEFAULT_TEST_MODEL = PROJECT_ROOT / "artifacts" / "models" / "saved_models" / "gat_benchmark_best.pt"
DEFAULT_TEST_PDB = DEFAULT_STRUCTURE_ROOT / "10gs" / "10gs_protein.pdb"
DEFAULT_TEST_LIG = DEFAULT_STRUCTURE_ROOT / "10gs" / "10gs_ligand.sdf"
DEFAULT_MEDICAL_METADATA_JSON = PROJECT_ROOT / "artifacts" / "exports" / "pdbbind_medical_results_top.json"
DEFAULT_MEDICAL_METADATA_CSV = PROJECT_ROOT / "artifacts" / "exports" / "pdbbind_medical_results_top.csv"


def load_medical_metadata_index() -> dict[str, dict[str, str]]:
    if DEFAULT_MEDICAL_METADATA_JSON.exists():
        with DEFAULT_MEDICAL_METADATA_JSON.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        index = {}
        for pdb_id, record in payload.items():
            normalized = {
                key: "" if value is None else str(value)
                for key, value in (record or {}).items()
            }
            normalized["pdb_id"] = normalized.get("pdb_id") or str(pdb_id)
            index[str(pdb_id).upper()] = normalized
        return index

    if DEFAULT_MEDICAL_METADATA_CSV.exists():
        with DEFAULT_MEDICAL_METADATA_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            index = {}
            for row in reader:
                normalized = {
                    key: "" if value is None else str(value)
                    for key, value in (row or {}).items()
                }
                pdb_id = normalized.get("pdb_id", "").upper().strip()
                if pdb_id:
                    index[pdb_id] = normalized
            return index

    return {}


def discover_model_checkpoints(model_dir: Path) -> list[Path]:
    if not model_dir.exists():
        return []
    return sorted(model_dir.glob("*_best.pt"))


def model_dataset_path(model_path: Path) -> Path:
    stem = model_path.stem.lower()
    if stem.startswith("egnn_run"):
        return DEFAULT_TEST_PT_POSE
    return DEFAULT_TEST_PT


def model_label(model_path: Path) -> str:
    stem = model_path.stem
    if stem == "egnn_run1_best":
        return "EGNN REAL POS"
    return stem.replace("_benchmark_best", "").replace("_best", "").replace("_", " ").upper()


def _can_import_torch(python_exe: Path) -> bool:
    try:
        result = subprocess.run(
            [str(python_exe), "-c", "import torch"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return result.returncode == 0
    except Exception:
        return False


def _candidate_pythons():
    candidates = []
    if os.environ.get("NEO_DOCK_PYTHON"):
        candidates.append(Path(os.environ["NEO_DOCK_PYTHON"]))
    candidates.append(Path(sys.executable))
    if os.environ.get("CONDA_PREFIX"):
        candidates.append(Path(os.environ["CONDA_PREFIX"]) / "python.exe")

    user = Path(os.environ.get("USERPROFILE", "C:/Users/RDC Partner"))
    for env_name in ["neo_dock", "base"]:
        candidates += [
            user / "miniconda3" / "envs" / env_name / "python.exe",
            user / "anaconda3" / "envs" / env_name / "python.exe",
            Path("C:/Dev/miniconda3/envs") / env_name / "python.exe",
        ]

    seen = set()
    unique = []
    for path in candidates:
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def resolve_inference_python() -> str:
    for path in _candidate_pythons():
        if path.exists() and _can_import_torch(path):
            return str(path)
    checked = [str(path) for path in _candidate_pythons()]
    raise RuntimeError(
        "Torch yuklu Python bulunamadi.\nKontrol edilenler: " + ", ".join(checked)
    )


class InferenceWorker(QObject):
    result_ready = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        pt_path,
        model_path,
        sample_index,
        extra_args=None,
        return_attention=False,
        structure_root=None,
        attention_dir=None,
    ):
        super().__init__()
        self.pt_path = pt_path
        self.model_path = model_path
        self.sample_index = sample_index
        self.extra_args = extra_args or []
        self.return_attention = return_attention
        self.structure_root = structure_root
        self.attention_dir = attention_dir or str(PROJECT_ROOT / "attention_maps")
        self.python_exe = resolve_inference_python()

    def run(self):
        cmd = [
            self.python_exe,
            "-m",
            "python.inference.viewer_ui.infer_binding",
            "--pt-path",
            self.pt_path,
            "--model-path",
            self.model_path,
            "--sample-index",
            str(self.sample_index),
            "--output-format",
            "json",
        ]
        if self.return_attention:
            cmd += [
                "--return-attention",
                "--attention-dir",
                self.attention_dir,
            ]
            if self.structure_root:
                cmd += ["--structure-root", str(self.structure_root)]
        cmd += self.extra_args

        try:
            env = os.environ.copy()
            env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=180,
                cwd=str(PROJECT_ROOT),
                env=env,
            )
            if result.returncode != 0:
                self.error_occurred.emit(result.stderr or "Inference basarisiz.")
                return
            self.result_ready.emit(result.stdout.strip())
        except subprocess.TimeoutExpired:
            self.error_occurred.emit("Inference zaman asimi (180s).")
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class NeoDockViewerWidget(QWidget):
    sample_change_requested = pyqtSignal(int)
    model_change_requested = pyqtSignal(str)

    def __init__(self, parent=None, structure_root=None, return_attention: bool = False):
        super().__init__(parent)
        self._structure_root = Path(structure_root) if structure_root else DEFAULT_STRUCTURE_ROOT
        self._return_attention = return_attention
        self._metadata_index = load_medical_metadata_index()
        self._loaded = False
        self._pending_pdb = None
        self._pending_result = None
        self._thread = None
        self._worker = None
        self._last_json = None
        self._total_graphs = None
        self._model_options = []
        self._selected_model_path: Optional[str] = None
        self._model_dataset_map: dict[str, str] = {}
        self._setup_ui()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(300)
        self._poll_timer.timeout.connect(self._poll_sample_request)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.web = QWebEngineView()
        self.web.setMinimumSize(700, 500)
        self.web.loadFinished.connect(self._on_load_finished)
        self.web.load(QUrl.fromLocalFile(str(VIEWER_HTML)))
        layout.addWidget(self.web)

    def _on_load_finished(self, ok: bool):
        if not ok:
            print("[NeoDockViewer] HTML yuklenemedi:", VIEWER_HTML)
            return
        self._loaded = True
        self._poll_timer.start()

        if self._pending_pdb:
            self._exec_load_pdb(*self._pending_pdb)
            self._pending_pdb = None
        if self._pending_result:
            self._exec_show_result(self._pending_result)
            self._pending_result = None
        if self._model_options:
            self._sync_model_options()

    def load_pdb(self, protein_path: str, pdb_id: str = "", ligand_path: str | None = None):
        args = (protein_path, pdb_id, ligand_path)
        if not self._loaded:
            self._pending_pdb = args
        else:
            self._exec_load_pdb(*args)

    def show_result(self, json_string: str):
        if not self._loaded:
            self._pending_result = json_string
            return
        self._exec_show_result(json_string)

    def run_inference(self, pt_path: str, model_path: str, sample_index: int, extra_args=None):
        if self._thread_running():
            return
        wants_attention = self._return_attention and Path(model_path).stem.lower().startswith("gat")
        try:
            self._worker = InferenceWorker(
                pt_path,
                model_path,
                sample_index,
                extra_args,
                return_attention=wants_attention,
                structure_root=str(self._structure_root),
            )
        except RuntimeError as exc:
            print("[NeoDockViewer]", exc)
            return

        self._thread = QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.result_ready.connect(self._on_result)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.result_ready.connect(self._thread.quit)
        self._worker.error_occurred.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def set_total_graphs(self, total: int):
        self._total_graphs = total
        if self._loaded:
            self.web.page().runJavaScript(f"setSampleMeta({0}, {total});")

    def set_available_models(self, model_paths, selected_model_path: Optional[str] = None):
        options = []
        dataset_map = {}
        for model_path in model_paths:
            model_path = Path(model_path)
            model_value = str(model_path)
            dataset_map[model_value] = str(model_dataset_path(model_path))
            options.append(
                {
                    "label": model_label(model_path),
                    "value": model_value,
                }
            )
        self._model_options = options
        self._model_dataset_map = dataset_map
        if selected_model_path is not None:
            self._selected_model_path = str(selected_model_path)
        elif options and self._selected_model_path is None:
            self._selected_model_path = options[0]["value"]

        if self._loaded:
            self._sync_model_options()

    def set_selected_model(self, model_path: str):
        self._selected_model_path = str(model_path)
        if self._loaded and self._model_options:
            self._sync_model_options()

    def _sync_model_options(self):
        payload = json.dumps(self._model_options)
        selected = json.dumps(self._selected_model_path or "")
        self.web.page().runJavaScript(f"setModelOptions({payload}, {selected});")

    def _resolve_pdb_paths(self, sample_pdb: str):
        if not sample_pdb:
            return None, None
        base = self._structure_root / sample_pdb
        protein_path = base / f"{sample_pdb}_protein.pdb"
        ligand_path = base / f"{sample_pdb}_ligand.sdf"
        return (
            str(protein_path) if protein_path.exists() else None,
            str(ligand_path) if ligand_path.exists() else None,
        )

    def _exec_load_pdb(self, protein_path, pdb_id, ligand_path=None):
        protein_url = QUrl.fromLocalFile(os.path.abspath(protein_path)).toString()
        ligand_url = QUrl.fromLocalFile(os.path.abspath(ligand_path)).toString() if ligand_path else ""
        safe_id = (pdb_id or os.path.basename(protein_path)).replace("'", "\\'")
        self.web.page().runJavaScript(
            f"loadPDB('{protein_url}', '{safe_id}', '{ligand_url}');"
        )

    def _exec_show_result(self, json_string: str):
        merged_json = json_string
        try:
            data = json.loads(json_string)
            sample_pdb = data.get("sample_pdb")
            if sample_pdb:
                medical_metadata = self._metadata_index.get(str(sample_pdb).upper())
                if medical_metadata:
                    data["medical_metadata"] = medical_metadata
            if sample_pdb:
                protein_path, ligand_path = self._resolve_pdb_paths(sample_pdb)
                if protein_path:
                    self._exec_load_pdb(protein_path, sample_pdb, ligand_path)
                else:
                    print(f"[NeoDockViewer] PDB bulunamadi: {sample_pdb} -> {self._structure_root / sample_pdb}")

            graph_count = data.get("graph_count")
            sample_index = data.get("sample_index", 0)
            if graph_count is not None:
                self.web.page().runJavaScript(f"setSampleMeta({int(sample_index)}, {int(graph_count)});")
            merged_json = json.dumps(data, ensure_ascii=False)
        except Exception as exc:
            print("[NeoDockViewer] PDB cozumleme hatasi:", exc)
            merged_json = json_string

        self._last_json = merged_json
        safe = merged_json.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "")
        self.web.page().runJavaScript(f"showResult('{safe}');")

    def _poll_sample_request(self):
        self.web.page().runJavaScript(
            "(function(){ var v=window._pendingSampleIndex; window._pendingSampleIndex=undefined; return v; })()",
            self._handle_pending_sample,
        )
        self.web.page().runJavaScript(
            "(function(){ var v=window._pendingModelValue; window._pendingModelValue=undefined; return v; })()",
            self._handle_pending_model,
        )

    def _handle_pending_sample(self, idx):
        if idx is None:
            return
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            return
        self.sample_change_requested.emit(idx)

    def _handle_pending_model(self, model_path):
        if not model_path:
            return
        self._selected_model_path = str(model_path)
        self.model_change_requested.emit(self._selected_model_path)

    def _thread_running(self) -> bool:
        if self._thread is None:
            return False
        try:
            return self._thread.isRunning()
        except RuntimeError:
            self._thread = None
            self._worker = None
            return False

    def _cleanup_thread(self):
        self._thread = None
        self._worker = None

    def _on_result(self, json_str: str):
        self.show_result(json_str)

    def _on_error(self, msg: str):
        print("[NeoDockViewer] Inference hatasi:", msg)


def main():
    app_mod = "PyQt5.QtWidgets" if PYQT_VERSION == 5 else "PyQt6.QtWidgets"
    import importlib

    QtWidgets = importlib.import_module(app_mod)
    QApplication = QtWidgets.QApplication
    QHBoxLayout = QtWidgets.QHBoxLayout
    QMainWindow = QtWidgets.QMainWindow
    QPushButton = QtWidgets.QPushButton

    app = QApplication(sys.argv)
    win = QMainWindow()
    win.setWindowTitle("NEO-DOCK — Molecular Binding Affinity Viewer")
    win.setMinimumSize(900, 600)
    win.resize(1100, 740)

    central = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(central)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    viewer = NeoDockViewerWidget(
        structure_root=DEFAULT_STRUCTURE_ROOT,
        return_attention=True,
    )
    layout.addWidget(viewer)

    current_state = {
        "pt_path": str(DEFAULT_TEST_PT),
        "model_path": str(DEFAULT_TEST_MODEL),
    }
    available_models = discover_model_checkpoints(PROJECT_ROOT / "artifacts" / "models" / "saved_models")
    viewer.set_available_models(available_models, selected_model_path=current_state["model_path"])

    def current_sample_index() -> int:
        if not viewer._last_json:
            return 0
        try:
            return int(json.loads(viewer._last_json).get("sample_index", 0))
        except Exception:
            return 0

    def on_sample_change(idx: int):
        print(f"[Test] Sample degisti: {idx}")
        viewer.run_inference(current_state["pt_path"], current_state["model_path"], idx)

    viewer.sample_change_requested.connect(on_sample_change)

    def on_model_change(model_path: str):
        current_state["model_path"] = model_path
        selected_dataset = viewer._model_dataset_map.get(model_path)
        if selected_dataset:
            current_state["pt_path"] = selected_dataset
        viewer.set_selected_model(model_path)
        print(f"[Test] Model degisti: {Path(model_path).name} | dataset: {Path(current_state['pt_path']).name}")
        viewer.run_inference(current_state["pt_path"], current_state["model_path"], current_sample_index())

    viewer.model_change_requested.connect(on_model_change)

    def demo_result():
        viewer.show_result(json.dumps({
            "model_file": "gat_benchmark_best.pt",
            "model_name": "gat",
            "val_mse": 0.6456593988471291,
            "graph_count": 4513,
            "sample_index": 0,
            "sample_pdb": "10gs",
            "mode": "single",
            "normalized": -0.14375364780426025,
            "real_value": 7.85,
            "binding_class": "High binding",
        }))

    def run_real_inference():
        if not Path(current_state["pt_path"]).exists():
            print("[Test] Dataset bulunamadi:", current_state["pt_path"])
            return
        viewer.run_inference(current_state["pt_path"], current_state["model_path"], sample_index=0)

    debug_bar = QtWidgets.QWidget()
    debug_bar.setStyleSheet("background:#0f1117; border-top:1px solid #20263d;")
    debug_layout = QHBoxLayout(debug_bar)
    debug_layout.setContentsMargins(12, 6, 12, 8)
    debug_layout.setSpacing(8)

    btn1 = QPushButton("Demo")
    btn1.clicked.connect(demo_result)
    btn1.setFixedHeight(28)
    btn1.setStyleSheet(
        "QPushButton { background:#1a1f33; color:#c8d2f0; border:1px solid #31395d; border-radius:8px; padding:4px 12px; font-weight:600; }"
        "QPushButton:hover { background:#232943; }"
    )
    debug_layout.addWidget(btn1)

    btn2 = QPushButton("Gercek Inference")
    btn2.clicked.connect(run_real_inference)
    btn2.setFixedHeight(28)
    btn2.setStyleSheet(
        "QPushButton { background:#1d3a2c; color:#d1fae5; border:1px solid #15803d; border-radius:8px; padding:4px 12px; font-weight:700; }"
        "QPushButton:hover { background:#245338; }"
    )
    debug_layout.addWidget(btn2)
    debug_layout.addStretch(1)

    layout.addWidget(debug_bar)

    win.setCentralWidget(central)
    win.show()

    if DEFAULT_TEST_PDB.exists():
        viewer.load_pdb(
            str(DEFAULT_TEST_PDB),
            "10gs",
            ligand_path=str(DEFAULT_TEST_LIG) if DEFAULT_TEST_LIG.exists() else None,
        )

    if PYQT_VERSION == 5:
        sys.exit(app.exec_())
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
