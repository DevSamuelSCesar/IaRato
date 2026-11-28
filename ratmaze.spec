# PyInstaller: gera o executável do app.
#   pip install pyinstaller
#   pyinstaller ratmaze.spec
# Resultado em dist/RatoNoLabirinto/ (Windows .exe, macOS .app, Linux binário).
# Use o PyTorch CPU (pip install torch --index-url https://download.pytorch.org/whl/cpu)
# para o pacote não carregar centenas de MB de CUDA.
import sys

from PyInstaller.utils.hooks import collect_submodules

hidden = collect_submodules("pyqtgraph.opengl") + ["OpenGL.platform.win32", "OpenGL.arrays.numpymodule"]

excludes = [
    "torch.cuda", "torch.distributed", "torch.testing", "torch.utils.tensorboard",
    "torchvision", "torchaudio", "tensorboard", "caffe2",
    "matplotlib",  # só usado pelo treino headless
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore",
    "PySide6.QtMultimedia", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtPdf",
    "PyQt5", "PyQt6", "tkinter", "IPython", "pytest",
]

a = Analysis(
    ["launcher.py"],
    pathex=["."],
    datas=[("ratmaze/assets/icon.png", "ratmaze/assets")],
    hiddenimports=hidden,
    excludes=excludes,
    noarchive=False,
)
# remove DLLs de CUDA/cuDNN caso o torch instalado seja o de GPU
a.binaries = [b for b in a.binaries if not any(k in b[0].lower() for k in ("cudnn", "cublas", "cufft", "curand",
                                                                            "cusparse", "cusolver", "nvrtc", "cudart",
                                                                            "nccl", "nvjit"))]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RatoNoLabirinto",
    console=False,
    upx=False,  # UPX comprimido é um gatilho comum de falso positivo em antivírus
    icon="ratmaze/assets/icon.ico",
    version="installer/version_info.txt",
)
coll = COLLECT(exe, a.binaries, a.datas, name="RatoNoLabirinto", upx=False)

if sys.platform == "darwin":
    app = BUNDLE(coll, name="RatoNoLabirinto.app", bundle_identifier="local.ratmaze", icon=None)
