# PyInstaller spec: build with  .venv\Scripts\python.exe -m PyInstaller FaceStudio.spec --noconfirm
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, collect_dynamic_libs

datas = [
    ("models/lbpcascade_frontalface.xml", "models"),
    ("models/experiment/face_knn_svm_experiment.joblib", "models/experiment"),
    ("models/v2/*.joblib", "models/v2"),
    ("LBP mat ngang/lbpcascade_profileface.xml", "LBP mat ngang"),
    ("haarcascade_eye_tree_eyeglasses.xml", "."),
]
datas += collect_data_files("cv2", includes=["data/*.xml"])
datas += collect_data_files("scenedetect")

hiddenimports = ["HOG.detector", "dlib", "_dlib_pybind11"]
hiddenimports += collect_submodules("sklearn.neighbors")
hiddenimports += collect_submodules("sklearn.svm")
hiddenimports += collect_submodules("skimage.feature")

binaries = collect_dynamic_libs("dlib")

a = Analysis(
    ["app_entry.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["matplotlib", "IPython", "jupyter", "notebook", "pytest", "PyQt5", "PySide6"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FaceStudio",
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="FaceStudio")
