# PyInstaller spec: one-folder build with a window and a console executable.
# Run through build.sh / build.bat. It packages whichever PyTorch (CUDA or CPU)
# is installed in the build environment, for the operating system it runs on.

from importlib.util import find_spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH)

# torchvision loads these by file path, and PyInstaller's hook does not know
# their names (.so on Linux, .pyd / .dll on Windows).
torchvision = Path(find_spec("torchvision").origin).parent
extensions = [
    (str(path), "torchvision")
    for path in torchvision.iterdir()
    if path.suffix in {".so", ".pyd", ".dll"}
]

analysis = Analysis(
    [str(root / "src" / "photosearch" / "__main__.py")],
    pathex=[str(root / "src")],
    binaries=extensions,
    datas=[
        (str(root / "config.toml"), "."),
        (str(root / "assets" / "icon.png"), "assets"),
        # Required by transformers, which fails to import without its JSON file.
        *collect_data_files("kernels"),
    ],
)
pyz = PYZ(analysis.pure)


def executable(name, console):
    return EXE(
        pyz,
        analysis.scripts,
        [],
        exclude_binaries=True,
        name=name,
        console=console,
        icon=str(root / "assets" / "icon.ico"),
        upx=False,  # UPX corrupts CUDA and Qt libraries
    )


COLLECT(
    executable("PhotoSearch", console=False),
    # Windows windowed programs have no output, so the command line has its own.
    executable("photosearch-cli", console=True),
    analysis.binaries,
    analysis.datas,
    name="PhotoSearch",
    upx=False,
)
