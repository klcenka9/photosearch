# PhotoSearch

Local semantic photo search for Linux and Windows 10/11: describe a photo in
Czech or English and PhotoSearch finds it in your folder. A SigLIP 2 model runs
on your computer (NVIDIA GPU if there is one, otherwise the CPU). Nothing leaves
the computer except with the optional AI rerank, and apart from downloading the
model once.

Needs Python 3.11 - 3.13, about 4.5 GB of disk for the model and several GB for
PyTorch with CUDA.

## Setup on Linux

    python3.12 -m venv .venv
    .venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m pip install -e .
    ./run.sh

- The `cu130` build needs NVIDIA driver 580 or newer. With an older driver use
  `.../whl/cu126`; without an NVIDIA card use `.../whl/cpu`.
  RTX 50xx cards need `cu130`: `cu126` does not support them.
- On distributions whose `python3` is newer than 3.13, `uv venv -p 3.12` and
  `uv pip install` work in place of the commands above.

## Setup on Windows 10/11

In a Command Prompt, in the PhotoSearch folder:

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m pip install -e .
    run.bat

The same driver rule applies: `cu126` for drivers older than 580, `cpu` without
an NVIDIA card. The Windows steps have not yet been tried on a real machine.

## The window

Select (or drop) a photo folder, press "Index / Update index", then type a
description and press Enter. The first start downloads the model. Wheel zooms
the preview, double-click on it fits it again; double-click on a tile opens the
photo.

Keyboard: Ctrl+F goes to the search box, Esc clears it, Down moves from the box
to the results, arrows move the selection, Enter opens the selected photo in the
preview panel.

The colours follow the system's dark or light setting, read at start. Some Linux
desktops (KDE among them) do not tell the application when it changes; restart
it then.

On Linux the window works under Wayland and X11. If it does not start, force
one of them: `QT_QPA_PLATFORM=xcb ./run.sh` (or `=wayland`). X11 needs the
system package `libxcb-cursor0` (`xcb-util-cursor` on Arch and Fedora).

## Settings

Settings > Settings… changes the model, the batch size, the Anthropic API key
and the interface language (English or Czech, applied after a restart). They are
saved to `config.toml` in the data folder (`~/.local/share/photosearch` or
`%LOCALAPPDATA%\photosearch`), which the command line reads too. Saving rewrites
that file without its comments.

- To change the model, pick it here or set `model_id` in `config.toml`, for
  example `model_id = "google/siglip2-base-patch16-384"`.
- Every model in the list is multilingual. A model set by hand in `config.toml`
  must be multilingual too: queries are not translated.
- After changing the model, index again. Larger models than the default may not
  fit on a 4 GB graphics card.

## AI rerank (optional)

Tick "Rerank with AI" to let a Claude vision model score the best 30 candidates
from 0 to 10 and sort by that score. It needs an Anthropic API key (Settings, or
the `ANTHROPIC_API_KEY` environment variable), and each search costs money.

**This is the one feature that sends data off your computer:** the query and
reduced copies of those 30 photos (longer side 768 px, without file names or
EXIF data). The key saved in Settings is stored as plain text; on Linux only your
user can read the file.

The model is `rerank_model` in `config.toml` (default `claude-opus-5-5`); the
number of photos is `rerank_candidates`. If the call fails, the local order stays
and a non-blocking warning says why.

## Command line

    ./run.sh index ~/Pictures                  # Windows: run.bat index C:\Photos
    ./run.sh search "pes na pláži"
    ./run.sh search "birthday cake" -k 10 --from 2023-01-01 --to 2023-12-31
    ./run.sh search "hory" --folder ~/Pictures --subfolder dovolena

- The first run downloads the model (about 4.5 GB).
- Running `index` again only processes new and changed files. Ctrl+C stops
  after the current batch and keeps the progress.
- `index --rebuild` embeds everything again (needed after changing `model_id`).
- With `--from` or `--to`, photos without an EXIF date are left out.
- The index is stored in `<photo folder>/.photosearch/`. For a read-only folder
  it goes to the per-user data folder instead.
- Files that cannot be read are listed in `logs/errors.log` in the data folder.
- Scores are cosine similarities. SigLIP values are small (about 0.05 - 0.15
  for a good match), so compare them with each other, not with 1.

## Building the executable

Set up the environment as above first. The build packages the PyTorch that is
installed in it (CUDA or CPU) and works only for the system it is built on.

    ./build.sh          # Linux
    build.bat           # Windows

The result is the folder `dist/PhotoSearch/`; copy the whole folder. It contains
`PhotoSearch` (the window) and `photosearch-cli` (the command line, for example
`photosearch-cli index ~/Pictures`), with `.exe` on Windows. With CUDA the folder is about 5.3 GB (measured on Linux). The model is
not inside: it is downloaded on first start into the usual Hugging Face cache.

### Windows installer from GitHub

`.github/workflows/build-windows.yml` builds `PhotoSearch-Setup.exe` on GitHub,
installs and starts it there, and attaches it to a draft release of the
repository:

    gh workflow run build-windows.yml
    gh run watch

That single file can be given to anyone with 64-bit Windows 10 or 11. It
installs for the current user without administrator rights. The first start
downloads the model (about 4.5 GB). An NVIDIA card with a current driver is used
if there is one, otherwise the processor, which is many times slower. The file
is not code-signed, so Windows SmartScreen asks first: "More info", then "Run
anyway".

## Tests

    .venv/bin/python -m pytest            # fast, uses a stand-in model
    PHOTOSEARCH_MODEL_TESTS=1 .venv/bin/python -m pytest -m model   # real model
    .venv/bin/python scripts/benchmark.py                  # search at 100k photos
    .venv/bin/python scripts/benchmark.py --images FOLDER  # indexing speed

On Windows use `.venv\Scripts\python`. GitHub Actions
(`.github/workflows/ci.yml`) runs the tests with CPU PyTorch on Ubuntu and
Windows.

## Search by photo and updates

- **Search by photo…** (or drop a photo on the window, or right-click a result >
  Find similar photos) shows the photos that look like it. AI rerank is not used.
- The installed Windows application asks GitHub for a newer release at startup and
  offers to install it. Nothing is installed without your confirmation.
  To publish an update: raise the version in `src/photosearch/__init__.py` and
  `pyproject.toml`, run the `build-windows` workflow, publish its draft release.

## Duplicate photos

**Find duplicates…** groups indexed photos with the same file size and/or EXIF
capture date (index the folder first). Only byte-identical copies are ticked in
advance. Ticked files are moved to the system trash after a confirmation; nothing
is ever deleted permanently.

## Better models

**Settings > Install a better model…** downloads a stronger SigLIP 2 model
(512 px or "giant"). Index the folder again afterwards.
