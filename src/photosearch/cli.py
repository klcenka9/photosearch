"""Command line: `photosearch` (window), `photosearch index` and `photosearch search`."""

import argparse
import logging
import os
import signal
import sys
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from photosearch import __version__
from photosearch import import_embedder
from photosearch.config import AppPaths, Settings, app_paths, load_last_root, load_settings, save_last_root
from photosearch.errors import NoIndexError, PhotoSearchError

if TYPE_CHECKING:
    from photosearch.embedder import Encoder

log = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(prog="photosearch", description="Semantic photo search.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command")  # none: open the window
    index = commands.add_parser("index", help="index or update a photo folder")
    index.add_argument("folder", type=Path)
    index.add_argument("--rebuild", action="store_true", help="embed every photo again")
    search = commands.add_parser("search", help="search the indexed photos")
    search.add_argument("query")
    search.add_argument("--folder", type=Path, help="default: the last indexed folder")
    search.add_argument("-k", "--top-k", type=int, help="number of results")
    search.add_argument("--from", dest="date_from", type=date.fromisoformat, help="YYYY-MM-DD")
    search.add_argument("--to", dest="date_to", type=date.fromisoformat, help="YYYY-MM-DD")
    search.add_argument("--subfolder", default="")
    return parser


def _load_encoder(model_id: str) -> "Encoder":
    """Load the model; show download progress only when there is a download."""
    # Imported here so that --help does not wait for PyTorch.
    embedder = import_embedder()
    from transformers.utils import logging as transformers_logging

    if embedder.is_model_cached(model_id):
        transformers_logging.disable_progress_bar()
    else:
        log.info("Downloading model %s (only once; it can be several GB).", model_id)
    return embedder.Embedder(model_id)


def _run_index(args: argparse.Namespace, settings: Settings, paths: AppPaths) -> int:
    from photosearch.indexer import IndexControl, Progress, index_folder
    from photosearch.store import Store

    control = IndexControl()
    started = time.monotonic()
    last_report = 0.0

    def report(progress: Progress) -> None:
        nonlocal last_report
        now = time.monotonic()
        if now - last_report < 2 and progress.done != progress.total:
            return
        last_report = now
        log.info("%d/%d (%.1f/s) %s", progress.done, progress.total,
                 progress.done / max(now - started, 1e-6), progress.current)

    def interrupt(*_: object) -> None:
        log.warning("Stopping after the current batch; press Ctrl+C again to abort.")
        control.cancel()
        signal.signal(signal.SIGINT, signal.default_int_handler)

    with Store.open(args.folder, paths.data_dir, create=True) as store:
        encoder = _load_encoder(settings.model_id)
        if args.rebuild:  # only once the model is known to load
            store.clear()
        log.info("Device: %s", encoder.device)
        save_last_root(paths, store.root)
        previous = signal.signal(signal.SIGINT, interrupt)
        try:
            stats = index_folder(store, encoder, settings, paths, control, report)
        finally:
            signal.signal(signal.SIGINT, previous)
        log.info("%s; %d images in the index", stats, store.count())
    if stats.failed:
        log.warning("%d files failed, see %s", stats.failed, paths.error_log)
    return 130 if stats.cancelled else 0


def _run_search(args: argparse.Namespace, settings: Settings, paths: AppPaths) -> int:
    from photosearch.search import Filters, search
    from photosearch.store import Store

    folder = args.folder or load_last_root(paths)
    if folder is None:
        raise NoIndexError("Nothing is indexed yet. Run: photosearch index <folder>")
    with Store.open(folder, paths.data_dir) as store:
        encoder = _load_encoder(settings.model_id)
        store.check_model(encoder.model_id, encoder.dim)
        top_k = settings.top_k if args.top_k is None else args.top_k
        filters = Filters(args.date_from, args.date_to, args.subfolder)
        results = search(store, encoder.encode_text(args.query), top_k, filters)
    for result in results:
        sys.stdout.write(f"{result.score:+.4f}  {result.path}\n")
    if not results:
        log.info("No matching photos.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    if args.command is None:
        from photosearch.gui.app import main as gui_main

        return gui_main()
    for stream in (sys.stdout, sys.stderr):  # Czech names on a Windows console
        stream.reconfigure(errors="replace")
    # Keep transformers' config warnings out of the output.
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    paths = app_paths()
    paths.ensure()
    run = _run_index if args.command == "index" else _run_search
    try:
        return run(args, load_settings(), paths)
    except PhotoSearchError as error:
        log.error("%s", error)
        return 1
