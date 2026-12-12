"""Allow `python -m photosearch`."""

import multiprocessing

from photosearch.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
