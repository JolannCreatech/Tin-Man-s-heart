"""Entry point used by the packaged macOS application.

Development keeps using the ``diastole`` console script, which points at
``diastole_desktop.interface.cli:main``.  A double-clicked .app has no
arguments, so we send it straight to the normal interactive ``run`` command.
"""

from __future__ import annotations

import sys

from diastole_desktop.interface.cli import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("run")
    main()
