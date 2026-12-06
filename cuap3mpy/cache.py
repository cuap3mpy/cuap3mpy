"""Table cache root: ``$CUAP3MPY_CACHE``, else ``~/.cache/cuap3mpy``.

Force and transfer tables are built on first use and saved under this
root; every file or directory name spells out the parameters it depends
on.  Deleting the root forces a rebuild.
"""

import os
from pathlib import Path

cache_root = Path(os.environ.get(
    "CUAP3MPY_CACHE", Path.home() / ".cache" / "cuap3mpy"))
