"""`python -m libgsp ARGS` is the same program as `python -m libgsp_cli ARGS` (`libgsp_cli.main`)."""

import sys

from libgsp_cli import main

if __name__ == "__main__":
    sys.exit(main())
