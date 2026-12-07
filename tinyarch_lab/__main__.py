"""Allow ``python -m tinyarch_lab`` as well as the installed console script."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
