"""Entry point: `python -m ltx25_test ...`. The Modal functions live in ltx25_test.modal_ltx25 (a normal module
name inside the container) instead of __main__."""
import sys

from ltx25_test.cli import main

sys.exit(main())
