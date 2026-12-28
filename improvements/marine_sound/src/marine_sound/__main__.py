"""`python -m marine_sound` does the same as the command marine-sound."""
import sys

from .cli import main

sys.exit(main())
