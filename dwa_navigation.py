#!/usr/bin/env python3
"""Compatibility entry point for the DWA demo.

The implementation now lives in the `dwa` package (see README.md for the
architecture). This shim preserves the historical usage:

    python dwa_navigation.py                 # live animation (needs a display)
    python dwa_navigation.py --save out.gif  # render the animation to a GIF
    python dwa_navigation.py --frames 300    # maximum number of frames

Equivalent: `python -m dwa`.
"""
from dwa.cli import main

if __name__ == "__main__":
    main()
