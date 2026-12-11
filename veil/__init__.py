"""Veil - adaptive screen privacy assistance for Windows.

Veil watches the laptop webcam for people other than the primary user and,
when an observer appears to be looking at the display, draws a click-through,
always-on-top privacy overlay over the screen region they can plausibly see.

It is a spatially adaptive privacy *assistance* system: a conventional
display cannot selectively hide pixels from one viewing angle while keeping
them visible from another, so Veil cannot guarantee privacy.  It reduces
casual shoulder-surfing exposure.
"""

__version__ = "0.1.0"
