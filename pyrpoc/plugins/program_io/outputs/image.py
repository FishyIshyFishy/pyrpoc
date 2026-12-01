"""``ImageOutput``: pictures added one after another, one plane per channel."""

from __future__ import annotations

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.storage import Stack

from .building_blocks.array_stack import ArrayStack


@program_output_registry.register("image")
class ImageOutput(ArrayStack):
    """``(channel, y, x)`` pictures. Saved, each channel is one TIFF with a page per picture,
    which an image viewer opens while the run goes."""

    axes = ("channel", "y", "x")

    def stack(self) -> Stack:
        return self.storage.pictures(self.name, "", self.channels)
