"""``ImageOutput``: pictures added one after another, one plane per channel."""

from __future__ import annotations

from pathlib import Path

from pyrpoc.core.program_output import program_output_registry
from pyrpoc.core.recording import Recording
from pyrpoc.utils.file_formats.tiff import channel_paths

from .building_blocks.array_stack import ArrayStack
from .building_blocks.tiff_pages import ChannelPages, pages_of_channels


@program_output_registry.register("image")
class ImageOutput(ArrayStack):
    """``(channel, y, x)`` images, saved as ``<root>_<name>_<channel>.tiff`` with one page per
    image, readable while the run goes."""

    axes = ("channel", "y", "x")

    def store_in(self, root: Path) -> ChannelPages:
        # Named by output too, so two image outputs of one recording never share a file.
        pages = ChannelPages(
            channel_paths(root.with_name(f"{root.name}_{self.name}"), self.channels)
        )
        self.paths |= pages.files
        return pages

    def restore(self, files: dict[str, Path]) -> None:
        """Take the images saved in ``files``, a TIFF per channel keyed by its label."""
        self.channels = tuple(files)
        self.store = pages_of_channels(files)

    @classmethod
    def load(cls, *, name: str, recording: Recording, files: dict[str, Path]) -> ImageOutput:
        output = cls(name=name, recording=recording, root=None)
        if files:
            output.restore(files)
        return output
