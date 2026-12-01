"""``FactsOutput``: a program output that knows facts about itself, small enough to keep whole
each time they change."""

from __future__ import annotations

from typing import Any

from pyrpoc.core.program_output import ProgramOutput


class FactsOutput(ProgramOutput):
    """An output whose type says its facts as JSON in ``facts`` and reads them back in
    ``take``."""

    def facts(self) -> dict[str, Any]:
        """What it knows of itself, as JSON."""
        raise NotImplementedError

    def take(self, facts: dict[str, Any]) -> None:
        """Set what it knows of itself from facts it kept."""
        raise NotImplementedError

    def keep_facts(self) -> None:
        """Keep its facts as they are now, in place of those kept before."""
        self.storage.write(self.name, self.facts())

    def restore(self) -> None:
        facts = self.storage.read(self.name)
        # None when its run ended before it kept any.
        if facts is not None:
            self.take(facts)
