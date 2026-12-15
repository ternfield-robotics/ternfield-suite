"""Ternfield robot evaluation suite: simulated work cells driven through one general robot interface."""

VERSION = "tt1-0.5.dev0"

# Importing any module of the suite loads the registered task families first: they add their tasks to
# `ternfield.tasks.TASKS`, and loading them here, before anything else, lets a family module import the rest.
from ternfield import families  # noqa: E402, F401
