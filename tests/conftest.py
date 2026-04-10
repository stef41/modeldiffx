"""Shared test configuration for modeldiffx."""

import sys

# Register plugin only when entry-point auto-discovery hasn't loaded it
if "modeldiffx.plugin" not in sys.modules:
    pytest_plugins = ["modeldiffx.plugin"]
