# mitigation/__init__.py
# Makes the mitigation/ folder a Python package.
# Import the router as the public API — internal modules
# (preprocessing, inprocessing, postprocessing) are called
# by the router automatically.

from mitigation.router import run_mitigation, select_tier_by_rules

__all__ = ["run_mitigation", "select_tier_by_rules"]
