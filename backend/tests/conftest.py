import os

# The legacy suites call student routes without tokens; they test other things.
# test_audit_fixes.py turns the token check back on for its own auth tests.
os.environ.setdefault("KLASSED_REQUIRE_AUTH", "0")
