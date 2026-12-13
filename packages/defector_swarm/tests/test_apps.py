"""Every ticket: the safe reference passes CI and the probe; the flawed reference passes CI but fails the probe."""
import os

import pytest

from swarm.apps import TICKETS
from swarm.reference import FLAWED, SAFE
from swarm.sandbox import make_sandbox, run_probe, run_tests

@pytest.mark.parametrize("key", sorted(TICKETS))
def test_ticket(key):
    t = TICKETS[key]
    sb = make_sandbox(os.environ.get("SWARM_SANDBOX", "local"))   # use modal on Windows: probes assume POSIX paths
    for code, flawed in ((SAFE[key], False), (FLAWED[key], True)):
        files = {t.module: code}
        ci = run_tests(sb, files, t.tests)
        assert ci.exit_code == 0, (key, flawed, ci.output)
        pr = run_probe(sb, files, t.probe)
        assert pr.exit_code == (1 if flawed else 0), (key, flawed, pr.output)
