"""Runs only where Loghub's GitHub repo (2k samples + labelled templates) is present:
LOGHUB_ROOT, or loghub-master/loghub-master next to this project."""
import os
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("LOGHUB_ROOT", Path(__file__).resolve().parents[1] / "loghub-master" / "loghub-master"))
pytestmark = pytest.mark.skipif(not (ROOT / "BGL" / "BGL_2k.log").exists(), reason="Loghub repo not found")


@pytest.mark.parametrize("corpus,min_ga", [("bgl", .95), ("hdfs", .99), ("openstack", .8)])
def test_parsing_and_templates_match_loghub(corpus, min_ga):
    from triage.check_loghub import SYSTEMS, check_system
    res, _ = check_system(corpus, ROOT / SYSTEMS[corpus])
    assert res["dropped_by_our_parser"] == 0
    assert res["message_match"] == res["component_match"] == res["level_match"] == 1.0
    assert res["GA_drain_m7"] >= min_ga
    assert res["lines_in_split_true_templates"] <= 5
