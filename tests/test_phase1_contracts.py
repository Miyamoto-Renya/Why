"""Phase 1 Contract & Pure-Python Validation Tests."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from why.config import load_config  # noqa: E402


def test_load_both_configs_and_validate_contracts() -> None:
    c128 = load_config(PROJECT_ROOT / "configs" / "why_128b.toml")
    cdev = load_config(PROJECT_ROOT / "configs" / "why_dev.toml")

    assert c128.model.n_layers == 64
    assert c128.model.num_experts == 128
    assert c128.pretrain.parallelism.wan_allow_expert_parallel is False
    assert cdev.model.n_layers == 4
    assert cdev.pretrain.parallelism.wan_allow_expert_parallel is False


def test_contract_guard_rejects_wan_ep() -> None:
    cdev = load_config(PROJECT_ROOT / "configs" / "why_dev.toml")
    bad = copy.deepcopy(cdev)
    bad.pretrain.parallelism.wan_allow_expert_parallel = True
    try:
        bad.validate_contracts()
        raise AssertionError("Expected ValueError for WAN Expert Parallelism")
    except ValueError as e:
        assert "wan_allow_expert_parallel" in str(e)


def test_contract_guard_rejects_shared_p2p_ttt() -> None:
    cdev = load_config(PROJECT_ROOT / "configs" / "why_dev.toml")
    bad = copy.deepcopy(cdev)
    bad.inference["in_place_ttt"]["enabled_on_shared_p2p"] = True
    try:
        bad.validate_contracts()
        raise AssertionError("Expected ValueError for shared P2P In-Place TTT")
    except ValueError as e:
        assert "In-Place TTT" in str(e)


if __name__ == "__main__":
    test_load_both_configs_and_validate_contracts()
    test_contract_guard_rejects_wan_ep()
    test_contract_guard_rejects_shared_p2p_ttt()
    print("ALL LOCAL PHASE 1 CONTRACT TESTS PASSED!")
