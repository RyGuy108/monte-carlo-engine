from __future__ import annotations

import json

from mc_engine.cli import main


def test_cli_emits_machine_readable_result(capsys: object) -> None:
    assert (
        main(
            [
                "price",
                "--simulations",
                "10_000",
                "--seed",
                "11",
                "--json",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert payload["simulated_paths"] == 10_000
    assert payload["variance_reduction"] == "none"
    assert payload["confidence_low"] < payload["monte_carlo_price"]
