import json

from lora_ml_kit.cli import main


def test_cli_demo_json_report(capsys) -> None:
    rc = main(["demo", "--rank", "8", "--alpha", "16", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["lora_parity"]["parity_passed"] is True
    assert payload["lead_ranking_auc"] >= 0.90
    assert len(payload["flagged_anomalies"]) >= 2
    assert "synthetic" in payload["synthetic_data_notice"].lower()


def test_cli_parity_command(capsys) -> None:
    rc = main(["parity", "--rank", "8", "--alpha", "16"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rank"] == 8
    assert payload["base_weights_frozen"] is True
