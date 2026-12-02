from pathlib import Path

from workflows.gef.extract_gef_triax import parse_gef


def test_parse_reporttext(tmp_path: Path) -> None:
    gef_file = tmp_path / "sample.gef"
    gef_file.write_text(
        "#REPORTTEXT= 1, Baskarp zand: ., T01 Text1\n"
        "#REPORTTEXT= 2, Boring 77647_HKN67-BH-SA_A_sa_CTX_20_rev10\\; Sample 0103BagAC1, T02 Text2\n"
        "#EOH=\n",
        encoding="utf-8",
    )

    result = parse_gef(gef_file)

    assert result["reporttext"] == {
        1: {"index": 1, "value": "Baskarp zand: .", "unit": "", "label": "T01 Text1"},
        2: {
            "index": 2,
            "value": "Boring 77647_HKN67-BH-SA_A_sa_CTX_20_rev10; Sample 0103BagAC1",
            "unit": "",
            "label": "T02 Text2",
        },
    }