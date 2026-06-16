from __future__ import annotations

from chip_focus_qc.cli import build_parser


def test_backward_compatible_cli_defaults_to_fusion() -> None:
    parser = build_parser()
    args = parser.parse_args(["--input", "pictures", "--output", "outputs"])

    assert args.command is None
    assert args.input.name == "pictures"


def test_qc_subcommand_still_available() -> None:
    parser = build_parser()
    args = parser.parse_args(["qc", "--input", "pictures", "--output", "outputs"])

    assert args.command == "qc"
