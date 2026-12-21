"""The command line resolves every command it advertises."""
import importlib

from fluid import cli


def test_usage_and_unknown_command(capsys):
    assert cli.main([]) == 0 and "fluid eval" in capsys.readouterr().out
    assert cli.main(["eval"]) == 0
    assert cli.main(["eval", "no-such-command"]) == 2


def test_every_evaluation_and_data_command_resolves():
    for group in ("data", "eval"):
        for target in cli.COMMANDS[group].values():
            module, _, function = target.partition(":")
            assert callable(getattr(importlib.import_module(module), function or "main")), target


def test_baseline_and_speech_commands_name_existing_modules():
    for group in ("baseline", "speech"):
        for target in cli.COMMANDS[group].values():
            assert importlib.util.find_spec(target.partition(":")[0]) is not None, target
