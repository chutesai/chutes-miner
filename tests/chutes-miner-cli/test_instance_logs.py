"""instance-logs streams a launch config's startup logs from the validator, signed with the hotkey."""

from unittest.mock import AsyncMock, MagicMock

import pytest
import typer

from chutes_miner_cli import cli


@pytest.fixture
def validator(monkeypatch):
    """A validator answering with ``status`` and two SSE lines; records the GET."""

    def _setup(status=200):
        lines = [b'data: {"log": "starting", "cursor": "1785110401500000000"}\n', b"data: .\n"]

        async def _chunks(_size):
            for line in lines:
                yield line

        response = MagicMock(status=status)
        response.text = AsyncMock(return_value="nope")
        response.content.iter_chunked = _chunks
        get_cm = MagicMock()
        get_cm.__aenter__ = AsyncMock(return_value=response)
        get_cm.__aexit__ = AsyncMock(return_value=None)
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=None)
        session.get = MagicMock(return_value=get_cm)
        monkeypatch.setattr(cli.aiohttp, "ClientSession", MagicMock(return_value=session))
        monkeypatch.setattr(
            cli, "sign_request", MagicMock(return_value=({"X-Chutes-Hotkey": "miner-1"}, None))
        )
        return session

    return _setup


def test_logs_are_requested_by_config_id_and_signed_with_the_hotkey(validator, capsysbinary):
    session = validator()

    cli.instance_logs(
        config_id="cfg-1",
        hotkey="/keys/hotkey",
        validator_api="https://api.example/",
        cursor="1785110401000000000",
    )

    cli.sign_request.assert_called_once_with("/keys/hotkey", purpose="miner", remote=True)
    url = session.get.call_args.args[0]
    assert url == "https://api.example/miner/instance_logs/cfg-1"
    assert session.get.call_args.kwargs["headers"] == {"X-Chutes-Hotkey": "miner-1"}
    assert session.get.call_args.kwargs["params"] == {"cursor": "1785110401000000000"}
    assert capsysbinary.readouterr().out == b"starting\n"


def test_a_refused_request_exits_with_the_validators_answer(validator, capsys):
    validator(status=404)

    with pytest.raises(typer.Exit) as exc:
        cli.instance_logs(
            config_id="cfg-2",
            hotkey="/keys/hotkey",
            validator_api="https://api.example",
            cursor=None,
        )

    assert exc.value.exit_code == 1
    assert "HTTP 404: nope" in capsys.readouterr().out


def test_a_malformed_cursor_is_refused_before_any_request(validator):
    session = validator()

    with pytest.raises(typer.Exit):
        cli.instance_logs(
            config_id="cfg-1",
            hotkey="/keys/hotkey",
            validator_api="https://api.example",
            cursor="x",
        )

    session.get.assert_not_called()
