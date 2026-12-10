from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fixtures.bootstrap_fixtures import *  # noqa

from chutes_miner.api.exceptions import GraValBootstrapFailure  # noqa: E402
from chutes_miner.api.server.verification import (  # noqa: E402
    TEEVerificationStrategy,
    VerificationStrategy,
)


@pytest.mark.asyncio
async def test_create_blocks_non_tee_node(mock_node, mock_server_args, mock_server):
    """A node without chutes/tee=true must be rejected (network is TEE-exclusive)."""
    mock_node.metadata.labels.pop("chutes/tee", None)
    with pytest.raises(GraValBootstrapFailure):
        await VerificationStrategy.create(mock_node, mock_server_args, mock_server)


@pytest.mark.asyncio
async def test_create_returns_tee_strategy_for_tee_node(
    mock_node, mock_server_args, mock_server
):
    """A node labeled chutes/tee=true gets the TEE verification strategy."""
    mock_node.metadata.labels["chutes/tee"] = "true"
    strategy = await VerificationStrategy.create(mock_node, mock_server_args, mock_server)
    assert isinstance(strategy, TEEVerificationStrategy)


@pytest.mark.asyncio
async def test_tracked_gpus_take_their_type_from_the_server_args(
    mock_node, mock_server_args, mock_server
):
    """The GPU type comes from the add-node arguments; the miner sets no node labels."""
    mock_node.metadata.labels["chutes/tee"] = "true"
    strategy = await VerificationStrategy.create(mock_node, mock_server_args, mock_server)
    added = []
    session = MagicMock()
    session.add = added.append
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=session)
    context.__aexit__ = AsyncMock(return_value=False)

    with patch("chutes_miner.api.server.verification.get_session", return_value=context):
        await strategy._track_gpus([{"uuid": "gpu-1", "name": "H200"}])

    assert [gpu.model_short_ref for gpu in added] == [mock_server_args.gpu_short_ref]
