from abc import ABC, abstractmethod
import asyncio
from contextlib import asynccontextmanager
import json
import ssl

import aiohttp
import backoff
from chutes_miner.api.config import settings
from chutes_miner.api.server.schemas import NodeArgs, ServerArgsRequest
from chutes_common.auth import sign_request
from chutes_common.schemas.gpu import GPU
from chutes_common.schemas.server import Server, ServerArgs
from chutes_miner.api.config import validator_by_hotkey
from chutes_miner.api.database import get_session
from chutes_miner.api.exceptions import (
    GraValBootstrapFailure,
    TEEBootstrapFailure,
    VerificationFailure,
)
from chutes_miner.api.util import sse_message
from loguru import logger
from sqlalchemy import select
from kubernetes.client import (
    V1Node,
)


def format_error_message(exc: Exception) -> str:
    """
    Format an exception message in a readable way, especially for aiohttp.ClientResponseError.
    Removes escaped quotes to make error messages more convenient to pass to support teams.
    """
    if isinstance(exc, aiohttp.ClientResponseError):
        status = exc.status
        message = exc.message
        url = exc.request_info.url if exc.request_info else None

        # Try to parse the message as JSON to make it more readable
        try:
            parsed = json.loads(message)
            # Format the JSON nicely without extra escaping
            formatted_message = json.dumps(parsed, indent=2)
        except (json.JSONDecodeError, TypeError):
            # If it's not JSON, use the message as-is
            formatted_message = message

        # Format the output to avoid Python's repr() escaping
        # Use a format that's easy to read and copy
        if url:
            return f"{status}, message={formatted_message}, url={url}"
        else:
            return f"{status}, message={formatted_message}"
    else:
        # For other exceptions, use the string representation
        return str(exc)


class VerificationStrategy(ABC):
    def __init__(self, node: V1Node, server_args: ServerArgs, server: Server):
        self.node = node
        self.node_ip = self.node.metadata.labels.get("chutes/external-ip")
        self.server_args = server_args
        self.server = server
        self.validator = validator_by_hotkey(server_args.validator)
        self.queue = asyncio.Queue()
        self._finished = False

    @classmethod
    async def create(cls, node: V1Node, server_args: ServerArgs, server: Server):
        """Async factory method."""
        is_tee = node.metadata.labels.get("chutes/tee", "false").lower() == "true"

        if is_tee:
            return TEEVerificationStrategy(node, server_args, server)

        # GraVal-based verification is no longer supported: the chutes network is now
        # TEE-exclusive. Worker nodes must be deployed as Intel TDX confidential VMs using
        # the sek8s host-tools (https://github.com/chutesai/sek8s/tree/main/host-tools),
        # which label the node with chutes/tee=true. Block the legacy GraVal path explicitly
        # rather than silently attempting a verification the network will reject.
        raise GraValBootstrapFailure(
            f"Node {node.metadata.name} is missing the chutes/tee=true label; GraVal-based "
            "verification is no longer supported. Deploy worker nodes as TEE VMs via the sek8s "
            "host-tools: https://github.com/chutesai/sek8s/tree/main/host-tools"
        )

    async def emit_message(self, message: str):
        await self.queue.put(sse_message(message))

    async def run(self):
        try:
            await self.prepare_verification_environment()
            await self.gather_gpu_info()
            await self.verify_with_validator()
        finally:
            self._finished = True

    async def stream_messages(self):
        """Yield messages from the queue until run has finished executing."""
        while not self._finished:
            try:
                # Wait for a message with a timeout to avoid hanging indefinitely
                message = await asyncio.wait_for(self.queue.get(), timeout=1.0)
                self.queue.task_done()
                yield message
            except asyncio.TimeoutError:
                await asyncio.sleep(1)

        # Drain any remaining messages in the queue after finishing
        while not self.queue.empty():
            try:
                message = self.queue.get_nowait()
                self.queue.task_done()
                yield message
            except asyncio.QueueEmpty:
                break

    @abstractmethod
    async def prepare_verification_environment(self):
        """
        Prepare the environment for verification.
        - TEE: Verify TEE service availability

        Returns environment details needed for subsequent steps.
        """
        pass

    async def gather_gpu_info(self):
        """
        Gather GPU information using the appropriate method.
        - TEE: Use TDX quotes and nv trust evidence
        """
        raw_device_info = await self._gather_gpu_info()

        self.gpus = await self._track_gpus(raw_device_info)

        model_name = self.gpus[0].device_info["name"]
        await self.emit_message(
            f"discovered {len(self.gpus)} GPUs [{model_name=}] on node, advertising node to {len(settings.validators)} validator(s)...",
        )

    async def _track_gpus(self, devices) -> list[GPU]:
        # Store inventory.
        server_id = self.server.server_id
        validator = self.validator.hotkey
        gpu_short_ref = self.server_args.gpu_short_ref
        gpus = []
        async with get_session() as session:
            for device_id in range(len(devices)):
                device_info = devices[device_id]
                gpu = GPU(
                    server_id=server_id,
                    validator=validator,
                    gpu_id=device_info["uuid"],
                    device_info=device_info,
                    model_short_ref=gpu_short_ref,
                    verified=False,
                )
                session.add(gpu)
                gpus.append(gpu)
            await session.commit()
            for idx in range(len(gpus)):
                await session.refresh(gpus[idx])
        return gpus

    @abstractmethod
    async def _gather_gpu_info(self):
        """
        Gather GPU information using the appropriate method.
        - TEE: Use TDX quotes and nv trust evidence
        """
        pass

    @abstractmethod
    async def verify_with_validator(self):
        """
        Advertise nodes to validator using appropriate endpoint.
        - TEE: POST to /nodes/tee (or similar TEE-specific endpoint)

        Returns (task_id, validator_nodes)
        """
        pass

    @abstractmethod
    async def cleanup(self, delete_node: bool = True) -> None:
        """
        Clean up verification-specific resources.
        - TEE: Cleanup TEE-specific resources if needed
        """
        pass


class TEEVerificationStrategy(VerificationStrategy):
    @asynccontextmanager
    async def _attestation_session(self):
        """
        Creates an aiohttp session configured for the attestation service.

        SSL verification is disabled because certificate authenticity is verified
        through TDX quotes, which include a hash of the service's public key.
        """
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE

        connector = aiohttp.TCPConnector(ssl=ssl_context)

        async with aiohttp.ClientSession(connector=connector, raise_for_status=True) as session:
            yield session

    async def prepare_verification_environment(self):
        """
        Prepare the environment for verification.
        - TEE: Verify TEE service availability

        Returns environment details needed for subsequent steps.
        """
        await self._verify_attestation_service()

    async def _verify_attestation_service(self):
        try:
            async with self._attestation_session() as http_session:
                async with http_session.get(f"https://{self.node_ip}:30443/server/health"):
                    logger.success(f"Verified attestation service for {self.server.name}")
                    await self.emit_message(
                        f"Verified attestation service is available for {self.server.name}[{self.node_ip}]"
                    )
        except Exception as exc:
            logger.warning(f"Error verifying attestation services for {self.server.name}: {exc}")
            raise TEEBootstrapFailure(f"Failed to verify attestion service for {self.server.name}")

    async def _gather_gpu_info(self):
        """
        Gather the device info from the attestation service.
        """
        # Query the GPU information.
        devices = None
        expected_gpu_count = int(self.node.metadata.labels.get("nvidia.com/gpu.count", "0"))
        try:
            raw_devices = await self._fetch_devices()
            assert raw_devices
            assert len(raw_devices) == expected_gpu_count

            devices = raw_devices

        except Exception as exc:
            raise TEEBootstrapFailure(
                f"Failed to fetch devices from attestation service: {self.node_ip}:30443/server/devices: {exc}"
            )

        return devices

    @backoff.on_exception(
        backoff.constant,
        Exception,
        jitter=None,
        interval=3,
        max_tries=5,
    )
    async def _fetch_devices(self):
        """
        Query the attestation service for device info.
        """
        devices = []
        async with self._attestation_session() as http_session:
            headers, _ = sign_request(purpose="attest")
            async with http_session.get(
                f"https://{self.node_ip}:30443/server/devices", headers=headers
            ) as resp:
                devices = await resp.json()
                logger.success(f"Retrieved {len(devices)} GPUs from {self.server.name}.")

        return devices

    async def verify_with_validator(self):
        """
        Advertise nodes to validator using appropriate endpoint.
        - TEE: POST to /nodes/tee (or similar TEE-specific endpoint)

        Returns (task_id, validator_nodes)
        """
        validator = self.validator
        await self.emit_message(
            f"Verifying server with {validator.hotkey} via {validator.api}...",
        )

        try:
            await self._advertise_server()
        except aiohttp.ClientResponseError as exc:
            if exc.status == 409:
                # Handle 409 specifically - emit message and raise VerificationFailure
                error_msg = format_error_message(exc)
                await self.emit_message(
                    f"failed to verify server with {validator.hotkey} via {validator.api}: {error_msg}",
                )
                raise VerificationFailure(error_msg) from exc
            else:
                # For other HTTP errors, emit message and re-raise
                await self.emit_message(
                    f"failed to verify server with {validator.hotkey} via {validator.api}: {format_error_message(exc)}",
                )
                raise
        except Exception as exc:
            await self.emit_message(
                f"failed to verify server with {validator.hotkey} via {validator.api}: {format_error_message(exc)}",
            )
            raise

        await self.emit_message(
            f"successfully verifeid server {self.server.name} to validator {validator.hotkey}"
        )

    @backoff.on_exception(
        backoff.constant,
        (aiohttp.ClientError, asyncio.TimeoutError),
        giveup=lambda e: isinstance(e, aiohttp.ClientResponseError),
        jitter=None,
        interval=3,
        max_tries=5,
    )
    async def _advertise_server(self):
        """
        Post Server information to one validator, with retries.
        """
        gpus = self.gpus
        async with aiohttp.ClientSession() as session:
            gpu_args = [
                NodeArgs.from_device_info(
                    gpus[idx].device_info,
                    gpus[idx].model_short_ref,
                    device_index=idx,
                    verification_host=self.node_ip,
                    verification_port=30443,
                )
                for idx in range(len(gpus))
            ]
            server_args = ServerArgsRequest(
                host=self.node_ip,
                id=self.server.server_id,
                name=self.server.name,
                gpus=gpu_args,
            )
            payload = server_args.model_dump(exclude_none=True)
            headers, payload_string = sign_request(payload=payload)
            async with session.post(
                f"{self.validator.api}/servers/", data=payload_string, headers=headers
            ) as response:
                response_text = await response.text()
                if response.status != 201:
                    # Raise ClientResponseError for bad status codes - won't be retried
                    raise aiohttp.ClientResponseError(
                        request_info=response.request_info,
                        history=response.history,
                        status=response.status,
                        message=response_text,
                        headers=response.headers,
                    )
                logger.success(
                    f"Successfully advertised {self.server.name} with {len(gpus)} GPUs to {self.validator.hotkey} via {self.validator.api}"
                )

    async def cleanup(self, delete_node: bool = True) -> None:
        """
        Clean up verification-specific resources.
        - TEE: Cleanup TEE-specific resources if needed
        """
        if delete_node:
            logger.info(f"Purging failed server: {self.server.name=} {self.server.server_id=}")
            validator = self.validator
            async with get_session() as session:
                server_id = None
                server = (
                    (
                        await session.execute(
                            select(Server).where(Server.server_id == self.server.server_id)
                        )
                    )
                    .unique()
                    .scalar_one_or_none()
                )
                if server:
                    server_id = server.server_id
                    await session.delete(server)
                await session.commit()

                try:
                    async with aiohttp.ClientSession(raise_for_status=True) as http_session:
                        headers, _ = sign_request(purpose="tee")
                        async with http_session.delete(
                            f"{validator.api}/servers/{server_id}", headers=headers
                        ) as resp:
                            logger.success(
                                f"Successfully purged {server_id=} from validator={validator.hotkey}: {await resp.json()}"
                            )
                except Exception as exc:
                    logger.warning(
                        f"Error purging {server_id=} from validator={validator.hotkey}: {exc}"
                    )
