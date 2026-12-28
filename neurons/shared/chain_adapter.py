"""Bittensor 11.x chain access boundary."""
from __future__ import annotations

from ipaddress import ip_address
from urllib.request import urlopen
from typing import Any, Optional

import bittensor as bt


class MetagraphSnapshot:
    def __init__(self, adapter: "ChainAdapter", netuid: int, max_uids: Optional[int] = None) -> None:
        self._adapter = adapter
        self.netuid = netuid
        self.max_uids = max_uids
        self.sync()

    def sync(self, subtensor: Any = None) -> None:
        current = self._adapter._build_snapshot(self.netuid, self.max_uids)
        self.__dict__.update(current.__dict__)
        self._validator_trust = None

    @property
    def validator_trust(self) -> list[float]:
        # Only the interactive tools need this extra storage query.
        if self._validator_trust is None:
            values = self._adapter.subtensor.query(
                ("SubtensorModule", "ValidatorTrust"), params=[self.netuid], block=self.block
            )
            self._validator_trust = [int(value) / 65535 for value in values[:self.n]]
        return self._validator_trust


class ChainAdapter:
    """Thin boundary around SDK 11.x Subtensor and its raw transport methods."""

    def __init__(self, network: str = "local", endpoint: Optional[str] = None) -> None:
        # SDK 11 accepts a websocket URL directly as the network value.
        # This is required for private localnet endpoints.
        self.network = network
        selected_network = endpoint if endpoint and endpoint.startswith("ws") else network
        kwargs = {}
        if endpoint and selected_network == network:
            kwargs["fallback_endpoints"] = [endpoint]
        self.subtensor = bt.Subtensor(network=selected_network, **kwargs)

    def close(self) -> None:
        close = getattr(self.subtensor, "close", None)
        if close:
            close()

    def query(self, module: str, storage_function: str, params: Optional[list[Any]] = None) -> Any:
        return self.subtensor.query((module, storage_function), params=params or [])

    def query_map(self, module: str, storage_function: str, params: Optional[list[Any]] = None) -> Any:
        return self.subtensor.query_map((module, storage_function), params=params or [])

    def compose(self, call: Any) -> Any:
        return self.subtensor.compose(call)

    def submit_call(self, call: Any, wallet: Any) -> Any:
        return self.subtensor.submit_call(call, wallet=wallet)

    def metagraph_snapshot(self, netuid: int, max_uids: Optional[int] = None) -> MetagraphSnapshot:
        return MetagraphSnapshot(self, netuid, max_uids)

    def _build_snapshot(self, netuid: int, max_uids: Optional[int]) -> Any:
        """Read all registered neurons at one block without commitment lookups."""
        from types import SimpleNamespace

        graph = self.subtensor.subnets.metagraph(netuid, commitments=False)
        if graph is None:
            raise ValueError(f"Subnet {netuid} has no metagraph")
        neurons = graph.neurons[:max_uids]
        axons = []
        raw_axons = graph.raw.get("axons") or []
        for neuron in neurons:
            host, _, port = (neuron.axon or "0.0.0.0:0").rpartition(":")
            raw = raw_axons[neuron.uid] if neuron.uid < len(raw_axons) else None
            raw = raw or {}
            is_serving = bool(neuron.axon) and host not in ("0.0.0.0", "[::]") and 1 <= int(port) <= 65535
            axons.append(SimpleNamespace(
                ip=host.strip("[]"), port=int(port), is_serving=is_serving,
                uri=f"ws://{neuron.axon}" if is_serving else None,
                hotkey=neuron.hotkey, coldkey=neuron.coldkey,
                ip_type=6 if host.startswith("[") else 4,
                version=raw.get("version", 0), protocol=raw.get("protocol", 0),
            ))
        # Keep the legacy numeric total-stake scale (whole units of the subnet).
        total_stake = [neuron.total_stake.rao / 1_000_000_000 for neuron in neurons]
        return SimpleNamespace(
            netuid=netuid, n=len(neurons), block=graph.block,
            emission=[n.emission.rao / 1_000_000_000 for n in neurons],
            weight_update_tempo=graph.tempo,
            uids=[neuron.uid for neuron in neurons],
            hotkeys=[neuron.hotkey for neuron in neurons],
            coldkeys=[neuron.coldkey for neuron in neurons],
            active=[neuron.active for neuron in neurons],
            validator_permit=[neuron.validator_permit for neuron in neurons],
            last_update=[neuron.last_update for neuron in neurons],
            axons=axons, stake=total_stake, total_stake=total_stake,
            trust=[neuron.trust for neuron in neurons],
            consensus=[neuron.consensus for neuron in neurons],
            incentive=[neuron.incentive for neuron in neurons],
        )

    def get_current_block(self) -> int:
        return self.subtensor.block

    def tempo(self, netuid: int) -> int:
        return self.query("SubtensorModule", "Tempo", [netuid])

    def blocks_since_last_step(self, netuid: int) -> int:
        return self.query("SubtensorModule", "BlocksSinceLastStep", [netuid])

    def weights(self, netuid: int, block: Optional[int] = None) -> list:
        return list(self.subtensor.query_map(
            ("SubtensorModule", "Weights"), params=[netuid], block=block
        ))

    @staticmethod
    def _detect_public_ip() -> str:
        for url in ("https://api.ipify.org", "https://checkip.amazonaws.com"):
            try:
                with urlopen(url, timeout=4) as response:
                    address = ip_address(response.read(64).decode("ascii").strip())
                if address.is_global and not address.is_multicast:
                    return str(address)
            except (OSError, ValueError):
                continue
        raise RuntimeError("Cannot determine public IP. Configure external_ip explicitly.")

    def ensure_endpoint(self, wallet, graph, external_ip: Optional[str], port: int) -> bool:
        """Publish once after binding. Existing SDK 10 version metadata is immaterial."""
        hotkey = wallet.hotkey.ss58_address
        if hotkey not in graph.hotkeys:
            raise RuntimeError(f"Validator hotkey is not registered on subnet {graph.netuid}")
        current = graph.axons[graph.hotkeys.index(hotkey)]
        if not external_ip:
            try:
                external_ip = self._detect_public_ip()
            except RuntimeError:
                if not current.is_serving or current.port != port or current.protocol != 4:
                    raise
                bt.logging.warning("IP detection failed. Keeping existing chain endpoint.")
                external_ip = current.ip
        address = ip_address(external_ip)
        if (address.is_unspecified or address.is_multicast or
                (self.network != "local" and not address.is_global)):
            raise ValueError("Configure a routable external_ip, separate from transport.host")
        if not 1 <= port <= 65535:
            raise ValueError("Invalid validator port")
        if (current.is_serving and ip_address(current.ip) == address
                and current.port == port and current.protocol == 4):
            bt.logging.info(f"Validator endpoint unchanged | ip={address} port={port}")
            return False
        intent = bt.ServeAxon(netuid=graph.netuid, ip=str(address), port=port, protocol=4)
        self.subtensor.execute(intent, wallet).raise_for_failure()
        bt.logging.info(f"Published validator endpoint | ip={address} port={port}")
        return True

    def blocks_since_last_update(self, netuid: int, uid: int) -> int:
        block = self.subtensor.block
        updates = self.subtensor.query(("SubtensorModule", "LastUpdate"), params=[netuid], block=block)
        if updates is None or not 0 <= uid < len(updates):
            raise ValueError(f"No weight update entry for subnet {netuid}, UID {uid}")
        return block - updates[uid]

    def set_weights(self, wallet: Any, netuid: int, uids: list[int], weights: list[int], **kwargs: Any) -> tuple[bool, str]:
        """Submit weights through the SDK 11 intent API."""
        intent = bt.SetWeights(
            netuid=netuid, uids=uids, weights=[weight / 65535 for weight in weights],
            version_key=kwargs.pop("version_key", 0),
        )
        result = self.subtensor.execute(intent, wallet, **kwargs)
        return result.success, result.message
