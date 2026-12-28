#!/usr/bin/env python3
"""Read-only SDK 11.3.8 RPC and Subnet 128 verification."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neurons.shared.chain_adapter import ChainAdapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", default="finney")
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--netuid", type=int, default=128)
    args = parser.parse_args()
    adapter = ChainAdapter(args.network, args.endpoint)
    try:
        snapshot = adapter.metagraph_snapshot(args.netuid)
        print(f"endpoint={adapter.subtensor.endpoint}")
        print(f"block={snapshot.block}")
        print(f"netuid={snapshot.netuid}")
        print(f"uids={len(snapshot.uids)}")
        print(f"active={sum(bool(value) for value in snapshot.active)}")
        print(f"hotkeys={sum(bool(value) for value in snapshot.hotkeys)}")
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
