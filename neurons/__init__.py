"""
Neurons - Three-tier compute resource management platform for Bittensor.

This package provides a complete implementation of a three-tier architecture:
- Validator: Challenge validation, weight management, data storage
- Miner: Worker management, resource aggregation, network communication
- Worker: System monitoring, task execution, resource provision
"""

__version__ = "1.0.0"

# SDK 11.x removed bt.logging. Install the project logger adapter when the
# package is imported so existing call sites keep their logging behavior.
from .shared.bittensor_compat import install_logging_compat
install_logging_compat()
