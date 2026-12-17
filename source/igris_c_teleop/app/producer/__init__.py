"""The producer (``igris-c-gmr``): retarget headset poses and publish the motion reference over SDK DDS.

cli     command-line options (the ``--help`` text) and the start-up checks
params  TeleopParams: the tunable values of retargeting, walking, convergence and arm hold
stages  what one loop tick does, stage by stage
io      ProducerIO: every endpoint, opened and closed in a fixed order
loop    main(): start-up, the order of one tick, shutdown
"""

from .cli import DEFAULT_ROBOT, parse_args
from .loop import main

__all__ = ["DEFAULT_ROBOT", "main", "parse_args"]
