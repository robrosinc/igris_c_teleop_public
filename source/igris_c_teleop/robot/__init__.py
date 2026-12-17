"""The igris_c adapter: everything that knows the robot software.

The only package that imports ``igris_c_sdk`` (the public SDK wheel of the pixi env) and names its
symbols (control-mode commands, robot states, topics, message types). The other packages get robot
facts from here as arguments.

* ``sdk``: import of the binding.
* ``dds``: the DDS channel, the robot-command publishers (motion reference, HandCmd, cmd_vel), the
  control-mode service client, the state readers, the stream's state subscriptions, the recorder's
  topic readers and the teleop signal topics.
* ``camera``: camera frames from the SDK image topic.
* ``modes``: controller events -> control-mode commands, the robot states that follow the reference.

Nothing here imports the binding at module load; it is loaded on first use.
"""
