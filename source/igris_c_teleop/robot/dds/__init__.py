"""igris_c DDS (CycloneDDS through ``igris_c_sdk``): channel, robot-command publishers, control-mode
service client, state readers and the teleop signal topics.

The motion reference (``retarget_frame``), HandCmd (``hand_cmd``), cmd_vel (``cmd_vel``) and the
control-mode requests (``control_mode``) drive the real robot (ROBROS hardware-change approval and
validation before running against it); RefState (``ref_state``) is display-only for the headset.
LowState and RobotState (``state_readers``) are read-only inputs of the convergence ramp;
``subscribers`` feeds the stream's robot-state ring buffers, ``robot_topics`` the recorder, and
``teleop_signals`` carries the session signals between producer, stream and recorder. The modules are
imported explicitly by their users; the SDK is loaded on first use (``robot.sdk.import_sdk``).
"""
