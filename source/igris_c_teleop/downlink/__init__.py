"""The stream's downlink pipeline: camera frames and robot state to the headset.

``frame`` is the camera frame and the source interface the pump reads, ``pump`` the source -> encoder ->
downlink server loop, ``robot_state`` the per-frame ``RobotState`` / ``Signals`` assembly, ``config`` the
downlink sections of the stream configuration. Robot facts (the camera source, the DDS readers, the robot's
config sections) come in from ``app``; the wire codec and transports are ``link``'s.
"""
