"""What the recorder stores of igris_c: its camera streams and its ``state.jsonl`` row.

``cameras`` is the table of the robot's camera streams (topics, views, sizes) and the default
selection; ``rows`` builds one hit-execution row from the topics ``robot.dds.robot_topics`` reads.
The generic recording code (``igris_c_teleop.recording``) gets both as arguments.
"""
