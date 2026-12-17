"""The PC side's control items, answered to the headset over the 9102 control plane (vr_link 3.2).

``registry`` holds the items in catalog order, builds their state and answers every request with exactly one result;
``number`` is the entry of a value set on the PC (grid, allowed headset states); ``stage`` is the producer loop's step
that moves requests, results and status between the registry and the link. Robot facts (which robot readouts exist,
their texts) come in from ``robot.status``, the teleop values from ``app.producer.settings``; ``app`` builds the
registry. The wire codec and the 9102 writer are ``link``'s.
"""
