# igris_c_teleop

VR teleoperation producer for the **IGRIS-C** humanoid.

The VR headset (`vr_system`) streams the operator's full-body skeleton, head pose, hands and
controller state to this host over TCP (`vr_link`). This producer retargets the human motion
onto IGRIS-C, shapes the reference for smooth transitions, and publishes it to
`igris_c_inference_node` using DDS through `igris_c_sdk`. The producer sends hand,
walking, and control-mode commands over the same SDK. [GMR](https://github.com/YanjieZe/GMR)

> The DDS output of this producer moves a real robot and switches its control mode.
> Validate on a simulator or with torque off before connecting to hardware.

## Release compatibility

Use teleop `v2.4.0` with `vr_system_v2.2.0.apk`. The producer and headset app
have separate versions. [Headset APK](https://github.com/robrosinc/igris_c_teleop_public/releases/tag/v2.3.0)

| Component | Compatible version |
| --- | --- |
| Inference for GMT and HWC | `igris_c_inference_public` v1.1.x. [Compatible checkout](https://github.com/robrosinc/igris_c_inference_public/tree/5241c4cb43220b82e2b78c89f5def0b2129e4b33) |
| Robot software | `igris_c` v2.x.x |

For GMT or HWC, upgrade the producer and inference together to use SDK DDS
v2 references. Existing Isaac Sim receivers use v1 with `--target isaac`.
Both formats use `<ns>/teleop/retarget_frame`. [Release notes and upgrade details](CHANGELOG.md#240---2026-12-02)

## Pipeline

```
VR headset (vr_system)
   │  skeleton, head pose, hands, controller   (TCP, vr_link)
   ▼
igris_c_teleop
   ├─ retarget      GMR: human skeleton -> IGRIS-C joints, neck from head pose
   ├─ shaping       resume anchor, convergence ramp, arm hold (see below)
   └─ outputs
        ├─ DDS    reference motion frame   ──>  igris_c_inference_node  ──>  robot (lowcmd)
        ├─ DDS    hand command            ──>  robot
        ├─ DDS    walk velocity (cmd_vel)  ──>  robot or inference node (thumbsticks)
        ├─ DDS    control-mode request    ──>  robot   (controller buttons)
        └─ DDS    motion feedback         ──>  headset HUD (via stream)

stream                     robot camera + robot state (DDS)  ──>  headset   (started by `pixi run teleop`)
recorder (optional)        robot state, commands, camera frames (DDS, read only)  ──>  files   (`--record`)
```

Source layout follows the pipeline (`source/igris_c_teleop/`): `link` (TCP link to the headset:
pose receiver, video and robot-state sender), `uplink` (headset input), `retarget` (with the GMR
subset in `retarget/gmr`), `shaping`, `dds` (outputs), `recording` (the recorder), `app` (entry points).

## Setup

Requirements: Linux x86_64, git, [pixi](https://pixi.sh), network access to GitHub, conda-forge
and PyPI. Pixi installs the pinned `igris_c_sdk` wheel and the `vr_link` submodule (wire schema)
for the environment.

```bash
git clone --recurse-submodules <this repo>
cd igris_c_teleop
scripts/setup.sh          # submodules + pixi install + check-env
```

Or step by step:

```bash
git submodule update --init --recursive
pixi install
pixi run check-env        # should print the SDK path under .pixi/envs
```

## Code formatting

From the repository root, run `pixi run fmt` to format the project's Python code in place.
Pixi installs Ruff. Ruff uses the settings in `pyproject.toml` and skips the `thirdparty/`
submodules when scanning the repository.

```bash
pixi run fmt -- --check                             # Check formatting without editing files
pixi run fmt -- source/igris_c_teleop/app/viewer.py  # Format one file
```

### Robot NUC: DDS on loopback

On the robot NUC, bind CycloneDDS to the loopback interface `lo`: set
`/robros/configs/cyclonedds/cyclonedds.xml` to the following, then restart IGRIS-C.

```xml
<CycloneDDS>
    <Domain>
        <General>
            <Interfaces>
                <NetworkInterface name="lo" autodetermine="false" />
            </Interfaces>
            <AllowMulticast>spdp</AllowMulticast>
        </General>
        <Discovery>
            <ParticipantIndex>auto</ParticipantIndex>
            <MaxAutoParticipantIndex>30</MaxAutoParticipantIndex>
        </Discovery>
        <Internal>
            <SocketReceiveBufferSize max="64MiB"/>
            <SocketSendBufferSize max="64MiB"/>
        </Internal>
    </Domain>
</CycloneDDS>
```

Why: the robot bridge, the inference node and this producer all run on the robot NUC, but
CycloneDDS bound to a wired or wireless interface still sends their traffic through that network
card. A TOP Fatal error of the BE201 network card takes the interface down, `lowcmd` stops, and the
robot stops after its 100 ms `lowcmd` timeout. On `lo`, DDS inside the NUC does not depend on the
card. The headset link (TCP) still uses the card, and DDS clients outside the NUC can no longer
reach the robot. Every DDS program on the NUC must then use this file (`CYCLONEDDS_URI`, see Run).

## Run

Start the PC side first, then the headset. Neither program has a start-up deadline: this producer
publishes nothing until a headset skeleton is connected, and the inference node waits until
reference frames arrive.

1. Start the robot controller / bridge (DDS `lowstate`, `handcmd`, control-mode service).
2. Start the teleop session.
   ```bash
   export CYCLONEDDS_URI=file:///robros/configs/cyclonedds/cyclonedds.xml   # robot NUC: DDS on lo (see Setup)
   pixi run teleop -- --dds_namespace igris_c_<unit> --dds_domain_id <id> --ros_domain_id <id> --target robot
   ```
   Without `CYCLONEDDS_URI` the session picks a network card, does not see the robot on `lo`, and
   the headset never becomes Active. Set it in every new terminal (or in `~/.bashrc`).
   `teleop` runs the producer and `vr-link-stream` (camera and robot state back to the headset)
   as two supervised processes. `--target` names what the session drives: `robot`, `usb`,
   `mujoco`, `isaac` or `shm`. Extra arguments are passed to the producer.

   Match both settings to the inference profile and the robot bridge.

   | Option | Must match | Default |
   |---|---|---|
   | `--dds_namespace` | robot bridge namespace (`<ns>/handcmd`, `<ns>/lowstate`, …) | Required |
   | `--dds_domain_id` | robot bridge DDS domain | 0 |
   | `--ros_domain_id` | inference node `domain_id` (`command.yaml`) | 91 |
3. Start the inference node. It subscribes to the reference frame on
   `/gmr/teleop/retarget_frame`, runs the policy and sends the joint command to the robot. It is
   a separate repository: see
   [igris_c_inference_public](https://github.com/robrosinc/igris_c_inference_public). Export the
   same `CYCLONEDDS_URI` in its terminal first: its `params.yaml` leaves the CycloneDDS XML empty.
4. Put on the headset, start `vr_system` and put it in **Active**. Wait for
   `VR skeleton connected` in the log.

The startup log prints the resolved topic names and domain ids. Compare them with what the robot
bridge and the inference node actually use before trusting a silent run.

Variants:

- **Without vision feedback (pass-through).** Run the same `teleop` session and check
  **NO CAMERA** on the headset's connect page.
- **Simulator.** `--target mujoco` or `--target isaac`. Isaac defaults to v1 on
  `<ns>/teleop/retarget_frame` for compatibility with existing Isaac receivers.
  Use `--retarget_dds_version 2` when using Isaac with a v2 receiver.
- **Camera calibration.** `--target robot` serves `data/calibration/igris_c_eyes_stereo.yaml`
  (`data/` is git-ignored) to the headset; without the file the session runs, sends no
  calibration and answers the headset's request with the reason. Create it on the machine the stereo camera is plugged into:
  `pixi run python tools/capture_checkerboard.py`, then `pixi run python tools/calibrate_cams.py`.
  The simulator targets compute the calibration from the camera model in
  `source/igris_c_teleop/link/configs/stream.yaml`.
- **Producer alone.** `pixi run producer -- --dds_namespace igris_c_<unit>` runs without
  the stream, for debugging and for replaying a recording (`--replay <file>.vrl3`).
  It cannot run a live session with `vr_system` v2.2.0 or newer: the headset stays in Resuming.
- **Recording playback.** `pixi run --locked replay -- path/to/recording.vrl3`
  plays back the pose on loopback in namespace `igris_c_replay`. It publishes
  reference frames only. A recording is the byte stream of the headset's uplink connection
  (port 9102). A recording made before protocol 3 (`.vrs1`) is refused.
- **Protocol version.** The headset app and this repo must use the same `vr_link` protocol
  major version (3). On a mismatch the receiving side logs an error and closes the connection.
  This repo speaks 3.2; a headset app on 3.0 or 3.1 keeps working and does not use what the later
  minor versions add (3.1: retarget preview, stream requests, discovery; 3.2: the
  [headset menu](#headset-menu-vr_link-32)).
- **Network.** The headset connects to TCP 9100 (video and state), 9101 (calibration) and
  9102 (poses). The stream also broadcasts a discovery beacon on UDP 9103 once per second on
  every IPv4 interface that is up, so a 3.1 headset can list this PC; `--no_beacon` turns it off.
- **Head camera.** The head colour camera is sent only while the headset asks for it.
  `--head_rgb on` sends it always, `--head_rgb off` never.
- **Retarget preview.** While the headset is stopped or paused and sends its live skeleton, the
  producer publishes the pose it would give on `<ns>/teleop/retarget_preview` for the headset
  display. It is not a robot command; `--no_preview` turns it off.
- **Viewer.** The producer opens a MuJoCo window when a display is available.

`pixi run producer -- --help` lists all options.

## Controls

Controller input is read only while the headset is Active. Right A belongs to the headset itself
(Start / Pause / Resume).

| Input | Action |
|---|---|
| Right B | control mode: low-level joint control (teleoperation) |
| Right thumbstick click | control mode: joint position hold |
| Left thumbstick click | control mode: motion preset HOME |
| Left thumbstick | walk forward / backward, step left / right |
| Right thumbstick left / right | turn left / right |
| Left X | start / stop a recording (the headset's record toggle; needs `--record`) |

The thumbsticks publish a walk velocity (`cmd_vel`, up to 0.5 m/s and 0.8 rad/s) only while a
stick is pushed; on release five zero commands follow, then nothing. The phone app or the robot
gamepad can therefore walk the robot while the sticks are idle, but do not drive from two of them
at once. The robot uses it in walk mode and ignores it in low-level joint control. `--no_walk_dds`
disables it.

### Headset menu (vr_link 3.2)

A 3.2 headset shows a menu that the producer serves on the uplink connection (port 9102); an older
headset gets nothing there.

- **ROBOT STATUS**: robot mode, E-stop, power, PDU and battery from `robotstate` and `pdustate`
  (display only).
- **Robot commands**: HOLD, HOME, WALK, LOW, WALK LOW, HAND INIT, and SIM RESET on a simulator
  target. LOW is the same request as right B. While the robot is stopped, WALK, LOW and WALK LOW
  wait for HOME. The texts and rules are drafts for the robot team to confirm before real-robot use.
- **TELEOP · PC**: walk speed, turn rate and converge rate, changeable while the headset is
  Stopped or Paused, for this producer run only.

`--no_control` turns the menu off; `--no_robot_commands` turns off only its robot commands.

## Recording

`--record` starts the recorder next to the producer. It only reads the robot's DDS topics and
stores them while the operator records; the one topic it writes is the recording state for the
headset HUD. It works the same against a simulator and the robot.

```bash
pixi run teleop -- --dds_namespace igris_c_<unit> --target isaac --record
```

The headset's record toggle (Left X, while Active) starts a recording and the next one ends it.
Each recording is one folder, `recordings/<session start>/<NNNN>/` in the working directory
(`--record_root`):

| File | Content |
|---|---|
| `state.jsonl` | 50 rows per second: `lowstate` (joint position, velocity, torque, IMU), `handstate`, `robotstate`, the low-level command on the wire (`lowcmd`), the last `cmd_vel`, and under `teleop` the hand command (`handcmd`). Every value carries the sender's stamp and the local receive time. |
| `<stream>/<capture stamp ns>.jpg` | every camera frame received during the recording, exactly as the robot sent it (not decoded or encoded again). `eyes_stereo` is one 1280x480 image with the left eye in the left half. |
| `images.jsonl` | one line per stored frame: the file, its capture stamp, the cameras it holds and the `record_index` of the row it arrived with. Rows and frames are matched by `record_index` or by the stamps. |
| `camera_info.jsonl` | camera calibrations, when the robot publishes them. |
| `segment.json` | selected cameras, image size per stream, start and end time, end reason and counts. `closed: false` marks a recording whose recorder was killed. |

- **Cameras.** `--record_cameras eyes_stereo,left_hand,right_hand` is the default; `d435_color`
  can be added and `none` stores the state only. Only the selected streams are subscribed, for the
  whole session, so each of them adds camera traffic from the robot to this PC.
- **Image rate.** Every received frame is stored. `--record_image_max_hz N` keeps a frame only when
  its capture time is at least 1/N s after the last kept one.
- **End of a recording.** The toggle, the end of the session (the open recording is closed), a
  write error or less than 1 GiB of free disk space. A recording does not start with less than
  5 GiB free. The HUD shows what the recorder reports, so it turns off when a recording ends for
  any of these reasons.
- **Recorder failure.** If the recorder exits after its start-up, teleoperation continues without
  recording and the HUD shows no recording. If it cannot start (record folder, a second recorder on
  the same namespace), the session stops at once.
- A simulator reset is not visible to the recorder: end the recording before resetting.

The recorder can also run alone: `pixi run python -m igris_c_teleop.app.recorder --dds_namespace
igris_c_<unit>` (`--help` lists its options).

## Reference shaping

The policy applies the reference without a rate limit of its own, so the producer shapes it
before publishing. All of these are on by default:

- **Convergence ramp** (`--no_converge`). On Start / Resume, when the headset's skeleton stream
  comes back after a loss, and when the robot enters low-level control, the upper-body reference
  ramps from the robot's measured pose to the operator's pose instead of jumping. The waist and
  leg reference is not ramped; `--converge_joints all` ramps every joint.
  `--no_reconnect_converge` removes the stream-loss case.
- **Resume anchor** (`--no_resume_anchor`). A turn or a walk the operator made while paused is
  not passed to the robot.
- **Arm hold** (`--arm_hold off`). An arm whose bare hand leaves the headset's tracking view is
  frozen, and ramps back when the hand is tracked again.
- **Motion feedback** (`--no_motion_feedback_dds`). The converging and arm-hold states are shown
  on the headset HUD. The headset also needs this feedback to become Active, so keep it on.

The reference frame is published once per headset record (about 52 Hz) and timed by the headset
clock. The producer's command loop runs at 100 Hz. `--no_source_timing` restores one reference
frame per loop tick.

## Verification checklist

Before the first use on hardware, and after bumping a submodule or the SDK wheel:

1. `pixi run check-env` passes.
2. With the headset **Active**, the inference node reports ready. Use `--measure_fps` to log
   the publication rate, about 52 Hz.
   Publishing stops on headset disconnect and resumes on reconnect: the log shows
   `convergence ramp started (skeleton (re)connected)` and the arms do not jump.
3. Torque off: the hand command arrives on the bridge at 100 Hz; each controller button sends
   exactly one control-mode request per press.
4. Torque on, safe posture: Pause the headset, move the arms away, Resume. The arms move
   smoothly to the operator's pose with no jump. Check a lower-body posture change across
   Pause / Resume in simulation before the robot: that reference is not ramped by default.
5. Bare hands: cover one hand. That arm stays still while the rest follows; it ramps back
   smoothly after uncovering.
6. Walk velocity, torque off first: push each thumbstick axis and read `cmd_vel` on the bridge:
   left forward gives +vx, left left gives +vy, right left gives +yaw rate, release gives five
   zeros and then no samples (with `--measure_fps` the `written` count stops). With the headset
   Active and the sticks idle, the phone app walks the robot as without the headset.
   Only then, in walk mode with torque on and a clear floor.
7. Viewer: with `--measure_fps` the log still reports `loop` about 100 Hz with the window open.
8. Headset menu (3.2 headset), in simulation first, then torque off: ROBOT STATUS matches the
   robot, each robot command shows the robot's answer, and after HOLD the menu offers WALK, LOW
   and WALK LOW again only once HOME has run.

Rollback to the unshaped reference: `--no_converge --arm_hold off`. Single switches:
`--converge_joints all` (whole-body ramp), `--no_reconnect_converge`, `--no_resume_anchor`, `--no_source_timing`,
`--no_viewer`, `--walk_stream_idle` (zero `cmd_vel` while Active and idle). Headset link:
`--no_preview`, `--no_beacon`, `--head_rgb off`, `--no_control` (no headset menu),
`--no_robot_commands` (menu without robot commands).

## Submodule

- `thirdparty/vr_link`: the wire schema shared with the headset app (protocol 3:
  `vr_link_common.fbs`, `vr_link_uplink.fbs`, `vr_link_downlink.fbs` and their generated bindings). The TCP receiver, the downlink sender and the DDS helpers that used to
  live there are in `source/igris_c_teleop/link` (the stream process is
  `source/igris_c_teleop/app/stream.py`), the camera calibration tools in `tools/`.

## License

`source/igris_c_teleop/retarget/gmr` holds the part of
[GMR (General Motion Retargeting)](https://github.com/YanjieZe/GMR) this producer uses, copied
from our fork `robrosinc/GMR` (f3f78b1): the retargeter, the IGRIS-C IK configuration and robot
model, the hand command mapping and the motion utilities. GMR is Copyright 2025 Yanjie Ze and
released under the **MIT License**; the license text is kept in
`source/igris_c_teleop/retarget/gmr/LICENSE` and applies to our modifications of that code as well.
