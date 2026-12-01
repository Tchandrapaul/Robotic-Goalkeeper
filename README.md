# Robotic Goalkeeper

Experimental EGN4060C pivot goalie. A Linux PC captures the ball, estimates its
trajectory, previews paddle movement, and sends target angles over UDP. A
Raspberry Pi drives the stepper using a continuous acceleration/braking planner.

The current calibration workflow uses ball-color calibration and an 8 × 10.5-inch
notebook for floor mapping. Camera position is entered in local settings.
Single-camera airborne estimates and interception accuracy remain experimental.

## 1. Set up the vision PC

Run commands from the repository folder. The camera tools use Linux V4L2 and
open desktop windows. Use a desktop session for vision and calibration.

```bash
sudo apt install python3-venv v4l-utils
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For an existing environment in the parent folder, activate it instead:

```bash
source ../.venv/bin/activate
```

All subsequent PC commands use `python3` from the activated environment.

Create local geometry settings once, preserving any existing setup:

```bash
test -f config/live_settings.json || cp config/live_settings.example.json config/live_settings.json
```

Edit the local file to match the actual assembly. All geometry values use meters.

| Setting | Meaning |
| --- | --- |
| `ball_diameter_m` | Actual ball diameter |
| `camera_center_m` | `[x, y, z]` camera lens position relative to the blocking-line origin |
| `goal_width_m`, `goal_height_m` | Inside goal dimensions |
| `pivot_height_m` | Shaft center height above the playing surface |
| `paddle_length_m`, `paddle_width_m` | Full paddle dimensions |
| `paddle_below_pivot_m` | Distance from pivot to the paddle's lower end |
| `angle_min_deg`, `angle_max_deg` | Legacy settings; live tracker overrides these from `src/motion_limits.py` |
| `preview_speed_deg_s` | Simulated paddle speed |

The origin is at floor level directly beneath the paddle pivot on the blocking
line. X is image-right, Y points toward the shooter, and Z points upward. A camera
behind the blocking line has negative Y. The live tracker and receiver share the limits in `src/motion_limits.py`.
The example dimensions require verification for each assembly.

### Camera placement

The camera can be placed at different distances from the blocking plane. Enter
its actual lens position in `camera_center_m`, measured in meters from the floor
point directly beneath the paddle pivot on the blocking plane:

- X measures sideways displacement, positive toward image-right.
- Y measures distance toward the shooter. Behind the blocking plane is negative.
- Z measures lens height above the playing surface.

For example, a centered camera lens 20 inches behind the blocking plane and
42 inches above the playing surface uses:

```json
"camera_center_m": [0.0, -0.508, 1.0668]
```

Measure from the camera lens. After changing its position, update these values
and run `python3 src/live_goalie.py --calibrate`. A tilt-only change also requires
floor recalibration. Keep the camera fixed after calibration. Notebook calibration
provides the floor mapping; camera position must still be supplied in settings.

**Returning from ArUco experiments:** run notebook calibration again before
tracking. The current code uses raw camera pixels and manually entered camera
position. An old `aruco_single_v2` floor file contains a mapping for corrected
pixels and must be replaced by a fresh notebook calibration.

## 2. Calibrate and run on the PC

Run both calibration steps followed by tracking:

```bash
python3 src/live_goalie.py --ball-calibrate --calibrate
```

The color window opens first. Click a colored patch inside the ball to sample
its color, then adjust HSV sliders as needed. Aim for the ball's colored regions
to appear white in the mask while the background stays mostly black. S saves,
Q cancels. The green outline provides a preview using the current detector.

Next place a measured **8 × 10.5-inch notebook** flat on the floor. Put its
8-inch edge across the goal and its near edge toward the camera. Exclude spirals
from the rectangle. Initial placement prompts use inches and ask for:

- Near-edge distance forward from the paddle's blocking line.
- Notebook center's sideways offset, with zero centered and image-right positive.

The guide box is an image search area. The physical measurements establish the
floor coordinates. Reuse the same notebook location on later runs or press E
to change its placement. After moving or tilting the camera, recalibrate the
floor and update `camera_center_m` if the lens position changed.

| Notebook control | Action |
| --- | --- |
| Enter or S | Confirm/save a valid detected or reviewed outline |
| Space | Freeze the detected outline for review |
| M | Select corners manually |
| Drag corners | Correct a frozen outline |
| R | Return to live view |
| E | Request new placement measurements on save |
| Q | Cancel |

After calibration, select a tracking region covering the floor approach and the
space for airborne balls. Calibration cancellation exits the integrated run.
Previous floor calibration is backed up when a replacement is saved.

### Common launch commands

```bash
# Reuse saved settings and calibrations, with simulation
python3 src/live_goalie.py

# Calibrate a new ball, then track
python3 src/live_goalie.py --ball-calibrate

# Recalibrate the floor after a camera move
python3 src/live_goalie.py --calibrate

# Use another ball profile
python3 src/live_goalie.py --config config/pink_ball.json

# Use another camera index
python3 src/live_goalie.py --camera 2

# Restore automatic camera image controls
python3 src/live_goalie.py --camera-auto

# Calibrate both and send commands to the Pi
python3 src/live_goalie.py --ball-calibrate --calibrate --pi-ip PI_IP

# Normal PC-to-Pi run with saved calibration
python3 src/live_goalie.py --config config/hsv_config.json --pi-ip PI_IP
```

Replace `PI_IP` with the Pi's address. The development setup used `192.168.68.93`.

### All live tracker options

| Option | Default / behavior |
| --- | --- |
| `--config PATH` | Ball HSV JSON, default `config/hsv_config.json` |
| `--settings PATH` | Geometry/camera JSON, default `config/live_settings.json` |
| `--calibration PATH` | Floor JSON, default `config/floor_calibration.json` |
| `--camera N` | Camera index, default 0 |
| `--ball-calibrate` | Color calibration first, saving to `--config` |
| `--calibrate` | Notebook calibration before tracking, saving to `--calibration` |
| `--camera-auto` | Automatic exposure, white balance and focus; skips brightness tuning |
| `--pi-ip ADDRESS` | Enable UDP output to that Pi |
| `--motor-port PORT` | UDP destination port, default 5005 |
| `-h`, `--help` | Show available options |

This revision's CLI has no ArUco, lens-calibration, fast-intercept or timing-log
options. Use the table above when launching this checkout.

### Tracking controls and diagnostics

| Key | Action |
| --- | --- |
| Q | Quit |
| R | Reselect tracking area and reset tracking/geometry history |
| M | Toggle color-mask window |
| S | Save a snapshot set in `snapshots/` |

Snapshots include the camera view, overlay, mask, simulation and state JSON.
Automatic loss captures also save short groups around tracking failures. There
is no A-key automatic-snapshot toggle in this version. Wait
for the saved message when collecting diagnostics. These files are ignored by Git.

FOLLOW gently aims toward the current estimated position. APPROACH uses a faster
response when recent depth measurements consistently move toward the goal, before
a reliable crossing prediction exists. INTERCEPT aims toward a predicted crossing.
A predicted bounce no longer immediately clears the last blocking-angle latch;
it may hold briefly while new observations establish the path. This does not
predict bounce physics. HOLD indicates no usable target. The drawing is a simulation;
physical paddle position requires observation. Retained trajectories can continue
sending commands briefly through detection loss. Lens distortion is uncorrected.

## 3. Set up the Pi and network

The PC and Pi need connectivity over UDP port 5005. Packet acceptance does not
require synchronized clocks.
Find each machine's address on that machine:

```bash
hostname -I
```

On Ubuntu, SSH can provide terminal access to the Pi:

```bash
sudo apt install openssh-server
sudo systemctl enable --now ssh
```

From the PC:

```bash
ssh USERNAME@PI_IP
```

Use the Pi's account credentials. The development account was
`kevin2796@192.168.68.93`. Motor control needs Python 3 and `lgpio` on the Pi.
On Ubuntu with the packaged library available:

```bash
sudo apt install python3-lgpio
python3 -c "import lgpio; print(lgpio.__file__)"
```

Use the Pi's working GPIO environment and permissions. If using a virtual
environment, create it with `--system-site-packages` to access the apt-installed
library. Run the receiver from `~/Robotic-Goalkeeper` or your actual repo path.
The motor-only receiver imports standard Python modules and `lgpio`.

Copy the complete motor dependency set from the PC when deploying manually:

```bash
scp src/{vision_motor_receiver,vision_link,continuous_goalie,moveGoalieTest,motion_limits}.py USERNAME@PI_IP:~/Robotic-Goalkeeper/src/
```

If SSH key authentication is unavailable, add `-o PubkeyAuthentication=no` to
`ssh` or `scp` and enter the Pi account password in the terminal.

## 4. Run the motor receiver

Confirm the driver settings and wiring match these code assumptions:

| Signal | BCM GPIO | Physical header pin |
| --- | --- | --- |
| Pulse | 18 | 12 |
| Direction | 23 | 16 |

The pulse scale is **1600 pulses/revolution**. The software uses **90° as vertical**.
The current receiver uses manual centering and has no switch-based homing or
physical limit monitoring. Angle is estimated from commanded pulses.

Start with the receiver's default dry run on the Pi:

```bash
python3 src/vision_motor_receiver.py --pc-ip LAPTOP_IP
```

`LAPTOP_IP` is the address of the computer running CV or the manual sender.
The receiver ignores packets from other addresses.

For physical movement, use the established manual centering procedure. With motor
power off, align the paddle at 90°, clear the travel area, then power on and type
CENTERED at the prompt. Keep the power cutoff accessible.

```bash
python3 src/vision_motor_receiver.py --pc-ip LAPTOP_IP --rpm 5 --live
```

The shared `src/motion_limits.py` sets `LOW, HIGH = 10.0, 170.0`, the team's
physically tested range for this assembly. Targets are clamped to it. Keep this
file identical on the PC and Pi; changing it requires redeploying and restarting.
The team has also tested blocking at 120 RPM. For that established setup:

```bash
python3 src/vision_motor_receiver.py --pc-ip LAPTOP_IP --rpm 120 --live
```

| Receiver option | Default / behavior |
| --- | --- |
| `--pc-ip ADDRESS` | Required allowed sender IP |
| `--port PORT` | 5005 |
| `--live` | Enable GPIO after the centering prompt; omitted means dry run |
| `--chip N` | Explicit GPIO chip; otherwise autodetect |
| `--rpm NUMBER` | Peak RPM, default 60; accepted CLI range 5–300 |
| `--accel NUMBER` | Positive pulse-frequency acceleration, default 20000 Hz/s |
| `-h`, `--help` | Show options |

Accepted parameter ranges are software validation limits, not verified hardware
performance. The continuous planner accelerates, brakes and retargets during
movement. HOLD or expired packets request braking. Ctrl-C stops the receiver;
the driver can retain holding torque afterward.

The sender normally updates at up to 20 Hz (independent of camera FPS). The Pi
brakes after 250 ms without a newly accepted command, using its own monotonic
clock. Session and sequence checks reject other sessions, duplicates and reordered
packets. They do not measure network transit delay. The receiver locks to the first
valid sender session. Restart and recenter the receiver when restarting or changing sender
programs. Use one motor receiver at a time and a trusted local network.

## 5. Manual angle tests

Start the same Pi receiver, then run this on the PC:

```bash
python3 src/udp_angle_sender.py --pi-ip PI_IP
```

Type an angle between 0 and 180. The sender repeats it until changed. H requests
HOLD, and Q quits. The receiver applies its configured range. Stop the CV sender
before starting manual control, and restart the receiver for the new session.

Sender options are `--pi-ip ADDRESS` (required), `--port PORT` (default 5005), and
`--help`. Keep speed and travel within the physically tested setup.

## 6. Standalone calibration and older test programs

```bash
# Color only, default camera 0
python3 src/calibrate_color.py

# Camera 2, saving a separate ball profile
python3 src/calibrate_color.py 2 --output config/my_ball.json

# Notebook floor only
python3 src/calibrate_floor.py

# Camera 2, saving a separate floor profile
python3 src/calibrate_floor.py 2 --output config/my_floor.json

# Probe camera indices and save diagnostic images
python3 src/camera_check.py

# Original standalone color tracker
python3 src/ball_tracker.py

# Older stop/start motor test in dry run
python3 src/moveGoalieTest.py --dry-run

# Separate homing-controller simulation
python3 src/move_goalie.py --dry-run
```

Both calibration programs accept positional `camera` (default 0), `--output PATH`,
`--settings PATH` and `--camera-auto`. Defaults are the shared HSV file or local
floor file respectively. The original `ball_tracker.py` runs on camera 0 and accepts Q to quit.
`camera_check.py` scans its configured index range.

`moveGoalieTest.py` accepts `--port`, `--max-rpm` (default 10, range 10–150),
`--chip`, and `--dry-run`. Its classes/constants are also dependencies of the
current continuous controller, so keep the file.

`move_goalie.py` accepts `--port`, `--max-rpm` (default 60, range 10–150),
`--chip`, and `--dry-run`. Its live path automatically homes using BCM17/24,
assumes switch reference angles, and implements limit recovery. Keep it as
experimental homing work until the actual switch assembly is verified.

`udp_angle_receiver.py` is an older receiver. It imports `move_goalie.Goalie` but
does not establish `position_known`, so movement fails with the current class.
Use `vision_motor_receiver.py` for the working PC-to-Pi workflow. Its legacy
options are `--port`, `--max-rpm`, `--chip`, and `--dry-run`.

## Files and troubleshooting

- Keep all imported modules in `src/`, including `moveGoalieTest.py`.
- `config/hsv_config.json` is tracked shared ball calibration. Saving over it
  changes the team's default. Use another profile with `--output`/`--config`
  when needed. `config/pink_ball.json` is an optional example.
- Local geometry, floor/lens calibration backups, snapshots and Python caches
  are ignored. Keep local `code*.zip` source snapshots out of commits.
- If the Pi prints nothing, check `--pc-ip` against the laptop address, PC
  `--pi-ip` against the Pi address, matching ports and
  network/firewall rules. The receiver prints periodic rejection diagnostics.
- If the camera is unavailable, close other camera apps and check its index
  using `v4l2-ctl --list-devices` or `camera_check.py`.
- Live capture requests 1280 × 720 MJPG at 90 FPS by default; a saved ball
  profile can override `camera_fps`. Recent testing delivered about 59 FPS. Check delivered/capture FPS in the
  terminal. Dynamic frame-rate control is disabled at startup when supported.
- For dark or blurry images, improve lighting and inspect the exposure report.
  `--camera-auto` restores automatic controls. Local camera settings can specify
  `camera_exposure_time`, `camera_gain`, `camera_max_exposure`,
  `camera_target_brightness`, `camera_white_balance_k`, `camera_focus`,
  `camera_lock_white_balance` and `camera_lock_focus`. Exposure control values
  use the device's units; the startup report also prints milliseconds.
- If tracking works but physical movement differs from the preview, check the
  receiver's range, speed, acceleration, manual reference and driver pulse scale.


### Repeatable green-ball camera setup

Run `../.venv/bin/python src/live_goalie.py --ball-calibrate` with the taped ball.
Saving with **s** stores the measured exposure, gain, white balance and focus in
`camera_settings` alongside HSV. Normal launches restore these values and skip
brightness tuning. Recalibrate when lighting or the camera changes. Calibration
requests 720p MJPG at 90 FPS by default; delivered FPS still depends on the camera.
Set `camera_fps` in the saved profile to 60 if needed. Initial tuning caps exposure
at 4 ms and increases gain first; add lighting if the image is dark.
`--camera-auto` is a temporary automatic-control override; profile saving requires
locked controls. Existing HSV profiles still work, but lack repeatable image settings
until calibrated again.

The shared `src/motion_limits.py` defines the team's verified 10–170 degree range.
Copy it alongside the receiver to the Pi when deploying. Manual centering is still
required; these software limits do not provide homing or physical switch protection.
Isolated invalid 3D measurements are skipped without immediately deleting trajectory
history; the existing 0.25-second history timeout and explicit motion resets remain.

### Demonstrated behavior and remaining limitations

The team reports smoother tracking with a neon-green taped ball and successful
physical blocks, including tests at approximately 1 m. The detector includes a
filled, round color-silhouette fallback for weak grayscale edges. Isolated invalid
3D measurements are skipped while the existing history timeout remains active.

Fast shots, approach recognition and bouncing shots remain inconsistent. Saved
successful clips demonstrate individual blocks, not a measured overall success
rate. Airborne geometry, floor mapping away from the notebook and actual motor
position are not independently validated by the preview. Receiver angle and RPM
are commanded-motion estimates, not encoder feedback to this application.

Keep the final code together with the tested local ball profile, geometry and floor
calibration when preparing a demo. Those local files may be ignored by Git; a code
commit alone does not preserve the complete tested setup.
