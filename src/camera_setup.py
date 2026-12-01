"""Apply the camera control verified in Brio tests on every startup."""
import re
import subprocess


def configure_camera_timing(camera_index=0):
    device = f'/dev/video{camera_index}'
    command = [
        'v4l2-ctl', f'--device={device}',
        '--set-ctrl=exposure_dynamic_framerate=0',
        '--get-ctrl=exposure_dynamic_framerate',
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5)
    except FileNotFoundError:
        print('CAMERA WARNING: v4l2-ctl missing; could not disable dynamic frame rate.', flush=True)
        return False
    except subprocess.TimeoutExpired:
        print('CAMERA WARNING: setting frame-rate control timed out.', flush=True)
        return False
    if result.returncode != 0 or not re.search(r'exposure_dynamic_framerate:\s*0\b', result.stdout):
        detail = (result.stderr or result.stdout).strip()
        print(f'CAMERA WARNING: dynamic frame rate was not verified off on {device}: {detail}', flush=True)
        return False
    print(f'CAMERA: dynamic frame rate OFF on {device} (verified); delivered FPS still measured separately.', flush=True)
    return True


# ---------------------------------------------------------------------------------------------
# Lock the image: auto exposure / auto white balance / autofocus all change colors, brightness and
# edge sharpness from frame to frame, which shows up as outline jitter and shifting HSV matches.
# ---------------------------------------------------------------------------------------------
_CTRL_LINE = re.compile(r'^\s*(\w+)\s+0x[0-9a-f]+\s+\((\w+)\)\s*:\s*(.*)$')


def _list_controls(device):
    try:
        result = subprocess.run(['v4l2-ctl', f'--device={device}', '--list-ctrls'],
                                capture_output=True, text=True, timeout=5)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    controls = {}
    for line in result.stdout.splitlines():
        match = _CTRL_LINE.match(line)
        if not match:
            continue
        name, kind, rest = match.groups()
        values = dict(re.findall(r'(\w+)=(-?\d+)', rest))
        controls[name] = {'type': kind, **{k: int(v) for k, v in values.items()}}
    return controls


def _set_control(device, name, value):
    try:
        result = subprocess.run(['v4l2-ctl', f'--device={device}', f'--set-ctrl={name}={int(value)}'],
                                capture_output=True, text=True, timeout=5)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _first(controls, *names):
    for name in names:
        if name in controls:
            return name
    return None


def lock_camera_image(camera_index=0, settings=None):
    """Configure exposure; white balance and focus remain automatic unless opted in.

    camera_auto overrides all manual options and restores automatic controls.
    camera_lock_white_balance / camera_lock_focus opt in to locking their current
    reported values; explicit camera_white_balance_k / camera_focus values also opt in.
    """
    settings = settings or {}
    device = f'/dev/video{camera_index}'
    controls = _list_controls(device)
    if not controls:
        print(f'CAMERA WARNING: cannot read controls on {device}; image mode not verified.', flush=True)
        return False
    auto = bool(settings.get('camera_auto', False))
    expected, report, problems = {}, [], []

    def set_verified_later(name, value):
        if not name or not _set_control(device, name, value):
            problems.append(f'{name or "required control"} could not be set')
            return False
        expected[name] = int(value)
        return True

    ae = _first(controls, 'auto_exposure', 'exposure_auto')
    exposure = _first(controls, 'exposure_time_absolute', 'exposure_absolute')
    if ae:
        if auto:
            # UVC webcams commonly support aperture priority (3), others full auto (0).
            for value in (3, 0):
                if _set_control(device, ae, value):
                    expected[ae] = value
                    report.append('exposure automatic')
                    break
            else:
                problems.append('automatic exposure could not be restored')
        elif set_verified_later(ae, 1):
            if 'camera_exposure_time' in settings:
                set_verified_later(exposure, settings['camera_exposure_time'])
            if 'camera_gain' in settings:
                set_verified_later(_first(controls, 'gain'), settings['camera_gain'])
            report.append('exposure manual (fixed value or startup brightness tuning)')
    else:
        problems.append('automatic exposure control unavailable')

    for label, aliases, manual_alias, flag, setting in (
        ('white balance', ('white_balance_automatic', 'white_balance_temperature_auto'),
         'white_balance_temperature', 'camera_lock_white_balance', 'camera_white_balance_k'),
        ('focus', ('focus_automatic_continuous', 'focus_auto'),
         'focus_absolute', 'camera_lock_focus', 'camera_focus'),
    ):
        control = _first(controls, *aliases)
        manual = _first(controls, manual_alias)
        locked = not auto and (bool(settings.get(flag, False)) or setting in settings)
        if not control:
            report.append(f'{label} automatic control unavailable')
            if locked:
                problems.append(f'{label} lock unavailable')
            continue
        if set_verified_later(control, 0 if locked else 1):
            if locked:
                value = settings.get(setting, controls.get(manual, {}).get('value'))
                if value is None:
                    problems.append(f'{label} has no readable manual value')
                else:
                    set_verified_later(manual, value)
            report.append(f'{label} {"locked" if locked else "automatic"}')

    after = _list_controls(device) or {}
    for name, value in expected.items():
        if after.get(name, {}).get('value') != value:
            problems.append(f'{name} did not retain requested value {value}')
    print(f'CAMERA: requested {", ".join(report)} on {device}.', flush=True)
    for problem in problems:
        print(f'CAMERA WARNING: {problem}.', flush=True)
    if not problems:
        print('CAMERA: image control settings verified.', flush=True)
    return not problems


def tune_exposure(cap, camera_index=0, settings=None):
    """After lock_camera_image(): measure the real picture and adjust exposure, then gain, until the mean
    brightness reaches a target. Exposure is capped below one frame time so the camera keeps its frame rate
    (dynamic frame rate is off, so a longer exposure would silently drop FPS) and to limit motion blur.
    Optional live_settings.json keys: camera_exposure_time (fixed value, skips tuning),
    camera_max_exposure, camera_target_brightness (0-255, default 115), camera_gain (fixed gain)."""
    settings = settings or {}
    if settings.get("camera_auto", False):
        return True
    import cv2
    import numpy as np
    if 'camera_exposure_time' in settings:
        return True
    device = f'/dev/video{camera_index}'
    controls = _list_controls(device)
    ae = _first(controls or {}, 'auto_exposure', 'exposure_auto')
    if not ae or controls[ae].get('value') != 1:
        print('CAMERA WARNING: manual exposure not verified; skipping brightness tuning.', flush=True)
        return False
    exposure = _first(controls or {}, 'exposure_time_absolute', 'exposure_absolute')
    if not exposure:
        print('CAMERA WARNING: no manual exposure control; brightness not tuned.', flush=True)
        return False
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.
    lo, hi = controls[exposure].get('min', 3), controls[exposure].get('max', 2047)
    hi = min(hi, int(min(settings.get('camera_max_exposure', 40), 9000./fps)))   # units of 100 us; 90% of a frame
    target = float(settings.get('camera_target_brightness', 115))
    has_gain = 'gain' in controls and 'camera_gain' not in settings
    gmin, gmax = (controls['gain'].get('min', 0), controls['gain'].get('max', 255)) if 'gain' in controls else (0, 0)
    gain_cap = gmin+int(.6*(gmax-gmin))       # past this the picture gets noisy; ask for more light instead
    exp = max(lo, min(hi, controls[exposure]['value']))
    gain = controls['gain']['value'] if has_gain else None
    mean = None
    for _ in range(16):
        _set_control(device, exposure, exp)
        if has_gain:
            _set_control(device, 'gain', gain)
        frame = None
        for _ in range(6):                    # let the new setting reach the frames
            ok, image = cap.read()
            frame = image if ok else frame
        if frame is None:
            break
        mean = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        if abs(mean-target) <= 8:
            break
        ratio = target/max(mean, 1.)
        if ratio > 1:                         # too dark: gain first, then exposure
            if has_gain and gain < gain_cap:
                gain = min(gain_cap, max(gain+1, int(max(gain, 1)*min(ratio, 2.))))
            elif exp < hi:
                exp = min(hi, max(exp+1, int(exp*min(ratio, 4.))))
            else:
                break
        else:                                 # too bright: gain first, then exposure
            if has_gain and gain > gmin:
                gain = max(gmin, int(gain*max(ratio, .25)))
            elif exp > lo:
                exp = max(lo, int(exp*max(ratio, .25)))
            else:
                break
    if mean is None:
        return False
    extra = f', gain {gain}' if has_gain else ''
    print(f'CAMERA: exposure {exp} ({exp/10:.1f} ms){extra}, mean brightness {mean:.0f}/255 (target {target:.0f}).', flush=True)
    if mean < target-25:
        print('CAMERA WARNING: image is still dark at the exposure/gain limits. Add light, or raise '
              'camera_max_exposure (slower shutter = more blur) in live_settings.json.', flush=True)
    return abs(mean-target) <= 25

def read_camera_profile(camera_index=0):
    """Save actual locked UVC values, never assumed requested values."""
    controls = _list_controls(f'/dev/video{camera_index}') or {}
    for aliases, expected in [(('auto_exposure', 'exposure_auto'), 1),
                              (('white_balance_automatic', 'white_balance_temperature_auto'), 0),
                              (('focus_automatic_continuous', 'focus_auto'), 0)]:
        name = _first(controls, *aliases)
        if name is None or controls[name].get('value') != expected:
            return None
    profile = {}
    for setting, aliases in [('camera_exposure_time', ('exposure_time_absolute', 'exposure_absolute')),
                             ('camera_gain', ('gain',)),
                             ('camera_white_balance_k', ('white_balance_temperature',)),
                             ('camera_focus', ('focus_absolute',))]:
        name = _first(controls, *aliases)
        if name is None or 'value' not in controls[name]:
            return None
        profile[setting] = controls[name]['value']
    return profile
