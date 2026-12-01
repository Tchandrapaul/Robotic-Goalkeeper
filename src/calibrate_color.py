"""
Interactive ball HSV calibration. Run it with the ball in view, in the lighting you'll actually play in.

    python3 src/calibrate_color.py            (standalone)
    python3 src/live_goalie.py --ball-calibrate ...   (calibrate, then start tracking)

Uses the live detector and camera mode. Click a colored patch inside the ball, or drag
a rectangle within its colored surface to include shadows. Green means a measured
outline accepted by the live tracker; a white mask alone is not a confirmed ball.
Hue MIN greater than MAX represents a hue range wrapping across red at 179/0.

Keys: s = save and finish, q = quit without saving. Saving keeps any other keys already in the config
(such as the filter_* tuning values).
"""
import json
import sys
import time
from ball_color import color_mask, sample_color
from ball_tracking import BallTracker
from pathlib import Path

import cv2
import numpy as np

from camera_setup import configure_camera_timing, lock_camera_image, tune_exposure, read_camera_profile

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1]/'config/hsv_config.json'
KEYS = ('h_min', 'h_max', 's_min', 's_max', 'v_min', 'v_max')


def main(camera_index=0, output=None, settings=None):
    """Returns True if a calibration was saved, False if cancelled or the camera failed."""
    output = Path(output) if output else DEFAULT_OUTPUT
    try:
        existing = json.loads(output.read_text())
    except (OSError, ValueError):
        existing = {}
    settings = dict(settings or {})
    if not settings.get('camera_auto'):
        settings.setdefault('camera_lock_focus', True)
        settings.setdefault('camera_lock_white_balance', True)
    start = {'h_min': 0, 'h_max': 179, 's_min': 0, 's_max': 255, 'v_min': 0, 'v_max': 255}
    start.update({k: int(existing[k]) for k in KEYS if k in existing})

    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f'Could not open camera index {camera_index}')
        return False
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, (settings or {}).get("camera_fps", 90))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        configure_camera_timing(camera_index)
        for _ in range(45):
            cap.read()
        lock_camera_image(camera_index, settings)
        tune_exposure(cap, camera_index, settings)

        cv2.namedWindow('controls')
        for key, limit in zip(KEYS, (179, 179, 255, 255, 255, 255)):
            cv2.createTrackbar(key.replace('_', ' ').upper(), 'controls', start[key], limit, lambda _v: None)

        clicked = {}
        tracker = None
        last_range = None
        displayed_hsv = None
        drag_start = None

        def on_mouse(event, x, y, flags, param):
            nonlocal drag_start
            if event == cv2.EVENT_LBUTTONDOWN:
                drag_start = (x,y)
            elif event == cv2.EVENT_LBUTTONUP and drag_start is not None and displayed_hsv is not None:
                x0,y0=drag_start;drag_start=None
                if abs(x-x0)<6 and abs(y-y0)<6:
                    x0,y0,x,y=x-6,y-6,x+7,y+7
                xa,xb=sorted((max(0,x0),max(0,x)));ya,yb=sorted((max(0,y0),max(0,y)))
                clicked['patch']=displayed_hsv[ya:yb,xa:xb].copy()

        cv2.namedWindow('camera')
        cv2.setMouseCallback('camera', on_mouse)
        print('Click or drag INSIDE a colored part of the ball. Avoid background, white markings, and glare.')
        print("White = color seed; GREEN circle = live detector accepted ball. Hue MIN > MAX wraps red. s saves; q cancels.")

        def pos(name):
            return cv2.getTrackbarPos(name.replace('_', ' ').upper(), 'controls')

        while True:
            ok, frame = cap.read()
            if not ok:
                print('Failed to read frame from camera.')
                return False
            hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)   # same blur as the tracker

            if 'patch' in clicked:
                sampled = sample_color(clicked.pop('patch'))
                if sampled is None:
                    print('Sample too neutral, dark, or mixed. Click a colored patch inside the ball; settings unchanged.')
                else:
                    for name,value in sampled.items():
                        cv2.setTrackbarPos(name.replace('_',' ').upper(),'controls',value)
                    print(f'Sampled color range: {sampled}')

            values = {k:pos(k) for k in KEYS}
            signature = tuple(values[k] for k in KEYS)
            if signature != last_range:
                tracker = BallTracker({**existing,**values})
                last_range = signature
            allowed = np.full(frame.shape[:2],255,np.uint8)
            detection,mask = tracker.update(frame,allowed,time.monotonic())
            view = frame.copy()
            if detection is not None:
                measured = detection.get('source') == 'outline'
                color = (0,255,0) if measured else (0,180,255)
                cv2.circle(view,(round(detection['x']),round(detection['y'])),round(detection['radius']),color,2)
            coverage = 100*cv2.countNonZero(mask)/mask.size
            label = f'{tracker.status} | mask {coverage:.1f}% | s save, q cancel'
            cv2.putText(view,label,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1)
            if values['s_min']>values['s_max'] or values['v_min']>values['v_max']:
                cv2.putText(view,'Invalid S/V range: MIN must not exceed MAX',(10,50),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),1)
            displayed_hsv = hsv.copy()
            cv2.imshow('camera', view)
            cv2.imshow('mask', mask)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                return False
            if key == ord('s'):
                if values['s_min']>values['s_max'] or values['v_min']>values['v_max']:
                    print('Invalid S/V range; not saved.')
                    continue
                profile = read_camera_profile(camera_index)
                if not profile:
                    print('Camera controls are not locked/readable. Disable --camera-auto before saving a repeatable profile.')
                    continue
                config = dict(existing)
                config['camera_settings'] = profile
                config['camera_settings']['camera_fps'] = settings.get('camera_fps', 90)
                config.update({k: pos(k) for k in KEYS})
                config.setdefault('min_area', 300)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(config, indent=2))
                print(f'Saved to {output}: {config}')
                return True
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('camera', type=int, nargs='?', default=0)
    parser.add_argument('--camera-auto', action='store_true')
    parser.add_argument('--settings', type=Path, default=Path(__file__).resolve().parents[1]/'config/live_settings.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        settings = json.loads(args.settings.read_text()) if args.settings.exists() else {}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.camera_auto:
        settings['camera_auto'] = True
    raise SystemExit(0 if main(camera_index=args.camera, output=args.output, settings=settings) else 1)
