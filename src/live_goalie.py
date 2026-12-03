"""Experimental color/outline tracker and single-camera goalie simulator. No GPIO."""
import argparse
import json
import math
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from ball_tracking import BallTracker
from loss_capture import LossCapture
from ball_geometry import BallGeometry, preview_command
from camera_setup import configure_camera_timing, lock_camera_image, tune_exposure, read_camera_profile
from motion_limits import LOW, HIGH
from tracking_area import select_tracking_area, area_mask


class CommandSmoother:
    """Time-based low-pass + slew limit + short dropout hold for the paddle command.
    Runs on every processed frame, before the 20 Hz UDP throttle, so it filters real samples."""
    def __init__(self,tau=.08,max_rate=400.,hold_s=.10):
        self.tau=tau;self.max_rate=max_rate;self.hold_s=hold_s
        self.value=None;self.last_t=None;self.last_in=None
    def update(self,command,now,tau=None,max_rate=None):
        # tau/max_rate override the defaults per call (INTERCEPT uses a faster filter: the ball is already committed).
        tau=self.tau if tau is None else tau;max_rate=self.max_rate if max_rate is None else max_rate
        dt=0. if self.last_t is None else max(0.,now-self.last_t);self.last_t=now
        if command is None:
            if self.value is not None and self.last_in is not None and now-self.last_in<=self.hold_s:return self.value
            self.value=None;return None
        if self.value is None:self.value=command
        else:
            step=(command-self.value)*(1-math.exp(-dt/max(tau,1e-3)));limit=max_rate*dt
            self.value+=max(-limit,min(limit,step))
        self.last_in=now
        return self.value


class CameraStream:
    def __init__(self,cap):
        self.cap=cap;self.lock=threading.Lock();self.stop=threading.Event()
        self.frame=None;self.timestamp=0.;self.sequence=0;self.failed=False
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def run(self):
        while not self.stop.is_set():
            ok,frame=self.cap.read()
            if not ok:self.failed=True;return
            with self.lock:
                self.frame=frame;self.timestamp=time.monotonic();self.sequence+=1
    def get(self):
        with self.lock:return self.frame,self.timestamp,self.sequence
    def close(self):
        self.stop.set();self.thread.join(timeout=2)
        if not self.thread.is_alive():self.cap.release()


def draw_simulation(position,target,angle,command,settings,status):
    canvas=np.zeros((620,1100,3),np.uint8)
    def label(text,x,y,color=(230,230,230),size=.48):
        cv2.putText(canvas,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1)
    label('EXPERIMENTAL SINGLE-CAMERA 3D - size/outline errors affect depth',12,25)
    label(status[:145],12,50)
    label('Provisional paddle geometry. No physical motor commands.',12,75)
    # Top-down uses one metric scale, y positive away from the goal.
    def top(x,y):return int(270+np.clip(x,-3,3)*110),int(555-np.clip(y,-.1,4)*110)
    for y in range(5):
        cv2.line(canvas,top(-2,y),top(2,y),(45,45,45),1);label(f'{y}m',15,top(0,y)[1])
    half=settings['goal_width_m']/2
    cv2.line(canvas,top(-half,0),top(half,0),(255,255,255),5)
    label('TOP DOWN',210,110)
    if position is not None:
        cv2.circle(canvas,top(position[0],position[1]),6,(0,255,0),-1)
    if target is not None:
        cv2.drawMarker(canvas,top(target[0],0),(0,200,255),cv2.MARKER_CROSS,18,2)
        if position is not None:cv2.line(canvas,top(position[0],position[1]),top(target[0],0),(0,200,255),2)
    # Front view uses the same scale in x and z; paddle rectangle includes lower end.
    def front(x,z):return int(820+np.clip(x,-2,2)*330),int(555-np.clip(z,-.1,2)*330)
    cv2.line(canvas,front(-.8,0),front(.8,0),(150,150,150),2)
    for x in (-half,half):cv2.line(canvas,front(x,0),front(x,settings['goal_height_m']),(255,255,255),2)
    cv2.line(canvas,front(-half,settings['goal_height_m']),front(half,settings['goal_height_m']),(255,255,255),2)
    pivot=settings['pivot_height_m'];lower=settings['paddle_below_pivot_m'];upper=settings['paddle_length_m']-lower;width=settings['paddle_width_m']
    a=np.radians(angle);corners=[]
    for along,across in [(-lower,-width/2),(upper,-width/2),(upper,width/2),(-lower,width/2)]:
        corners.append(front(along*np.cos(a)-across*np.sin(a),pivot+along*np.sin(a)+across*np.cos(a)))
    cv2.polylines(canvas,[np.int32(corners)],True,(0,255,0),2)
    cv2.circle(canvas,front(0,pivot),5,(255,255,255),-1)
    if target is None and position is not None:
        cv2.circle(canvas,front(position[0],position[2]),max(2,round(settings['ball_diameter_m']/2*330)),(255,255,0),2)
    if target is not None:cv2.circle(canvas,front(target[0],target[2]),max(2,round(settings['ball_diameter_m']/2*330)),(0,200,255),2)
    label('FRONT: orange intercept | cyan current position',600,110)
    label(f'Paddle {angle:.1f} deg | command '+('hold' if command is None else f'{command:.1f}'),600,140)
    label('Floor overlap in drawing = unverified shaft offset',600,165,(0,170,255))
    if position is not None:label(f'Est. x={position[0]:+.2f} y={position[1]:.2f} z={position[2]:.2f} m',30,600)
    return canvas


def save_snapshot(folder, images, state):
    """Write one captured snapshot in a worker; never queue an unbounded backlog."""
    folder.mkdir(parents=True)
    for name,image in images:
        if not cv2.imwrite(str(folder/(name+'.png')),image,[cv2.IMWRITE_PNG_COMPRESSION,1]):
            raise OSError(f'Could not save {name} snapshot')
    (folder/'state.json').write_text(json.dumps(state,indent=2))
    return folder


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=root/'config/hsv_config.json',help='Ball HSV calibration JSON')
    parser.add_argument('--settings',type=Path,default=root/'config/live_settings.json',help='Measured geometry settings JSON')
    parser.add_argument('--calibration',type=Path,default=root/'config/floor_calibration.json',help='Floor calibration JSON')
    parser.add_argument('--camera',type=int,default=0,help='Linux camera index (default: 0)')
    parser.add_argument('--calibrate',action='store_true',help='Run notebook calibration before tracking')
    parser.add_argument('--camera-auto',action='store_true',help='Restore automatic exposure, white balance and focus; skip brightness tuning')
    parser.add_argument('--ball-calibrate',action='store_true',help='Run ball color (HSV) calibration before tracking; saves to --config')
    parser.add_argument('--pi-ip',help='Opt in to UDP motor commands to this Pi')
    parser.add_argument('--motor-port',type=int,default=5005)
    args=parser.parse_args()
    if not 1 <= args.motor_port <= 65535:parser.error('Motor port must be 1-65535')
    try:
        settings=json.loads(args.settings.read_text())
        settings.update(angle_min_deg=LOW, angle_max_deg=HIGH)
        if args.camera_auto:settings["camera_auto"]=True
        if args.ball_calibrate:
            from calibrate_color import main as calibrate_ball
            print('Ball calibration: use the same lighting you will play in.')
            if not calibrate_ball(camera_index=args.camera,output=args.config,settings=settings):
                print('Ball calibration cancelled; tracking not started. Existing color settings kept.')
                return
        config=json.loads(args.config.read_text())
        if not args.camera_auto:settings.update(config.get('camera_settings', {}))
        if args.calibrate:
            from calibrate_floor import main as calibrate_notebook
            print('If camera height or position relative to the blocking line changed, update your geometry settings too.')
            if not calibrate_notebook(camera=args.camera, output=args.calibration, settings=settings):
                print('Calibration cancelled; tracking not started. Existing calibration kept.')
                return
        calibration=json.loads(args.calibration.read_text())
    except (OSError,json.JSONDecodeError) as exc:
        parser.error(f'{exc}. Copy config/live_settings.example.json to config/live_settings.json, edit measurements, and run src/calibrate_floor.py. See README.')
    tracker=BallTracker(config);geometry=BallGeometry(calibration,settings)
    cv2.setNumThreads(2)
    cap=cv2.VideoCapture(args.camera,cv2.CAP_V4L2)
    if not cap.isOpened():raise SystemExit(f'Camera {args.camera} unavailable. Reconnect and restart.')
    stream=None
    sender=None
    snapshot_writer=ThreadPoolExecutor(max_workers=1,thread_name_prefix="snapshots")
    snapshot_job=None
    loss_capture=LossCapture(root/'snapshots',save_snapshot)
    try:
        if args.pi_ip:
            from vision_link import VisionSender
            sender=VisionSender(args.pi_ip,args.motor_port)
            print("UDP enabled: preview is not motor feedback. Pi bench limits are 10-170 degrees.")
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
        cap.set(cv2.CAP_PROP_FPS,settings.get("camera_fps",90));cap.set(cv2.CAP_PROP_BUFFERSIZE,4)
        configure_camera_timing(args.camera)
        for _ in range(45):cap.read()   # let auto exposure / white balance settle, then freeze them
        lock_camera_image(args.camera,settings)
        tune_exposure(cap,args.camera,settings)
        ok,setup=cap.read()
        if not ok:raise RuntimeError('Camera read failed')
        if (setup.shape[1],setup.shape[0])!=tuple(calibration['image_size']):raise RuntimeError('Resolution differs from floor calibration')
        print('Select the entire ball corridor INCLUDING air above the floor. Exclude furniture where possible.')
        region=select_tracking_area(setup)
        if region is None:return
        allowed=area_mask(setup.shape,region)
        stream=CameraStream(cap)
        angle=90.;last_update=time.monotonic();last_log=last_update;last_seq=-1
        smoother=CommandSmoother(settings.get('command_smooth_tau_s',.08),settings.get('command_max_rate_deg_s',400.),.10);last_fresh=-1.;latch_cmd=None;latch_t=-1.;lost_cmd=None;lost_t=-1.;holding=False;follow_cmd=None
        counters=Counter();processing=[];detect_times=[];frame_ages=[];show_mask=False;fps=0.;capture_fps=0.;last_capture_seq=0
        while True:
            frame,stamp,seq=stream.get()
            if stream.failed:raise RuntimeError('Camera disconnected/read failed')
            if frame is None or seq==last_seq:
                if cv2.waitKey(1)&255==ord('q'):break
                time.sleep(.001);continue
            last_seq=seq
            if frame.shape[:2]!=allowed.shape:raise RuntimeError('Camera resolution changed; restart')
            start=time.monotonic()
            detection,mask=tracker.update(frame,allowed,stamp)
            detect_times.append((time.monotonic()-start)*1000)
            frame_ages.append((time.monotonic()-stamp)*1000)
            position,target,arrival=geometry.update(detection,frame.shape,stamp)
            now=time.monotonic();dt=min(.05,max(0,now-last_update));last_update=now
            command,note=preview_command(position,target,angle,settings,arrival)
            # Intercept latch: if the intercept estimate drops out for a moment while the ball is still tracked,
            # keep the last intercept angle instead of flipping to FOLLOW (which can be many degrees away).
            if geometry.drop_retained:
                latch_cmd=None;latch_t=-1.
            if note.startswith('INTERCEPT') and command is not None:
                latch_cmd=command;latch_t=now
            elif note.startswith('FOLLOW') and latch_cmd is not None and now-latch_t<=settings.get('intercept_hold_s',.30):
                command=latch_cmd;note='INTERCEPT (held) | '+note
            elif position is None or now-latch_t>settings.get('intercept_hold_s',.30):
                latch_cmd=None
            if note.startswith('FOLLOW') and geometry.approaching:
                note='APPROACH | fast current-position aim; crossing not yet reliable'
            # FOLLOW deadband: ignore small wandering of the tracked position (a still ball jitters a few px) so the paddle
            # only moves when the aim changes by more than follow_deadband_deg. INTERCEPT is never deadbanded.
            if command is not None and note.startswith('FOLLOW'):
                band=settings.get('follow_deadband_deg',2.5)
                if follow_cmd is not None and abs(command-follow_cmd)<band:command=follow_cmd
                else:follow_cmd=command
            elif not note.startswith('FOLLOW'):follow_cmd=None
            # Lost-ball hold: remember the last command computed from a MEASURED ball. If tracking drops (ball too close,
            # blur, edge of the tracking area) keep driving to that last position and stay there for lost_hold_s.
            holding=False
            if command is not None and detection is not None and detection.get('measured'):
                lost_cmd=command;lost_t=now
            elif command is None and lost_cmd is not None and not (detection is not None and detection.get('measured')) and now-lost_t<=settings.get('lost_hold_s',1.2):
                command=lost_cmd;holding=True;note=f'HOLD LAST | ball lost {now-lost_t:.2f}s ago, going to last tracked position'
            elif now-lost_t>settings.get('lost_hold_s',1.2):
                lost_cmd=None
            if note.startswith(('INTERCEPT','APPROACH')) or holding:
                command=smoother.update(command,now,settings.get('intercept_smooth_tau_s',.02),settings.get('intercept_max_rate_deg_s',1500.))
            else:
                # No forward velocity (ball not approaching / no motion evidence): move gently. The Pi only goes as fast as the target moves.
                command=smoother.update(command,now,settings.get('follow_smooth_tau_s',.12),settings.get('follow_max_rate_deg_s',150.))
            if sender is not None:
                fresh=detection is not None and detection.get('measured') and now-stamp<=.15
                if fresh:last_fresh=now
                sender.send(command if (now-last_fresh<=.10 or geometry.coasting or holding) else None)  # coasting = retained trajectory keeps driving the paddle
            if command is not None:
                angle+=float(np.clip(command-angle,-settings['preview_speed_deg_s']*dt,settings['preview_speed_deg_s']*dt))
            canvas=frame.copy()
            if detection is not None:
                color=(0,255,0) if detection['measured'] else (0,180,255)
                cv2.circle(canvas,(round(detection['x']),round(detection['y'])),round(detection['radius']),color,2)
            counters['frames']+=1
            counters['measured' if detection is not None and detection['measured'] else 'predicted' if detection is not None else 'missing']+=1
            rx,ry,rw,rh=region;cv2.rectangle(canvas,(rx,ry),(rx+rw,ry+rh),(255,180,0),1)
            labels=[f'{fps:.1f} processed / {capture_fps:.1f} capture FPS | '+tracker.status,geometry.reason,note,
                    'Q quit | R reselect area | S snapshot | M mask']
            for i,text in enumerate(labels):cv2.putText(canvas,text,(10,25+i*25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1)
            sim=draw_simulation(position,target,angle,command,settings,note)
            if sender is not None:
                cv2.rectangle(sim,(0,55),(1100,85),(0,0,0),-1)
                cv2.putText(sim,'UDP ON | Pi bench range 10-170 deg | drawing is NOT motor feedback',(12,75),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,180,255),1)
            processing.append((time.monotonic()-start)*1000)
            cv2.imshow('Ball tracking - outline',canvas);cv2.imshow('Goalie simulation',sim)
            if show_mask:cv2.imshow('Color seeds',mask)
            if now-last_log>=1:
                elapsed=now-last_log
                fps=counters['frames']/elapsed
                _,_,capture_seq=stream.get()
                capture_fps=(capture_seq-last_capture_seq)/elapsed
                last_capture_seq=capture_seq
                crossing='none' if target is None else f'x={target[0]:+.3f} z={target[2]:.3f} arrival={arrival:.3f}s'
                print(f'TRACK | fps={fps:.1f} measured={counters["measured"]} predicted={counters["predicted"]} missing={counters["missing"]} capture_fps={capture_fps:.1f} detect={np.median(detect_times):.1f}ms frame_age={np.median(frame_ages):.1f}ms median_process={np.median(processing):.1f}ms | {tracker.status}',flush=True)
                print(f'AIM | {crossing} | {geometry.reason} | {note}',flush=True)
                counters.clear();processing.clear();detect_times.clear();frame_ages.clear();last_log=now
            if snapshot_job is not None and snapshot_job.done():
                try:print('Saved snapshot:',snapshot_job.result(),flush=True)
                except Exception as exc:print(f'SNAPSHOT WARNING: {exc}',flush=True)
                snapshot_job=None
            def capture_loss_frame():
                images=[(name,img.copy()) for name,img in [('camera',frame),('overlay',canvas),('mask',mask),('simulation',sim)]]
                state={'detection':None if detection is None else dict(detection),
                       'tracking':tracker.status,'geometry':geometry.reason,'mode':note,
                       'region':list(region),'hsv_config':dict(config),
                       'floor_calibration':calibration,'geometry_settings':settings,
                       'capture_time_monotonic':stamp,'capture_sequence':seq,
                       'processed_fps':fps,'capture_fps':capture_fps,'automatic_loss_capture':True}
                return images,state
            loss_capture.update(stamp,detection is not None and detection.get('source')=='outline',capture_loss_frame)
            key=cv2.waitKey(1)&255
            if key==ord('q'):break
            if key==ord('r'):
                if sender is not None:sender.send(None,force=True)
                selected=select_tracking_area(frame)
                if selected is not None:region=selected;allowed=area_mask(frame.shape,region)
                tracker.reset();geometry.reset(full=True);loss_capture.reset()
            elif key==ord('m'):
                show_mask=not show_mask
                if not show_mask:cv2.destroyWindow('Color seeds')
            elif key==ord('s'):
                if snapshot_job is not None:
                    print('Snapshot still saving; skipped duplicate request.',flush=True)
                    continue
                folder=root/'snapshots'/str(time.time_ns())
                images=[(name,image.copy()) for name,image in [('camera',frame),('overlay',canvas),('mask',mask),('simulation',sim)]]
                state={'detection':detection,'tracking':tracker.status,'mode':note,'geometry':geometry.reason,
                       'position':None if position is None else position.tolist(),
                       'target':None if target is None else target.tolist(),'arrival':arrival,'angle':angle,
                       'region':list(region),'hsv_config':dict(config),
                       'floor_calibration':calibration,'geometry_settings':settings,'capture_time_monotonic':stamp,
                       'capture_sequence':seq,'capture_fps':capture_fps,'processed_fps':fps}
                snapshot_job=snapshot_writer.submit(save_snapshot,folder,images,state)
    finally:
        if sender is not None:
            try:sender.close()
            except OSError as exc:print(f"UDP stop packet failed: {exc}; receiver expires commands.")
        if stream is not None:stream.close()
        else:cap.release()
        cv2.destroyAllWindows()
        loss_capture.close()
        snapshot_writer.shutdown(wait=True)
        if snapshot_job is not None:
            try:print("Saved snapshot:",snapshot_job.result(),flush=True)
            except Exception as exc:print(f"SNAPSHOT WARNING: {exc}",flush=True)


if __name__=='__main__':main()