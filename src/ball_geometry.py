"""Experimental monocular sphere estimate from floor homography and camera center.
Uses a small-sphere projection approximation; outline errors directly affect depth.
"""
from collections import deque
import numpy as np


class BallGeometry:
    def __init__(self, calibration, settings):
        self.h=np.asarray(calibration['image_to_floor'],float)
        self.image_size=tuple(calibration['image_size'])
        self.radius=settings['ball_diameter_m']/2
        self.camera=np.asarray(settings['camera_center_m'],float)
        if self.h.shape!=(3,3) or not np.isfinite(self.h).all() or self.camera.shape!=(3,) or not np.isfinite(self.camera).all() or self.camera[2]<=self.radius or self.radius<=0:
            raise ValueError('Invalid camera/ball geometry')
        plane=np.linalg.inv(self.h)
        vertical=-(plane[:,0]*self.camera[0]+plane[:,1]*self.camera[1]+plane[:,2])/self.camera[2]
        self.p=np.column_stack((plane[:,:2],vertical,plane[:,2]))
        reference=np.mean(np.asarray(calibration['floor_points_m']),axis=0)
        if (self.p@np.array([*reference,0,1]))[2]<0:self.p=-self.p
        self.history=deque(maxlen=10)
        self.image_history=deque(maxlen=30)
        self.motion_center_px=float(settings.get('motion_center_min_px',6.))
        self.motion_radius_px=float(settings.get('motion_radius_min_px',3.))
        self.motion_sigma=float(settings.get('motion_confidence_sigma',4.))
        self.last=None
        self.radius_filt=None
        self.on_floor=True
        self.floor_enter_m=float(settings.get('floor_enter_m',.12))   # size-based height below this -> treat as on the floor
        self.floor_exit_m=float(settings.get('floor_exit_m',.30))     # ...and above this -> airborne
        self.retained=None;self.coasting=False;self.drop_retained=False
        self.retain_s=settings.get('trajectory_retain_s',1.5)   # max time to coast on a retained trajectory
        self.radius_alpha=settings.get('radius_smooth_alpha',1.) # 1 = off (ball_tracking.py already filters radius); lower = extra depth smoothing
        self.approaching=False
        self.reason='Waiting for measured outline'

    def reset(self,full=False):
        self.history.clear();self.image_history.clear();self.last=None;self.radius_filt=None
        if full:self.retained=None;self.coasting=False;self.on_floor=True

    def estimate(self, detection, frame_shape):
        if (frame_shape[1],frame_shape[0])!=self.image_size:
            self.reason='Resolution mismatch - recalibrate';return None
        u,v,r=detection['x'],detection['y'],detection['radius']
        if r<8:return None
        self.radius_filt=r if self.radius_filt is None else self.radius_filt+self.radius_alpha*(r-self.radius_filt)
        r=self.radius_filt
        q=self.h@np.array([u,v,1.])
        if abs(q[2])<1e-8:return None
        ground=np.array([q[0]/q[2],q[1]/q[2],0.])
        image=self.p@np.r_[ground,1.]
        if abs(image[2])<1e-8:return None
        # Local image scale of a sphere at the ray's floor intersection.
        jacobian=(self.p[:2,:3]*image[2]-image[:2,None]*self.p[2,:3])/image[2]**2
        singular=np.linalg.svd(jacobian,compute_uv=False)
        floor_radius=self.radius*np.sqrt(singular[0]*singular[1])
        scale=np.sign(image[2])*floor_radius/r
        by_size=self.camera+scale*(ground-self.camera)    # depth from apparent size (needed in the air)
        # A ball on the floor has a known height, so the ray through its center pixel pins its position
        # without using the outline radius at all. Size-based depth is very sensitive to outline error
        # (a patterned ball flips between inner and outer circles), so it's only used for airborne balls.
        # Hysteresis stops the two methods from alternating near the switch height.
        floor_t=1.-self.radius/self.camera[2]
        by_floor=self.camera+floor_t*(ground-self.camera)
        z_size=by_size[2] if np.isfinite(by_size).all() else -np.inf
        if self.on_floor:
            if z_size>self.radius+self.floor_exit_m:self.on_floor=False
        elif z_size<self.radius+self.floor_enter_m:
            self.on_floor=True
        position=by_floor if self.on_floor else by_size
        if not np.isfinite(position).all() or abs(position[0])>3 or not .05<position[1]<6 or not self.radius-.08<position[2]<3:
            self.reason=(f'Geometry rejected: x={position[0]:+.2f} y={position[1]:+.2f} z={position[2]:+.2f} m; r={r:.1f}px');return None
        position[2]=max(self.radius,position[2])
        return position

    def motion_supported(self):
        """Require visible motion above a pixel floor and fitted noise uncertainty.
        A longer image-only window catches slow movement without extending the
        short 3D velocity fit. Optical flow does not establish a new shot.
        """
        if len(self.image_history)<4:return False
        samples=np.asarray(self.image_history,float)
        t=samples[:,0]-samples[-1,0];span=-t[0]
        if span<.06:return False
        centered=t-t.mean();ss=centered@centered
        if ss<1e-9:return False
        values=samples[:,1:];slope=centered@values/ss
        residual=values-(values.mean(0)+centered[:,None]*slope)
        noise=np.sqrt(np.sum(residual**2,axis=0)/max(1,len(t)-2))
        change=slope*span;uncertainty=noise*span/np.sqrt(ss)
        center_ok=(np.linalg.norm(change[:2])>=self.motion_center_px and
                   np.linalg.norm(change[:2])>self.motion_sigma*np.linalg.norm(uncertainty[:2]))
        # A ball coming toward the camera grows; shrinking radius alone isn't approach evidence.
        radius_ok=change[2]>=max(self.motion_radius_px,self.motion_sigma*uncertainty[2])
        return bool(center_ok or radius_ok)

    def approach_supported(self, now):
        """Short-window depth trend for urgency, not a crossing prediction."""
        recent=[(t,p[1]) for t,p in self.history if now-t<=.15]
        if len(recent)<4 or now-recent[-1][0]>.10:return False
        a=np.asarray(recent);t=a[:,0]-a[0,0];span=t[-1]
        if span<.04:return False
        design=np.column_stack((np.ones(len(t)),t))
        fit=np.linalg.lstsq(design,a[:,1],rcond=None)[0]
        noise=np.sqrt(np.mean((design@fit-a[:,1])**2))
        travel=-fit[1]*span
        return bool(fit[1]<-.25 and travel>max(.025,3*noise))

    def _core(self,detection,frame_shape,now):
        self.drop_retained=False
        if self.history and now-self.history[-1][0]>.25:self.reset()
        if detection is not None and detection.get('measured'):
            position=self.estimate(detection,frame_shape)
            if position is None:
                self.reason='Invalid measurement skipped';return None,None,None
            if detection.get('motion_reset'):self.reset()
            if self.history:
                dt=now-self.history[-1][0]
                if dt<=0:return None,None,None
                if np.linalg.norm(position-self.history[-1][1])>max(.20,15*dt):
                    self.reason='Position outlier skipped'
                    return None,None,None
            while self.image_history and now-self.image_history[0][0]>.5:
                self.image_history.popleft()
            if detection.get('source')=='outline':
                self.image_history.append((now,detection['x'],detection['y'],detection['radius']))
            self.history.append((now,position))
            self.last=position
            self.reason=('Optical-flow size -> estimated 3D' if detection.get('source')=='optical_flow' else 'Measured outline -> estimated 3D')
        elif self.history and now-self.history[-1][0]<=.10:
            self.reason='Predicted 3D gap'
        else:
            self.reason='No fresh outline - holding';return None,None,None
        times=np.array([a[0] for a in self.history]);positions=np.array([a[1] for a in self.history])
        latest=positions[-1].copy();age=now-times[-1]
        if len(times)<4 or times[-1]-times[0]<.06:return latest,None,None
        if not self.motion_supported():
            self.reason+=' | insufficient motion evidence'
            self.drop_retained=True
            return latest,None,None
        t=times-times[-1]
        air=bool(np.median(positions[-3:,2])>self.radius+.06)
        gravity=9.81 if air else 0.
        adjusted=positions.copy();adjusted[:,2]+=.5*gravity*t*t
        design=np.column_stack((np.ones(len(t)),t))
        coeff=np.linalg.lstsq(design,adjusted,rcond=None)[0]
        residual=np.sqrt(np.mean((design@coeff-adjusted)**2))
        if residual>.07:
            self.reason='Trajectory inconsistent - collecting fresh motion'
            self.history=deque(list(self.history)[-2:],maxlen=10)
            return latest,None,None
        pos,velocity=coeff
        pos=pos+velocity*age;pos[2]-=.5*gravity*age*age
        velocity=velocity.copy();velocity[2]-=gravity*age
        if not air:pos[2]=self.radius;velocity[2]=0
        if pos[2]<self.radius-.02:
            self.reason='Possible bounce - waiting for fresh observations';return latest,None,None
        if velocity[1]>=-.08:
            self.reason+=' | not approaching';self.drop_retained=True;return pos,None,None
        arrival=-pos[1]/velocity[1]
        if not .02<arrival<=2:
            self.reason+=' | outside prediction horizon';return pos,None,None
        target=pos+velocity*arrival;target[2]-=.5*gravity*arrival*arrival
        if target[2]<self.radius:
            self.reason='Bounce before goal - awaiting new path';return pos,None,None
        self.reason+= ' | AIR estimate' if air else ' | rolling estimate'
        self._fit=dict(vel=velocity.copy(),air=air)
        return pos,target,float(arrival)


    def update(self,detection,frame_shape,now):
        """Same outputs as before, plus trajectory retention: once an intercept has been predicted, keep
        coasting on it (physics only) while the ball is off camera/occluded, until it should have arrived."""
        self.coasting=False
        measured=detection is not None and bool(detection.get('measured'))
        pos,target,arrival=self._core(detection,frame_shape,now)
        self.approaching=self.approach_supported(now)
        if target is not None:
            self.retained=dict(t=now,pos=np.array(pos,float),target=np.array(target,float),arrival=float(arrival),**self._fit)
            return pos,target,arrival
        r=self.retained
        if r is None:return pos,target,arrival
        if measured:
            # A fresh observation that fails the shot checks supersedes retained physics.
            self.retained=None
            return pos,target,arrival
        age=now-r['t'];remaining=r['arrival']-age
        if self.drop_retained or age>self.retain_s or remaining<-.15:
            self.retained=None;return pos,target,arrival
        gravity=9.81 if r['air'] else 0.
        coast=r['pos']+r['vel']*age;coast[2]-=.5*gravity*age*age
        coast[2]=max(coast[2],self.radius)
        self.coasting=True
        self.reason='Coasting on retained trajectory (ball not currently measured)'
        return coast,r['target'],max(0.,remaining)


def paddle_target(target, current, settings, arrival=None):
    """Find overlap with a provisional rectangular paddle in the blocking plane."""
    if target is None:return None,'No interception estimate'
    x,_,z=target
    radius=settings['ball_diameter_m']/2
    if abs(x)>settings['goal_width_m']/2+radius or z>settings['goal_height_m']+radius:
        return None,'Outside modeled goal'
    angles=np.arange(settings['angle_min_deg'],settings['angle_max_deg']+.01,.5)
    a=np.radians(angles);dz=z-settings['pivot_height_m']
    along=x*np.cos(a)+dz*np.sin(a)
    across=-x*np.sin(a)+dz*np.cos(a)
    lower=settings['paddle_below_pivot_m'];upper=settings['paddle_length_m']-lower
    distance=np.hypot(np.maximum(np.maximum(-lower-along,along-upper),0),np.maximum(abs(across)-settings['paddle_width_m']/2,0))
    valid=distance<=radius*.85
    if not valid.any():return None,'Outside provisional paddle reach'
    candidates=angles[valid];clearance=distance[valid]
    score=abs(candidates-current)+clearance*100
    selected=float(candidates[np.argmin(score)])
    return selected,'Provisional overlap; floor clearance/stopping unverified'


def preview_command(position, target, current, settings, arrival=None):
    """Follow is visibly distinct from an estimated interception, simulation only."""
    if target is not None:
        command,note=paddle_target(target,current,settings,arrival)
        return command,'INTERCEPT | '+note
    if position is None:
        return None,'HOLD | no usable ball position'
    x,_,z=position
    if not np.isfinite(position).all():return None,'HOLD | invalid position'
    dz=z-settings['pivot_height_m']
    if np.hypot(x,dz)<1e-6:return None,'HOLD | target at pivot'
    desired=np.degrees(np.arctan2(dz,x))
    if not 0<=desired<=180:return None,'HOLD | position below permitted pointing range'
    command=float(np.clip(desired,settings['angle_min_deg'],settings['angle_max_deg']))
    return command,'FOLLOW | current estimated position; NOT an interception'