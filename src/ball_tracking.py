"""Color-seeded outline detection with bounded temporal association."""
from collections import deque
from flow_bridge import FlowBridge
from ball_color import color_mask
import cv2
import numpy as np


class OneEuro:
    """Adaptive low-pass: heavy smoothing when the value is nearly still, light smoothing when it moves fast.
    mincutoff (Hz) sets the stillness jitter; beta sets how quickly it opens up with speed."""
    def __init__(self, mincutoff, beta, dcutoff=1.0):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self.x = None; self.raw = None; self.dx = 0.; self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1./(2*np.pi*cutoff)
        return 1./(1.+tau/dt)

    def __call__(self, value, now):
        if self.x is None or self.t is None or now <= self.t:
            self.x, self.raw, self.dx, self.t = float(value), float(value), 0., now
            return self.x
        dt = now-self.t; self.t = now
        raw_dx = (value-self.raw)/dt
        self.raw = float(value)
        self.dx += self._alpha(self.dcutoff, dt)*(raw_dx-self.dx)
        cutoff = self.mincutoff + self.beta*abs(self.dx)
        self.x += self._alpha(cutoff, dt)*(value-self.x)
        return self.x


def refine_circle(gray, x, y, r, samples=48, window=4.0):
    """Sub-pixel circle fit: find the strongest edge along each radial line near the Hough circle,
    then least-squares fit a circle to those edge points. Returns (x, y, r) or None to keep the Hough circle."""
    h, w = gray.shape
    pad = int(r+window+6)
    x0, y0 = max(0, int(x)-pad), max(0, int(y)-pad)
    x1, y1 = min(w, int(x)+pad+1), min(h, int(y)+pad+1)
    if x1-x0 < 12 or y1-y0 < 12:
        return None
    tile = cv2.GaussianBlur(gray[y0:y1, x0:x1], (3, 3), 0).astype(np.float32)
    radii = np.arange(r-window, r+window+.01, .5, dtype=np.float32)
    if radii[0] < 2:
        return None
    angles = np.linspace(0, 2*np.pi, samples, endpoint=False, dtype=np.float32)
    map_x = (x-x0)+np.outer(np.cos(angles), radii)
    map_y = (y-y0)+np.outer(np.sin(angles), radii)
    if map_x.min() < 1 or map_y.min() < 1 or map_x.max() > tile.shape[1]-2 or map_y.max() > tile.shape[0]-2:
        return None
    profile = cv2.remap(tile, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)
    grad = np.gradient(profile, axis=1)
    sign = np.sign(np.median(grad[np.arange(samples), np.abs(grad).argmax(axis=1)]))
    if sign == 0:
        return None
    grad = grad*sign                       # ball edge has one consistent polarity; ignore opposite edges
    peak = grad.argmax(axis=1)
    strength = grad[np.arange(samples), peak]
    ok = (strength > max(4., .35*np.median(strength))) & (peak > 0) & (peak < len(radii)-1)
    if ok.sum() < .6*samples:
        return None
    idx = np.flatnonzero(ok)
    left, mid, right = grad[idx, peak[idx]-1], grad[idx, peak[idx]], grad[idx, peak[idx]+1]
    denom = left-2*mid+right
    shift = np.divide(.5*(left-right),denom,out=np.zeros_like(denom),where=np.abs(denom)>1e-6)   # parabolic sub-sample peak
    rad = radii[peak[idx]]+np.clip(shift, -1, 1)*.5
    px = (x-x0)+rad*np.cos(angles[idx]); py = (y-y0)+rad*np.sin(angles[idx])
    keep = np.ones(len(idx), bool)
    for _ in range(2):                     # algebraic circle fit, then drop outliers and refit
        if keep.sum() < .5*samples:
            return None
        a = np.column_stack((2*px[keep], 2*py[keep], np.ones(keep.sum())))
        b = px[keep]**2+py[keep]**2
        (cx, cy, c), *_ = np.linalg.lstsq(a, b, rcond=None)
        rr = np.sqrt(max(c+cx*cx+cy*cy, 0.))
        keep = np.abs(np.hypot(px-cx, py-cy)-rr) < 1.2
    if keep.sum() < .5*samples or abs(rr-r) > .15*r+1 or np.hypot(cx+x0-x, cy+y0-y) > 3:
        return None
    return float(cx+x0), float(cy+y0), float(rr)


class BallTracker:
    def __init__(self, config):
        self.config = dict(config)
        self.history = deque(maxlen=6)
        self.pending = None
        self.pending_count = 0
        self.flow = FlowBridge()
        self.status = 'Searching'
        self.seed_cursor = 0
        self.wide_due = False
        self.last_wide_search = -float('inf')
        self.last_outline_time = -float('inf')
        self.last_radius = None
        self.filters = None
        # Smoothing: lower mincutoff = steadier when still; higher beta = less lag when the ball moves.
        self.pos_params = (config.get('filter_mincutoff', 1.5), config.get('filter_beta', .2))
        self.radius_params = (config.get('filter_radius_mincutoff', 1.0), config.get('filter_radius_beta', .2))

    def reset(self):
        self.seed_cursor=0
        self.wide_due=False
        self.last_wide_search = -float('inf')
        self.last_outline_time = -float('inf')
        self.flow.reset()
        self.history.clear()
        self.pending = None
        self.pending_count = 0
        self.last_radius = None
        self.filters = None

    def velocity(self):
        if len(self.history)<2:
            return np.zeros(2)
        a=np.asarray(self.history);t=a[:,0]-a[-1,0];t-=t.mean()
        den=t@t
        return np.zeros(2) if den<1e-8 else (t@a[:,1:3])/den

    def candidates(self, frame, allowed, origin=(0,0), full=None):
        blurred=cv2.GaussianBlur(frame,(5,5),0)
        hsv=cv2.cvtColor(blurred,cv2.COLOR_BGR2HSV)
        mask=color_mask(hsv,self.config,allowed)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        seeds=[]
        for c in sorted(contours,key=cv2.contourArea,reverse=True)[:8]:
            if cv2.contourArea(c)<45:continue
            (x,y),r=cv2.minEnclosingCircle(c)
            if r<5 or r>180:continue
            if not any(np.hypot(x-s[0],y-s[1])<max(r,s[2]) for s in seeds):
                seeds.append((x,y,r,c.reshape(-1,2)))
        gray=cv2.cvtColor(blurred,cv2.COLOR_BGR2GRAY)
        found=[]
        h,w=mask.shape
        full_h,full_w=full if full is not None else (h,w)
        half_diag=np.hypot(full_w/2,full_h/2)
        # Spread clutter reacquisition across frames, prioritizing the tracked or
        # pending ball so confirmation can still happen on consecutive frames.
        if len(seeds)>2:
            preferred=None
            if self.history:preferred=self.history[-1][1:]
            elif self.pending is not None:preferred=(self.pending['x'],self.pending['y'])
            # A cropped frame has different coordinates; its nearest useful seed
            # is normally the largest, and all remaining seeds rotate below.
            if preferred is not None and frame.shape[:2]==getattr(self,'full_shape',frame.shape[:2]):
                first=min(range(len(seeds)),key=lambda i:np.hypot(seeds[i][0]-preferred[0],seeds[i][1]-preferred[1]))
                rest=[i for i in range(len(seeds)) if i!=first]
                indices=[first,rest[self.seed_cursor%len(rest)]]
            else:
                indices=[self.seed_cursor%len(seeds),(self.seed_cursor+1)%len(seeds)]
            self.seed_cursor+=1
            seeds=[seeds[i] for i in indices]
        for sx,sy,sr,seed_contour in seeds:
            # A uniformly taped ball can have strong chroma but weak grayscale edges.
            # Require a filled, convex, round silhouette before proposing its outline.
            contour = seed_contour.astype(np.float32).reshape(-1, 1, 2)
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            if (perimeter > 0 and hull_area > 0 and
                    area >= max(100, self.config.get('min_area', 300)) and
                    area / (np.pi * sr * sr) >= .80 and
                    area / hull_area >= .90 and
                    4 * np.pi * area / perimeter**2 >= .68 and
                    sx-sr > 2 and sy-sr > 2 and sx+sr < w-2 and sy+sr < h-2):
                yy, xx = np.ogrid[:h, :w]
                disk = (xx-sx)**2 + (yy-sy)**2 <= sr**2
                if np.mean(allowed[disk] > 0) >= .98:
                    found.append(dict(x=float(sx), y=float(sy), radius=float(sr),
                                      quality=.75, source='outline', measured=True,
                                      color_silhouette=True))
            reach=int(min(220,max(45,2.8*sr)))
            x0,y0=max(0,int(sx)-reach),max(0,int(sy)-reach)
            x1,y1=min(w,int(sx)+reach),min(h,int(sy)+reach)
            tile=gray[y0:y1,x0:x1]
            minr=max(7,int(sr*.65));maxr=min(180,int(sr*2.5+12),min(tile.shape)//2)
            if maxr<=minr:continue
            # Bound the expensive circle vote even when moving/lost in room clutter.
            # Validate and refine proposals against the original-resolution pixels below.
            scale=min(1.,max(120./max(tile.shape),20./sr))
            vote=tile if scale==1. else cv2.resize(tile,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            circles=cv2.HoughCircles(vote,cv2.HOUGH_GRADIENT,1.0,max(4,8*scale),param1=90,param2=max(12,20*scale),minRadius=max(3,int(minr*scale)),maxRadius=max(4,int(maxr*scale)))
            if circles is not None:circles/=scale
            gx=cv2.Sobel(tile,cv2.CV_32F,1,0,ksize=3)
            gy=cv2.Sobel(tile,cv2.CV_32F,0,1,ksize=3)
            before=len(found)
            for cx,cy,r in (circles[0][:40] if circles is not None else []):
                x,y=float(cx+x0),float(cy+y0);r=float(r)
                if np.hypot(x-sx,y-sy)>r*1.1:continue
                # A wide-angle lens stretches a sphere radially into an ellipse toward the image edges, so a
                # fixed circle tolerance rejects real balls there. Tolerance grows with distance from center.
                edge=min(1.,np.hypot(x+origin[0]-full_w/2,y+origin[1]-full_h/2)/half_diag)
                # The shared 5x5 blur can grow the color seed beyond the physical edge.
                color_boundary = r*(1.08+.14*edge) + 2.0
                containment=np.mean(np.sum((seed_contour-[x,y])**2,axis=1)<color_boundary**2)
                if containment<.85:continue
                # Reject circles around an interior pattern when ball-colored pixels
                # belonging to the same local object extend beyond its outline.
                bx0,by0=max(0,int(x-2.0*r)),max(0,int(y-2.0*r))
                bx1,by1=min(w,int(x+2.0*r)+1),min(h,int(y+2.0*r)+1)
                yy_local,xx_local=np.ogrid[by0:by1,bx0:bx1]
                distance2=(xx_local-x)**2+(yy_local-y)**2
                local_color=(mask[by0:by1,bx0:bx1]>0)&(distance2<(2.0*r)**2)
                total=int(local_color.sum())
                outside=int((local_color&(distance2>color_boundary**2)).sum())
                if total and outside/total>.06:continue
                if x-r<1 or x+r>=w-1 or y-r<1 or y+r>=h-1:continue
                xx,yy=np.meshgrid(np.arange(max(0,int(x-r)),min(w,int(x+r)+1)),np.arange(max(0,int(y-r)),min(h,int(y+r)+1)))
                disk=(xx-x)**2+(yy-y)**2 <= (.9*r)**2
                if disk.sum()==0:continue
                if np.mean(allowed[yy[disk],xx[disk]]>0)<.98:continue
                color=np.mean(mask[yy[disk],xx[disk]]>0)
                if color<.10:continue
                angles=np.linspace(0,2*np.pi,64,endpoint=False)
                ux,uy=np.cos(angles),np.sin(angles)
                support=np.zeros(64,dtype=bool)
                band=max(3.,r*(.10+.15*edge))
                for offset in (-band,-band/2,-1.,1.,band/2,band):
                    ex=np.rint(cx+(r+offset)*ux).astype(int);ey=np.rint(cy+(r+offset)*uy).astype(int)
                    valid=(ex>=0)&(ey>=0)&(ex<tile.shape[1])&(ey<tile.shape[0])
                    indices=np.flatnonzero(valid)
                    dx,dy=gx[ey[valid],ex[valid]],gy[ey[valid],ex[valid]]
                    magnitude=np.hypot(dx,dy)
                    alignment=abs(dx*ux[valid]+dy*uy[valid])/np.maximum(magnitude,1)
                    support[indices]|=(magnitude>45)&(alignment>.80)
                coverage=float(support.mean())
                if coverage<.48 or sum(np.mean(g)>.30 for g in np.split(support,4))<3:continue
                score=.80*coverage+.20*min(1,color/.4)
                found.append({'x':x,'y':y,'radius':r,'quality':score,'source':'outline','measured':True})
            if len(found)==before:
                ellipse=self._ellipse_candidate(seed_contour,sx,sy,x0,y0,gx,gy,tile.shape,mask,allowed,origin,(full_h,full_w),half_diag)
                if ellipse is not None:found.append(ellipse)
        return found,mask

    def _ellipse_candidate(self, contour, sx, sy, x0, y0, gx, gy, tile_shape, mask, allowed, origin, full, half_diag):
        """Fallback for the image edges: a wide-angle lens stretches a sphere into an ellipse there, so
        the circle tests can reject a real ball. Fit an ellipse to the color blob and require the same
        edge evidence along it. Only used away from the image center. Radius = equal-area circle radius."""
        full_h,full_w=full
        edge=np.hypot(sx+origin[0]-full_w/2,sy+origin[1]-full_h/2)/half_diag
        if edge<.25 or len(contour)<8:return None
        (ex,ey),(d1,d2),angle=cv2.fitEllipse(contour.astype(np.float32).reshape(-1,1,2))
        a,b=d1/2,d2/2                       # semi-axes along the rotated frame (angle = rotation of the d1 axis)
        if min(a,b)<6 or max(a,b)/min(a,b)>1.7:return None
        if cv2.contourArea(contour.astype(np.float32).reshape(-1,1,2))<.85*np.pi*a*b:return None   # blob must be filled, not a ring/pattern
        radius=float(np.sqrt(a*b))
        if ex-max(a,b)<1 or ex+max(a,b)>=mask.shape[1]-1 or ey-max(a,b)<1 or ey+max(a,b)>=mask.shape[0]-1:return None
        theta=np.linspace(0,2*np.pi,64,endpoint=False)
        phi=np.radians(angle);cp,sp=np.cos(phi),np.sin(phi)
        px=a*np.cos(theta);py=b*np.sin(theta)                       # ellipse points in its own frame
        nx=np.cos(theta)/a;ny=np.sin(theta)/b;norm=np.hypot(nx,ny);nx/=norm;ny/=norm   # outward normals
        ux=nx*cp-ny*sp;uy=nx*sp+ny*cp                               # normals in image frame
        bx=ex+px*cp-py*sp;by=ey+px*sp+py*cp                         # boundary points in image frame
        band=max(3.,radius*(.10+.15*min(1.,edge)))
        support=np.zeros(64,dtype=bool)
        for offset in (-band,-band/2,-1.,1.,band/2,band):
            tx=np.rint(bx+offset*ux-x0).astype(int);ty=np.rint(by+offset*uy-y0).astype(int)
            valid=(tx>=0)&(ty>=0)&(tx<tile_shape[1])&(ty<tile_shape[0])
            idx=np.flatnonzero(valid)
            dx,dy=gx[ty[valid],tx[valid]],gy[ty[valid],tx[valid]]
            magnitude=np.hypot(dx,dy)
            alignment=abs(dx*ux[valid]+dy*uy[valid])/np.maximum(magnitude,1)
            support[idx]|=(magnitude>45)&(alignment>.80)
        coverage=float(support.mean())
        if coverage<.48 or sum(np.mean(g)>.30 for g in np.split(support,4))<3:return None
        yy,xx=np.mgrid[max(0,int(ey-b)):min(mask.shape[0],int(ey+b)+1),max(0,int(ex-a)):min(mask.shape[1],int(ex+a)+1)]
        inside=(((xx-ex)*cp+(yy-ey)*sp)/a)**2+((-(xx-ex)*sp+(yy-ey)*cp)/b)**2<=.8
        if inside.sum()==0 or np.mean(allowed[yy[inside],xx[inside]]>0)<.98:return None
        color=float(np.mean(mask[yy[inside],xx[inside]]>0))
        if color<.5:return None
        return {'x':float(ex),'y':float(ey),'radius':radius,'quality':.80*coverage+.20*min(1,color/.4)-.05,'source':'outline','measured':True,'ellipse':True}

    def search(self, frame, allowed, now):
        self.full_shape=frame.shape[:2]
        # Full-resolution local search preserves small-ball detail without searching room clutter.
        if self.history and now-self.last_outline_time <= .25 and not self.wide_due:
            last=np.asarray(self.history[-1][1:]);dt=max(0.,now-self.history[-1][0])
            velocity=self.velocity();expected=last+velocity*dt
            margin=max(70.,self.last_radius*3)+min(100.,np.linalg.norm(velocity)*dt)
            h,w=frame.shape[:2]
            x0=max(0,int(expected[0]-margin));x1=min(w,int(expected[0]+margin+1))
            y0=max(0,int(expected[1]-margin));y1=min(h,int(expected[1]+margin+1))
            if x1-x0>20 and y1-y0>20:
                found,local=self.candidates(frame[y0:y1,x0:x1],allowed[y0:y1,x0:x1],origin=(x0,y0),full=frame.shape[:2])
                for c in found:c['x']+=x0;c['y']+=y0
                mask=np.zeros(allowed.shape,np.uint8);mask[y0:y1,x0:x1]=local
                if found:return found,mask
                # Permit flow to bridge brief misses; periodic full search catches kicks out of ROI.
                if now-self.last_wide_search>=.12:self.wide_due=True
                return [],mask
        self.wide_due=False
        self.last_wide_search=now
        return self.candidates(frame,allowed)

    def update(self, frame, allowed, now):
        if self.history and now-self.history[-1][0]>.30:self.reset()
        candidates,mask=self.search(frame,allowed,now)
        chosen=None
        if self.history:
            last=np.asarray(self.history[-1][1:]);dt=now-self.history[-1][0]
            expected=last+self.velocity()*dt
            ranked=[]
            for c in candidates:
                ratio=c['radius']/self.last_radius
                if not .50<ratio<1.9:continue
                distance=np.linalg.norm(np.array([c['x'],c['y']])-expected)
                # Allows fast kicks while still bounding association by time and ball size.
                gate=max(70,self.last_radius*3)+5500*dt
                if distance<=gate:
                    ranked.append((c['quality']-distance/max(gate,1)*.55-.25*abs(np.log(ratio)),c))
            if ranked:chosen=max(ranked,key=lambda a:a[0])[1]
        elif candidates:
            c=max(candidates,key=lambda a:a['quality'])
            if self.pending is not None and np.hypot(c['x']-self.pending['x'],c['y']-self.pending['y'])<max(70,3*c['radius']):
                self.pending_count+=1
            else:self.pending_count=1
            self.pending=c
            if self.pending_count>=3:chosen=c
            self.status=f'Confirming outline {self.pending_count}/3'
        else:
            self.pending=None;self.pending_count=0
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        if chosen is None and self.history:
            chosen=self.flow.estimate(gray,mask,allowed,now)
        if chosen is not None:
            if self.history:
                dt=now-self.history[-1][0]
                expected=np.asarray(self.history[-1][1:])+self.velocity()*dt
                if np.linalg.norm(np.array([chosen['x'],chosen['y']])-expected)>max(20,chosen['radius']*.7):
                    self.history.clear() # Do not average old velocity through a kick/bounce.
                    chosen['motion_reset']=True
            if self.history and chosen.get('motion_reset'):self.filters=None
            chosen['raw_radius']=chosen['radius'];chosen['raw_x']=chosen['x'];chosen['raw_y']=chosen['y']
            if chosen['source']=='outline':
                self.last_outline_time=now
                refined=None if chosen.get('color_silhouette') else refine_circle(gray,chosen['x'],chosen['y'],chosen['radius'])
                if refined is not None:
                    chosen['x'],chosen['y'],chosen['radius']=refined;chosen['refined']=True
            if not self.history:self.filters=None
            if self.filters is None:
                self.filters=(OneEuro(*self.pos_params),OneEuro(*self.pos_params),OneEuro(*self.radius_params))
            chosen['x']=self.filters[0](chosen['x'],now)
            chosen['y']=self.filters[1](chosen['y'],now)
            chosen['radius']=self.filters[2](chosen['radius'],now)
            self.history.append((now,chosen['x'],chosen['y']))
            self.last_radius=chosen['radius']
            self.flow.remember(gray,chosen,now)
            self.status='Measured color + outline' if chosen['source']=='outline' else 'Optical-flow bridge (max 200 ms)'
            return chosen,mask
        if self.history:
            age=now-self.history[-1][0]
            if 0<=age<=.10:
                predicted=np.asarray(self.history[-1][1:])+self.velocity()*age
                x,y=predicted
                if 0<=x<frame.shape[1] and 0<=y<frame.shape[0] and allowed[int(y),int(x)]:
                    self.status=f'Predicted gap {age*1000:.0f} ms'
                    return {'x':float(x),'y':float(y),'radius':self.last_radius,'quality':0,'source':'prediction','measured':False},mask
        if not candidates:self.status='No supported ball outline'
        elif self.history:self.status='Candidate rejected by association'
        return None,mask