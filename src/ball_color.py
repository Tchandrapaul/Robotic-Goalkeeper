"""Shared HSV segmentation and robust circular-hue sampling for calibration/tracking."""
import cv2
import numpy as np
KEYS = ('h_min','h_max','s_min','s_max','v_min','v_max')

def color_mask(hsv, config, allowed=None):
    lo = [int(config[k]) for k in ('h_min','s_min','v_min')]
    hi = [int(config[k]) for k in ('h_max','s_max','v_max')]
    if lo[0] <= hi[0]:
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
    else:  # Circular hue: e.g. 172..8 includes red on both sides of zero.
        mask = cv2.inRange(hsv, np.array([0,*lo[1:]]), np.array(hi))
        mask |= cv2.inRange(hsv, np.array(lo), np.array([179,*hi[1:]]))
    if allowed is not None:mask = cv2.bitwise_and(mask, allowed)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    if allowed is not None:mask = cv2.bitwise_and(mask, allowed)
    return mask

def sample_color(patch):
    """Sample a colored area inside the ball; reject neutral/dark or mixed-hue patches.
    Returns None for unsuitable samples, preserving the user's current thresholds.
    """
    pixels = np.asarray(patch).reshape(-1,3).astype(float)
    valid = pixels[(pixels[:,1]>=25)&(pixels[:,2]>=25)]
    if len(valid)<max(12,len(pixels)*.25):return None
    hue=valid[:,0];vector=np.mean(np.exp(hue*2j*np.pi/180))
    if abs(vector)<.65:return None
    center=(np.angle(vector)*180/(2*np.pi))%180
    delta=(hue-center+90)%180-90
    lower,upper=np.percentile(delta,[5,95])
    if upper-lower>50:return None
    return dict(h_min=int(np.floor(center+lower-8))%180,
                h_max=int(np.ceil(center+upper+8))%180,
                s_min=max(20,int(np.percentile(valid[:,1],5))-40),s_max=255,
                v_min=max(15,int(np.percentile(valid[:,2],5))-50),v_max=255)
