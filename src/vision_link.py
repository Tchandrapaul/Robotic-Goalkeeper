"""Versioned, opt-in UDP commands for the manually referenced motor bench test."""
import json
import math
import socket
import time
import uuid

MAX_AGE = .25


def decode_command(data, now):
    try:
        msg = json.loads(data)
        if not isinstance(msg, dict) or msg.get('version') != 1:
            return None
        if not isinstance(msg.get('session'), str) or not 1 <= len(msg['session']) <= 64:
            return None
        if type(msg.get('seq')) is not int or msg['seq'] < 0:
            return None
        stamp = msg.get('ts')
        if type(stamp) not in (int, float) or not math.isfinite(stamp):
            return None
        if not -.05 <= now-stamp <= MAX_AGE:
            return None
        angle = msg.get('angle')
        if angle is not None and (type(angle) not in (int, float) or not math.isfinite(angle) or not 0 <= angle <= 180):
            return None
        if 'angle' not in msg:
            return None
        return msg
    except (ValueError, TypeError, UnicodeError, OverflowError):
        return None


class VisionSender:
    def __init__(self, host, port):
        self.address = (socket.gethostbyname(host), port)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.session = uuid.uuid4().hex
        self.seq = 0
        self.last = -float('inf')

    def send(self, angle, force=False):
        now = time.monotonic()
        if not force and now-self.last < .05:
            return
        self.seq += 1
        payload = dict(version=1, session=self.session, seq=self.seq, ts=time.time(), angle=angle)
        self.socket.sendto(json.dumps(payload, allow_nan=False).encode(), self.address)
        self.last = now

    def close(self):
        try:
            self.send(None, force=True)
        finally:
            self.socket.close()
