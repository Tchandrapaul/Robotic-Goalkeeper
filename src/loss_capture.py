"""Bounded, background diagnostic snapshots around loss of a ball outline."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time


class LossCapture:
    def __init__(self, root, save_snapshot):
        self.root=root
        self.save_snapshot=save_snapshot
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='loss-capture')
        self.job=None
        self.recent=deque(maxlen=6)
        self.event=None
        self.last_sample=-float('inf')
        self.last_outline=None
        self.run_start=None
        self.armed=False
        self.cooldown=-float('inf')
        self.count=0

    def update(self, now, outline, capture):
        if self.job is not None and self.job.done():
            try:print('AUTO LOSS saved:',self.job.result(),flush=True)
            except Exception as exc:print('AUTO LOSS warning:',exc,flush=True)
            self.job=None
        if outline:
            if self.run_start is None:self.run_start=now
            if now-self.run_start>=.3:self.armed=True
            self.last_outline=now
        else:self.run_start=None
        trigger=(self.armed and not outline and self.last_outline is not None
                 and now-self.last_outline>=.10 and now>=self.cooldown
                 and self.event is None and self.job is None and self.count<10)
        if trigger:
            self.event=list(self.recent)
            self.end=now+.5
            self.armed=False
            self.count+=1
            self.folder=self.root/('auto-loss-'+str(time.time_ns()))
        if now-self.last_sample>=.10 or trigger:
            sample=capture()
            self.last_sample=now
            self.recent.append(sample)
            if self.event is not None:self.event.append(sample)
        if self.event is not None and now>=self.end:
            self._submit()
            self.cooldown=now+5.

    def _submit(self):
        self.job=self.pool.submit(self._save,self.folder,self.event)
        self.event=None

    def _save(self, folder, samples):
        for i,(images,state) in enumerate(samples):
            self.save_snapshot(folder/f'{i:02d}',images,state)
        return folder

    def reset(self):
        self.recent.clear()
        self.run_start=None
        self.last_outline=None
        self.armed=False

    def close(self):
        if self.event is not None:self._submit()
        self.pool.shutdown(wait=True)
        if self.job is not None:
            try:print('AUTO LOSS saved:',self.job.result(),flush=True)
            except Exception as exc:print('AUTO LOSS warning:',exc,flush=True)
