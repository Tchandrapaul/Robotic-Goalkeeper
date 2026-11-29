"""PC vision -> Pi receiver with continuous tracking. Dry run by default; no homing or switch protection."""
import argparse
import json
import socket
import time
from moveGoalieTest import ACCEL_HZ_PER_SEC
from continuous_goalie import ContinuousGoalie
from vision_link import decode_command, MAX_AGE

LOW, HIGH = 45., 135.      # paddle limits in degrees
RETARGET_DEADBAND = .3     # ignore target changes smaller than this (degrees)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pc-ip', required=True, help='Only accept this vision PC IP')
    parser.add_argument('--port', type=int, default=5005)
    parser.add_argument('--live', action='store_true', help='Enable physical motor output after manual centering')
    parser.add_argument('--chip', type=int)
    parser.add_argument('--rpm', type=float, default=60., help='Peak speed (raise in stages)')
    parser.add_argument('--accel', type=float, default=ACCEL_HZ_PER_SEC, help='Pulse-frequency ramp, Hz per second')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Port must be 1-65535')
    if not 5 <= args.rpm <= 300 or args.accel <= 0:
        parser.error('--rpm must be 5-300 and --accel positive')
    pc_ip = socket.gethostbyname(args.pc_ip)
    print(f'CONTINUOUS TRACKING: {LOW:g}-{HIGH:g} degrees, {args.rpm:g} RPM peak, {args.accel:g} Hz/s ramp.', flush=True)
    print('No physical limits or homing. Position is an estimate from manual center.', flush=True)
    if args.live:
        print('Motor power OFF: align at 90 degrees. Clear travel, then power ON.')
        if input('Type CENTERED to arm: ').strip() != 'CENTERED':
            return
    motor = None
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(('0.0.0.0', args.port))
        sock.setblocking(False)
        try:
            motor = ContinuousGoalie(args.rpm, args.chip, dry_run=not args.live, accel=args.accel)
            motor.position_known = True
            motor.start()
            session = None
            last_seq = -1
            command = None
            last_target = None
            last_print = time.monotonic()
            rx = {'ok': 0, 'wrong_ip': 0, 'bad': 0, 'last_ip': None, 'offset': None}
            print(f'Listening for {pc_ip} on {args.port}; '+('LIVE' if args.live else 'DRY RUN'), flush=True)
            while True:
                if motor.fault is not None:
                    print(f'MOTOR FAULT: {motor.fault}. Recenter before restarting.')
                    return
                for _ in range(256):   # drain a bounded burst; only the newest valid command matters
                    try:
                        data, address = sock.recvfrom(2048)
                    except BlockingIOError:
                        break
                    if address[0] != pc_ip:
                        rx['wrong_ip'] += 1
                        rx['last_ip'] = address[0]
                        continue
                    msg = decode_command(data, time.time())
                    if msg is None:
                        rx['bad'] += 1
                        try:   # how far off is the sender's clock from ours?
                            rx['offset'] = time.time()-float(json.loads(data)['ts'])
                        except (ValueError, TypeError, KeyError, UnicodeError):
                            pass
                        continue
                    rx['ok'] += 1
                    if session is None:
                        session = msg['session']
                    if msg['session'] != session or msg['seq'] <= last_seq:
                        continue
                    last_seq = msg['seq']
                    command = msg
                if command is not None and command['angle'] is not None and -.05 <= time.time()-command['ts'] <= MAX_AGE:
                    target = max(LOW, min(HIGH, command['angle']))
                    if last_target is None or abs(target-last_target) >= RETARGET_DEADBAND:
                        motor.set_target_angle(target)
                        last_target = target
                elif last_target is not None:   # HOLD or lost link: brake smoothly and stay put
                    motor.hold()
                    last_target = None
                now = time.monotonic()
                if now-last_print >= 1:
                    last_print = now
                    tgt = 'hold' if last_target is None else f'{last_target:.1f}'
                    print(f'target={tgt} angle={motor.angle:.1f} speed={motor.speed_rpm:+.0f}rpm', flush=True)
                    if rx['wrong_ip']:
                        print(f"  !! {rx['wrong_ip']} packets from {rx['last_ip']} ignored: use --pc-ip {rx['last_ip']}", flush=True)
                    if rx['bad']:
                        off = '?' if rx['offset'] is None else f"{rx['offset']:+.2f}s"
                        print(f"  !! {rx['bad']} packets rejected; PC clock is behind the Pi by {off} (must be within 0.25s)", flush=True)
                time.sleep(.005)
        except KeyboardInterrupt:
            print('Stopped. Recenter before restarting.')
        finally:
            if motor is not None:
                motor.close()


if __name__ == '__main__':
    main()