"""Type angles on the PC to test the Pi's vision_motor_receiver.py (continuous tracker) with no camera.

Run the receiver on the Pi first, then on the PC:
    python3 src/udp_angle_sender.py --pi-ip 192.168.68.93

The receiver ignores commands older than ~0.25 s, so this resends your angle 20x per second until
you type a new one. Type h for HOLD (paddle brakes and stays), q to quit.
"""
import argparse
import threading
import time
from vision_link import VisionSender


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pi-ip', required=True, help='IP address of the Pi')
    parser.add_argument('--port', type=int, default=5005)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Port must be 1-65535')

    sender = VisionSender(args.pi_ip, args.port)
    state = {'angle': None, 'quit': False}

    def resend():
        while not state['quit']:
            sender.send(state['angle'], force=True)
            time.sleep(.05)

    thread = threading.Thread(target=resend, daemon=True)
    thread.start()
    print(f'Sending to {args.pi_ip}:{args.port}. Receiver clamps to its 45-135 limits. h = hold, q = quit.')
    try:
        while True:
            text = input('\nTarget angle (h hold, q quit): ').strip().lower()
            if text in ('q', 'quit', 'exit'):
                break
            if text in ('h', 'hold'):
                state['angle'] = None
                print('HOLD')
                continue
            try:
                angle = float(text)
            except ValueError:
                print('Enter an angle, h, or q.')
                continue
            if not 0 <= angle <= 180:
                print('Enter an angle between 0 and 180.')
                continue
            state['angle'] = angle
            print(f'sending {angle:g}')
    except (KeyboardInterrupt, EOFError):
        print('\nInterrupted.')
    finally:
        state['quit'] = True
        thread.join(timeout=1)
        sender.close()


if __name__ == '__main__':
    main()
