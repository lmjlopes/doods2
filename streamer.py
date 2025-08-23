import base64
import cv2
import asyncio
import odrpc
import time
import logging
from fresh_frame import FreshestFrame

class Streamer:
    def __init__(self, doods):
        self.doods = doods
        self.logger = logging.getLogger("doods.streamer")

    def start_stream(self, detect_request: odrpc.DetectRequest):
        url = detect_request.data

        last_frame_time = 0
        vcap = self.create_vcap(url)
        while True:
            # Handle throttling
            if time.time() - last_frame_time < detect_request.throttle:
                time.sleep(detect_request.throttle - (time.time() - last_frame_time))
            last_frame_time = time.time()

            # Get a frame
            seqnum, detect_request.data = vcap.read()
            if detect_request.data is None:
                self.logger.error("Got no data back from video capture. Assuming stream error and attempting to re-create...")
                try:
                    vcap.release()
                except Exception:
                    pass
                vcap = self.create_vcap(url)  # blocks with backoff until it reopens
                continue

            # Run detection but don't let exceptions kill the stream loop
            try:
                detect_response = self.doods.detect(detect_request)
            except Exception as e:
                self.logger.error("Detection error: %r; continuing", e)
                continue

            stop = yield detect_response
            if stop:
                vcap.release()
                return

    def create_vcap(self, url, initial_backoff: float = 1.0, max_backoff: float = 30.0):
        """
        Create a VideoCapture wrapped in FreshestFrame, retrying with exponential backoff
        and falling back to CAP_ANY if CAP_FFMPEG can't open the stream.
        This never raises; it will keep retrying until a capture is opened.
        """
        backoff = initial_backoff
        while True:
            # Try FFmpeg backend first
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                # Fallback to any available backend
                cap = cv2.VideoCapture(url)

            if cap.isOpened():
                try:
                    return FreshestFrame(cap)
                except Exception:
                    # Opened then immediately failed — retry
                    self.logger.warning("Stream opened then failed during init, retrying in %.1fs", backoff)
                    try:
                        cap.release()
                    except Exception:
                        pass
                # fall through to sleep and retry

            # Not opened — wait and retry
            self.logger.warning("Unable to open stream %s; retrying in %.1fs", url, backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, max_backoff)

    @staticmethod
    async def mjpeg_streamer(gen):
        try:
            for detect_response in gen:
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + bytearray(detect_response.image) + b'\r\n')
                await asyncio.sleep(0.01)
        except StopIteration:
            pass
        except asyncio.CancelledError:
            try: 
                gen.send(True) # Stop
            except StopIteration:
                pass
