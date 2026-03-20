import argparse
import sys
import numpy as np
import gi
import cv2
import json
import signal
import threading
import termios
import tty

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds

# --- IMPORT CUSTOM LOGIC FROM YOUR REPO ---
from court.homography import HomographyMapper
from court.geometry import court_bounds, COURT_WIDTH_FT, COURT_LENGTH_FT

# --- VIDEO PATHS ---
LEFT_VIDEO_PATH = "/home/chetan/Desktop/court/left_cam_split.mp4"
RIGHT_VIDEO_PATH = "/home/chetan/Desktop/court/right_cam_split.mp4"
# --- CONFIGURATION ---
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"
CONFIDENCE_THRESHOLD = 0.30 
CAM_ROI_TOP = {0: 380, 1: 340}
MIN_BALL_SIZE = 5 
MIN_DISPLACEMENT = 25 # Pixels the ball must move from its origin to be "confirmed"
MIN_VELOCITY = 4.0    # Minimum pixels/frame to be considered "moving" like a ball

# --- DIMENSIONS ---
CAM_CROP_WIDTH = 960 
CAM_CROP_HEIGHT = 800  # using 800 assuming '960x80' was a typo for 800
TILED_WIDTH = 1920     # CAM_CROP_WIDTH * 2
TILED_HEIGHT = 800

# --- INITIALIZE THE LOGIC ENGINE ---
mapper = HomographyMapper()

# Load Calibration Data from JSON
calib_data = {}
def init_calibration():
    global calib_data
    try:
        with open("court_calib.json", "r") as f:
            calib_data = json.load(f)
        print("Loaded court calibration successfully.")
        
        for cam_id, key in enumerate(["left_camera", "right_camera"]):
            if key in calib_data:
                # Use src_pixels and dst_court from JSON
                src = np.array(calib_data[key]["src_pixels"], dtype=np.float32)
                dst = np.array(calib_data[key]["dst_court"], dtype=np.float32)
                H, _ = cv2.findHomography(src, dst)
                mapper.H_by_camera[cam_id] = H
            else:
                print(f"WARNING: MISSING calibration data for {key}")
    except FileNotFoundError:
        print("ERROR: court_calib.json not found! Using hardcoded fallback.")
        # Fallback to internal defaults if file missing
        fallback_data = {
            "left_camera": {"src": [[10, 325], [564, 299], [145, 641], [948, 391]], "dst": [[0, 22], [20, 22], [0, 0], [20, 0]]},
            "right_camera": {"src": [[1363, 366], [1912, 333], [972, 508], [1797, 685]], "dst": [[0, 22], [20, 22], [0, 44], [20, 44]]}
        }
        for cam_id, key in enumerate(["left_camera", "right_camera"]):
            src = np.array(fallback_data[key]["src"], dtype=np.float32)
            dst = np.array(fallback_data[key]["dst"], dtype=np.float32)
            H, _ = cv2.findHomography(src, dst)
            mapper.H_by_camera[cam_id] = H

init_calibration()


# Load lens calibration data for undistortion
lens_calib = {}
try:
    with open("lens_calib.json", "r") as f:
        lens_calib = json.load(f)
        # Convert lists back to numpy arrays for OpenCV
        for cam in lens_calib:
            lens_calib[cam]['camera_matrix'] = np.array(lens_calib[cam]['camera_matrix'], dtype=np.float32)
            lens_calib[cam]['dist_coeffs'] = np.array(lens_calib[cam]['dist_coeffs'], dtype=np.float32)
    print("Loaded lens calibration successfully.")
except FileNotFoundError:
    print("WARNING: lens_calib.json not found. Proceeding without lens undistortion.") # Graceful fallback if missing

def undistort_point(c_x, c_y, cam_id):
    """ Helper to undistort a single point using loaded camera matrix and dist coeffs. """
    cam_key = "left_camera" if cam_id == 0 else "right_camera"
    if cam_key not in lens_calib:
        return c_x, c_y
    
    # Needs to be shape (1, 1, 2) for cv2.undistortPoints
    pt = np.array([[[float(c_x), float(c_y)]]], dtype=np.float32)
    mtx = lens_calib[cam_key]['camera_matrix']
    dist = lens_calib[cam_key]['dist_coeffs']
    
    # Undistort the point, then re-project it using the same camera matrix so it matches the homography scale
    undistorted_pt = cv2.undistortPoints(pt, mtx, dist, P=mtx)
    return undistorted_pt[0][0][0], undistorted_pt[0][0][1]

# --- KALMAN FILTER & BOUNCE DETECTION ---
class BallTracker:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.1
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.01
        self.last_seen = 0
        self.found = False
        
        # Bounce logic
        self.feet_history = []
        self.is_bouncing = False
        self.last_status = ""
        self.last_status_frames = 0
        self.last_bounce_pos = None
        self.last_bounce_frame = -999
        self.first_pos = None
        self.last_pixel_pos = None
        self.max_velocity_seen = 0.0
        self.is_confirmed = False

    def predict(self):
        pred = self.kf.predict()
        return float(pred[0][0]), float(pred[1][0])

    def update(self, x, y, feet_x, feet_y):
        if self.first_pos is None:
            self.first_pos = (x, y)
        
        # Calculate instantaneous velocity (pixels per frame)
        if self.last_pixel_pos is not None:
            vel = np.sqrt((x - self.last_pixel_pos[0])**2 + (y - self.last_pixel_pos[1])**2)
            self.max_velocity_seen = max(self.max_velocity_seen, vel)
            
            if vel > 400:
                self.is_confirmed = False
                self.first_pos = (x, y)
                self.max_velocity_seen = 0.0

        self.last_pixel_pos = (x, y)
        
        displacement = np.sqrt((x - self.first_pos[0])**2 + (y - self.first_pos[1])**2)
        if displacement > MIN_DISPLACEMENT and self.max_velocity_seen > MIN_VELOCITY:
            self.is_confirmed = True

        self.kf.correct(np.array([[np.float32(x)], [np.float32(y)]]))
        self.found = True
        self.last_seen = 0
        self.is_bouncing = False
        
        self.feet_history.append((feet_x, feet_y))
        if len(self.feet_history) > 4:
            self.feet_history.pop(0)

        if len(self.feet_history) == 4:
            xs = [pos[0] for pos in self.feet_history]
            ys = [pos[1] for pos in self.feet_history]
            x_spread = max(xs) - min(xs)
            y_spread = max(ys) - min(ys)
            
            if x_spread < 1.0 and y_spread < 1.0 and self.is_confirmed:
                self.is_bouncing = True
                self.feet_history.clear()

    def miss(self):
        self.last_seen += 1
        if self.last_seen > 10: 
            self.found = False
            self.feet_history.clear()
            self.first_pos = None
            self.last_pixel_pos = None
            self.max_velocity_seen = 0.0
            self.is_confirmed = False

# One tracker per camera
trackers = {0: BallTracker(), 1: BallTracker()}

frame_counter = 0
total_detections = 0

def osd_sink_pad_buffer_probe(pad, info, u_data):
    global frame_counter, total_detections
    gst_buffer = info.get_buffer()
    if not gst_buffer: return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration: break

        frame_counter += 1
        best_objs = {0: None, 1: None}
        
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration: break
            
            if frame_counter <= 1:
                print(f"[DEBUG Frame {frame_counter}] raw detection - class_id: {obj_meta.class_id}, confidence: {obj_meta.confidence:.4f}")

            if obj_meta.class_id == 0 and obj_meta.confidence > CONFIDENCE_THRESHOLD:
                c_x = obj_meta.rect_params.left + (obj_meta.rect_params.width / 2)
                c_y = obj_meta.rect_params.top + (obj_meta.rect_params.height / 2)
                cam_id = 0 if c_x < 960 else 1
                
                if obj_meta.rect_params.width < MIN_BALL_SIZE or obj_meta.rect_params.height < MIN_BALL_SIZE:
                    obj_meta.rect_params.border_width = 0
                    obj_meta.text_params.display_text = ""
                else:
                    if best_objs[cam_id] is None or obj_meta.confidence > best_objs[cam_id].confidence:
                        best_objs[cam_id] = obj_meta
            else:
                obj_meta.rect_params.border_width = 0
                obj_meta.text_params.display_text = ""

            try: l_obj = l_obj.next
            except StopIteration: break
        
        for cam_id, best_obj_meta in best_objs.items():
            tracker = trackers[cam_id]
            if best_obj_meta is not None:
                c_x = best_obj_meta.rect_params.left + (best_obj_meta.rect_params.width / 2)
                c_y = best_obj_meta.rect_params.top + best_obj_meta.rect_params.height
                
                roi_top = CAM_ROI_TOP.get(cam_id, 0)
                if c_y < roi_top:
                    best_obj_meta.rect_params.border_width = 0
                    best_obj_meta.text_params.display_text = ""
                    trackers[cam_id].miss()
                    continue

                u_x, u_y = undistort_point(c_x, c_y, cam_id)
                feet_x, feet_y = mapper.pixel_to_court(cam_id, (u_x, u_y))

                if not (-2.0 <= feet_x <= COURT_WIDTH_FT + 2.0):
                    best_obj_meta.rect_params.border_width = 0
                    best_obj_meta.text_params.display_text = ""
                    trackers[cam_id].miss()
                    continue

                tracker.update(c_x, c_y, feet_x, feet_y)
                total_detections += 1
                
                if tracker.is_confirmed:
                    best_obj_meta.rect_params.border_width = 3
                    if cam_id == 0:
                        best_obj_meta.rect_params.border_color.set(0.0, 1.0, 0.0, 1.0)
                    else:
                        best_obj_meta.rect_params.border_color.set(1.0, 1.0, 0.0, 1.0)
                else:
                    best_obj_meta.rect_params.border_width = 0
                    
                if tracker.is_bouncing:
                    if not (-2.0 <= feet_x <= COURT_WIDTH_FT + 2.0):
                        continue
                    if feet_y > 20.0:
                        print(f"[SKIP] Bounce at {feet_y:.1f}ft — outside reliable homography zone")
                        continue
                        
                    other_cam_id = 1 if cam_id == 0 else 0
                    other_tracker = trackers[other_cam_id]
                    if other_tracker.last_bounce_pos is not None:
                        frames_since_other = frame_counter - other_tracker.last_bounce_frame
                        if frames_since_other <= 8:
                            dist = np.sqrt((feet_x - other_tracker.last_bounce_pos[0])**2 + (feet_y - other_tracker.last_bounce_pos[1])**2)
                            if dist <= 2.0:
                                print(f"[DEDUP] Suppressed duplicate bounce from cam {cam_id}")
                                continue
                                
                    is_in = (0 <= feet_x <= COURT_WIDTH_FT and 0 <= feet_y <= COURT_LENGTH_FT)
                    status_text = "BOUNCE IN" if is_in else "BOUNCE OUT"
                    print(f"[BOUNCE Frame {frame_counter}] Cam {cam_id} | Pos: ({feet_x:.1f}ft, {feet_y:.1f}ft) | {status_text}")
                    tracker.last_status = status_text
                    tracker.last_status_frames = 30
                    tracker.last_bounce_pos = (feet_x, feet_y)
                    tracker.last_bounce_frame = frame_counter
                    
                if tracker.last_status_frames > 0:
                    best_obj_meta.text_params.display_text = tracker.last_status
                    best_obj_meta.text_params.font_params.font_size = 12
                    best_obj_meta.text_params.set_bg_clr = 1
                    if "IN" in tracker.last_status:
                        best_obj_meta.text_params.text_bg_clr.set(0.0, 0.8, 0.0, 0.7)
                    else:
                        best_obj_meta.text_params.text_bg_clr.set(0.8, 0.0, 0.0, 0.7)
                    tracker.last_status_frames -= 1
                elif tracker.is_confirmed:
                    best_obj_meta.text_params.display_text = "Tracking..."
                    best_obj_meta.text_params.font_params.font_size = 8
                    best_obj_meta.text_params.set_bg_clr = 1
                    best_obj_meta.text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.5)
                else:
                    best_obj_meta.text_params.display_text = ""
                    
                best_obj_meta.text_params.x_offset = int(best_obj_meta.rect_params.left)
                best_obj_meta.text_params.y_offset = max(0, int(best_obj_meta.rect_params.top) - 20)
                best_obj_meta.text_params.font_params.font_name = "Serif"
                best_obj_meta.text_params.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
            else:
                trackers[cam_id].miss()

        for cam_id, tracker in trackers.items():
            smooth_x, smooth_y = tracker.predict()
            if tracker.found and tracker.is_confirmed:
                display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
                display_meta.num_rects = 1
                rect = display_meta.rect_params[0]
                rect.left, rect.top = smooth_x - 14, smooth_y - 14
                rect.width, rect.height = 28, 28
                rect.border_width = 3
                if cam_id == 0:
                    rect.border_color.set(0.0, 0.5, 1.0, 1.0)
                else:
                    rect.border_color.set(0.0, 1.0, 1.0, 1.0)
                pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

        display_meta_lines = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        display_meta_lines.num_lines = 8
        line_idx = 0
        for cam, color in [("left_camera", (0.0, 1.0, 0.0, 1.0)), ("right_camera", (1.0, 1.0, 0.0, 1.0))]:
            if cam in calib_data:
                src = calib_data[cam]["src_pixels"]
                edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
                for p1_idx, p2_idx in edges:
                    lp = display_meta_lines.line_params[line_idx]
                    lp.x1 = int(src[p1_idx][0]); lp.y1 = int(src[p1_idx][1])
                    lp.x2 = int(src[p2_idx][0]); lp.y2 = int(src[p2_idx][1])
                    lp.line_width = 3; lp.line_color.set(*color)
                    line_idx += 1
        pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta_lines)

        if frame_counter % 60 == 0:
            print(f"Stats Update: Processed {frame_counter} frames. Handled {total_detections} ball detections.")

        try: l_frame = l_frame.next
        except StopIteration: break
            
    return Gst.PadProbeReturn.OK

def make_source_pipeline(index, filepath, pipeline, streammux):
    source = Gst.ElementFactory.make("filesrc", f"source-{index}")
    source.set_property('location', filepath)
    demux = Gst.ElementFactory.make("qtdemux", f"demux-{index}")
    parser = Gst.ElementFactory.make("h264parse", f"parse-{index}")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", f"decode-{index}")
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", f"nvvidconv-{index}")
    queue = Gst.ElementFactory.make("queue", f"queue-{index}")
    
    pipeline.add(source); pipeline.add(demux); pipeline.add(parser)
    pipeline.add(decoder); pipeline.add(nvvidconv); pipeline.add(queue)

    source.link(demux)
    parser.link(decoder); decoder.link(nvvidconv); nvvidconv.link(queue)

    sinkpad = streammux.get_request_pad(f"sink_{index}")
    srcpad = queue.get_static_pad("src")
    srcpad.link(sinkpad)

    def on_pad_added(demuxer, pad, target_parser):
        if "video" in pad.get_name():
            pad.link(target_parser.get_static_pad("sink"))
    demux.connect("pad-added", on_pad_added, parser)

def bus_call(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.EOS:
        sys.stdout.write("End of stream. Finishing file...\n"); loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        sys.stderr.write("Error: %s: %s\n" % (err, debug)); loop.quit()
    return True

def keyboard_listener(pipeline, loop):
    try:
        tty.setcbreak(sys.stdin.fileno())
        while True:
            key = sys.stdin.read(1).lower()
            if key == 'q':
                pipeline.send_event(Gst.Event.new_eos()); break
            elif key == 'p': pipeline.set_state(Gst.State.PAUSED)
            elif key == 'r': pipeline.set_state(Gst.State.PLAYING)
    except Exception: pass

def main():
    global pipeline
    parser_args = argparse.ArgumentParser(description='Pickleball Dual Camera Tracking')
    parser_args.add_argument('--headless', action='store_true')
    parser_args.add_argument('--left', default=LEFT_VIDEO_PATH)
    parser_args.add_argument('--right', default=RIGHT_VIDEO_PATH)
    parser_args.add_argument('--out', default='')
    args = parser_args.parse_args()

    Gst.init(None)
    pipeline = Gst.Pipeline()

    streammux = Gst.ElementFactory.make("nvstreammux", "muxer")
    streammux.set_property('width', CAM_CROP_WIDTH)
    streammux.set_property('height', CAM_CROP_HEIGHT)
    streammux.set_property('batch-size', 2)
    pipeline.add(streammux)

    make_source_pipeline(0, args.left, pipeline, streammux)
    make_source_pipeline(1, args.right, pipeline, streammux)

    pgie = Gst.ElementFactory.make("nvinfer", "pgie")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 1); tiler.set_property("columns", 2)
    tiler.set_property("width", TILED_WIDTH); tiler.set_property("height", TILED_HEIGHT)
    
    nvosd = Gst.ElementFactory.make("nvdsosd", "osd")
    nvvidconv_out = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv_out")
    
    if args.out:
        encoder = Gst.ElementFactory.make("nvjpegenc", "jpeg-encoder")
        parser = Gst.ElementFactory.make("jpegparse", "jpeg-parser")
        container = Gst.ElementFactory.make("qtmux", "muxer_out")
        sink = Gst.ElementFactory.make("filesink", "sink")
        sink.set_property("location", args.out)
        for el in [pgie, tiler, nvosd, nvvidconv_out, encoder, parser, container, sink]: pipeline.add(el)
        streammux.link(pgie); pgie.link(tiler); tiler.link(nvosd); nvosd.link(nvvidconv_out)
        nvvidconv_out.link(encoder); encoder.link(parser); parser.link(container); container.link(sink)
    else:
        if args.headless: sink = Gst.ElementFactory.make("fakesink", "sink")
        else: sink = Gst.ElementFactory.make("nveglglessink", "sink")
        sink.set_property('sync', 0)
        for el in [pgie, tiler, nvosd, nvvidconv_out, sink]: pipeline.add(el)
        streammux.link(pgie); pgie.link(tiler); tiler.link(nvosd); nvosd.link(nvvidconv_out); nvvidconv_out.link(sink)
    
    nvosd.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    def sigint_handler(sig, frame): pipeline.send_event(Gst.Event.new_eos())
    signal.signal(signal.SIGINT, sigint_handler)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus(); bus.add_signal_watch(); bus.connect("message", bus_call, loop)
    kb_thread = threading.Thread(target=keyboard_listener, args=(pipeline, loop), daemon=True)
    kb_thread.start()

    pipeline.set_state(Gst.State.PLAYING)
    try: loop.run()
    except Exception: pass
    finally:
        pipeline.set_state(Gst.State.NULL)
    
    print(f"--- SUMMARY ---\nTotal Frames Processed: {frame_counter}\nTotal Ball Detections: {total_detections}")

if __name__ == '__main__':
    main()
