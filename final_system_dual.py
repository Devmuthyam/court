import argparse
import sys
import time
import numpy as np
import gi
import os
import cv2
import json
import signal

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
CONFIDENCE_THRESHOLD = 0.25 

# --- DIMENSIONS ---
CAM_CROP_WIDTH = 960 
CAM_CROP_HEIGHT = 800  # using 800 assuming '960x80' was a typo for 800
TILED_WIDTH = 1920     # CAM_CROP_WIDTH * 2
TILED_HEIGHT = 800

# --- INITIALIZE THE LOGIC ENGINE ---
mapper = HomographyMapper()

# Manual Calibration Data from your clicks
# Point Order: Top-Left, Top-Right, Bottom-Left, Bottom-Right
calib_data = {
    "left_camera": {
        "src": [[74, 113], [576, 81], [337, 591], [885, 290]],
        "dst": [[0, 0], [0, 22], [20, 0], [20, 22]]
    },
    "right_camera": {
        "src": [[1384, 194], [1850, 307], [1062, 345], [1579, 718]],
        "dst": [[0, 22], [0, 44], [20, 22], [20, 44]]
    }
}

# Load the matrices into the mapper
def init_calibration():
    for cam_id, key in enumerate(["left_camera", "right_camera"]):
        src = np.array(calib_data[key]["src"], dtype=np.float32)
        dst = np.array(calib_data[key]["dst"], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        mapper.H_by_camera[cam_id] = H

init_calibration()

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
        self.y_history = []
        self.is_bouncing = False
        self.last_status = ""
        self.last_status_frames = 0

    def predict(self):
        pred = self.kf.predict()
        return float(pred[0]), float(pred[1])

    def update(self, x, y):
        self.kf.correct(np.array([[np.float32(x)], [np.float32(y)]]))
        self.found = True
        self.last_seen = 0
        
        self.is_bouncing = False
        self.y_history.append(y)
        if len(self.y_history) > 4:
            self.y_history.pop(0)

        # Detect transition from falling (dy > 0) to rising (dy < 0)
        if len(self.y_history) == 4:
            dy1 = self.y_history[1] - self.y_history[0]
            dy2 = self.y_history[2] - self.y_history[1]
            dy3 = self.y_history[3] - self.y_history[2]
            
            if dy1 > 1.0 and dy2 > 1.0 and dy3 < -1.0:
                self.is_bouncing = True

    def miss(self):
        self.last_seen += 1
        if self.last_seen > 10: 
            self.found = False
            self.y_history.clear()

# One tracker per camera to avoid cross-camera position corruption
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
        best_obj_meta = None
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration: break
            
            if obj_meta.class_id == 0 and obj_meta.confidence > CONFIDENCE_THRESHOLD:
                best_obj_meta = obj_meta
            else:
                # Hide non-ball YOLO detections
                obj_meta.rect_params.border_width = 0
                obj_meta.text_params.display_text = ""

            try: l_obj = l_obj.next
            except StopIteration: break
        
        if best_obj_meta is not None:
            # PARALLAX FIX: Evaluate at the *bottom center* of the ball bounding box (contact point with ground)
            c_x = best_obj_meta.rect_params.left + (best_obj_meta.rect_params.width / 2)
            c_y = best_obj_meta.rect_params.top + best_obj_meta.rect_params.height
            
            # The 'source_id' maps to the pad_index of the streammux (0 = Left, 1 = Right)
            detected_cam_id = frame_meta.source_id
            tracker = trackers[detected_cam_id]
            
            # Update Tracker with new coords
            tracker.update(c_x, c_y)
            
            total_detections += 1
            
            # Show Bounding Box
            best_obj_meta.rect_params.border_width = 3
            if detected_cam_id == 0:
                best_obj_meta.rect_params.border_color.set(0.0, 1.0, 0.0, 1.0)
            else:
                best_obj_meta.rect_params.border_color.set(1.0, 1.0, 0.0, 1.0)
                
            # Log and calculate IN/OUT *ONLY* when the ball bounces
            if tracker.is_bouncing:
                feet_x, feet_y = mapper.pixel_to_court(detected_cam_id, (c_x, c_y))
                is_in = (0 <= feet_x <= COURT_WIDTH_FT and 0 <= feet_y <= COURT_LENGTH_FT)
                status_text = "BOUNCE IN" if is_in else "BOUNCE OUT"
                
                print(f"[BOUNCE Frame {frame_counter}] Cam {detected_cam_id} | Pos: ({feet_x:.1f}ft, {feet_y:.1f}ft) | {status_text}")
                
                tracker.last_status = status_text
                tracker.last_status_frames = 30 # Display status for 30 frames
                
            # Render Text over the box
            if tracker.last_status_frames > 0:
                best_obj_meta.text_params.display_text = tracker.last_status
                best_obj_meta.text_params.font_params.font_size = 12
                best_obj_meta.text_params.set_bg_clr = 1
                if "IN" in tracker.last_status:
                    best_obj_meta.text_params.text_bg_clr.set(0.0, 0.8, 0.0, 0.7) # Green BG
                else:
                    best_obj_meta.text_params.text_bg_clr.set(0.8, 0.0, 0.0, 0.7) # Red BG
                tracker.last_status_frames -= 1
            else:
                best_obj_meta.text_params.display_text = "Tracking..."
                best_obj_meta.text_params.font_params.font_size = 8
                best_obj_meta.text_params.set_bg_clr = 1
                best_obj_meta.text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.5)
                
            best_obj_meta.text_params.x_offset = int(best_obj_meta.rect_params.left)
            best_obj_meta.text_params.y_offset = max(0, int(best_obj_meta.rect_params.top) - 20)
            best_obj_meta.text_params.font_params.font_name = "Serif"
            best_obj_meta.text_params.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)

        else:
            # Miss on both trackers if no detection this frame
            for t in trackers.values(): t.miss()

        # Draw Kalman-smoothed circle overlay for each active tracker
        for cam_id, tracker in trackers.items():
            smooth_x, smooth_y = tracker.predict()
            if tracker.found:
                display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
                display_meta.num_rects = 1
                rect = display_meta.rect_params[0]
                rect.left, rect.top = smooth_x - 14, smooth_y - 14
                rect.width, rect.height = 28, 28
                rect.border_width = 3
                # Blue for left cam, Cyan for right cam
                if cam_id == 0:
                    rect.border_color.set(0.0, 0.5, 1.0, 1.0)  # Blue = Left
                else:
                    rect.border_color.set(0.0, 1.0, 1.0, 1.0)  # Cyan = Right
                pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

        # Draw boundaries based on calibration points to verify mapping
        display_meta_lines = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        display_meta_lines.num_lines = 8
        line_idx = 0
        
        # Left (Green) and Right (Yellow)
        for cam, color in [("left_camera", (0.0, 1.0, 0.0, 1.0)), ("right_camera", (1.0, 1.0, 0.0, 1.0))]:
            src = calib_data[cam]["src"]
            # Connect the corners: TL(0) to TR(1), TR(1) to BR(3), BR(3) to BL(2), BL(2) to TL(0)
            edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
            for p1_idx, p2_idx in edges:
                lp = display_meta_lines.line_params[line_idx]
                lp.x1 = int(src[p1_idx][0])
                lp.y1 = int(src[p1_idx][1])
                lp.x2 = int(src[p2_idx][0])
                lp.y2 = int(src[p2_idx][1])
                lp.line_width = 3
                lp.line_color.set(*color)
                line_idx += 1
                
        pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta_lines)

        if frame_counter % 60 == 0:
            print(f"Stats Update: Processed {frame_counter} frames. Handled {total_detections} ball detections.")

        try: l_frame = l_frame.next
        except StopIteration: break
            
    return Gst.PadProbeReturn.OK

def make_source_pipeline(index, filepath, pipeline, streammux):
    """
    Creates a source pipeline for a single video file and links it to streammux.
    """
    source = Gst.ElementFactory.make("filesrc", f"source-{index}")
    source.set_property('location', filepath)
    demux = Gst.ElementFactory.make("qtdemux", f"demux-{index}")
    parser = Gst.ElementFactory.make("h264parse", f"parse-{index}")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", f"decode-{index}")
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", f"nvvidconv-{index}")
    queue = Gst.ElementFactory.make("queue", f"queue-{index}")
    
    pipeline.add(source)
    pipeline.add(demux)
    pipeline.add(parser)
    pipeline.add(decoder)
    pipeline.add(nvvidconv)
    pipeline.add(queue)

    source.link(demux)
    parser.link(decoder)
    decoder.link(nvvidconv)
    nvvidconv.link(queue)

    # Link queue to streammux
    sinkpad = streammux.get_request_pad(f"sink_{index}")
    srcpad = queue.get_static_pad("src")
    srcpad.link(sinkpad)

    # Connect demux to parser dynamically
    def on_pad_added(demuxer, pad, target_parser):
        if "video" in pad.get_name():
            pad.link(target_parser.get_static_pad("sink"))
            
    demux.connect("pad-added", on_pad_added, parser)

# --- GRACEFUL EXIT HANDLER ---
def bus_call(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.EOS:
        sys.stdout.write("End of stream. Finishing file...\n")
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        sys.stderr.write("Error: %s: %s\n" % (err, debug))
        loop.quit()
    return True

# --- PIPELINE MAIN ---
def main():
    global pipeline
    parser_args = argparse.ArgumentParser(description='Pickleball Dual Camera Tracking')
    parser_args.add_argument('--headless', action='store_true', help='Run without a display sink (for SSH environments)')
    parser_args.add_argument('--left', default=LEFT_VIDEO_PATH, help='Path to left video')
    parser_args.add_argument('--right', default=RIGHT_VIDEO_PATH, help='Path to right video')
    parser_args.add_argument('--out', default='', help='Path to output AVI file (e.g. output.avi) to record video')
    args = parser_args.parse_args()

    Gst.init(None)
    pipeline = Gst.Pipeline()

    streammux = Gst.ElementFactory.make("nvstreammux", "muxer")
    streammux.set_property('width', CAM_CROP_WIDTH)
    streammux.set_property('height', CAM_CROP_HEIGHT)
    streammux.set_property('batch-size', 2)
    pipeline.add(streammux)

    # Build individual source pipelines for left and right
    make_source_pipeline(0, args.left, pipeline, streammux)  # pad_index 0 = left
    make_source_pipeline(1, args.right, pipeline, streammux) # pad_index 1 = right

    pgie = Gst.ElementFactory.make("nvinfer", "pgie")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 1)
    tiler.set_property("columns", 2)
    tiler.set_property("width", TILED_WIDTH)
    tiler.set_property("height", TILED_HEIGHT)
    
    nvosd = Gst.ElementFactory.make("nvdsosd", "osd")
    nvvidconv_out = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv_out")
    
    if args.out:
        print(f"Running in RECORD mode - saving to {args.out}")
        
        encoder = Gst.ElementFactory.make("nvjpegenc", "jpeg-encoder")
        parser = Gst.ElementFactory.make("jpegparse", "jpeg-parser")
        container = Gst.ElementFactory.make("qtmux", "muxer_out")
        sink = Gst.ElementFactory.make("filesink", "sink")
        sink.set_property("location", args.out)
        
        if not encoder or not parser or not container or not sink:
            sys.stderr.write("Failed to create recording elements. Make sure plugins are installed.\n")
            sys.exit(1)
            
        for el in [pgie, tiler, nvosd, nvvidconv_out, encoder, parser, container, sink]:
            pipeline.add(el)
            
        streammux.link(pgie)
        pgie.link(tiler)
        tiler.link(nvosd)
        nvosd.link(nvvidconv_out)
        nvvidconv_out.link(encoder)
        encoder.link(parser)
        parser.link(container)
        container.link(sink)
    else:
        if args.headless:
            print("Running in HEADLESS mode (fakesink)")
            sink = Gst.ElementFactory.make("fakesink", "sink")
        else:
            print("Running in DISPLAY mode (nveglglessink)")
            sink = Gst.ElementFactory.make("nveglglessink", "sink")
            
        sink.set_property('sync', 0)

        for el in [pgie, tiler, nvosd, nvvidconv_out, sink]:
            pipeline.add(el)

        streammux.link(pgie)
        pgie.link(tiler)
        tiler.link(nvosd)
        nvosd.link(nvvidconv_out)
        nvvidconv_out.link(sink)
    
    nvosd.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    def sigint_handler(sig, frame):
        print("\nCtrl+C pressed. Sending EOS to save video...")
        pipeline.send_event(Gst.Event.new_eos())

    signal.signal(signal.SIGINT, sigint_handler)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    pipeline.set_state(Gst.State.PLAYING)
    print("LOGIC ENGINE ACTIVE: Monitoring Pickleball Boundaries (Dual Video, 20x44ft)...")
    try:
        loop.run()
    except Exception as e:
        print(e)
        pass
    pipeline.set_state(Gst.State.NULL)
    
    print(f"--- SUMMARY ---")
    print(f"Total Frames Processed: {frame_counter}")
    print(f"Total Ball Detections: {total_detections}")
    if frame_counter > 0:
        print(f"Dual-Cam Detection Rate: {(total_detections/frame_counter)*100:.1f}%")

if __name__ == '__main__':
    main()
