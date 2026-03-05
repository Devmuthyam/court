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

# --- CONFIGURATION ---
VIDEO_PATH = "/home/chetan/Desktop/court/sample1.mp4"
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"
CONFIDENCE_THRESHOLD = 0.25 

# --- DIMENSIONS ---
CAM_CROP_WIDTH = 1280 
CAM_CROP_HEIGHT = 800
TILED_WIDTH = 2560
TILED_HEIGHT = 800

# --- INITIALIZE THE LOGIC ENGINE ---
mapper = HomographyMapper()

# Manual Calibration Data from your clicks
# Point Order: Top-Left, Top-Right, Bottom-Left, Bottom-Right
calib_data = {
    "left_camera": {
        "src": [[407, 54], [771, 293], [631, 663], [1154, 789]],
        "dst": [[0, 44], [20, 44], [0, 0], [20, 0]]
    },
    "right_camera": {
        "src": [[1525, 491], [2085, 359], [1929, 722], [2489, 402]],
        "dst": [[0, 44], [20, 44], [0, 0], [20, 0]]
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

# --- KALMAN FILTER ---
class BallTracker:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.1
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.01
        self.last_seen = 0
        self.found = False

    def predict(self):
        pred = self.kf.predict()
        return float(pred[0]), float(pred[1])

    def update(self, x, y):
        self.kf.correct(np.array([[np.float32(x)], [np.float32(y)]]))
        self.found = True
        self.last_seen = 0

    def miss(self):
        self.last_seen += 1
        if self.last_seen > 10: self.found = False

tracker = BallTracker()

def osd_sink_pad_buffer_probe(pad, info, u_data):
    gst_buffer = info.get_buffer()
    if not gst_buffer: return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration: break

        detected_coords = None
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration: break
            
            if obj_meta.class_id == 32 and obj_meta.confidence > CONFIDENCE_THRESHOLD:
                c_x = obj_meta.rect_params.left + (obj_meta.rect_params.width / 2)
                c_y = obj_meta.rect_params.top + (obj_meta.rect_params.height / 2)
                detected_coords = (c_x, c_y)
                
                # --- LOGIC ENGINE: LINE CALLING ---
                # Translate pixels to feet based on camera ID
                feet_x, feet_y = mapper.pixel_to_court(frame_meta.pad_index, (c_x, c_y))
                
                # Check boundaries
                is_in = (0 <= feet_x <= COURT_WIDTH_FT and 0 <= feet_y <= COURT_LENGTH_FT)
                status_text = "IN" if is_in else "OUT"
                
                # Print to terminal for real-time monitoring
                print(f"Cam {frame_meta.pad_index} | Pos: ({feet_x:.1f}ft, {feet_y:.1f}ft) | {status_text}")
                
            # Hide raw Yolo visuals
            obj_meta.rect_params.border_width = 0
            obj_meta.text_params.display_text = ""

            try: l_obj = l_obj.next
            except StopIteration: break
        
        if detected_coords: tracker.update(detected_coords[0], detected_coords[1])
        else: tracker.miss()

        smooth_x, smooth_y = tracker.predict()

        if tracker.found:
            display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
            display_meta.num_rects = 1
            rect = display_meta.rect_params[0]
            rect.left, rect.top = smooth_x - 12, smooth_y - 12
            rect.width, rect.height = 24, 24
            rect.border_width = 3
            rect.border_color.set(0.0, 0.5, 1.0, 1.0) 
            pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

        try: l_frame = l_frame.next
        except StopIteration: break
            
    return Gst.PadProbeReturn.OK

# --- PIPELINE MAIN ---
def main():
    parser_args = argparse.ArgumentParser(description='Pickleball Camera Tracking')
    parser_args.add_argument('--headless', action='store_true', help='Run without a display sink')
    parser_args.add_argument('--video', default=VIDEO_PATH, help='Path to video')
    args = parser_args.parse_args()

    Gst.init(None)
    pipeline = Gst.Pipeline()

    source = Gst.ElementFactory.make("filesrc", "file-source")
    source.set_property('location', args.video)
    demux = Gst.ElementFactory.make("qtdemux", "qt-demux")
    parser = Gst.ElementFactory.make("h264parse", "h264-parser")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", "nvv4l2-decoder")
    tee = Gst.ElementFactory.make("tee", "splitter")
    
    queue1, queue2 = Gst.ElementFactory.make("queue", "q1"), Gst.ElementFactory.make("queue", "q2")
    crop1, crop2 = Gst.ElementFactory.make("nvvideoconvert", "c1"), Gst.ElementFactory.make("nvvideoconvert", "c2")
    crop1.set_property("src-crop", f"0:0:{CAM_CROP_WIDTH}:{CAM_CROP_HEIGHT}") 
    crop2.set_property("src-crop", f"{CAM_CROP_WIDTH}:0:{CAM_CROP_WIDTH}:{CAM_CROP_HEIGHT}")

    streammux = Gst.ElementFactory.make("nvstreammux", "muxer")
    streammux.set_property('width', CAM_CROP_WIDTH)
    streammux.set_property('height', CAM_CROP_HEIGHT)
    streammux.set_property('batch-size', 2) 
    
    pgie = Gst.ElementFactory.make("nvinfer", "pgie")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 1)
    tiler.set_property("columns", 2)
    tiler.set_property("width", TILED_WIDTH)
    tiler.set_property("height", TILED_HEIGHT)
    
    nvosd = Gst.ElementFactory.make("nvdsosd", "osd")
    if args.headless:
        print("Running in HEADLESS mode (fakesink)")
        sink = Gst.ElementFactory.make("fakesink", "sink")
    else:
        print("Running in DISPLAY mode (nveglglessink)")
        sink = Gst.ElementFactory.make("nveglglessink", "sink")
    sink.set_property('sync', 0)

    # Add and Link Elements
    elements = [source, demux, parser, decoder, tee, queue1, crop1, queue2, crop2, streammux, pgie, tiler, nvosd, sink]
    for el in elements: pipeline.add(el)

    source.link(demux)
    parser.link(decoder)
    decoder.link(tee)
    demux.connect("pad-added", lambda d,p,r: p.link(r.get_static_pad("sink")) if "video" in p.get_name() else None, parser)

    tee.get_request_pad("src_%u").link(queue1.get_static_pad("sink"))
    queue1.link(crop1)
    crop1.get_static_pad("src").link(streammux.get_request_pad("sink_0"))
    
    tee.get_request_pad("src_%u").link(queue2.get_static_pad("sink"))
    queue2.link(crop2)
    crop2.get_static_pad("src").link(streammux.get_request_pad("sink_1"))
    
    streammux.link(pgie); pgie.link(tiler); tiler.link(nvosd); nvosd.link(sink)
    
    nvosd.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    pipeline.set_state(Gst.State.PLAYING)
    print("LOGIC ENGINE ACTIVE: Monitoring Pickleball Boundaries (20x44ft)...")
    try: loop.run()
    except: pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()