import sys
import time
import numpy as np
import gi
import os
import cv2
import pyds
import argparse
sys.path.append('../')

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

# --- IMPORT CUSTOM LOGIC FROM YOUR REPO ---
from court.homography import HomographyMapper
from court.geometry import court_bounds, COURT_WIDTH_FT, COURT_LENGTH_FT

# --- CONFIGURATION ---
VIDEO_PATH = "/home/chetan/Desktop/court/left_cam_split.mp4"
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"
CONFIDENCE_THRESHOLD = 0.25 

CAM_CROP_WIDTH = 960
CAM_CROP_HEIGHT = 800
TILED_WIDTH = 960
TILED_HEIGHT = 800

# --- INITIALIZE THE LOGIC ENGINE ---
mapper = HomographyMapper()
calib_data = {
    "left_camera": {
        "src": [[427, 208], [763, 65], [48, 666], [427, 798]],
        "dst": [[0, 0], [0, 22], [20, 0], [20, 22]]
    }
}

src = np.array(calib_data["left_camera"]["src"], dtype=np.float32)
dst = np.array(calib_data["left_camera"]["dst"], dtype=np.float32)
H, _ = cv2.findHomography(src, dst)
mapper.H_by_camera[0] = H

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
        detected_coords = None
        l_obj = frame_meta.obj_meta_list
        
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration: break
            
            if obj_meta.class_id == 0 and obj_meta.confidence > CONFIDENCE_THRESHOLD:
                c_x = obj_meta.rect_params.left + (obj_meta.rect_params.width / 2)
                c_y = obj_meta.rect_params.top + (obj_meta.rect_params.height / 2)
                detected_coords = (c_x, c_y)
                
                feet_x, feet_y = mapper.pixel_to_court(0, (c_x, c_y))
                is_in = (0 <= feet_x <= COURT_WIDTH_FT and 0 <= feet_y <= COURT_LENGTH_FT)
                status_text = "IN" if is_in else "OUT"
                
                total_detections += 1
                
                print(f"[Frame {frame_counter}] BALL DETECTED!")
                print(f"   -> Pixel Pos : ({c_x:.1f}, {c_y:.1f})")
                print(f"   -> Court Pos : ({feet_x:.1f}ft, {feet_y:.1f}ft) | {status_text}")
                print(f"   -> Confidence: {obj_meta.confidence:.2f}")
                print("-" * 50)
                
                obj_meta.rect_params.border_width = 3
                obj_meta.rect_params.border_color.set(0.0, 1.0, 0.0, 1.0)
                obj_meta.text_params.display_text = f"{status_text} ({feet_x:.1f},{feet_y:.1f}ft)"
                obj_meta.text_params.x_offset = int(obj_meta.rect_params.left)
                obj_meta.text_params.y_offset = max(0, int(obj_meta.rect_params.top) - 20)
                obj_meta.text_params.font_params.font_name = "Serif"
                obj_meta.text_params.font_params.font_size = 12
                obj_meta.text_params.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
                obj_meta.text_params.set_bg_clr = 1
                obj_meta.text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.6)
            else:
                obj_meta.rect_params.border_width = 0
                obj_meta.text_params.display_text = ""

            try: l_obj = l_obj.next
            except StopIteration: break
        
        if detected_coords:
            tracker.update(detected_coords[0], detected_coords[1])
        else:
            tracker.miss()

        smooth_x, smooth_y = tracker.predict()
        if tracker.found:
            display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
            display_meta.num_rects = 1
            rect = display_meta.rect_params[0]
            rect.left, rect.top = smooth_x - 14, smooth_y - 14
            rect.width, rect.height = 28, 28
            rect.border_width = 3
            rect.border_color.set(0.0, 0.5, 1.0, 1.0)
            pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

        # Draw boundaries
        display_meta_lines = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        display_meta_lines.num_lines = 4
        src = calib_data["left_camera"]["src"]
        edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
        for i, (p1_idx, p2_idx) in enumerate(edges):
            lp = display_meta_lines.line_params[i]
            lp.x1 = int(src[p1_idx][0])
            lp.y1 = int(src[p1_idx][1])
            lp.x2 = int(src[p2_idx][0])
            lp.y2 = int(src[p2_idx][1])
            lp.line_width = 3
            lp.line_color.set(0.0, 1.0, 0.0, 1.0)
        pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta_lines)

        if frame_counter % 30 == 0:
            print(f"Stats Update: Processed {frame_counter} frames. Handled {total_detections} ball detections.")

        try: l_frame = l_frame.next
        except StopIteration: break
            
    return Gst.PadProbeReturn.OK

def main():
    parser_args = argparse.ArgumentParser(description='Pickleball Left Camera Tracking')
    parser_args.add_argument('--headless', action='store_true', help='Run without a display sink (for SSH environments)')
    args = parser_args.parse_args()

    Gst.init(None)
    pipeline = Gst.Pipeline()

    source = Gst.ElementFactory.make("filesrc", "file-source")
    source.set_property('location', VIDEO_PATH)
    demux = Gst.ElementFactory.make("qtdemux", "qt-demux")
    parser = Gst.ElementFactory.make("h264parse", "h264-parser")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", "nvv4l2-decoder")
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv")
    streammux = Gst.ElementFactory.make("nvstreammux", "muxer")
    streammux.set_property('width', CAM_CROP_WIDTH)
    streammux.set_property('height', CAM_CROP_HEIGHT)
    streammux.set_property('batch-size', 1) 
    
    pgie = Gst.ElementFactory.make("nvinfer", "pgie")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 1)
    tiler.set_property("columns", 1)
    tiler.set_property("width", TILED_WIDTH)
    tiler.set_property("height", TILED_HEIGHT)
    
    nvosd = Gst.ElementFactory.make("nvdsosd", "osd")
    nvvidconv_out = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv_out")
    
    if args.headless:
        print("Running in HEADLESS mode (fakesink)")
        sink = Gst.ElementFactory.make("fakesink", "sink")
    else:
        print("Running in DISPLAY mode (nveglglessink)")
        sink = Gst.ElementFactory.make("nveglglessink", "sink")
        
    sink.set_property('sync', 0)

    queue = Gst.ElementFactory.make("queue", "queue-0")
    
    for el in [source, demux, parser, decoder, nvvidconv, queue, streammux, pgie, tiler, nvosd, nvvidconv_out, sink]:
        pipeline.add(el)

    source.link(demux)
    parser.link(decoder)
    decoder.link(nvvidconv)
    nvvidconv.link(queue)
    
    # Link queue to streammux
    sinkpad = streammux.get_request_pad("sink_0")
    srcpad = queue.get_static_pad("src")
    srcpad.link(sinkpad)
    
    def on_pad_added(demuxer, pad, target_parser):
        if "video" in pad.get_name():
            pad.link(target_parser.get_static_pad("sink"))
    demux.connect("pad-added", on_pad_added, parser)

    streammux.link(pgie)
    pgie.link(tiler)
    tiler.link(nvosd)
    nvosd.link(nvvidconv_out)
    nvvidconv_out.link(sink)
    
    nvosd.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    pipeline.set_state(Gst.State.PLAYING)
    print("LOGIC ENGINE ACTIVE: Left Camera Single View (with enhanced logging)")
    try: loop.run()
    except KeyboardInterrupt: pass
    pipeline.set_state(Gst.State.NULL)
    
    print(f"--- SUMMARY ---")
    print(f"Total Frames Processed: {frame_counter}")
    print(f"Total Ball Detections: {total_detections}")
    if frame_counter > 0:
        print(f"Detection Rate: {(total_detections/frame_counter)*100:.1f}%")

if __name__ == '__main__':
    main()
