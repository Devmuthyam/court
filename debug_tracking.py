import sys
import time
import numpy as np
import gi
import os
import cv2
import threading

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds

# --- CONFIGURATION ---
VIDEO_PATH = "/home/chetan/Desktop/court/dual-cam.mp4"
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"
CONFIDENCE_THRESHOLD = 0.5  # <--- NEW: Ignore weak detections (Ghosts)

# --- DIMENSIONS ---
CAM_CROP_WIDTH = 960 
CAM_CROP_HEIGHT = 800
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 800
TILED_WIDTH = 2560
TILED_HEIGHT = 800

# --- KALMAN FILTER ---
class BallTracker:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        # Fast Tuning
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.1
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.01
        self.last_seen = 0
        self.found = False
        self.predicted_x = 0
        self.predicted_y = 0

    def predict(self):
        pred = self.kf.predict()
        self.predicted_x = float(pred[0])
        self.predicted_y = float(pred[1])
        return self.predicted_x, self.predicted_y

    def update(self, x, y):
        self.kf.correct(np.array([[np.float32(x)], [np.float32(y)]]))
        self.found = True
        self.last_seen = 0

    def miss(self):
        self.last_seen += 1
        if self.last_seen > 10:
            self.found = False

tracker = BallTracker()

def bus_call(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.EOS:
        sys.stdout.write("End of stream\n")
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        sys.stderr.write("Error: %s: %s\n" % (err, debug))
        loop.quit()
    return True

def osd_sink_pad_buffer_probe(pad, info, u_data):
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break

        detected_coords = None
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            # --- FILTERING LOGIC ---
            if obj_meta.class_id == 32: # Ball
                if obj_meta.confidence > CONFIDENCE_THRESHOLD:
                    # Valid Ball
                    c_x = obj_meta.rect_params.left + (obj_meta.rect_params.width / 2)
                    c_y = obj_meta.rect_params.top + (obj_meta.rect_params.height / 2)
                    detected_coords = (c_x, c_y)
                    
                    # Draw RED Box with Confidence Score
                    obj_meta.rect_params.border_width = 2
                    obj_meta.rect_params.border_color.set(1.0, 0.0, 0.0, 1.0)
                    obj_meta.rect_params.has_bg_color = 0
                    
                    # Show Score (e.g. "0.85")
                    obj_meta.text_params.display_text = f"{obj_meta.confidence:.2f}"
                    obj_meta.text_params.font_params.font_size = 10
                    obj_meta.text_params.set_bg_clr = 1
                    obj_meta.text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.5)
                else:
                    # Ghost Ball (Low Confidence) -> HIDE IT
                    obj_meta.rect_params.border_width = 0
                    obj_meta.text_params.display_text = ""
            else:
                # Not a ball -> HIDE IT
                obj_meta.rect_params.border_width = 0
                obj_meta.text_params.display_text = ""

            try:
                l_obj = l_obj.next
            except StopIteration:
                break
        
        # Only update brain if we found a VALID ball (High Confidence)
        if detected_coords:
            tracker.update(detected_coords[0], detected_coords[1])
        else:
            tracker.miss()

        smooth_x, smooth_y = tracker.predict()

        if tracker.found:
            display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
            display_meta.num_rects = 1
            rect = display_meta.rect_params[0]
            
            rect.left = smooth_x - 13
            rect.top = smooth_y - 13
            rect.width = 26
            rect.height = 26
            rect.border_width = 2
            rect.border_color.set(0.0, 0.0, 1.0, 1.0) 
            rect.has_bg_color = 0
            
            pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

        try:
            l_frame = l_frame.next
        except StopIteration:
            break
            
    return Gst.PadProbeReturn.OK

# --- TERMINAL LISTENER ---
def keyboard_listener(pipeline):
    current_state = Gst.State.PLAYING
    print("\n" + "="*40)
    print("  FOCUS TERMINAL -> PRESS [ENTER] TO PAUSE")
    print("="*40 + "\n")
    while True:
        try:
            sys.stdin.read(1) 
            if current_state == Gst.State.PLAYING:
                pipeline.set_state(Gst.State.PAUSED)
                current_state = Gst.State.PAUSED
            else:
                pipeline.set_state(Gst.State.PLAYING)
                current_state = Gst.State.PLAYING
        except:
            break

def main():
    Gst.init(None)
    pipeline = Gst.Pipeline()

    source = Gst.ElementFactory.make("filesrc", "file-source")
    source.set_property('location', VIDEO_PATH)
    demux = Gst.ElementFactory.make("qtdemux", "qt-demux")
    parser = Gst.ElementFactory.make("h264parse", "h264-parser")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", "nvv4l2-decoder")
    tee = Gst.ElementFactory.make("tee", "splitter")
    
    queue1 = Gst.ElementFactory.make("queue", "queue1")
    crop1 = Gst.ElementFactory.make("nvvideoconvert", "crop-left")
    crop1.set_property("src-crop", f"0:0:{CAM_CROP_WIDTH}:{CAM_CROP_HEIGHT}") 
    
    queue2 = Gst.ElementFactory.make("queue", "queue2")
    crop2 = Gst.ElementFactory.make("nvvideoconvert", "crop-right")
    crop2.set_property("src-crop", f"{CAM_CROP_WIDTH}:0:{CAM_CROP_WIDTH}:{CAM_CROP_HEIGHT}")

    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    streammux.set_property('width', DISPLAY_WIDTH)
    streammux.set_property('height', DISPLAY_HEIGHT)
    streammux.set_property('batch-size', 2) 
    
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 1)
    tiler.set_property("columns", 2)
    tiler.set_property("width", TILED_WIDTH)
    tiler.set_property("height", TILED_HEIGHT)
    
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "convertor")
    nvosd = Gst.ElementFactory.make("nvdsosd", "onscreendisplay")
    sink = Gst.ElementFactory.make("nveglglessink", "nvvideo-renderer")
    sink.set_property('sync', 0)
    
    if not all([source, demux, parser, decoder, tee, queue1, crop1, queue2, crop2, streammux, pgie, tiler, nvvidconv, nvosd, sink]):
        sys.exit("Error: Elements missing")

    pipeline.add(source)
    pipeline.add(demux)
    pipeline.add(parser)
    pipeline.add(decoder)
    pipeline.add(tee)
    pipeline.add(queue1)
    pipeline.add(crop1)
    pipeline.add(queue2)
    pipeline.add(crop2)
    pipeline.add(streammux)
    pipeline.add(pgie)
    pipeline.add(tiler)
    pipeline.add(nvvidconv)
    pipeline.add(nvosd)
    pipeline.add(sink)

    source.link(demux)
    parser.link(decoder)
    decoder.link(tee)
    demux.connect("pad-added", lambda d, p, r: p.link(r.get_static_pad("sink")) if p.get_name().startswith("video") else None, parser)

    tee.get_request_pad("src_%u").link(queue1.get_static_pad("sink"))
    queue1.link(crop1)
    crop1.get_static_pad("src").link(streammux.get_request_pad("sink_0"))
    
    tee.get_request_pad("src_%u").link(queue2.get_static_pad("sink"))
    queue2.link(crop2)
    crop2.get_static_pad("src").link(streammux.get_request_pad("sink_1"))
    
    streammux.link(pgie)
    pgie.link(tiler)
    tiler.link(nvvidconv)
    nvvidconv.link(nvosd)
    nvosd.link(sink)
    
    osd_sink_pad = nvosd.get_static_pad("sink")
    osd_sink_pad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)
    
    input_thread = threading.Thread(target=keyboard_listener, args=(pipeline,))
    input_thread.daemon = True
    input_thread.start()
    
    print("Starting... Watch for 'Ghosts' disappearing.")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()