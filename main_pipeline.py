import sys
import time
import numpy as np
import ctypes
import gi
import os
import cv2

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds

# --- CONFIGURATION ---
VIDEO_PATH = os.path.abspath("input_rally.mp4")
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"

# --- AUTO-DETECT RESOLUTION ---
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    sys.exit(f"CRITICAL ERROR: Could not open {VIDEO_PATH}")
ORIG_WIDTH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
ORIG_HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

# ROTATION CONFIG
# We rotate for AI, but we need to know HOW to un-rotate for drawing
if ORIG_HEIGHT > ORIG_WIDTH:
    # Vertical Video
    MUXER_WIDTH = ORIG_HEIGHT  # 3840
    MUXER_HEIGHT = ORIG_WIDTH  # 2160
    ROTATE_METHOD = 1 # 90 CCW for AI
    IS_VERTICAL = True
else:
    # Standard Video
    MUXER_WIDTH = ORIG_WIDTH
    MUXER_HEIGHT = ORIG_HEIGHT
    ROTATE_METHOD = 0
    IS_VERTICAL = False

# --- ROI (Vertical Coords) ---
ROI_LEFT = 533
ROI_TOP = 501
ROI_WIDTH = 1328
ROI_HEIGHT = 2960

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

def cb_demuxer_newpad(demux, pad, h264parse):
    if pad.get_name().startswith("video"):
        sinkpad = h264parse.get_static_pad("sink")
        if not sinkpad.is_linked():
            pad.link(sinkpad)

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

        display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        display_meta.num_circles = 0 
        display_meta.num_rects = 0

        # DRAW ROI (Yellow Box) - We draw this in the AI's coordinate system
        # Because the OSD is happening AFTER rotation (on the landscape frame)
        # We need to draw "Sideways" so it looks right on the sideways video
        
        # NOTE: If the video is landscape on screen, we draw landscape boxes.
        
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            # Draw Logic
            # Class 0 = Person (COCO standard)
            # Class 32 = Sports Ball (COCO standard)
            
            if obj_meta.class_id == 0:
                # PERSON: Draw Blue Box (Use the rect_params that already exist)
                obj_meta.rect_params.border_color.set(0.0, 0.0, 1.0, 1.0) # Blue
                obj_meta.rect_params.border_width = 4
                obj_meta.text_params.display_text = "Player"
                
            elif obj_meta.class_id == 32:
                # BALL: Draw Red Circle
                # We hide the default box and draw a circle instead
                obj_meta.rect_params.border_width = 0 # Hide box
                obj_meta.text_params.display_text = "" # Hide text
                
                # Center of the box
                c_x = int(obj_meta.rect_params.left + (obj_meta.rect_params.width / 2))
                c_y = int(obj_meta.rect_params.top + (obj_meta.rect_params.height / 2))
                
                # Check Bounds (Logic is tricky on rotated frame, let's skip strict ROI for a moment to just SEE detection)
                
                circle_params = display_meta.circle_params[display_meta.num_circles]
                circle_params.xc = c_x
                circle_params.yc = c_y
                circle_params.radius = 15
                circle_params.circle_color.set(1.0, 0.0, 0.0, 1.0) # Red
                circle_params.has_bg_color = 0
                display_meta.num_circles += 1
                
                print(f"BALL FOUND at {c_x},{c_y}")

            try:
                l_obj = l_obj.next
            except StopIteration:
                break
        
        pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
            
    return Gst.PadProbeReturn.OK

def main():
    Gst.init(None)
    pipeline = Gst.Pipeline()

    source = Gst.ElementFactory.make("filesrc", "file-source")
    source.set_property('location', VIDEO_PATH)
    demux = Gst.ElementFactory.make("qtdemux", "qt-demux")
    parser = Gst.ElementFactory.make("h264parse", "h264-parser")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", "nvv4l2-decoder")
    
    # 1. Rotator (Rotates 90 CCW so 4K Vertical becomes 4K Landscape for AI)
    rotator = Gst.ElementFactory.make("nvvideoconvert", "rotator")
    rotator.set_property("flip-method", ROTATE_METHOD)

    # 2. Muxer (Must match the Rotated dimensions)
    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    streammux.set_property('width', MUXER_WIDTH)
    streammux.set_property('height', MUXER_HEIGHT)
    streammux.set_property('batch-size', 1)
    
    # 3. AI (YOLO)
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
    # 4. OSD (Draws on the Rotated Frame)
    nvvidconv1 = Gst.ElementFactory.make("nvvideoconvert", "conv1")
    nvosd = Gst.ElementFactory.make("nvdsosd", "onscreendisplay")
    
    # 5. Display Resizer (Fits to screen)
    nvvidconv2 = Gst.ElementFactory.make("nvvideoconvert", "conv2")
    caps_filter = Gst.ElementFactory.make("capsfilter", "capsfilter")
    # We display it SIDEWAYS (Landscape) because it's easier than rotating back and causing lag
    caps = Gst.Caps.from_string("video/x-raw(memory:NVMM), width=1280, height=720") 
    caps_filter.set_property("caps", caps)
    
    sink = Gst.ElementFactory.make("nveglglessink", "nvvideo-renderer")
    sink.set_property('sync', 1)

    if not all([source, demux, parser, decoder, rotator, streammux, pgie, nvvidconv1, nvosd, nvvidconv2, caps_filter, sink]):
        sys.exit(1)
            
    pipeline.add(source)
    pipeline.add(demux)
    pipeline.add(parser)
    pipeline.add(decoder)
    pipeline.add(rotator)
    pipeline.add(streammux)
    pipeline.add(pgie)
    pipeline.add(nvvidconv1)
    pipeline.add(nvosd)
    pipeline.add(nvvidconv2)
    pipeline.add(caps_filter)
    pipeline.add(sink)

    source.link(demux)
    parser.link(decoder)
    decoder.get_static_pad("src").link(rotator.get_static_pad("sink"))
    rotator.get_static_pad("src").link(streammux.get_request_pad("sink_0"))
    streammux.link(pgie)
    pgie.link(nvvidconv1)
    nvvidconv1.link(nvosd)
    nvosd.link(nvvidconv2)
    nvvidconv2.link(caps_filter)
    caps_filter.link(sink)
    
    demux.connect("pad-added", cb_demuxer_newpad, parser)

    osd_sink_pad = nvosd.get_static_pad("sink")
    osd_sink_pad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    print(f"Starting Visual Debug Pipeline...")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()