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

# --- USER CONFIGURATION ---
# UPDATE THIS PATH to your new video file
VIDEO_PATH = "/home/chetan/Desktop/court/dual-cam.mp4" 
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"

# --- CONSTANTS ---
FRAME_WIDTH = 2560
FRAME_HEIGHT = 800
MID_POINT = 1280  # The dividing line between cameras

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

        display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        display_meta.num_labels = 0
        display_meta.num_lines = 0
        
        # 1. VISUALIZE THE SPLIT (Draw Green Line at 1280)
        line_params = display_meta.line_params[0]
        line_params.x1 = MID_POINT
        line_params.y1 = 0
        line_params.x2 = MID_POINT
        line_params.y2 = FRAME_HEIGHT
        line_params.line_width = 4
        line_params.line_color.set(0.0, 1.0, 0.0, 1.0) # Green
        display_meta.num_lines += 1

        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            # LOGIC: Which court is it on?
            # We use the center of the bounding box
            c_x = int(obj_meta.rect_params.left + (obj_meta.rect_params.width / 2))
            c_y = int(obj_meta.rect_params.top + (obj_meta.rect_params.height / 2))
            
            location_label = ""
            
            if c_x < MID_POINT:
                location_label = "LEFT"
                # Make Left detections Blue
                obj_meta.rect_params.border_color.set(0.0, 0.0, 1.0, 1.0)
            else:
                location_label = "RIGHT"
                # Make Right detections Red
                obj_meta.rect_params.border_color.set(1.0, 0.0, 0.0, 1.0)

            # Print to console to verify data flow
            if obj_meta.class_id == 32: # Ball
                print(f"BALL detected on {location_label} Court at {c_x}, {c_y}")
                obj_meta.rect_params.border_width = 0 # Hide box for ball
                # We could add circles here later, keeping it simple for now

            # Update text to show location
            current_label = obj_meta.text_params.display_text
            obj_meta.text_params.display_text = f"{location_label} | {current_label}"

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
    
    # Muxer - SET TO WIDE RESOLUTION
    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    streammux.set_property('width', FRAME_WIDTH)
    streammux.set_property('height', FRAME_HEIGHT)
    streammux.set_property('batch-size', 1)
    
    # AI
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
    # Visualization
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "convertor")
    nvosd = Gst.ElementFactory.make("nvdsosd", "onscreendisplay")
    
    # Renderer
    # We use nveglglessink. It might squash the 2560 width to your monitor.
    # That is fine for testing.
    sink = Gst.ElementFactory.make("nveglglessink", "nvvideo-renderer")
    sink.set_property('sync', 0) # Run as fast as possible

    if not all([source, demux, parser, decoder, streammux, pgie, nvvidconv, nvosd, sink]):
        sys.exit(" Error: Unable to create elements \n")
            
    pipeline.add(source)
    pipeline.add(demux)
    pipeline.add(parser)
    pipeline.add(decoder)
    pipeline.add(streammux)
    pipeline.add(pgie)
    pipeline.add(nvvidconv)
    pipeline.add(nvosd)
    pipeline.add(sink)

    source.link(demux)
    parser.link(decoder)
    
    sinkpad = streammux.get_request_pad("sink_0")
    srcpad = decoder.get_static_pad("src")
    srcpad.link(sinkpad)
    
    streammux.link(pgie)
    pgie.link(nvvidconv)
    nvvidconv.link(nvosd)
    nvosd.link(sink)
    
    demux.connect("pad-added", lambda demux, pad, parser: pad.link(parser.get_static_pad("sink")) if pad.get_name().startswith("video") else None, parser)

    osd_sink_pad = nvosd.get_static_pad("sink")
    osd_sink_pad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    print(f"Starting DUAL CAM Pipeline on {VIDEO_PATH}...")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()