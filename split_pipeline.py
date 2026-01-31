import sys
import time
import numpy as np
import gi
import os

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds

# --- CONFIGURATION ---
# UPDATE THIS TO YOUR FILE PATH
VIDEO_PATH = "/home/chetan/Desktop/court/dual-cam.mp4"
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"

# Original Video Dims
ORIG_W = 2560
ORIG_H = 800
# Split Dims
SPLIT_W = 1280
SPLIT_H = 800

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

        # Check which "Source" this is (0 = Left, 1 = Right)
        source_id = frame_meta.source_id
        
        display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        display_meta.num_labels = 0

        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            # --- BALL ENHANCEMENT ---
            if obj_meta.class_id == 32: # Ball
                # Make ball detections super visible
                obj_meta.rect_params.border_width = 0 # Hide Box
                obj_meta.rect_params.has_bg_color = 1
                
                # Color code by side
                if source_id == 0:
                    # Left Side = Blue Dot
                    obj_meta.rect_params.bg_color.set(0.0, 0.0, 1.0, 1.0) 
                    print(f"LEFT BALL: {obj_meta.rect_params.left}, {obj_meta.rect_params.top}")
                else:
                    # Right Side = Red Dot
                    obj_meta.rect_params.bg_color.set(1.0, 0.0, 0.0, 1.0)
                    print(f"RIGHT BALL: {obj_meta.rect_params.left}, {obj_meta.rect_params.top}")
                    
                obj_meta.text_params.display_text = "" # Remove text clutter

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

    # Elements
    source = Gst.ElementFactory.make("filesrc", "file-source")
    source.set_property('location', VIDEO_PATH)
    demux = Gst.ElementFactory.make("qtdemux", "qt-demux")
    parser = Gst.ElementFactory.make("h264parse", "h264-parser")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", "nvv4l2-decoder")
    
    # The Splitter logic
    tee = Gst.ElementFactory.make("tee", "splitter")
    
    # Branch 1 (Left) - REPLACED WITH NVVIDEOCONVERT
    queue1 = Gst.ElementFactory.make("queue", "queue1")
    crop1 = Gst.ElementFactory.make("nvvideoconvert", "crop-left")
    # Syntax: left:top:width:height
    crop1.set_property("src-crop", "0:0:1280:800") 
    
    # Branch 2 (Right) - REPLACED WITH NVVIDEOCONVERT
    queue2 = Gst.ElementFactory.make("queue", "queue2")
    crop2 = Gst.ElementFactory.make("nvvideoconvert", "crop-right")
    # Start at x=1280
    crop2.set_property("src-crop", "1280:0:1280:800")

    # Muxer (Batch Size = 2)
    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    streammux.set_property('width', SPLIT_W)
    streammux.set_property('height', SPLIT_H)
    streammux.set_property('batch-size', 2) 
    streammux.set_property('batched-push-timeout', 40000)
    
    # AI
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
    # Tiler (Stitches them back together for display)
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 1)
    tiler.set_property("columns", 2)
    tiler.set_property("width", 2560)
    tiler.set_property("height", 800)
    
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "convertor")
    nvosd = Gst.ElementFactory.make("nvdsosd", "onscreendisplay")
    sink = Gst.ElementFactory.make("nveglglessink", "nvvideo-renderer")
    sink.set_property('sync', 0)

    if not all([source, demux, parser, decoder, tee, queue1, crop1, queue2, crop2, streammux, pgie, tiler, nvvidconv, nvosd, sink]):
        sys.exit("Critical Error: Elements missing")

    # Add to pipeline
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

    # Linking
    # Source -> Decoder -> Tee
    source.link(demux)
    parser.link(decoder)
    decoder.link(tee)
    
    # Dynamic Demux Link
    demux.connect("pad-added", lambda demux, pad, parser: pad.link(parser.get_static_pad("sink")) if pad.get_name().startswith("video") else None, parser)

    # Tee -> Branch 1 (Left) -> Muxer Pad 0
    tee_pad1 = tee.get_request_pad("src_%u")
    tee_pad1.link(queue1.get_static_pad("sink"))
    queue1.link(crop1)
    
    sink_pad0 = streammux.get_request_pad("sink_0")
    crop1.get_static_pad("src").link(sink_pad0)
    
    # Tee -> Branch 2 (Right) -> Muxer Pad 1
    tee_pad2 = tee.get_request_pad("src_%u")
    tee_pad2.link(queue2.get_static_pad("sink"))
    queue2.link(crop2)
    
    sink_pad1 = streammux.get_request_pad("sink_1")
    crop2.get_static_pad("src").link(sink_pad1)
    
    # Standard Chain
    streammux.link(pgie)
    pgie.link(tiler)
    tiler.link(nvvidconv)
    nvvidconv.link(nvosd)
    nvosd.link(sink)
    
    # Probe for Visuals
    osd_sink_pad = nvosd.get_static_pad("sink")
    osd_sink_pad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    # --- RUN ---
    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)
    
    print("Starting GPU Multi-Camera Pipeline...")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()