import sys
import time
import numpy as np
import gi
import os
import cv2

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds

# --- CONFIGURATION ---
VIDEO_PATH = "/home/chetan/Desktop/court/dual-cam.mp4"
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"

# --- COURT CALIBRATION (THE MAGIC NUMBERS) ---
# Real World Coordinates (Meters)
# Format: [Distance_From_Net, Distance_From_Center_Line]
REAL_WORLD_PTS = np.float32([
    [2.13, 0.00],  # Kitchen Center
    [6.70, 0.00],  # Baseline Center
    [2.13, 3.05],  # Kitchen Sideline (Near)
    [6.70, 3.05]   # Baseline Sideline (Near)
])

# Left Camera Pixels (From your clicks)
LEFT_PIXEL_PTS = np.float32([
    [1002, 324], # Kitchen Center
    [583, 369],  # Baseline Center
    [879, 476],  # Kitchen Sideline
    [385, 476]   # Baseline Sideline
])

# Right Camera Pixels (From your clicks)
# Note: We subtract 1280 from X because the AI sees a split 1280x800 image
RIGHT_PIXEL_PTS = np.float32([
    [1708 - 1280, 409], # Kitchen Center
    [2115 - 1280, 384], # Baseline Center
    [1827 - 1280, 551], # Kitchen Sideline
    [2345 - 1280, 478]  # Baseline Sideline
])

# Compute Homography Matrices
H_LEFT, _ = cv2.findHomography(LEFT_PIXEL_PTS, REAL_WORLD_PTS)
H_RIGHT, _ = cv2.findHomography(RIGHT_PIXEL_PTS, REAL_WORLD_PTS)

def get_real_world_coords(x, y, matrix):
    """ Transforms pixel (x,y) to meters using the matrix """
    # Matrix multiplication: [x, y, 1] * H
    vec = np.array([x, y, 1]).reshape(3, 1)
    dst = np.dot(matrix, vec)
    # Normalize (divide by Z)
    if dst[2] != 0:
        real_x = dst[0] / dst[2]
        real_y = dst[1] / dst[2]
        return float(real_x), float(real_y)
    return 0.0, 0.0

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

        source_id = frame_meta.source_id
        display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        display_meta.num_labels = 0

        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            if obj_meta.class_id == 32: # Ball
                # 1. Get Pixel Center
                c_x = obj_meta.rect_params.left + (obj_meta.rect_params.width / 2)
                c_y = obj_meta.rect_params.top + (obj_meta.rect_params.height / 2)
                
                # 2. Map to Meters
                real_dist = 0.0
                real_side = 0.0
                
                if source_id == 0: # Left Cam
                    real_dist, real_side = get_real_world_coords(c_x, c_y, H_LEFT)
                    # Visuals: Blue
                    obj_meta.rect_params.border_width = 0
                    obj_meta.rect_params.has_bg_color = 1
                    obj_meta.rect_params.bg_color.set(0.0, 0.0, 1.0, 1.0)
                    label = f"L: {real_dist:.1f}m"
                else: # Right Cam
                    real_dist, real_side = get_real_world_coords(c_x, c_y, H_RIGHT)
                    # Visuals: Red
                    obj_meta.rect_params.border_width = 0
                    obj_meta.rect_params.has_bg_color = 1
                    obj_meta.rect_params.bg_color.set(1.0, 0.0, 0.0, 1.0)
                    label = f"R: {real_dist:.1f}m"

                # 3. Display Data on Screen
                obj_meta.text_params.display_text = label
                obj_meta.text_params.font_params.font_size = 14
                obj_meta.text_params.set_bg_clr = 1
                obj_meta.text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.5)

                # 4. Console Log for Analysis
                print(f"BALL | Cam: {source_id} | Pix: {c_x:.0f},{c_y:.0f} | Real: {real_dist:.2f}m from Net")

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
    tee = Gst.ElementFactory.make("tee", "splitter")
    
    # Left Branch (GPU Crop)
    queue1 = Gst.ElementFactory.make("queue", "queue1")
    crop1 = Gst.ElementFactory.make("nvvideoconvert", "crop-left")
    crop1.set_property("src-crop", "0:0:1280:800") 
    
    # Right Branch (GPU Crop)
    queue2 = Gst.ElementFactory.make("queue", "queue2")
    crop2 = Gst.ElementFactory.make("nvvideoconvert", "crop-right")
    crop2.set_property("src-crop", "1280:0:1280:800")

    # Muxer
    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    streammux.set_property('width', 1280)
    streammux.set_property('height', 800)
    streammux.set_property('batch-size', 2) 
    streammux.set_property('batched-push-timeout', 40000)
    
    # Inference
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
    # Tiler & OSD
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
        sys.exit("Error: Elements missing")

    # Build Pipeline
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

    tee_pad1 = tee.get_request_pad("src_%u")
    tee_pad1.link(queue1.get_static_pad("sink"))
    queue1.link(crop1)
    crop1.get_static_pad("src").link(streammux.get_request_pad("sink_0"))
    
    tee_pad2 = tee.get_request_pad("src_%u")
    tee_pad2.link(queue2.get_static_pad("sink"))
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
    
    print("Starting TRACKING Pipeline...")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()