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
# UPDATE THIS PATH if needed
VIDEO_PATH = "/home/chetan/Desktop/court/dual-cam.mp4"
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"

# --- GLOBAL COORDINATE SYSTEM (METERS) ---
# X = Distance from Net (Negative = Left Court, Positive = Right Court)
# Y = Distance from Center Line
# Pickleball Half Length = 6.7m. Width = 3.05m (half width).

# LEFT CAMERA MAPPING (Negative X)
LEFT_REAL_WORLD = np.float32([
    [-2.13, 0.00],  # Kitchen Center
    [-6.70, 0.00],  # Baseline Center
    [-2.13, 3.05],  # Kitchen Sideline
    [-6.70, 3.05]   # Baseline Sideline
])

LEFT_PIXELS = np.float32([
    [1002, 324], # Kitchen Center
    [583, 369],  # Baseline Center
    [879, 476],  # Kitchen Sideline
    [385, 476]   # Baseline Sideline
])

# RIGHT CAMERA MAPPING (Positive X)
RIGHT_REAL_WORLD = np.float32([
    [2.13, 0.00],  # Kitchen Center
    [6.70, 0.00],  # Baseline Center
    [2.13, 3.05],  # Kitchen Sideline
    [6.70, 3.05]   # Baseline Sideline
])

RIGHT_PIXELS = np.float32([
    [1708 - 1280, 409], # Kitchen Center
    [2115 - 1280, 384], # Baseline Center
    [1827 - 1280, 551], # Kitchen Sideline
    [2345 - 1280, 478]  # Baseline Sideline
])

# Generate Matrices
H_LEFT, _ = cv2.findHomography(LEFT_PIXELS, LEFT_REAL_WORLD)
H_RIGHT, _ = cv2.findHomography(RIGHT_PIXELS, RIGHT_REAL_WORLD)

# --- MINIMAP CONFIG ---
MAP_X = 1030   # Screen X position of map center
MAP_Y = 150    # Screen Y position of map center
MAP_SCALE = 20 # Pixels per meter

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

def get_real_world_coords(x, y, matrix):
    vec = np.array([x, y, 1]).reshape(3, 1)
    dst = np.dot(matrix, vec)
    if dst[2] != 0:
        return float(dst[0] / dst[2]), float(dst[1] / dst[2])
    return 0.0, 0.0

def draw_minimap_background(display_meta):
    # Helper to draw lines
    def add_line(x1, y1, x2, y2):
        l = display_meta.line_params[display_meta.num_lines]
        l.x1, l.y1, l.x2, l.y2 = int(x1), int(y1), int(x2), int(y2)
        l.line_width = 2
        l.line_color.set(1.0, 1.0, 1.0, 1.0) # White
        display_meta.num_lines += 1

    # Bounds in Meters
    left_base = -6.7 * MAP_SCALE
    right_base = 6.7 * MAP_SCALE
    top_side = -3.05 * MAP_SCALE
    bot_side = 3.05 * MAP_SCALE
    
    # 1. Outer Box
    add_line(MAP_X + left_base, MAP_Y + top_side, MAP_X + right_base, MAP_Y + top_side) # Top Edge
    add_line(MAP_X + left_base, MAP_Y + bot_side, MAP_X + right_base, MAP_Y + bot_side) # Bot Edge
    add_line(MAP_X + left_base, MAP_Y + top_side, MAP_X + left_base, MAP_Y + bot_side)  # Left Edge
    add_line(MAP_X + right_base, MAP_Y + top_side, MAP_X + right_base, MAP_Y + bot_side)# Right Edge
    
    # 2. Net (Center)
    add_line(MAP_X, MAP_Y + top_side, MAP_X, MAP_Y + bot_side)
    
    # 3. Kitchen Lines (+- 2.13m)
    k_left = -2.13 * MAP_SCALE
    k_right = 2.13 * MAP_SCALE
    add_line(MAP_X + k_left, MAP_Y + top_side, MAP_X + k_left, MAP_Y + bot_side)
    add_line(MAP_X + k_right, MAP_Y + top_side, MAP_X + k_right, MAP_Y + bot_side)

    # 4. Center Line
    add_line(MAP_X + left_base, MAP_Y, MAP_X + k_left, MAP_Y)
    add_line(MAP_X + k_right, MAP_Y, MAP_X + right_base, MAP_Y)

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
        display_meta.num_lines = 0
        display_meta.num_circles = 0
        display_meta.num_labels = 0
        
        # Draw the Static Minimap
        draw_minimap_background(display_meta)

        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            # --- FILTERING LOGIC ---
            if obj_meta.class_id != 32: 
                # If NOT a ball, hide it completely
                obj_meta.rect_params.border_width = 0
                obj_meta.text_params.display_text = ""
            else:
                # --- BALL LOGIC ---
                c_x = obj_meta.rect_params.left + (obj_meta.rect_params.width / 2)
                c_y = obj_meta.rect_params.top + (obj_meta.rect_params.height / 2)
                
                real_x, real_y = 0.0, 0.0
                
                # Determine Side based on Pixel Position
                if c_x < 1280:
                    # LEFT CAMERA
                    real_x, real_y = get_real_world_coords(c_x, c_y, H_LEFT)
                else:
                    # RIGHT CAMERA
                    real_x, real_y = get_real_world_coords(c_x - 1280, c_y, H_RIGHT)

                # Visuals: Small Dot on Video
                obj_meta.rect_params.border_width = 0
                obj_meta.rect_params.has_bg_color = 1
                if real_x < 0:
                    obj_meta.rect_params.bg_color.set(0.0, 0.0, 1.0, 1.0) # Blue (Left)
                else:
                    obj_meta.rect_params.bg_color.set(1.0, 0.0, 0.0, 1.0) # Red (Right)

                # Text Label
                obj_meta.text_params.display_text = f"{real_x:.2f}m"
                obj_meta.text_params.set_bg_clr = 1
                obj_meta.text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.6)

                # --- MINIMAP DOT ---
                mini_x = int(MAP_X + (real_x * MAP_SCALE))
                mini_y = int(MAP_Y + (real_y * MAP_SCALE))
                
                c = display_meta.circle_params[display_meta.num_circles]
                c.xc = mini_x
                c.yc = mini_y
                c.radius = 6
                c.circle_color.set(0.0, 1.0, 0.0, 1.0) # Green Dot on Map
                c.has_bg_color = 1
                c.bg_color.set(0.0, 1.0, 0.0, 1.0)
                display_meta.num_circles += 1

                print(f"BALL: {real_x:.2f}, {real_y:.2f}")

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
    tee = Gst.ElementFactory.make("tee", "splitter")
    
    # Branches (GPU Crop)
    queue1 = Gst.ElementFactory.make("queue", "queue1")
    crop1 = Gst.ElementFactory.make("nvvideoconvert", "crop-left")
    crop1.set_property("src-crop", "0:0:1280:800") 
    
    queue2 = Gst.ElementFactory.make("queue", "queue2")
    crop2 = Gst.ElementFactory.make("nvvideoconvert", "crop-right")
    crop2.set_property("src-crop", "1280:0:1280:800")

    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    streammux.set_property('width', 1280)
    streammux.set_property('height', 800)
    streammux.set_property('batch-size', 2) 
    
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property('config-file-path', CONFIG_FILE)
    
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
    
    print("Starting FINAL SYSTEM: Global Coords + Minimap...")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()