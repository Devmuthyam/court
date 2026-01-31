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
# UPDATE THIS PATH
VIDEO_PATH = "/home/chetan/Desktop/court/dual-cam.mp4"
CONFIG_FILE = "DeepStream-Yolo/config_infer_primary_yoloV8.txt"

# --- CALIBRATED COORDINATES (Derived from your Screenshot) ---

# LEFT CAMERA MAPPING (Negative X)
# Order: Kitchen Center, Baseline Center, Kitchen Sideline, Baseline Sideline
LEFT_PIXELS = np.float32([
    [856, 404],  # Kitchen Center
    [350, 379],  # Baseline Center
    [567, 546],  # Kitchen Sideline
    [179, 472]   # Baseline Sideline
])

# RIGHT CAMERA MAPPING (Positive X)
# Note: Pixel 1178 is technically in the Left Crop, but maps to Right World.
RIGHT_PIXELS_RAW = np.float32([
    [1178, 330], # Kitchen Center
    [1491, 372], # Baseline Center
    [1270, 477], # Kitchen Sideline
    [1634, 482]  # Baseline Sideline
])

# --- REAL WORLD MAPPING (Standard Pickleball Court) ---
# X = Distance from Net (Negative=Left, Positive=Right)
# Y = Distance from Center Line
LEFT_REAL_WORLD = np.float32([
    [-2.13, 0.00],  # Kitchen Center
    [-6.70, 0.00],  # Baseline Center
    [-2.13, 3.05],  # Kitchen Sideline
    [-6.70, 3.05]   # Baseline Sideline
])

RIGHT_REAL_WORLD = np.float32([
    [2.13, 0.00],   # Kitchen Center
    [6.70, 0.00],   # Baseline Center
    [2.13, 3.05],   # Kitchen Sideline
    [6.70, 3.05]    # Baseline Sideline
])

# --- PRE-PROCESS COORDINATES ---
# Right Logic expects crop starting at 1280.
RIGHT_PIXELS = RIGHT_PIXELS_RAW.copy()
RIGHT_PIXELS[:, 0] = RIGHT_PIXELS[:, 0] - 1280

# Generate Matrices
H_LEFT, _ = cv2.findHomography(LEFT_PIXELS, LEFT_REAL_WORLD)
H_RIGHT, _ = cv2.findHomography(RIGHT_PIXELS, RIGHT_REAL_WORLD)

# --- MINIMAP CONFIG ---
MAP_X = 1030   # Screen X
MAP_Y = 150    # Screen Y
MAP_SCALE = 20 # Pixels per meter

# --- HEATMAP MEMORY ---
HISTORY_BUFFER = []
MAX_HISTORY = 500 # Adjust this to make the trail longer/shorter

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
    def add_line(x1, y1, x2, y2):
        l = display_meta.line_params[display_meta.num_lines]
        l.x1, l.y1, l.x2, l.y2 = int(x1), int(y1), int(x2), int(y2)
        l.line_width = 2
        l.line_color.set(1.0, 1.0, 1.0, 1.0)
        display_meta.num_lines += 1

    left_base, right_base = -6.7 * MAP_SCALE, 6.7 * MAP_SCALE
    top_side, bot_side = -3.05 * MAP_SCALE, 3.05 * MAP_SCALE
    k_left, k_right = -2.13 * MAP_SCALE, 2.13 * MAP_SCALE
    
    # Outer Box & Net
    add_line(MAP_X + left_base, MAP_Y + top_side, MAP_X + right_base, MAP_Y + top_side)
    add_line(MAP_X + left_base, MAP_Y + bot_side, MAP_X + right_base, MAP_Y + bot_side)
    add_line(MAP_X + left_base, MAP_Y + top_side, MAP_X + left_base, MAP_Y + bot_side)
    add_line(MAP_X + right_base, MAP_Y + top_side, MAP_X + right_base, MAP_Y + bot_side)
    add_line(MAP_X, MAP_Y + top_side, MAP_X, MAP_Y + bot_side)
    add_line(MAP_X + k_left, MAP_Y + top_side, MAP_X + k_left, MAP_Y + bot_side)
    add_line(MAP_X + k_right, MAP_Y + top_side, MAP_X + k_right, MAP_Y + bot_side)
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
        
        # 1. Draw Map Lines
        draw_minimap_background(display_meta)

        # 2. Draw HISTORICAL Heatmap Points (Yellow Trail)
        # We only draw the last 16 points to prevent OSD overload
        # (For full heatmap, we would need to draw on a static background image, which is complex)
        recent_history = HISTORY_BUFFER[-16:] 
        for (hx, hy) in recent_history:
            if display_meta.num_circles < 16:
                c = display_meta.circle_params[display_meta.num_circles]
                c.xc = hx
                c.yc = hy
                c.radius = 4
                c.circle_color.set(1.0, 1.0, 0.0, 0.6) # Yellow
                c.has_bg_color = 1
                c.bg_color.set(1.0, 1.0, 0.0, 0.6)
                display_meta.num_circles += 1

        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            if obj_meta.class_id == 32: # Ball
                c_x = obj_meta.rect_params.left + (obj_meta.rect_params.width / 2)
                c_y = obj_meta.rect_params.top + (obj_meta.rect_params.height / 2)
                
                real_x, real_y = 0.0, 0.0
                if c_x < 1280:
                    real_x, real_y = get_real_world_coords(c_x, c_y, H_LEFT)
                else:
                    real_x, real_y = get_real_world_coords(c_x - 1280, c_y, H_RIGHT)

                # Add to History
                mini_x = int(MAP_X + (real_x * MAP_SCALE))
                mini_y = int(MAP_Y + (real_y * MAP_SCALE))
                HISTORY_BUFFER.append((mini_x, mini_y))
                if len(HISTORY_BUFFER) > MAX_HISTORY:
                    HISTORY_BUFFER.pop(0)

                # Draw Current Position (Green)
                if display_meta.num_circles < 16:
                    c = display_meta.circle_params[display_meta.num_circles]
                    c.xc = mini_x
                    c.yc = mini_y
                    c.radius = 6
                    c.circle_color.set(0.0, 1.0, 0.0, 1.0)
                    c.has_bg_color = 1
                    c.bg_color.set(0.0, 1.0, 0.0, 1.0)
                    display_meta.num_circles += 1

                # Hide Box on Video
                obj_meta.rect_params.border_width = 0
                obj_meta.text_params.display_text = ""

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
    
    # Left Branch (Standard)
    queue1 = Gst.ElementFactory.make("queue", "queue1")
    crop1 = Gst.ElementFactory.make("nvvideoconvert", "crop-left")
    crop1.set_property("src-crop", "0:0:1280:800")
    # crop1.set_property("flip-method", 4) # Uncomment if video is mirrored
    
    # Right Branch (Standard)
    queue2 = Gst.ElementFactory.make("queue", "queue2")
    crop2 = Gst.ElementFactory.make("nvvideoconvert", "crop-right")
    crop2.set_property("src-crop", "1280:0:1280:800")
    # crop2.set_property("flip-method", 4) # Uncomment if video is mirrored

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
    
    print("Starting HEATMAP SYSTEM...")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()