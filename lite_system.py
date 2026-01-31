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

# --- CALIBRATED COORDINATES (From your Screenshot) ---
LEFT_PIXELS = np.float32([
    [856, 404],  # Kitchen Center
    [350, 379],  # Baseline Center
    [567, 546],  # Kitchen Sideline
    [179, 472]   # Baseline Sideline
])

RIGHT_PIXELS_RAW = np.float32([
    [1178, 330], # Kitchen Center
    [1491, 372], # Baseline Center
    [1270, 477], # Kitchen Sideline
    [1634, 482]  # Baseline Sideline
])

# --- REAL WORLD MAPPING ---
LEFT_REAL_WORLD = np.float32([
    [-2.13, 0.00], [-6.70, 0.00], [-2.13, 3.05], [-6.70, 3.05]
])
RIGHT_REAL_WORLD = np.float32([
    [2.13, 0.00], [6.70, 0.00], [2.13, 3.05], [6.70, 3.05]
])

# Pre-process Right Pixels (Subtract 1280)
RIGHT_PIXELS = RIGHT_PIXELS_RAW.copy()
RIGHT_PIXELS[:, 0] = RIGHT_PIXELS[:, 0] - 1280

H_LEFT, _ = cv2.findHomography(LEFT_PIXELS, LEFT_REAL_WORLD)
H_RIGHT, _ = cv2.findHomography(RIGHT_PIXELS, RIGHT_REAL_WORLD)

# --- MINIMAP CONFIG ---
MAP_X = 1030
MAP_Y = 150
MAP_SCALE = 20

# --- HEATMAP REMOVED (Optimized) ---
# To detect bounces properly, we would need a tracker. 
# For now, we will just show the LIVE position to save FPS.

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
    
    add_line(MAP_X + left_base, MAP_Y + top_side, MAP_X + right_base, MAP_Y + top_side)
    add_line(MAP_X + left_base, MAP_Y + bot_side, MAP_X + right_base, MAP_Y + bot_side)
    add_line(MAP_X + left_base, MAP_Y + top_side, MAP_X + left_base, MAP_Y + bot_side)
    add_line(MAP_X + right_base, MAP_Y + top_side, MAP_X + right_base, MAP_Y + bot_side)
    add_line(MAP_X, MAP_Y + top_side, MAP_X, MAP_Y + bot_side)
    add_line(MAP_X + k_left, MAP_Y + top_side, MAP_X + k_left, MAP_Y + bot_side)
    add_line(MAP_X + k_right, MAP_Y + top_side, MAP_X + k_right, MAP_Y + bot_side)
    add_line(MAP_X + left_base, MAP_Y, MAP_X + k_left, MAP_Y)
    add_line(MAP_X + k_right, MAP_Y, MAP_X + right_base, MAP_Y)

# --- BOUNCE LOGIC (Per Source) ---
BOUNCE_HISTORY = []
# Key: source_id (0 or 1)
TRACKER_STATE = {
    0: {'last_y': -1, 'last_dy': 0, 'last_pos': (0,0)},
    1: {'last_y': -1, 'last_dy': 0, 'last_pos': (0,0)}
}

def osd_sink_pad_buffer_probe(pad, info, u_data):
    global BOUNCE_HISTORY, TRACKER_STATE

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
            
        # Determine Source ID (0=Left, 1=Right)
        # Note: In Tiled output, everything is in one frame, but we need to know "logical" source
        # However, checking coordinates (c_x > 1280) is safer for Tiled metadata
        # But wait, Tiler preserves source_frame_meta in the batch list? 
        # Actually, NvDsBatchMeta -> NvDsFrameMeta list corresponds to sources in the batch
        # So frame_meta.pad_index or frame_meta.source_id works.
        source_id = frame_meta.source_id

        display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        display_meta.num_lines = 0
        display_meta.num_circles = 0
        display_meta.num_labels = 0
        
        draw_minimap_background(display_meta)
        
        # --- DRAW BOUNCES (Persistent) ---
        for (bx, by) in BOUNCE_HISTORY:
            if display_meta.num_circles < 16:
                c = display_meta.circle_params[display_meta.num_circles]
                c.xc = max(0, min(2560, int(bx)))
                c.yc = max(0, min(800, int(by)))
                c.radius = 5
                c.circle_color.set(0.0, 1.0, 0.0, 1.0) # Green 
                c.has_bg_color = 1
                c.bg_color.set(0.0, 1.0, 0.0, 1.0)
                display_meta.num_circles += 1

        # PER-SOURCE DETECTIONS: {source_id: (y, map_x, map_y)}
        detected_balls = {} 

        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            # --- STRICT FILTERING ---
            if obj_meta.class_id != 32: 
                obj_meta.rect_params.border_width = 0
                obj_meta.text_params.display_text = ""
            else:
                c_x = obj_meta.rect_params.left + (obj_meta.rect_params.width / 2)
                c_y = obj_meta.rect_params.top + (obj_meta.rect_params.height / 2)
                
                # Determine Logical Source based on Position (Left vs Right of stitched frame)
                # Tiler outputs 2560x800. Left=0-1280, Right=1280-2560.
                if c_x < 1280:
                    real_x, real_y = get_real_world_coords(c_x, c_y, H_LEFT)
                    current_source = 0
                else:
                    real_x, real_y = get_real_world_coords(c_x - 1280, c_y, H_RIGHT)
                    current_source = 1

                mini_x = int(MAP_X + (real_x * MAP_SCALE))
                mini_y = int(MAP_Y + (real_y * MAP_SCALE))
                
                # Store detection for this source
                detected_balls[current_source] = (c_y, mini_x, mini_y)

                # Highlight Current Ball
                obj_meta.rect_params.border_width = 2
                obj_meta.rect_params.border_color.set(0.0, 0.0, 1.0, 1.0)
                obj_meta.text_params.display_text = ""

            try:
                l_obj = l_obj.next
            except StopIteration:
                break
        
        # --- INDEPENDENT BOUNCE LOGIC (Run for BOTH sources every frame) ---
        for s_id in [0, 1]:
            state = TRACKER_STATE[s_id]
            
            if s_id in detected_balls:
                # Ball Found for this source
                (curr_y, curr_map_x, curr_map_y) = detected_balls[s_id]
                
                last_y = state['last_y']
                last_dy = state['last_dy']
                
                if last_y != -1:
                    dy = curr_y - last_y
                    
                    # Filter small jitters
                    if abs(dy) > 2: 
                        current_dir = 1 if dy > 0 else -1
                        
                        if last_dy == 1 and current_dir == -1:
                            # CHANGE FROM DOWN TO UP = BOUNCE
                            print(f"BOUNCE DETECTED on SRC {s_id}! {state['last_pos']}")
                            BOUNCE_HISTORY.append(state['last_pos'])
                            
                        TRACKER_STATE[s_id]['last_dy'] = current_dir

                TRACKER_STATE[s_id]['last_y'] = curr_y
                TRACKER_STATE[s_id]['last_pos'] = (curr_map_x, curr_map_y)
                                
            else:
                # Ball Not Found for this source -> Reset State
                TRACKER_STATE[s_id]['last_y'] = -1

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
    sink.set_property('qos', 0) # Disable QOS to prevent frame dropping logic from interfering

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

    # --- PRE-SCALER (Fix for 1920x800 Anamorphic -> 2560x800) ---
    scaler = Gst.ElementFactory.make("nvvideoconvert", "pre-scaler")
    scaler_caps = Gst.ElementFactory.make("capsfilter", "scaler-caps")
    caps = Gst.Caps.from_string("video/x-raw(memory:NVMM), width=2560, height=800")
    scaler_caps.set_property("caps", caps)
    
    pipeline.add(scaler)
    pipeline.add(scaler_caps)
    
    decoder.link(scaler)
    scaler.link(scaler_caps)
    scaler_caps.link(tee)
    # ------------------------------------------------------------- 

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
    
    print("Starting LITE SYSTEM (Balls Only)...")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()