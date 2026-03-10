import sys
import time
import gi
import numpy as np
import cv2

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

# --- CONFIGURATION ---
VIDEO_PATH = "/home/chetan/Desktop/court/sample1.mp4"
OUTPUT_IMAGE = "court_map.jpg"

# --- NATIVE RESOLUTION (Match final_system.py) ---
CAM_CROP_WIDTH = 1280 
CAM_CROP_HEIGHT = 800
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 800

def bus_call(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.EOS:
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        sys.stderr.write("Error: %s: %s\n" % (err, debug))
        loop.quit()
    return True

def capture_probe(pad, info, u_data):
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK

    success, map_info = gst_buffer.map(Gst.MapFlags.READ)
    if not success:
        return Gst.PadProbeReturn.OK

    width = 2560
    height = 800
    
    # Check expected size to be safe
    expected_size = width * height * 4
    if map_info.size < expected_size:
        print(f"Error: Buffer size {map_info.size} too small (expected {expected_size})")
        gst_buffer.unmap(map_info)
        return Gst.PadProbeReturn.OK

    # Create array (RGBA from capsfilter)
    frame = np.ndarray((height, width, 4), buffer=map_info.data, dtype=np.uint8)
    
    # Convert RGBA to BGR for OpenCV
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    cv2.imwrite(OUTPUT_IMAGE, frame_bgr)
    print(f"Map Saved to: {OUTPUT_IMAGE}")
    
    gst_buffer.unmap(map_info)
    sys.exit(0)
    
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
    crop1.set_property("src-crop", f"0:0:{CAM_CROP_WIDTH}:{CAM_CROP_HEIGHT}") 
    
    queue2 = Gst.ElementFactory.make("queue", "queue2")
    crop2 = Gst.ElementFactory.make("nvvideoconvert", "crop-right")
    crop2.set_property("src-crop", f"{CAM_CROP_WIDTH}:0:{CAM_CROP_WIDTH}:{CAM_CROP_HEIGHT}")

    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    streammux.set_property('width', DISPLAY_WIDTH)
    streammux.set_property('height', DISPLAY_HEIGHT)
    streammux.set_property('batch-size', 2) 
    
    # We skip inference (pgie) for the map, we just want the image
    
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 1)
    tiler.set_property("columns", 2)
    tiler.set_property("width", 2560) # 1280+1280
    tiler.set_property("height", 800)
    
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "convertor")
    
    # Use capsfilter to force RGBA output in system memory for OpenCV
    caps = Gst.Caps.from_string("video/x-raw, format=RGBA")
    filter = Gst.ElementFactory.make("capsfilter", "filter")
    filter.set_property("caps", caps)
    
    sink = Gst.ElementFactory.make("fakesink", "fake-sink") # No display needed

    if not all([source, demux, parser, decoder, tee, queue1, crop1, queue2, crop2, streammux, tiler, nvvidconv, filter, sink]):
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
    pipeline.add(tiler)
    pipeline.add(nvvidconv)
    pipeline.add(filter)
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
    
    streammux.link(tiler) # Skip PGIE
    tiler.link(nvvidconv)
    nvvidconv.link(filter)
    filter.link(sink)
    
    # Attach probe to capture the frame
    sink_pad = sink.get_static_pad("sink")
    sink_pad.add_probe(Gst.PadProbeType.BUFFER, capture_probe, 0)

    loop = GLib.MainLoop()
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()