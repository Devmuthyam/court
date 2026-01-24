import sys
import time
import numpy as np
import ctypes
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds

# --- CONFIGURATION ---
VIDEO_FILE = "input_rally.mp4"
CONFIG_FILE = "configs/deepstream/config_infer_primary.txt"

# Dimensions
NETWORK_WIDTH = 512
NETWORK_HEIGHT = 288
INPUT_WIDTH = 1280
INPUT_HEIGHT = 720

# Logic Filters
MIN_CONFIDENCE = 0.5  # Ignore weak detections
# If the ball jumps more than this many pixels in 1 frame, ignore it (Noise)
MAX_JUMP_DISTANCE = 300 

# Global State for Tracking
last_x = -1
last_y = -1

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

def tiler_sink_pad_buffer_probe(pad, info, u_data):
    global last_x, last_y
    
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

        l_user = frame_meta.frame_user_meta_list
        while l_user is not None:
            try:
                user_meta = pyds.NvDsUserMeta.cast(l_user.data)
            except StopIteration:
                break
            
            if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
                try:
                    tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                except StopIteration:
                    break
                
                # Extract Heatmap
                layer = pyds.get_nvds_LayerInfo(tensor_meta, 0)
                ptr = ctypes.cast(pyds.get_ptr(layer.buffer), ctypes.POINTER(ctypes.c_float))
                heatmap_flat = np.ctypeslib.as_array(ptr, shape=(NETWORK_HEIGHT * NETWORK_WIDTH,))
                
                # Find Max Confidence
                max_loc = np.argmax(heatmap_flat)
                max_val = heatmap_flat[max_loc]
                
                if max_val > MIN_CONFIDENCE:
                    # Convert to Real Coordinates
                    y_net, x_net = np.unravel_index(max_loc, (NETWORK_HEIGHT, NETWORK_WIDTH))
                    x_real = int(x_net * (INPUT_WIDTH / NETWORK_WIDTH))
                    y_real = int(y_net * (INPUT_HEIGHT / NETWORK_HEIGHT))
                    
                    # Logic Filtering (Remove Teleporting Noise)
                    valid = True
                    if last_x != -1:
                        dist = np.sqrt((x_real - last_x)**2 + (y_real - last_y)**2)
                        if dist > MAX_JUMP_DISTANCE:
                            valid = False
                    
                    if valid:
                        print(f"BALL DETECTED: Frame {frame_meta.frame_num} @ ({x_real}, {y_real}) Conf: {max_val:.2f}")
                        last_x = x_real
                        last_y = y_real
                    else:
                        # Optional: Print ignored noise
                        # print(f"Ignored Noise: Frame {frame_meta.frame_num} (Jumped {dist:.0f}px)")
                        pass

            try:
                l_user = l_user.next
            except StopIteration:
                break
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
            
    return Gst.PadProbeReturn.OK

def main():
    Gst.init(None)
    pipeline = Gst.Pipeline()

    source = Gst.ElementFactory.make("filesrc", "file-source")
    source.set_property('location', VIDEO_FILE)
    demux = Gst.ElementFactory.make("qtdemux", "qt-demux")
    parser = Gst.ElementFactory.make("h264parse", "h264-parser")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", "nvv4l2-decoder")
    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    streammux.set_property('width', 1280)
    streammux.set_property('height', 720)
    streammux.set_property('batch-size', 1)
    streammux.set_property('batched-push-timeout', 4000000) 
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property('config-file-path', CONFIG_FILE)
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "convertor")
    sink = Gst.ElementFactory.make("fakesink", "fakesink")
    sink.set_property('sync', 0) 

    if not all([source, demux, parser, decoder, streammux, pgie, nvvidconv, sink]):
        sys.exit(1)
            
    pipeline.add(source)
    pipeline.add(demux)
    pipeline.add(parser)
    pipeline.add(decoder)
    pipeline.add(streammux)
    pipeline.add(pgie)
    pipeline.add(nvvidconv)
    pipeline.add(sink)

    source.link(demux)
    parser.link(decoder)
    decoder.get_static_pad("src").link(streammux.get_request_pad("sink_0"))
    streammux.link(pgie)
    pgie.link(nvvidconv)
    nvvidconv.link(sink)
    demux.connect("pad-added", cb_demuxer_newpad, parser)

    pgie.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, tiler_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    print("Starting Final Pipeline...")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()