import sys
import time
import numpy as np
import math
import platform
import os
import ctypes

# GStreamer imports
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

# DeepStream imports
import pyds

VIDEO_FILE = "input_rally.mp4"
CONFIG_FILE = "configs/deepstream/config_infer_primary.txt"

NETWORK_WIDTH = 512
NETWORK_HEIGHT = 288
INPUT_WIDTH = 1280
INPUT_HEIGHT = 720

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
        print(f"Linking Demuxer Pad {pad.get_name()} to Parser")
        sinkpad = h264parse.get_static_pad("sink")
        if not sinkpad.is_linked():
            pad.link(sinkpad)

def tiler_sink_pad_buffer_probe(pad, info, u_data):
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK

    # --- HEARTBEAT ---
    # If this prints, the pipeline is flowing. If not, we have a blockage.
    sys.stdout.write("#") 
    sys.stdout.flush()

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
            
            # Check for Tensor Output
            if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
                try:
                    tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                except StopIteration:
                    break
                
                layer = pyds.get_nvds_LayerInfo(tensor_meta, 0)
                ptr = ctypes.cast(pyds.get_ptr(layer.buffer), ctypes.POINTER(ctypes.c_float))
                heatmap_flat = np.ctypeslib.as_array(ptr, shape=(NETWORK_HEIGHT * NETWORK_WIDTH,))
                
                max_loc = np.argmax(heatmap_flat)
                max_val = heatmap_flat[max_loc]
                
                if max_val > 0.1:
                    y, x = np.unravel_index(max_loc, (NETWORK_HEIGHT, NETWORK_WIDTH))
                    real_x = int(x * (INPUT_WIDTH / NETWORK_WIDTH))
                    real_y = int(y * (INPUT_HEIGHT / NETWORK_HEIGHT))
                    print(f"\nBALL: ({real_x}, {real_y}) Conf: {max_val:.2f}")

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

    print("Creating Pipeline...")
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
    
    # INCREASE TIMEOUT: Give the decoder more time to produce the first frame
    streammux.set_property('batched-push-timeout', 4000000) 

    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property('config-file-path', CONFIG_FILE)
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "convertor")
    sink = Gst.ElementFactory.make("fakesink", "fakesink")
    sink.set_property('sync', 0)

    if not all([source, demux, parser, decoder, streammux, pgie, nvvidconv, sink]):
        sys.stderr.write(" Failed to create elements\n")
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
    sinkpad = streammux.get_request_pad("sink_0")
    srcpad = decoder.get_static_pad("src")
    srcpad.link(sinkpad)
    streammux.link(pgie)
    pgie.link(nvvidconv)
    nvvidconv.link(sink)

    demux.connect("pad-added", cb_demuxer_newpad, parser)

    tiler_src_pad = pgie.get_static_pad("src")
    tiler_src_pad.add_probe(Gst.PadProbeType.BUFFER, tiler_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    print("Starting pipeline...")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    main()