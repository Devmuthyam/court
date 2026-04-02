import argparse
import sys
import time
import numpy as np
import gi
import os
import cv2
import json

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds

# --- INSTRUMENTATION ---
frame_count = 0
start_time = 0
end_time = 0

def osd_sink_pad_buffer_probe(pad, info, u_data):
    global frame_count, start_time
    gst_buffer = info.get_buffer()
    if not gst_buffer: return Gst.PadProbeReturn.OK

    if frame_count % 100 == 0:
        sys.stderr.write(f"PROBE_DEBUG: Frames processed: {frame_count}\n")
        sys.stderr.flush()

    if start_time == 0:
        start_time = time.time()
        # Start the duration timer only now
        GLib.timeout_add_seconds(u_data['duration'], u_data['stop_func'])

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            frame_count += 1
        except StopIteration: break
        try: l_frame = l_frame.next
        except StopIteration: break
            
    return Gst.PadProbeReturn.OK

def main():
    parser = argparse.ArgumentParser(description='Headless Benchmark Pipeline')
    parser.add_argument('--config', required=True, help='Path to config_infer file')
    parser.add_argument('--video', required=True, help='Path to video file')
    parser.add_argument('--duration', default=30, type=int, help='Seconds to run')
    args = parser.parse_args()

    Gst.init(None)
    pipeline = Gst.Pipeline()

    # Elements
    source = Gst.ElementFactory.make("filesrc", "file-source")
    source.set_property('location', args.video)
    demux = Gst.ElementFactory.make("qtdemux", "qt-demux")
    parser_h264 = Gst.ElementFactory.make("h264parse", "h264-parser")
    decoder = Gst.ElementFactory.make("nvv4l2decoder", "nvv4l2-decoder")
    tee = Gst.ElementFactory.make("tee", "splitter")
    
    queue1, queue2 = Gst.ElementFactory.make("queue", "q1"), Gst.ElementFactory.make("queue", "q2")
    crop1, crop2 = Gst.ElementFactory.make("nvvideoconvert", "c1"), Gst.ElementFactory.make("nvvideoconvert", "c2")

    streammux = Gst.ElementFactory.make("nvstreammux", "muxer")
    streammux.set_property('width', 1280)
    streammux.set_property('height', 800)
    streammux.set_property('batch-size', 2) 
    
    pgie = Gst.ElementFactory.make("nvinfer", "pgie")
    pgie.set_property('config-file-path', args.config)
    
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 1); tiler.set_property("columns", 2)
    tiler.set_property("width", 2560); tiler.set_property("height", 800)
    
    nvosd = Gst.ElementFactory.make("nvdsosd", "osd")
    sink = Gst.ElementFactory.make("fakesink", "sink")
    sink.set_property('sync', 0)

    # Link everything
    for el in [source, demux, parser_h264, decoder, tee, queue1, crop1, queue2, crop2, streammux, pgie, tiler, nvosd, sink]:
        pipeline.add(el)

    source.link(demux)
    parser_h264.link(decoder)
    decoder.link(tee)
    demux.connect("pad-added", lambda d,p,r: p.link(r.get_static_pad("sink")) if "video" in p.get_name() else None, parser_h264)

    tee.get_request_pad("src_%u").link(queue1.get_static_pad("sink"))
    queue1.link(crop1)
    crop1.get_static_pad("src").link(streammux.get_request_pad("sink_0"))
    
    tee.get_request_pad("src_%u").link(queue2.get_static_pad("sink"))
    queue2.link(crop2)
    crop2.get_static_pad("src").link(streammux.get_request_pad("sink_1"))
    
    streammux.link(pgie); pgie.link(tiler); tiler.link(nvosd); nvosd.link(sink)

    loop = GLib.MainLoop()
    
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    def bus_call(bus, message, loop):
        t = message.type
        if t == Gst.MessageType.EOS:
            sys.stdout.write("End-of-stream\n")
            loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            sys.stderr.write("Error: %s: %s\n" % (err, debug))
            loop.quit()
        return True
    bus.connect("message", bus_call, loop)

    # Timer to stop
    def stop_pipeline():
        global end_time
        end_time = time.time()
        loop.quit()
        return False

    # Pass duration and stop function to probe via u_data
    u_data = {'duration': args.duration, 'stop_func': stop_pipeline}

    nvosd.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, u_data)

    pipeline.set_state(Gst.State.PLAYING)
    try: loop.run()
    except: pass
    
    pipeline.set_state(Gst.State.NULL)
    
    # Calculate Results
    if start_time == 0:
        print("BENCHMARK_ERROR: No frames were processed.")
        return

    duration = end_time - start_time
    fps = frame_count / duration
    print(f"BENCHMARK_RESULTS|FPS:{fps:.2f}|Frames:{frame_count}|Duration:{duration:.2f}")

if __name__ == '__main__':
    main()
