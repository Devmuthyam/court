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

# Benchmark Tracking Metrics
total_detections = 0
sum_confidence = 0.0
bounces_count = 0
track_disconnects = 0
tracking_frames = 0

class BallTracker:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.1
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.01
        self.last_seen = 0
        self.found = False
        self.y_history = []
        self.is_bouncing = False

    def predict(self):
        return self.kf.predict()

    def update(self, x, y):
        self.kf.correct(np.array([[np.float32(x)], [np.float32(y)]]))
        self.found = True
        self.last_seen = 0
        self.is_bouncing = False
        self.y_history.append(y)
        if len(self.y_history) > 5: self.y_history.pop(0)
        if len(self.y_history) == 5:
            y0, y1, y2, y3, y4 = self.y_history
            if y2 > y0 and y2 > y1 and y2 > y3 and y2 > y4:
                if y2 - min(y0, y1) > 2.0 and y2 - max(y3, y4) > 2.0:
                    self.is_bouncing = True

    def miss(self):
        self.last_seen += 1
        if self.last_seen > 10: 
            self.found = False
            self.y_history.clear()

trackers = {0: BallTracker(), 1: BallTracker()}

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
    
    global total_detections, sum_confidence, bounces_count, track_disconnects, tracking_frames

    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            frame_count += 1
        except StopIteration: break

        cam_id = frame_meta.pad_index
        best_obj = None
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration: break
            
            if obj_meta.class_id == 0:
                if best_obj is None or obj_meta.confidence > best_obj.confidence:
                    best_obj = obj_meta
            try: l_obj = l_obj.next
            except StopIteration: break

        tracker = trackers.get(cam_id)
        if not tracker:
            tracker = BallTracker()
            trackers[cam_id] = tracker
            
        was_found = tracker.found

        if best_obj is not None:
            total_detections += 1
            sum_confidence += best_obj.confidence
            c_x = best_obj.rect_params.left + (best_obj.rect_params.width / 2)
            c_y = best_obj.rect_params.top + best_obj.rect_params.height
            tracker.update(c_x, c_y)
            if tracker.is_bouncing: bounces_count += 1
        else:
            tracker.miss()
        
        if tracker.found:
            tracking_frames += 1
        
        # If it was found but just fell off completely (disconnect)
        if was_found and not tracker.found:
            track_disconnects += 1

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
    global end_time
    if start_time == 0:
        print("BENCHMARK_ERROR: No frames were processed.")
        return

    if end_time == 0:
        end_time = time.time()

    duration = end_time - start_time
    fps = frame_count / duration
    avg_conf = (sum_confidence / total_detections) if total_detections > 0 else 0
    det_rate = (total_detections / frame_count) * 100 if frame_count > 0 else 0
    lifespan = tracking_frames / (track_disconnects + 1)
    
    print(f"BENCHMARK_RESULTS|FPS:{fps:.2f}|Frames:{frame_count}|Duration:{duration:.2f}|AvgConf:{avg_conf:.4f}|DetRate%:{det_rate:.2f}|Bounces:{bounces_count}|TrackDrops:{track_disconnects}|AvgLife:{lifespan:.1f}")

if __name__ == '__main__':
    main()
