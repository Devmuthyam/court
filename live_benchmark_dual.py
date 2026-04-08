import argparse
import sys
import time
import gi
import os
import signal
import csv
import subprocess
import threading
import queue
from tegrastats_helper import TegrastatsMonitor

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds

# --- CONFIGURATIONS ---
DEFAULT_CONFIG = "DeepStream-Yolo/config_infer_primary_yolo26_fp16.txt"
DEFAULT_DURATION = 300 # 5 minutes default
CSV_OUTPUT = "live_benchmark_results.csv"

# --- GLOBAL STATS ---
class BenchmarkStats:
    def __init__(self):
        self.lock = threading.Lock()
        self.start_time = time.time()
        self.capture_frames = {} # source_id -> count
        self.inference_frames = 0
        self.total_detections = 0
        self.fps_history = []
        self.start_time_capture = {} # source_id -> time

    def update_capture(self, source_id):
        with self.lock:
            if source_id not in self.capture_frames:
                self.capture_frames[source_id] = 0
                self.start_time_capture[source_id] = time.time()
            self.capture_frames[source_id] += 1

    def update_inference(self):
        with self.lock:
            self.inference_frames += 1

    def update_detections(self, count):
        with self.lock:
            self.total_detections += count

    def get_capture_fps(self, source_id):
        with self.lock:
            if source_id not in self.capture_frames: return 0.0
            elapsed = time.time() - self.start_time_capture[source_id]
            return self.capture_frames[source_id] / elapsed if elapsed > 0 else 0.0

    def get_tracking_fps(self):
        with self.lock:
            elapsed = time.time() - self.start_time
            return self.inference_frames / elapsed if elapsed > 0 else 0.0

benchmark_stats = BenchmarkStats()

# --- ASYNC TRACKING QUEUE ---
# Probe pushes plain dicts here; worker thread does all math off the GStreamer bus.
tracking_queue = queue.Queue(maxsize=120)

def tracking_worker():
    """Background thread: pops frame dicts and runs tracking math."""
    while True:
        frame_data = tracking_queue.get()
        if frame_data is None:  # Sentinel — shut down
            break
        try:
            benchmark_stats.update_detections(len(frame_data["detections"]))
        finally:
            tracking_queue.task_done()

# Start the daemon worker once at module level so it is always alive.
_worker_thread = threading.Thread(target=tracking_worker, daemon=True)
_worker_thread.start()

def capture_fps_probe(pad, info, source_id):
    benchmark_stats.update_capture(source_id)
    return Gst.PadProbeReturn.OK

def inference_fps_probe(pad, info, u_data):
    """Non-blocking GStreamer probe.

    Extracts only primitive values from pyds metadata, packages them into a
    plain Python dict, and pushes that dict onto the tracking queue.
    Returns immediately so the GStreamer bus is never stalled.
    """
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK

    benchmark_stats.update_inference()

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break

        source_id  = int(frame_meta.source_id)
        frame_num  = int(frame_meta.frame_num)
        cap_fps    = benchmark_stats.get_capture_fps(source_id)
        track_fps  = benchmark_stats.get_tracking_fps()

        # --- Extract detection primitives (NO pyds objects leave this scope) ---
        detections = []
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
                detections.append({
                    "class_id":   int(obj_meta.class_id),
                    "confidence": float(obj_meta.confidence),
                    "left":       float(obj_meta.rect_params.left),
                    "top":        float(obj_meta.rect_params.top),
                    "width":      float(obj_meta.rect_params.width),
                    "height":     float(obj_meta.rect_params.height),
                })
            except StopIteration:
                break
            try:
                l_obj = l_obj.next
            except StopIteration:
                break

        # Push to worker (non-blocking; drop frame if queue is full to avoid back-pressure)
        try:
            tracking_queue.put_nowait({
                "source_id":  source_id,
                "frame_num":  frame_num,
                "detections": detections,
            })
        except queue.Full:
            pass

        # --- OSD overlay (still safe: we're inside the probe, batch_meta is valid) ---
        display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        display_meta.num_labels = 1
        txt = display_meta.text_params[0]
        txt.display_text = f"Cam {source_id} Cap: {cap_fps:.1f} FPS | Track: {track_fps:.1f} FPS"
        txt.x_offset = 10
        txt.y_offset = 12
        txt.font_params.font_name = "Serif"
        txt.font_params.font_size = 12
        txt.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
        txt.set_bg_clr = 1
        txt.text_bg_clr.set(0.0, 0.0, 0.0, 1.0)
        pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

        try:
            l_frame = l_frame.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK

def bus_call(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.EOS:
        print("End of stream. Finishing...")
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        print(f"Error: {err}: {debug}")
        loop.quit()
    return True

def make_v4l2_source(index, device, pipeline, streammux):
    """
    Software-Decoded / Hardware-Cropped Pipeline.
    Bypasses the strict NVIDIA hardware JPEG decoder to handle Arducam streams,
    then uses hardware to crop and push to NVMM.
    """
    source = Gst.ElementFactory.make("v4l2src", f"source-{index}")
    source.set_property("device", device)
    source.set_property("io-mode", 2)
    source.set_property("do-timestamp", True)
    
    # 1. Demand MJPEG at 100 FPS
    caps_in = Gst.Caps.from_string("image/jpeg, width=1280, height=800, framerate=100/1")
    caps_filter_in = Gst.ElementFactory.make("capsfilter", f"caps-in-{index}")
    caps_filter_in.set_property("caps", caps_in)
    
    # 2. Parse the JPEG stream
    jpegparse = Gst.ElementFactory.make("jpegparse", f"jpegparse-{index}")
    
    # 3. SOFTWARE JPEG Decoding (Highly forgiving, fixes the Arducam crash)
    jpegdec = Gst.ElementFactory.make("jpegdec", f"jpegdec-{index}")
    
    # 4. Hardware Crop to 960x800 and transfer to GPU memory
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", f"vidconv-{index}")
    nvvidconv.set_property("compute-hw", 1)
    nvvidconv.set_property("src-crop", "160:0:960:800")
    
    # 5. Output Caps for Streammux
    caps_out = Gst.Caps.from_string("video/x-raw(memory:NVMM), format=NV12, width=960, height=800")
    caps_filter_out = Gst.ElementFactory.make("capsfilter", f"nvmm-caps-{index}")
    caps_filter_out.set_property("caps", caps_out)
    
    # Add to pipeline
    for el in [source, caps_filter_in, jpegparse, jpegdec, nvvidconv, caps_filter_out]:
        pipeline.add(el)
    
    # Link elements sequentially
    source.link(caps_filter_in)
    caps_filter_in.link(jpegparse)
    jpegparse.link(jpegdec)
    jpegdec.link(nvvidconv)
    nvvidconv.link(caps_filter_out)
    
    # Attach to Streammux
    sinkpad = streammux.get_request_pad(f"sink_{index}")
    srcpad = caps_filter_out.get_static_pad("src")
    
    # Attach capture probe to measure real FPS
    srcpad.add_probe(Gst.PadProbeType.BUFFER, capture_fps_probe, index)
    srcpad.link(sinkpad)
    
def main():
    global start_time, pipeline
    parser = argparse.ArgumentParser(description='Live Dual Camera Benchmark')
    parser.add_argument('--config', default=DEFAULT_CONFIG, help='Path to nvinfer config')
    parser.add_argument('--cam0', default='/dev/video0', help='First camera device')
    parser.add_argument('--cam1', default='/dev/video2', help='Second camera device')
    parser.add_argument('--duration', type=int, default=DEFAULT_DURATION, help='Test duration in seconds')
    parser.add_argument('--headless', action='store_true', help='Run without display')
    args = parser.parse_args()

    Gst.init(None)
    pipeline = Gst.Pipeline()

    # Muxer
    streammux = Gst.ElementFactory.make("nvstreammux", "muxer")
    streammux.set_property('width', 960)
    streammux.set_property('height', 800)
    streammux.set_property('batch-size', 2)
    streammux.set_property('live-source', 1)            # CRITICAL for live USB cameras
    streammux.set_property('batched-push-timeout', 5000) # 5 ms — strict temporal sync
    streammux.set_property('nvbuf-memory-type', 4)
    pipeline.add(streammux)

    # Sources
    make_v4l2_source(0, args.cam0, pipeline, streammux)
    make_v4l2_source(1, args.cam1, pipeline, streammux)

    # Inference
    pgie = Gst.ElementFactory.make("nvinfer", "pgie")
    pgie.set_property('config-file-path', args.config)
    
    # Tiler (1x2)
    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "tiler")
    tiler.set_property("rows", 1)
    tiler.set_property("columns", 2)
    tiler.set_property("width", 1920)
    tiler.set_property("height", 800)
    
    nvosd = Gst.ElementFactory.make("nvdsosd", "osd")
    nvosd.set_property('display-text', 1)
    nvosd.set_property('display-bbox', 1)
    
    nvvidconv_out = Gst.ElementFactory.make("nvvideoconvert", "nvvidconv_out")
    
    if args.headless:
        print("Running in HEADLESS mode")
        sink = Gst.ElementFactory.make("fakesink", "sink")
    else:
        print("Running in DISPLAY mode")
        sink = Gst.ElementFactory.make("nveglglessink", "sink")
    sink.set_property('sync', 0)

    for el in [pgie, tiler, nvosd, nvvidconv_out, sink]:
        pipeline.add(el)

    streammux.link(pgie)
    pgie.link(tiler)
    tiler.link(nvosd)
    nvosd.link(nvvidconv_out)
    nvvidconv_out.link(sink)

    # Add Probe for FPS & Stats (Moved to OSD sink pad for correct rendering)
    nvosd.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, inference_fps_probe, 0)

    # Signal setup
    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    # Hardware Monitor
    monitor = TegrastatsMonitor(interval_ms=1000)
    
    def run_timer():
        time.sleep(args.duration)
        print("\nBenchmark duration reached. Stopping...")
        loop.quit()

    print(f"\n>>> INITIALIZING PIPELINE (Duration: {args.duration}s) ...")
    ret = pipeline.set_state(Gst.State.PLAYING)
    if ret == Gst.StateChangeReturn.FAILURE:
        print("ERROR: Failed to set pipeline to PLAYING state")
        sys.exit(1)
    
    # Wait for the engine to build if needed (blocks here)
    print(">>> PIPELINE READY. Starting metrics collection...")
    
    start_time = time.time()
    monitor.start()
    
    timer_thread = threading.Thread(target=run_timer)
    timer_thread.start()

    try:
        loop.run()
    except KeyboardInterrupt:
        pass

    pipeline.set_state(Gst.State.NULL)
    monitor.stop()
    
    # Final Metrics
    duration = time.time() - start_time
    tracking_fps = benchmark_stats.inference_frames / duration if duration > 0 else 0
    cam0_cap_fps = benchmark_stats.get_capture_fps(0)
    cam1_cap_fps = benchmark_stats.get_capture_fps(1)
    hw_stats = monitor.get_averages()
    
    print("\n--- LIVE BENCHMARK SUMMARY ---")
    print(f"Cam 0 Capture FPS: {cam0_cap_fps:.2f}")
    print(f"Cam 1 Capture FPS: {cam1_cap_fps:.2f}")
    print(f"Total Tracking FPS: {tracking_fps:.2f}")
    print(f"Avg Power: {hw_stats['power']}mW")
    print(f"Avg GPU Load: {hw_stats['gpu_load']}%")
    print(f"Total Detections: {benchmark_stats.total_detections}")
    
    # Save to CSV
    file_exists = os.path.isfile(CSV_OUTPUT)
    fieldnames = ["Test_Type", "Model", "Precision", "Cam0_Cap_FPS", "Cam1_Cap_FPS", "Tracking_FPS", "Avg_GPU_Load_%", "Avg_Power_mW", "Total_Detections"]
    with open(CSV_OUTPUT, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "Test_Type": "LIVE_USB",
            "Model": "yolo11n960",
            "Precision": "FP16",
            "Cam0_Cap_FPS": round(cam0_cap_fps, 2),
            "Cam1_Cap_FPS": round(cam1_cap_fps, 2),
            "Tracking_FPS": round(tracking_fps, 2),
            "Avg_GPU_Load_%": hw_stats['gpu_load'],
            "Avg_Power_mW": hw_stats['power'],
            "Total_Detections": benchmark_stats.total_detections
        })

    print(f"Results appended to: {CSV_OUTPUT}")

if __name__ == '__main__':
    main()
