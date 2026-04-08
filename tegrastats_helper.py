# Backward-compatibility shim — new code should import from src.benchmarking.hardware
# This file is kept so benchmark_master.py and other scripts continue to work.
import subprocess
import time
import re
import os
import signal

class TegrastatsMonitor:
    def __init__(self, interval_ms=1000):
        self.interval = interval_ms
        self.process = None
        self.metrics = []

    def start(self):
        # Clear existing logs if any
        self.metrics = []
        # Run tegrastats in background
        self.process = subprocess.Popen(
            ['tegrastats', '--interval', str(self.interval)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

    def stop(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
            
            # Parse all output collected
            output = self.process.stdout.read()
            self._parse_output(output)
            self.process = None

    def _parse_output(self, output):
        # Example line: RAM 1391/15744MB (lfb 3x4MB) ... CPU 2%@729 ... GPU 0%@306 ... AO 42.5C GPU 43.5C ... POM_5V_IN 3456/3456 ...
        # Note: Orin tegrastats might look slightly different than Xavier/Nano
        lines = output.strip().split('\n')
        for line in lines:
            try:
                # Extract GPU Load (On Orin it's GR3D_FREQ)
                gpu_match = re.search(r'GR3D_FREQ (\d+)%', line)
                gpu_load = int(gpu_match.group(1)) if gpu_match else 0
                
                # Extract Temperature (GPU) - gpu@XX.XXXC
                temp_match = re.search(r'gpu@([\d\.]+)C', line)
                temp = float(temp_match.group(1)) if temp_match else 0.0
                
                # Extract Power - VDD_IN XXXXmW/XXXXmW
                power_match = re.search(r'VDD_IN (\d+)mW/(\d+)', line)
                power = int(power_match.group(1)) if power_match else 0
                
                self.metrics.append({
                    'gpu_load': gpu_load,
                    'temp': temp,
                    'power': power
                })
            except Exception as e:
                continue

    def get_averages(self):
        if not self.metrics:
            return {'gpu_load': 0, 'temp': 0, 'power': 0}
        
        avg_gpu = sum(m['gpu_load'] for m in self.metrics) / len(self.metrics)
        avg_temp = sum(m['temp'] for m in self.metrics) / len(self.metrics)
        avg_power = sum(m['power'] for m in self.metrics) / len(self.metrics)
        
        return {
            'gpu_load': round(avg_gpu, 2),
            'temp': round(avg_temp, 1),
            'power': round(avg_power, 0)
        }

if __name__ == "__main__":
    # Test
    monitor = TegrastatsMonitor()
    print("Starting tegrastats for 5 seconds...")
    monitor.start()
    time.sleep(5)
    monitor.stop()
    print("Averages:", monitor.get_averages())
