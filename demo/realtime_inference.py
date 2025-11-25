"""
Real-time inference demo using webcam or video file
Demonstrates the quantized ONNX model running on edge device (CPU)
"""

import os
os.environ['DISPLAY'] = ':0'                     # Force DISPLAY
os.environ['LIBGL_ALWAYS_INDIRECT'] = '1'        # Already set, but repeat
import cv2
import numpy as np
import time
import argparse
from pathlib import Path
import sys
import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

try:
    import onnxruntime as ort
except ImportError:
    print("Error: ONNX Runtime not installed. Please install with: pip install onnxruntime")
    sys.exit(1)


class RealtimeInference:
    """Real-time inference with FPS tracking using ONNX Runtime"""
    
    def __init__(self, onnx_model_path, device='cpu'):
        self.device = device.lower()
        self.save_video = True
        
        # Configure ONNX Runtime session
        session_options = ort.SessionOptions()
        
        # Optimize for performance
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = 1  # Single thread for better latency
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        
        # Set execution providers based on device
        if self.device == 'cuda':
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']
        
        # Load ONNX model
        print(f"Loading ONNX model from {onnx_model_path}...")
        try:
            self.session = ort.InferenceSession(
                onnx_model_path, 
                sess_options=session_options,
                providers=providers
            )
            print(f"✓ ONNX model loaded successfully")
            print(f"  Execution providers: {self.session.get_providers()}")
            print(f"  Using: {self.session.get_providers()[0]}")
        except Exception as e:
            print(f"Error loading ONNX model: {e}")
            raise
        
        # Get input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        print(f"  Input: {self.input_name}, Shape: {input_shape}")
        print(f"  Output: {self.output_name}")
        
        # CIFAR-10 classes
        self.classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']
        
        # Normalization parameters
        self.mean = np.array([0.4914, 0.4822, 0.4465])
        self.std = np.array([0.2023, 0.1994, 0.2010])
        
        # Benchmark statistics
        self.benchmark_data = {
            'frame_count': 0,
            'latencies': [],
            'fps_values': [],
            'confidences': [],
            'predictions': [],
            'start_time': None,
            'end_time': None
        }
        
        # FPS tracking for display
        self.fps_history = []
        self.max_history = 30
    
    def preprocess_frame(self, frame):
        """Preprocess frame for ONNX model input"""
        # Resize to 32x32
        img = cv2.resize(frame, (32, 32))
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Normalize with CIFAR-10 mean/std
        img = (img - self.mean) / self.std
        
        # Convert to CHW format and add batch dimension
        img = np.transpose(img, (2, 0, 1))  # HWC to CHW
        img = np.expand_dims(img, axis=0)   # Add batch dimension
        
        return img.astype(np.float32)
    
    def predict(self, frame):
        """Run ONNX inference on frame"""
        # Preprocess
        img_array = self.preprocess_frame(frame)
        
        # Inference
        start_time = time.perf_counter()
        
        # Run ONNX inference
        outputs = self.session.run([self.output_name], {self.input_name: img_array})
        logits = outputs[0]
        
        # Apply softmax and get predictions
        probabilities = self.softmax(logits)
        confidence = np.max(probabilities)
        predicted = np.argmax(probabilities)
        
        inference_time = (time.perf_counter() - start_time) * 1000  # ms
        
        # Get results
        class_idx = predicted
        class_name = self.classes[class_idx]
        conf_value = confidence
        
        return class_name, conf_value, inference_time
    
    def softmax(self, x):
        """Compute softmax values for predictions"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def draw_info(self, frame, class_name, confidence, fps, inference_time):
        """Draw prediction and stats on frame"""
        height, width = frame.shape[:2]
        
        # Create info panel
        panel_height = 150
        panel = np.zeros((panel_height, width, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)  # Dark background
        
        # Model type
        model_type = "ONNX INT8 Quantized"
        cv2.putText(panel, f"Model: {model_type}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Device info
        device_info = f"Device: {self.device.upper()}"
        cv2.putText(panel, device_info, (width - 200, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Prediction
        color = (0, 255, 0) if confidence > 0.5 else (0, 165, 255)
        cv2.putText(panel, f"Prediction: {class_name}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Confidence
        cv2.putText(panel, f"Confidence: {confidence*100:.1f}%", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # FPS and latency
        cv2.putText(panel, f"FPS: {fps:.1f}", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(panel, f"Latency: {inference_time:.1f}ms", (200, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Combine frame and panel
        combined = np.vstack([frame, panel])
        
        return combined
    
    def print_benchmark_summary(self):
        """Print comprehensive benchmark statistics"""
        if not self.benchmark_data['latencies']:
            print("No benchmark data collected")
            return
        
        latencies = np.array(self.benchmark_data['latencies'])
        confidences = np.array(self.benchmark_data['confidences'])
        fps_values = np.array(self.benchmark_data['fps_values'])
        
        total_duration = self.benchmark_data['end_time'] - self.benchmark_data['start_time']
        
        print("\n" + "="*70)
        print("📊 REAL-TIME INFERENCE BENCHMARK SUMMARY")
        print("="*70)
        
        print(f"\n📈 PERFORMANCE STATISTICS:")
        print(f"  Total Frames Processed: {self.benchmark_data['frame_count']:,}")
        print(f"  Total Duration: {total_duration:.2f} seconds")
        print(f"  Overall Average FPS: {self.benchmark_data['frame_count'] / total_duration:.2f}")
        
        print(f"\n⏱️  LATENCY (Lower is Better):")
        print(f"  Average: {np.mean(latencies):.2f} ms")
        print(f"  Median: {np.median(latencies):.2f} ms")
        print(f"  Minimum: {np.min(latencies):.2f} ms")
        print(f"  Maximum: {np.max(latencies):.2f} ms")
        print(f"  Std Dev: {np.std(latencies):.2f} ms")
        print(f"  95th Percentile: {np.percentile(latencies, 95):.2f} ms")
        print(f"  99th Percentile: {np.percentile(latencies, 99):.2f} ms")
        
        print(f"\n🎯 CONFIDENCE STATISTICS:")
        print(f"  Average Confidence: {np.mean(confidences)*100:.2f}%")
        print(f"  Median Confidence: {np.median(confidences)*100:.2f}%")
        print(f"  Minimum Confidence: {np.min(confidences)*100:.2f}%")
        print(f"  Maximum Confidence: {np.max(confidences)*100:.2f}%")
        print(f"  Std Dev: {np.std(confidences)*100:.2f}%")
        
        # Confidence distribution
        high_conf = np.sum(confidences >= 0.7) / len(confidences) * 100
        medium_conf = np.sum((confidences >= 0.3) & (confidences < 0.7)) / len(confidences) * 100
        low_conf = np.sum(confidences < 0.3) / len(confidences) * 100
        
        print(f"\n📊 CONFIDENCE DISTRIBUTION:")
        print(f"  High (≥70%): {high_conf:.1f}%")
        print(f"  Medium (30-70%): {medium_conf:.1f}%")
        print(f"  Low (<30%): {low_conf:.1f}%")
        
        print(f"\n🔄 THROUGHPUT:")
        print(f"  Average FPS: {np.mean(fps_values):.2f}")
        print(f"  Peak FPS: {np.max(fps_values):.2f}")
        print(f"  Minimum FPS: {np.min(fps_values):.2f}")
        
        # Prediction distribution
        if self.benchmark_data['predictions']:
            from collections import Counter
            pred_counts = Counter(self.benchmark_data['predictions'])
            total_preds = len(self.benchmark_data['predictions'])
            
            print(f"\n🎭 PREDICTION DISTRIBUTION:")
            for class_name in self.classes:
                count = pred_counts.get(class_name, 0)
                percentage = (count / total_preds) * 100
                print(f"  {class_name:>12}: {count:>4} ({percentage:5.1f}%)")
        
        print(f"\n💾 MEMORY USAGE:")
        try:
            import psutil
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            print(f"  Process Memory: {memory_mb:.1f} MB")
        except ImportError:
            print("  Memory info: Install 'psutil' for memory statistics")
        
        print("="*70)
    
    def run_webcam(self, camera_id=0):
        """Run inference on webcam"""
        print(f"Starting webcam {camera_id}...")
        
        # Initialize benchmark data
        self.benchmark_data = {
            'frame_count': 0,
            'latencies': [],
            'fps_values': [],
            'confidences': [],
            'predictions': [],
            'start_time': time.time(),
            'end_time': None
        }
        
        # Try different camera backends in order of reliability
        backends = [
            cv2.CAP_DSHOW,  # DirectShow (Windows)
            cv2.CAP_MSMF,   # Microsoft Media Foundation
            cv2.CAP_ANY     # Auto-detect
        ]
        
        cap = None
        successful_backend = None
        
        for backend in backends:
            try:
                print(f"Trying backend: {backend}...")
                cap = cv2.VideoCapture(camera_id, backend)
                
                # Set some properties to help initialization
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1920)
                cap.set(cv2.CAP_PROP_FPS, 30)
                
                # Test if camera works by reading a frame
                if cap.isOpened():
                    print(f"  Camera opened with backend {backend}, testing frame capture...")
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        print(f"✓ Successfully captured frame with backend {backend}")
                        successful_backend = backend
                        break
                    else:
                        print(f"  Could not capture frame with backend {backend}")
                        cap.release()
                else:
                    print(f"  Failed to open with backend {backend}")
                    if cap:
                        cap.release()
            except Exception as e:
                print(f"  Error with backend {backend}: {e}")
                if cap:
                    cap.release()
                continue
        
        if not cap or not successful_backend:
            # Try different camera indices
            print("Trying different camera indices...")
            for cam_id in [0, 1, 700, 1000]:
                try:
                    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret:
                            print(f"✓ Found camera at index {cam_id}")
                            camera_id = cam_id
                            successful_backend = cv2.CAP_DSHOW
                            break
                    if cap:
                        cap.release()
                except:
                    continue
        
        if not cap or not successful_backend:
            print("Error: Could not open any camera")
            print("\nTroubleshooting steps:")
            print("1. Check if camera is being used by another app (Zoom, Teams, etc.)")
            print("2. Try running Windows Camera app to test your camera")
            print("3. Update your camera drivers")
            print("4. Try running with --source benchmark to test model without camera")
            return
        
        print(f"Camera successfully initialized! Backend: {successful_backend}, Index: {camera_id}")
        print("Press 'q' to quit, 's' to save screenshot")
        
        frame_count = 0
        fps = 0
        last_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame - camera may have disconnected")
                    break
                
                # Run inference
                class_name, confidence, inference_time = self.predict(frame)
                
                # Calculate FPS
                current_time = time.time()
                fps = 1.0 / (current_time - last_time) if (current_time - last_time) > 0 else 0
                last_time = current_time
                
                # Collect benchmark data
                self.benchmark_data['frame_count'] += 1
                self.benchmark_data['latencies'].append(inference_time)
                self.benchmark_data['fps_values'].append(fps)
                self.benchmark_data['confidences'].append(confidence)
                self.benchmark_data['predictions'].append(class_name)
                
                # Draw info
                display_frame = self.draw_info(frame, class_name, confidence, fps, inference_time)
                
                # Show frame
                cv2.imshow('Real-time ONNX Inference Demo - Press Q to quit', display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    filename = f'screenshot_onnx_{int(time.time())}.jpg'
                    cv2.imwrite(filename, display_frame)
                    print(f"Screenshot saved: {filename}")
                
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"Error during capture: {e}")
        finally:
            # Record end time
            self.benchmark_data['end_time'] = time.time()
            
            cap.release()
            cv2.destroyAllWindows()
        
        print(f"\nSession ended. Processed {frame_count} frames")
        
        # Print comprehensive benchmark summary
        self.print_benchmark_summary()
    
    def run_video(self, video_path):
        print(f"Processing video: {video_path}")
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return
        
        fps_in = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video: {width}x{height} @ {fps_in:.2f} FPS, {total_frames} frames")
        
        # Initialize benchmark data for video
        self.benchmark_data = {
            'frame_count': 0,
            'latencies': [],
            'fps_values': [],
            'confidences': [],
            'predictions': [],
            'start_time': time.time(),
            'end_time': None
        }
        
        # === CREATE OUTPUT VIDEO ===
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = f"output_onnx_demo_{timestamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # Panel adds 150px height
        out_height = height + 150
        self.writer = cv2.VideoWriter(output_path, fourcc, 30.0, (width, out_height))
        print(f"Saving result → {output_path}")
        
        frame_count = 0
        fps_display = 0.0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            class_name, confidence, inference_time = self.predict(frame)
            
            # Update FPS (smoothed)
            self.fps_history.append(1000.0 / inference_time if inference_time > 0 else 0)
            if len(self.fps_history) > self.max_history:
                self.fps_history.pop(0)
            fps_display = np.mean(self.fps_history)
            
            # Collect benchmark data
            self.benchmark_data['frame_count'] += 1
            self.benchmark_data['latencies'].append(inference_time)
            self.benchmark_data['fps_values'].append(fps_display)
            self.benchmark_data['confidences'].append(confidence)
            self.benchmark_data['predictions'].append(class_name)
            
            # Draw overlay
            display_frame = self.draw_info(frame, class_name, confidence, fps_display, inference_time)
            
            # Write to output video
            self.writer.write(display_frame)
            
            # Print progress
            frame_count += 1
            if frame_count % 50 == 0 or frame_count == total_frames:
                print(f"  Processed {frame_count}/{total_frames} frames | "
                      f"FPS: {fps_display:.1f} | Latency: {inference_time:.1f}ms")
        
        # Record end time and print summary
        self.benchmark_data['end_time'] = time.time()
        
        # Cleanup
        cap.release()
        self.writer.release()
        
        print(f"\nDONE! Output video saved as:\n   {output_path}")
        print(f"   Average FPS: {fps_display:.1f} | Final latency: {inference_time:.1f}ms")
        
        # Print benchmark summary for video
        self.print_benchmark_summary()
    
    def benchmark_mode(self, num_iterations=1000):
        """Run benchmark without display"""
        print(f"Running ONNX benchmark ({num_iterations} iterations)...")
        
        # Create dummy frame
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Initialize benchmark data
        self.benchmark_data = {
            'frame_count': 0,
            'latencies': [],
            'fps_values': [],
            'confidences': [],
            'predictions': [],
            'start_time': time.time(),
            'end_time': None
        }
        
        # Warmup
        print("Running warmup...")
        for _ in range(100):
            self.predict(dummy_frame)
        
        print("Starting benchmark...")
        for i in range(num_iterations):
            class_name, confidence, inference_time = self.predict(dummy_frame)
            
            # Collect benchmark data
            self.benchmark_data['frame_count'] += 1
            self.benchmark_data['latencies'].append(inference_time)
            self.benchmark_data['fps_values'].append(1000.0 / inference_time)
            self.benchmark_data['confidences'].append(confidence)
            self.benchmark_data['predictions'].append(class_name)
            
            if (i + 1) % 100 == 0:
                print(f"  Progress: {i+1}/{num_iterations}")
        
        # Record end time
        self.benchmark_data['end_time'] = time.time()
        
        # Print comprehensive benchmark summary
        self.print_benchmark_summary()


def main():
    parser = argparse.ArgumentParser(description='Real-time ONNX Inference Demo')
    parser.add_argument('--model', type=str, 
                       default='checkpoints/onnx/Model_NAS_Final_INT8.onnx',
                       help='Path to ONNX model')
    parser.add_argument('--source', type=str, default='webcam',
                       help='Source: webcam, video path, or benchmark')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera ID for webcam')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device: cpu or cuda')
    
    args = parser.parse_args()
    
    print("="*60)
    print("Real-time ONNX Inference Demo")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"Source: {args.source}")
    print("="*60)

    # Check if ONNX model exists
    if not os.path.exists(args.model):
        print(f"Error: ONNX model not found at {args.model}")
        print("\nAvailable ONNX models:")
        onnx_dir = "checkpoints/onnx"
        if os.path.exists(onnx_dir):
            for file in os.listdir(onnx_dir):
                if file.endswith('.onnx'):
                    print(f"  - {os.path.join(onnx_dir, file)}")
        return

    # Initialize ONNX inference
    demo = RealtimeInference(args.model, args.device)
    
    # Run based on source
    if args.source == 'webcam':
        demo.run_webcam(args.camera)
    elif args.source == 'benchmark':
        demo.benchmark_mode()
    else:
        # Assume video file path
        if os.path.exists(args.source):
            demo.run_video(args.source)
        else:
            print(f"Error: Video file not found at {args.source}")


if __name__ == '__main__':
    main()