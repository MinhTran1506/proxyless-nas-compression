"""
Real-time inference demo using webcam or video file
Demonstrates the quantized model running on edge device (CPU)
"""

import torch
import torch.nn as nn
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

from phase1_nas.train_searched_model import DiscoveredModel
import json


class RealtimeInference:
    """Real-time inference with FPS tracking"""
    
    def __init__(self, model_path, architecture_path, device='cpu'):
        self.device = torch.device(device)
        self.save_video = True
        # Load architecture
        with open(architecture_path, 'r') as f:
            architecture = json.load(f)
        
        # Load model
        print(f"Loading model from {model_path}...")
        try:
            # Try loading as quantized model
            self.model = torch.load(model_path, map_location=self.device)
            print("Loaded quantized model")
            self.is_quantized = True
        except:
            # Load as normal model
            self.model = DiscoveredModel(architecture, num_classes=10)
            checkpoint = torch.load(model_path, map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            print("Loaded FP32 model")
            self.is_quantized = False
        
        self.model.to(self.device)
        self.model.eval()
        
        # CIFAR-10 classes
        self.classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']
        
        # Normalization parameters
        self.mean = np.array([0.4914, 0.4822, 0.4465])
        self.std = np.array([0.2023, 0.1994, 0.2010])
        
        # FPS tracking
        self.fps_history = []
        self.max_history = 30
    
    def preprocess_frame(self, frame):
        """Preprocess frame for model input"""
        # Resize to 32x32
        img = cv2.resize(frame, (32, 32))
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Normalize with CIFAR-10 mean/std
        img = (img - self.mean) / self.std
        
        # Convert to tensor and add batch dimension
        img = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
        
        return img.to(self.device)
    
    def predict(self, frame):
        """Run inference on frame"""
        # Preprocess
        img_tensor = self.preprocess_frame(frame)
        
        # Inference
        start_time = time.time()
        with torch.no_grad():
            output = self.model(img_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        inference_time = (time.time() - start_time) * 1000  # ms
        
        # Get results
        class_idx = predicted.item()
        class_name = self.classes[class_idx]
        conf_value = confidence.item()
        
        return class_name, conf_value, inference_time
    
    def draw_info(self, frame, class_name, confidence, fps, inference_time):
        """Draw prediction and stats on frame"""
        height, width = frame.shape[:2]
        
        # Create info panel
        panel_height = 150
        panel = np.zeros((panel_height, width, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)  # Dark background
        
        # Model type
        model_type = "INT8 Quantized" if self.is_quantized else "FP32"
        cv2.putText(panel, f"Model: {model_type}", (10, 30),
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
    
    def run_webcam(self, camera_id=0):
        """Run inference on webcam"""
        print(f"Starting webcam {camera_id}...")
        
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
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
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
                
                # Draw info
                display_frame = self.draw_info(frame, class_name, confidence, fps, inference_time)
                
                # Show frame
                cv2.imshow('Real-time Inference Demo - Press Q to quit', display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    filename = f'screenshot_{int(time.time())}.jpg'
                    cv2.imwrite(filename, display_frame)
                    print(f"Screenshot saved: {filename}")
                
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"Error during capture: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        print(f"\nSession ended. Processed {frame_count} frames")
    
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
        
        # === CREATE OUTPUT VIDEO ===
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = f"output_quantized_demo_{timestamp}.mp4"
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
            
            # Draw overlay
            display_frame = self.draw_info(frame, class_name, confidence, fps_display, inference_time)
            
            # Write to output video
            self.writer.write(display_frame)
            
            # Print progress
            frame_count += 1
            if frame_count % 50 == 0 or frame_count == total_frames:
                print(f"  Processed {frame_count}/{total_frames} frames | "
                      f"FPS: {fps_display:.1f} | Latency: {inference_time:.1f}ms")
        
        # Cleanup
        cap.release()
        self.writer.release()
        
        print(f"\nDONE! Output video saved as:\n   {output_path}")
        print(f"   Average FPS: {fps_display:.1f} | Final latency: {inference_time:.1f}ms")
    
    def benchmark_mode(self, num_iterations=1000):
        """Run benchmark without display"""
        print(f"Running benchmark ({num_iterations} iterations)...")
        
        # Create dummy frame
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        latencies = []
        
        for i in range(num_iterations):
            _, _, inference_time = self.predict(dummy_frame)
            latencies.append(inference_time)
            
            if (i + 1) % 100 == 0:
                print(f"  Progress: {i+1}/{num_iterations}")
        
        latencies = np.array(latencies)
        
        print("\nBenchmark Results:")
        print(f"  Mean latency: {np.mean(latencies):.2f} ms")
        print(f"  Median latency: {np.median(latencies):.2f} ms")
        print(f"  Std latency: {np.std(latencies):.2f} ms")
        print(f"  Min latency: {np.min(latencies):.2f} ms")
        print(f"  Max latency: {np.max(latencies):.2f} ms")
        print(f"  P95 latency: {np.percentile(latencies, 95):.2f} ms")
        print(f"  P99 latency: {np.percentile(latencies, 99):.2f} ms")
        print(f"  Average FPS: {1000.0/np.mean(latencies):.2f}")


def main():
    parser = argparse.ArgumentParser(description='Real-time Inference Demo')
    parser.add_argument('--model', type=str, 
                       default='checkpoints/quantized/Model_NAS_Final_INT8.pth',
                       help='Path to model')
    parser.add_argument('--arch', type=str,
                       default='results/architectures/discovered_architecture.json',
                       help='Path to architecture JSON')
    parser.add_argument('--source', type=str, default='webcam',
                       help='Source: webcam, video path, or benchmark')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera ID for webcam')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device: cpu or cuda')
    
    args = parser.parse_args()
    
    print("="*60)
    print("Real-time Inference Demo")
    print("="*60)

    # Initialize
    demo = RealtimeInference(args.model, args.arch, args.device)
    
    # Run based on source
    if args.source == 'webcam':
        demo.run_webcam(args.camera)
    elif args.source == 'benchmark':
        demo.benchmark_mode()
    else:
        # Assume video file path
        demo.run_video(args.source)


if __name__ == '__main__':
    main()