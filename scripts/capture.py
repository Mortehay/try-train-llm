#!/usr/bin/env python3
import cv2
import time
import os
import argparse
import requests

def parse_args():
    parser = argparse.ArgumentParser(description="Antigravity Vision Stream Ingestion Engine")
    parser.add_argument("--source", type=str, default="laptop", choices=["laptop", "external"], help="Camera source type")
    parser.add_argument("--url", type=str, default="", help="HTTP URL for external Arduino/ESP32 MJPEG stream")
    parser.add_argument("--duration", type=int, default=5, help="Duration of stream capture in seconds")
    parser.add_argument("--fps", type=int, default=2, help="Frames per second to extract")
    parser.add_argument("--output", type=str, default="./workspace/frames", help="Target frame directory")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    
    frame_interval = 1.0 / args.fps
    start_time = time.time()
    last_frame_time = start_time
    frame_count = 0
    
    print(f"[*] Antigravity initializing {args.source} capture pipeline...")
    
    if args.source == "laptop":
        # Native Linux Video4Linux backend on Ubuntu
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    else:
        if not args.url:
            print("[!] Error: --url is required for external streams.")
            return
        cap = cv2.VideoCapture(args.url)

    if not cap.isOpened():
        print("[!] Error: Could not open video source.")
        return

    try:
        while (time.time() - start_time) < args.duration:
            ret, frame = cap.read()
            if not ret:
                break
                
            current_time = time.time()
            if (current_time - last_frame_time) >= frame_interval:
                # Downscale resolution to protect RAM limits (ideal for small vision processing)
                processed_frame = cv2.resize(frame, (384, 384))
                
                frame_filename = os.path.join(args.output, f"frame_{frame_count:04d}.jpg")
                cv2.imwrite(frame_filename, processed_frame)
                
                last_frame_time = current_time
                frame_count += 1
                print(f"[+] Captured frame {frame_count} saved to {frame_filename}")
                
    finally:
        cap.release()
        print(f"[*] Pipeline closed. Total frames preserved: {frame_count}")

if __name__ == "__main__":
    main()