#!/usr/bin/env python3
"""
Table Occupancy Detection using YOLOv8.

This script processes a video, detects people, and monitors a manually selected
region of interest representing a table. It logs events when the table becomes
empty or occupied, calculates the average time between a table becoming empty and
the next approach, and saves an output video with visual feedback.
"""

import argparse
import time
import pandas as pd
import cv2
import numpy as np
import torch
from ultralytics import YOLO


# Configuration (adjustable via command line)
DEFAULT_MODEL = "yolov8m.pt"        
PERSON_CLASS_ID = 0
CONF_THRESH = 0.4                   
BB_INSIDE_RATIO_THRESH = 0.7        # Person considered at table if >% of its bbox is inside ROI
STATE_CHANGE_INTERVAL = 1           # Time window for state smoothing
DEBUG_BOXES = False                 # Draw all person boxes for debugging if True


def select_table_roi(video_path):
    """Open the first frame and let the user select a rectangle ROI."""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("Cannot read video frame for ROI selection.")

    roi = cv2.selectROI("Select Table ROI", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select Table ROI")

    if roi == (0, 0, 0, 0):
        raise RuntimeError("ROI selection cancelled.")

    return roi  # (x, y, w, h)


def bbox_inside_roi_ratio(bbox, roi):
    """
    Compute the ratio of the bounding box area that lies inside the ROI.
    bbox: (x1, y1, x2, y2)
    roi: (x, y, w, h)
    Returns a float in [0, 1].
    """
    rx, ry, rw, rh = roi
    roi_rect = (rx, ry, rx + rw, ry + rh)

    # Intersection rectangle
    x1 = max(bbox[0], roi_rect[0])
    y1 = max(bbox[1], roi_rect[1])
    x2 = min(bbox[2], roi_rect[2])
    y2 = min(bbox[3], roi_rect[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

    if bbox_area == 0:
        return 0.0

    return inter_area / bbox_area


def person_overlaps_roi(detections, roi, inside_ratio_thresh):
    """
    Check if any detected person's bounding box has a sufficiently large portion inside the ROI.
    detections: list of (x1, y1, x2, y2, conf)
    roi: (x, y, w, h)
    Returns True if at least one person meets the condition.
    """
    for x1, y1, x2, y2, _ in detections:
        bbox = (x1, y1, x2, y2)
        ratio = bbox_inside_roi_ratio(bbox, roi)

        if ratio > inside_ratio_thresh:
            return True

    return False


def draw_roi(frame, roi, state):
    """Draw the ROI rectangle with color based on state."""
    x, y, w, h = roi
    color = (0, 255, 0) if state == 'empty' else (0, 0, 255)  # BGR
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, state.upper(), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def draw_debug_boxes(frame, detections):
    """Draw all detected person bounding boxes (for debugging)."""
    for x1, y1, x2, y2, conf in detections:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 1)
        cv2.putText(frame, f"{conf:.2f}", (int(x1), int(y1)-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)


def process_video(video_path, roi, args):
    """Process video, detect people, log events, compute statistics, and produce output video."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Prepare output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('results/output.mp4', fourcc, fps, (width, height))

    # Load YOLO model (downloads automatically on first use)
    print(f"Loading model {args.model}...")
    model = YOLO(args.model)

    # Determine device (GPU if available)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device.upper()}")
    model.to(device)

    # Event logging
    events = []                    # list of (timestamp_seconds, event_type)
    current_state = 'empty'        # initial assumption
    last_state_change = 0.0

    # For state smoothing: store occupancy decisions per frame over time window
    frame_occupancy_history = []    # list of (timestamp, occupied_flag)
    decision_interval = args.STATE_CHANGE_INTERVAL
    last_decision_time = 0.0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps

        # Run YOLO detection on the frame
        results = model(frame, classes=[PERSON_CLASS_ID],
                        conf=args.conf_thresh, verbose=False)[0]
        detections = []
        if results.boxes is not None:
            for box in results.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                detections.append((x1, y1, x2, y2, conf))

        # Determine occupancy for this single frame using the inside-ratio criteria
        occupied_frame = person_overlaps_roi(detections, roi, args.inside_ratio_thresh)

        # Store frame decision for smoothing
        frame_occupancy_history.append((timestamp, occupied_frame))

        # Periodically decide the final occupancy based on majority over interval
        if timestamp - last_decision_time >= decision_interval:
            start_time = last_decision_time
            end_time = timestamp
            votes = [occ for (ts, occ) in frame_occupancy_history
                     if start_time <= ts <= end_time]

            if votes:
                majority_occupied = sum(votes) > len(votes) / 2

                # Update state if changed
                new_state = 'occupied' if majority_occupied else 'empty'
                if new_state != current_state:
                    events.append((timestamp, new_state))
                    current_state = new_state
                    last_state_change = timestamp

            # Clear history up to current time (keep last few for next window)
            frame_occupancy_history = [(ts, occ) for ts, occ in frame_occupancy_history
                                       if ts > end_time - decision_interval]
            last_decision_time = timestamp

        # Draw ROI and state on frame
        draw_roi(frame, roi, current_state)

        # Optional: draw all person bounding boxes for debug
        if args.debug_boxes:
            draw_debug_boxes(frame, detections)

        out.write(frame)

        # Print progress every 100 frames
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx}/{total_frames} frames")

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Compute statistics
    if not events:
        print("No events detected.")
        return None

    # Convert events to DF
    df_events = pd.DataFrame(events, columns=['timestamp', 'event'])

    # For each 'empty' event, find the next 'occupied' event after it
    empty_times = df_events[df_events['event'] == 'empty']['timestamp'].tolist()
    occupied_times = df_events[df_events['event'] == 'occupied']['timestamp'].tolist()

    approach_intervals = []
    for empty_ts in empty_times:
        future_occ = [occ for occ in occupied_times if occ > empty_ts]
        if future_occ:
            approach_intervals.append(future_occ[0] - empty_ts)

    if approach_intervals:
        avg_interval = sum(approach_intervals) / len(approach_intervals)
        print(f"Average time between table becoming empty and next approach: {avg_interval:.2f} seconds")
        print(f"Number of cycles considered: {len(approach_intervals)}")
    else:
        print("No complete empty->occupied cycles found.")
        avg_interval = None

    # Save events to CSV
    df_events.to_csv('results/events.csv', index=False)
    print("Events saved to events.csv")

    return avg_interval


# Cmd interface
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Table occupancy detection from video.")
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="YOLO model name (e.g., yolov8n.pt, yolov8m.pt)")
    parser.add_argument("--conf_thresh", type=float, default=CONF_THRESH,
                        help="Confidence threshold for person detection")
    parser.add_argument("--inside_ratio_thresh", type=float, default=BB_INSIDE_RATIO_THRESH,
                        help="Threshold for fraction of person's bounding box inside ROI to consider 'at table'")
    parser.add_argument("--STATE_CHANGE_INTERVAL", type=float, default=STATE_CHANGE_INTERVAL,
                        help="Time window (seconds) for state smoothing")
    parser.add_argument("--debug_boxes", action="store_true",
                        help="Draw all detected person bounding boxes (debug)")
    args = parser.parse_args()

    # Select ROI interactively
    roi = select_table_roi(args.video)
    print(f"ROI selected: {roi}")

    # Process video
    avg_time = process_video(args.video, roi, args)

    if avg_time is not None:
        with open("results/result.txt", "w") as f:
            f.write(f"Average approach time: {avg_time:.2f} seconds\n")
        print("Result written to result.txt")