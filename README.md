# Driver Monitoring System (DMS) – Prototype

## Overview
This repository contains a basic CPU-runnable Driver Monitoring System (DMS) prototype built on a short driver-facing video.  
The system detects the driver’s face, extracts eye regions, and raises a simple alertness warning when the face is missing or eyes are missing/closed for a configurable number of consecutive frames.

This is an execution-focused prototype, prioritizing clarity and correctness over complexity.

---

## Features Implemented

- **Face detection per frame**
- **Eye region extraction** from detected face
- **Simple alertness cue**
  - Alert triggered if:
    - Face is not detected for `N` consecutive frames, or
    - Eyes are not visible/closed for `N` consecutive frames
- **Performance metrics**
  - End-to-end latency per frame (milliseconds)
  - Approximate FPS over the video
- **CPU-only execution**
  - No GPU or specialized hardware required

---

## How to Run

Install all dependencies and then run
```bash
python dms.py