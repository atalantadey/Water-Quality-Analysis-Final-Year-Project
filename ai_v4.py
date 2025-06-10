import cv2
import numpy as np
import time
import csv
import pygame
from collections import deque

# Set up video stream from ESP32 CAM
stream_url = 'http://192.168.1.3/stream'
cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

# Initialize background subtractor
bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=20, varThreshold=7, detectShadows=True)

# Initialize pygame for sound alerts
pygame.mixer.init()
try:
    alert_sound = pygame.mixer.Sound('alert.wav')
except FileNotFoundError:
    print("Warning: alert.wav not found. Sound alerts disabled.")
    alert_sound = None

# Thresholds for particle classification
MIN_AREA = 5
CONTAMINANT_AREA = 10
CONTAMINANT_CIRCULARITY = 0.4
CONTAMINANT_INTENSITY = 100
MAX_CONTAMINANTS = 4

# Particle tracking variables
particle_id = 0
tracked_particles = {}  # {id: (centroid, area, circularity, intensity)}
max_distance = 20  # Max distance to match particles across frames

# Data logging setup
csv_file = open('particle_data.csv', 'a', newline='')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(['Timestamp', 'Contaminants', 'Area', 'Circularity', 'Intensity', 'Region'])

# Region definitions (quadrants)
h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
regions = [
    (0, h // 2, 0, w // 2),  # Top-left
    (0, h // 2, w // 2, w),  # Top-right
    (h // 2, h, 0, w // 2),  # Bottom-left
    (h // 2, h, w // 2, w)  # Bottom-right
]

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Optional: Reduce resolution for performance
    # frame = cv2.resize(frame, (320, 240))

    # Convert to grayscale and apply adaptive thresholding
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    # Apply background subtraction
    fg_mask = bg_subtractor.apply(gray)
    fg_mask = cv2.bitwise_and(fg_mask, thresh)
    # Find contours
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contaminant_count = 0
    sizes = []
    circularities = []
    intensities = []
    region_counts = [0] * 4  # Contaminants per quadrant
    new_particles = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > MIN_AREA:
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * (area / (perimeter ** 2)) if perimeter > 0 else 0

            # Calculate centroid
            M = cv2.moments(contour)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                continue

            # Calculate intensity
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [contour], -1, 255, -1)
            mean_val = cv2.mean(gray, mask=mask)[0]

            # Determine region
            region_idx = 0
            if cx > w // 2 and cy < h // 2:
                region_idx = 1
            elif cx < w // 2 and cy > h // 2:
                region_idx = 2
            elif cx > w // 2 and cy > h // 2:
                region_idx = 3

            # Classify as contaminant
            is_contaminant = area > CONTAMINANT_AREA or circularity < CONTAMINANT_CIRCULARITY or mean_val > CONTAMINANT_INTENSITY
            if is_contaminant:
                contaminant_count += 1
                region_counts[region_idx] += 1
                cv2.drawContours(frame, [contour], -1, (0, 0, 255), 2)  # Red for contaminants
            else:
                cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)  # Green for safe

            # Track particle
            matched = False
            for pid, (prev_centroid, _, _, _) in list(tracked_particles.items()):
                dist = np.sqrt((cx - prev_centroid[0]) ** 2 + (cy - prev_centroid[1]) ** 2)
                if dist < max_distance:
                    tracked_particles[pid] = ((cx, cy), area, circularity, mean_val)
                    cv2.putText(frame, f"ID: {pid}", (cx, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    matched = True
                    break
            if not matched:
                tracked_particles[particle_id] = ((cx, cy), area, circularity, mean_val)
                cv2.putText(frame, f"ID: {particle_id}", (cx, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                            1)
                particle_id += 1

            # Log data
            csv_writer.writerow([time.time(), is_contaminant, area, circularity, mean_val, region_idx])

            sizes.append(area)
            circularities.append(circularity)
            intensities.append(mean_val)

    # Remove stale particles
    tracked_particles = {pid: data for pid, data in tracked_particles.items() if any(
        np.sqrt((data[0][0] - cx) ** 2 + (data[0][1] - cy) ** 2) < max_distance for cx, cy in
        [(M['m10'] / M['m00'], M['m01'] / M['m00']) for c in contours if
         cv2.contourArea(c) > MIN_AREA and cv2.moments(c)['m00'] != 0])}

    # Draw histogram
    if sizes:
        hist, bins = np.histogram(sizes, bins=10, range=(0, 500))
        for i, h in enumerate(hist):
            cv2.rectangle(frame, (i * 20, frame.shape[0] - int(h / 5)), ((i + 1) * 20, frame.shape[0]), (255, 255, 0),
                          -1)

    # Determine water status
    status = "Not Drinkable" if contaminant_count > MAX_CONTAMINANTS else "Drinkable"
    color = (0, 0, 255) if status == "Not Drinkable" else (0, 255, 0)

    # Sound alert for critical contamination
    if alert_sound and contaminant_count > MAX_CONTAMINANTS * 2:
        alert_sound.play()

    # Display stats
    avg_size = np.mean(sizes) if sizes else 0
    avg_circularity = np.mean(circularities) if circularities else 0
    avg_intensity = np.mean(intensities) if intensities else 0
    cv2.putText(frame, f"Water Status: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)
    cv2.putText(frame, f"Contaminants: {contaminant_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255),
                1)
    cv2.putText(frame, f"Avg Size: {avg_size:.0f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    cv2.putText(frame, f"Avg Circularity: {avg_circularity:.2f}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                (255, 255, 255), 1)
    cv2.putText(frame, f"Regions: {region_counts}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.2, (255, 255, 255), 1)

    # Show frame
    cv2.imshow('Water Quality Analysis', frame)

    # Print to terminal
    print(
        f"Time: {time.time():.2f}, Contaminants: {contaminant_count}, Avg Size: {avg_size:.0f}, Avg Circularity: {avg_circularity:.2f}, Regions: {region_counts}, Status: {status}")

    # Handle user input
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('a'):
        MIN_AREA = min(MIN_AREA + 10, 1000)
        print(f"MIN_AREA updated to: {MIN_AREA}")
    elif key == ord('s'):
        MIN_AREA = max(10, MIN_AREA - 10)
        print(f"MIN_AREA updated to: {MIN_AREA}")
    elif key == ord('c'):
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50)
        print("Background recalibrated")

# Cleanup
cap.release()
cv2.destroyAllWindows()
csv_file.close()