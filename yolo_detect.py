import os
import sys
import argparse
import glob
import time

import cv2
import numpy as np
from ultralytics import YOLO
# Try to import the visualizer from the same folder as this script. If the
# import fails (different CWD or missing file), add the script directory to
# sys.path and retry. Fall back to a lightweight stub so detection still runs.
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

try:
    from uno_visualizer import UnoVisualizer
except Exception as e:
    print(f"Warning: could not import UnoVisualizer ({e}). Continuing without visualization.")

    class UnoVisualizer:  # fallback stub
        def __init__(self, *a, **k):
            pass

        def update_display(self, *a, **k):
            return

        def handle_events(self, *a, **k):
            return True

        def close(self, *a, **k):
            return

# Define and parse user input arguments

parser = argparse.ArgumentParser()
parser.add_argument('--model', help='Path to YOLO model file (example: "runs/detect/train/weights/best.pt")',
                    required=True)
parser.add_argument('--source', help='Image source, can be image file ("test.jpg"), \
                    image folder ("test_dir"), video file ("testvid.mp4"), or index of USB camera ("usb0")', 
                    required=True)
parser.add_argument('--thresh', help='Minimum confidence threshold for displaying detected objects (example: "0.4")',
                    default=0.5)
parser.add_argument('--resolution', help='Resolution in WxH to display inference results at (example: "640x480"), \
                    otherwise, match source resolution',
                    default=None)
parser.add_argument('--scale', help='Scale factor to rescale input frames before inference (example: 0.5 for half-size). Defaults to 1.0 (no scaling).',
                    default=1.0, type=float)
parser.add_argument('--record', help='Record results from video or webcam and save it as "demo1.avi". Must specify --resolution argument to record.',
                    action='store_true')

args = parser.parse_args()


# Parse user inputs
model_path = args.model
img_source = args.source
min_thresh = float(args.thresh)
user_res = args.resolution
record = args.record
scale = float(args.scale)

# Check if model file exists and is valid
if (not os.path.exists(model_path)):
    print('ERROR: Model path is invalid or model was not found. Make sure the model filename was entered correctly.')
    sys.exit(0)

# Load the model into memory and get labemap
model = YOLO(model_path, task='detect')
labels = model.names

# Print all available labels/classes
print("\nAvailable card classes:")
for idx, label in labels.items():
    print(f"  {idx}: {label}")
print("\n")

# Parse input to determine if image source is a file, folder, video, or USB camera
img_ext_list = ['.jpg','.JPG','.jpeg','.JPEG','.png','.PNG','.bmp','.BMP']
vid_ext_list = ['.avi','.mov','.mp4','.mkv','.wmv']

if os.path.isdir(img_source):
    source_type = 'folder'
elif os.path.isfile(img_source):
    _, ext = os.path.splitext(img_source)
    if ext in img_ext_list:
        source_type = 'image'
    elif ext in vid_ext_list:
        source_type = 'video'
    else:
        print(f'File extension {ext} is not supported.')
        sys.exit(0)
elif 'usb' in img_source:
    source_type = 'usb'
    usb_idx = int(img_source[3:])
elif 'picamera' in img_source:
    source_type = 'picamera'
    picam_idx = int(img_source[8:])
else:
    print(f'Input {img_source} is invalid. Please try again.')
    sys.exit(0)

# Parse user-specified display resolution
resize = False
if user_res:
    resize = True
    resW, resH = int(user_res.split('x')[0]), int(user_res.split('x')[1])

# Check if recording is valid and set up recording
if record:
    if source_type not in ['video','usb']:
        print('Recording only works for video and camera sources. Please try again.')
        sys.exit(0)
    if not user_res:
        print('Please specify resolution to record video at.')
        sys.exit(0)
    
    # Set up recording
    record_name = 'demo1.avi'
    record_fps = 30
    recorder = cv2.VideoWriter(record_name, cv2.VideoWriter_fourcc(*'MJPG'), record_fps, (resW,resH))

# Load or initialize image source
if source_type == 'image':
    imgs_list = [img_source]
elif source_type == 'folder':
    imgs_list = []
    filelist = glob.glob(img_source + '/*')
    for file in filelist:
        _, file_ext = os.path.splitext(file)
        if file_ext in img_ext_list:
            imgs_list.append(file)
elif source_type == 'video' or source_type == 'usb':

    if source_type == 'video': cap_arg = img_source
    elif source_type == 'usb': cap_arg = usb_idx
    cap = cv2.VideoCapture(cap_arg)

    # Prevent accidental upscaling from user input
    if scale > 1.0:
        scale = 1.0

    # Auto-calculate scale to ensure height is 480 or less for video sources
    try:
        orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if orig_height > 0 and orig_height > 480:
            target_scale = 480.0 / orig_height
            # use the smaller (more downscaling) factor between user-provided and target
            if target_scale < scale:
                scale = target_scale
                print(f'Auto-scaling video to height=480 (scale={scale:.3f})')
    except Exception:
        # If we can't query the capture device, silently continue and rely on per-frame checks
        pass

    # Set camera or video resolution if specified by user
    if user_res:
        ret = cap.set(3, resW)
        ret = cap.set(4, resH)

elif source_type == 'picamera':
    from picamera2 import Picamera2
    cap = Picamera2()
    cap.configure(cap.create_video_configuration(main={"format": 'XRGB8888', "size": (resW, resH)}))
    cap.start()

# Set bounding box colors (using the Tableu 10 color scheme)
bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106), 
              (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)]

# Initialize control and status variables
avg_frame_rate = 0
frame_rate_buffer = []
fps_avg_len = 200
img_count = 0

# Initialize the UNO card visualizer
visualizer_enabled = True
try:
    visualizer = UnoVisualizer()
    print("yolo_detect: UnoVisualizer initialized")
except Exception as e:
    print(f"Warning: UnoVisualizer init failed: {e}")
    visualizer_enabled = False
else:
    # If visualizer was created but failed to initialize a display, disable it
    try:
        if not getattr(visualizer, 'ok', lambda: True)():
            print("yolo_detect: UnoVisualizer reported not OK (no display). Disabling visualizer.")
            visualizer_enabled = False
    except Exception:
        visualizer_enabled = False

# Begin inference loop
while True:

    t_start = time.perf_counter()

    # Load frame from image source
    if source_type == 'image' or source_type == 'folder': # If source is image or image folder, load the image using its filename
        if img_count >= len(imgs_list):
            print('All images have been processed. Exiting program.')
            sys.exit(0)
        img_filename = imgs_list[img_count]
        frame = cv2.imread(img_filename)
        img_count = img_count + 1
    
    elif source_type == 'video': # If source is a video, load next frame from video file
        ret, frame = cap.read()
        if not ret:
            print('Reached end of the video file. Exiting program.')
            break
    
    elif source_type == 'usb': # If source is a USB camera, grab frame from camera
        ret, frame = cap.read()
        if (frame is None) or (not ret):
            print('Unable to read frames from the camera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    elif source_type == 'picamera': # If source is a Picamera, grab frames using picamera interface
        frame_bgra = cap.capture_array()
        frame = cv2.cvtColor(np.copy(frame_bgra), cv2.COLOR_BGRA2BGR)
        if (frame is None):
            print('Unable to read frames from the Picamera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    # Resize frame to desired display resolution
    # First, optionally rescale the input frame prior to inference (preserves aspect ratio)
    if scale != 1.0:
        try:
            newW = int(frame.shape[1] * scale)
            newH = int(frame.shape[0] * scale)
            if newW <= 0 or newH <= 0:
                raise ValueError('Resulting scaled dimensions are invalid')
            frame = cv2.resize(frame, (newW, newH))
        except Exception as e:
            print(f'Warning: unable to apply scale={scale} to frame: {e}. Skipping scaling for this frame.')

    # Then, optionally resize to the user-specified display/record resolution
    if resize == True:
        frame = cv2.resize(frame,(resW,resH))

    # Run inference on frame
    results = model(frame, verbose=False)

    # Extract results
    detections = results[0].boxes

    # Initialize variable for basic object counting example
    object_count = 0

    # Go through each detection and get bbox coords, confidence, and class
    for i in range(len(detections)):

        # Get bounding box coordinates
        # Ultralytics returns results in Tensor format, which have to be converted to a regular Python array
        xyxy_tensor = detections[i].xyxy.cpu() # Detections in Tensor format in CPU memory
        xyxy = xyxy_tensor.numpy().squeeze() # Convert tensors to Numpy array
        xmin, ymin, xmax, ymax = xyxy.astype(int) # Extract individual coordinates and convert to int

        # Get bounding box class ID and name
        classidx = int(detections[i].cls.item())
        classname = labels[classidx]

        # Get bounding box confidence
        conf = detections[i].conf.item()

        # Draw box if confidence threshold is high enough
        if conf > 0.5:

            color = bbox_colors[classidx % 10]
            cv2.rectangle(frame, (xmin,ymin), (xmax,ymax), color, 2)

            label = f'{classname}: {int(conf*100)}%'
            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1) # Get font size
            label_ymin = max(ymin, labelSize[1] + 10) # Make sure not to draw label too close to top of window
            cv2.rectangle(frame, (xmin, label_ymin-labelSize[1]-10), (xmin+labelSize[0], label_ymin+baseLine-10), color, cv2.FILLED) # Draw white box to put label text in
            cv2.putText(frame, label, (xmin, label_ymin-7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1) # Draw label text

            # Basic example: count the number of objects in the image
            object_count = object_count + 1

    # Calculate draw cards count (Draw One cards of all colors + Wild Draw Two)
    draw_cards = 0
    draw_names = set(['draw one red', 'draw one yellow', 'draw one green', 'draw one blue', 'wild draw two'])
    for i in range(len(detections)):
        conf_i = detections[i].conf.item()
        if conf_i > min_thresh:
            classname = labels[int(detections[i].cls.item())]
            if classname is None:
                continue
            if classname.lower() in draw_names:
                draw_cards += 1

    # Calculate and draw framerate (if using video, USB, or Picamera source)
    if source_type == 'video' or source_type == 'usb' or source_type == 'picamera':
        cv2.putText(frame, f'FPS: {avg_frame_rate:0.2f}', (10,20), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2) # Draw framerate
    
    # Display detection results
    cv2.putText(frame, f'Number of objects: {object_count}', (10,40), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2) # Draw total number of detected objects

    # Draw-cards text on right side (aligned with object count)
    draw_text = f'Draw cards: {draw_cards}'
    (tw, th), tbase = cv2.getTextSize(draw_text, cv2.FONT_HERSHEY_SIMPLEX, .7, 2)
    margin = 10
    x_right = frame.shape[1] - tw - margin
    y_pos = 20
    cv2.putText(frame, draw_text, (x_right, y_pos), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,255), 2)

    cv2.imshow('YOLO detection results',frame) # Display image
    if record: recorder.write(frame)

    # Update the UNO card visualizer (safe call)
    if visualizer_enabled:
        try:
            visualizer.update_display(detections, labels, min_thresh)
        except Exception as e:
            print(f"Warning: visualizer.update_display failed: {e}")
            visualizer_enabled = False

    # Handle both OpenCV and Pygame windows
    if source_type == 'image' or source_type == 'folder':
        key = cv2.waitKey(1)
    elif source_type == 'video' or source_type == 'usb' or source_type == 'picamera':
        key = cv2.waitKey(5)
    
    # Check if visualizer window should close
    if visualizer_enabled:
        try:
            if not visualizer.handle_events():
                break
        except Exception as e:
            print(f"Warning: visualizer.handle_events failed: {e}")
            visualizer_enabled = False
    
    if key == ord('q') or key == ord('Q'): # Press 'q' to quit
        break
    elif key == ord('s') or key == ord('S'): # Press 's' to pause inference
        cv2.waitKey()
    elif key == ord('p') or key == ord('P'): # Press 'p' to save a picture of results on this frame
        cv2.imwrite('capture.png',frame)
    
    # Calculate FPS for this frame
    t_stop = time.perf_counter()
    frame_rate_calc = float(1/(t_stop - t_start))

    # Append FPS result to frame_rate_buffer (for finding average FPS over multiple frames)
    if len(frame_rate_buffer) >= fps_avg_len:
        temp = frame_rate_buffer.pop(0)
        frame_rate_buffer.append(frame_rate_calc)
    else:
        frame_rate_buffer.append(frame_rate_calc)

    # Calculate average FPS for past frames
    avg_frame_rate = np.mean(frame_rate_buffer)


# Clean up
print(f'Average pipeline FPS: {avg_frame_rate:.2f}')
if source_type == 'video' or source_type == 'usb':
    cap.release()
elif source_type == 'picamera':
    cap.stop()
if record: recorder.release()
if visualizer_enabled:
    try:
        visualizer.close()
    except Exception as e:
        print(f"Warning: visualizer.close() failed: {e}")
cv2.destroyAllWindows()
