import cv2
import numpy as np
import mediapipe as mp

# --- CONFIGURATION ---
INPUT_VIDEO_PATH = 'gen.mp4'  # <-- IMPORTANT: Change this to your video's file name
OUTPUT_VIDEO_PATH = 'output_video.mp4'
NOISE_INTENSITY = 0.9  # Value between 0.0 (less noise) and 1.0 (more noise)
# ---------------------

# Initialize MediaPipe Selfie Segmentation
mp_selfie_segmentation = mp.solutions.selfie_segmentation
segmentation = mp_selfie_segmentation.SelfieSegmentation(model_selection=0)

# Open the input video file
cap = cv2.VideoCapture(INPUT_VIDEO_PATH)

# Get video properties (width, height, frames per second)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Define the codec and create a VideoWriter object to save the output
# Using 'mp4v' codec for .mp4 files
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))

print("Processing video... This may take a few moments.")

while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()
    if not success:
        break # End of video

    # Convert the frame from BGR to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame with MediaPipe to get the segmentation mask
    results = segmentation.process(rgb_frame)
    
    # The mask is a float array from 0.0 to 1.0. We create a solid binary mask from it.
    # Where the person is detected, the value will be > 0.1
    condition = results.segmentation_mask > 0.1
    mask = np.stack((condition,) * 3, axis=-1).astype('uint8')

    # Create a frame of pure black and white static noise
    # We use a threshold based on our intensity setting
    noise = np.random.rand(frame_height, frame_width, 3)
    noise = np.where(noise > (1 - NOISE_INTENSITY), [255, 255, 255], [0, 0, 0]).astype('uint8')

    # Combine the original frame and the noise using the mask
    # Where the mask is 1 (person), use the noise. Otherwise, use the original frame.
    output_frame = np.where(mask == 1, noise, frame)

    # Write the processed frame to the output video file
    out.write(output_frame)

# Release everything when the job is done
print(f"Processing complete! Video saved to {OUTPUT_VIDEO_PATH}")
cap.release()
out.release()
cv2.destroyAllWindows()
segmentation.close()