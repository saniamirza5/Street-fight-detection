import cv2
import os
from tqdm import tqdm

def extract_frames(video_folder, output_folder, fps=5, limit=100):
    
    os.makedirs(output_folder, exist_ok=True)

    videos = sorted(os.listdir(video_folder))[:limit]

    print(f"Processing {len(videos)} videos from {video_folder}")

    for video in tqdm(videos):
        video_path = os.path.join(video_folder, video)

        cap = cv2.VideoCapture(video_path)
        video_name = os.path.splitext(video)[0]

        frame_folder = os.path.join(output_folder, video_name)
        os.makedirs(frame_folder, exist_ok=True)

        original_fps = cap.get(cv2.CAP_PROP_FPS)

        if original_fps == 0:
            continue

        frame_interval = int(original_fps / fps)
        if frame_interval == 0:
            frame_interval = 1

        count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if count % frame_interval == 0:
                frame_path = os.path.join(frame_folder, f"frame_{saved_count}.jpg")
                cv2.imwrite(frame_path, frame)
                saved_count += 1

            count += 1

        cap.release()


# Violence videos
extract_frames(
    r"F:\dl_project\dataset\videos\violence",
    r"F:\dl_project\dataset\frames\violence",
    fps=5,
    limit=100
)

extract_frames(
    r"F:\dl_project\dataset\videos\non_violence",
    r"F:\dl_project\dataset\frames\non_violence",
    fps=5,
    limit=100
)

