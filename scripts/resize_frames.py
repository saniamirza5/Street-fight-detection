import cv2
import os
from tqdm import tqdm

def resize_images(input_folder, size=(160,160)):

    video_folders = os.listdir(input_folder)

    for video_folder in tqdm(video_folders):
        video_path = os.path.join(input_folder, video_folder)

        if not os.path.isdir(video_path):
            continue

        for image_name in os.listdir(video_path):
            image_path = os.path.join(video_path, image_name)

            img = cv2.imread(image_path)
            if img is None:
                continue

            resized_img = cv2.resize(img, size)

            # overwrite same file
            cv2.imwrite(image_path, resized_img)


print("Resizing violence frames...")
resize_images(r"F:/dl_project/dataset/frames/violence")

print("Resizing non-violence frames...")
resize_images(r"F:/dl_project/dataset/frames/non_violence")

print("Resizing completed!")
