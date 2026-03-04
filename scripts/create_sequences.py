import os
import cv2
import numpy as np
from tqdm import tqdm

SEQUENCE_LENGTH = 8

def create_sequences(input_folder, label):

    sequences = []
    labels = []

    video_folders = os.listdir(input_folder)

    for video in tqdm(video_folders):
        video_path = os.path.join(input_folder, video)

        if not os.path.isdir(video_path):
            continue

        frames = sorted(os.listdir(video_path))

        frame_list = []

        for frame in frames:
            frame_path = os.path.join(video_path, frame)
            img = cv2.imread(frame_path)

            if img is None:
                continue

            frame_list.append(img)

        # Create sequences
        for i in range(len(frame_list) - SEQUENCE_LENGTH):
            sequence = frame_list[i:i+SEQUENCE_LENGTH]
            sequences.append(sequence)
            labels.append(label)

    return sequences, labels


print("Processing Violence...")
violence_seq, violence_labels = create_sequences(
    r"F:/dl_project/dataset/frames/violence", 1
)

print("Processing Non-Violence...")
nonviolence_seq, nonviolence_labels = create_sequences(
    r"F:/dl_project/dataset/frames/non_violence", 0
)

X = violence_seq + nonviolence_seq
y = violence_labels + nonviolence_labels

X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)

np.save("X.npy", X)
np.save("y.npy", y)

print("Saved sequences successfully!")
