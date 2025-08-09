
"""
ASL Data Collection Script
Captures hand gesture data using MediaPipe and saves to dataset
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import json
import time
from datetime import datetime
import argparse

class ASLDataCollector:
    def __init__(self, output_dir="data/raw"):
        self.output_dir = output_dir
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

        # ASL alphabet
        self.asl_letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", 
                           "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

    def normalize_landmarks(self, landmarks):
        """Normalize landmarks relative to wrist"""
        if not landmarks:
            return None

        # Convert to numpy array
        points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])

        # Normalize relative to wrist (landmark 0)
        wrist = points[0]
        normalized = points - wrist

        # Scale to unit range
        max_dist = np.max(np.abs(normalized))
        if max_dist > 0:
            normalized = normalized / max_dist

        return normalized.tolist()

    def collect_samples(self, letter, num_samples=100):
        """Collect samples for a specific letter"""
        print(f"\nCollecting {num_samples} samples for letter '{letter}'")
        print("Position your hand in the ASL sign and press SPACE to capture")
        print("Press ESC to skip this letter")

        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        samples = []
        count = 0

        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                continue

            # Flip frame horizontally
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process frame
            results = self.hands.process(rgb_frame)

            # Draw landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                    # Show capture ready indicator
                    cv2.putText(frame, "HAND DETECTED - Press SPACE to capture", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Show your hand in frame", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Show progress
            cv2.putText(frame, f"Letter: {letter} | Samples: {count}/{num_samples}", 
                      (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, "Press SPACE to capture, ESC to skip", 
                      (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            cv2.imshow('ASL Data Collection', frame)

            key = cv2.waitKey(1) & 0xFF

            if key == 32:  # Space key
                if results.multi_hand_landmarks:
                    # Capture sample
                    landmarks = self.normalize_landmarks(results.multi_hand_landmarks[0])
                    if landmarks:
                        sample = {
                            'landmarks': landmarks,
                            'label': letter,
                            'timestamp': datetime.now().isoformat(),
                            'sample_id': f"{letter}_{count:04d}"
                        }
                        samples.append(sample)
                        count += 1
                        print(f"Captured sample {count}/{num_samples}")

                        # Brief pause to prevent accidental multiple captures
                        time.sleep(0.5)
                else:
                    print("No hand detected! Show your hand and try again.")

            elif key == 27:  # ESC key
                print(f"Skipping letter {letter}")
                break

        cap.release()
        cv2.destroyAllWindows()

        # Save samples
        if samples:
            filename = os.path.join(self.output_dir, f"asl_{letter.lower()}_samples.json")
            with open(filename, 'w') as f:
                json.dump(samples, f, indent=2)
            print(f"Saved {len(samples)} samples to {filename}")

        return samples

    def collect_full_dataset(self, samples_per_letter=100):
        """Collect samples for all ASL letters"""
        print("ASL Dataset Collection Tool")
        print("=" * 50)
        print(f"Will collect {samples_per_letter} samples for each of 26 letters")
        print("Total samples to collect:", 26 * samples_per_letter)
        print("\nInstructions:")
        print("1. Position your hand in the correct ASL sign")
        print("2. Press SPACE when ready to capture")
        print("3. Press ESC to skip a letter")
        print("\nPress ENTER to start...")
        input()

        all_samples = []

        for letter in self.asl_letters:
            samples = self.collect_samples(letter, samples_per_letter)
            all_samples.extend(samples)

            # Short break between letters
            if letter != self.asl_letters[-1]:
                print(f"\nBreak time! Next letter: {self.asl_letters[self.asl_letters.index(letter) + 1]}")
                print("Press ENTER to continue...")
                input()

        # Save complete dataset
        dataset_file = os.path.join(self.output_dir, "complete_asl_dataset.json")
        with open(dataset_file, 'w') as f:
            json.dump(all_samples, f, indent=2)

        print(f"\n✅ Data collection complete!")
        print(f"Total samples collected: {len(all_samples)}")
        print(f"Complete dataset saved to: {dataset_file}")

        # Generate summary
        summary = self.generate_summary(all_samples)
        summary_file = os.path.join(self.output_dir, "dataset_summary.json")
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        return all_samples

    def generate_summary(self, samples):
        """Generate dataset summary statistics"""
        from collections import Counter

        labels = [sample['label'] for sample in samples]
        label_counts = Counter(labels)

        summary = {
            'total_samples': len(samples),
            'unique_labels': len(label_counts),
            'samples_per_label': dict(label_counts),
            'collection_date': datetime.now().isoformat(),
            'feature_dimensions': 63  # 21 landmarks * 3 coordinates
        }

        return summary

def main():
    parser = argparse.ArgumentParser(description='ASL Data Collection Tool')
    parser.add_argument('--output-dir', default='data/raw', 
                       help='Output directory for collected data')
    parser.add_argument('--samples', type=int, default=100,
                       help='Number of samples per letter')
    parser.add_argument('--letter', type=str, 
                       help='Collect data for specific letter only')

    args = parser.parse_args()

    collector = ASLDataCollector(args.output_dir)

    if args.letter:
        if args.letter.upper() in collector.asl_letters:
            collector.collect_samples(args.letter.upper(), args.samples)
        else:
            print(f"Invalid letter: {args.letter}")
    else:
        collector.collect_full_dataset(args.samples)

if __name__ == "__main__":
    main()
