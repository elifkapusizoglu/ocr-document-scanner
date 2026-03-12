"""
OCR Document Scanner
====================
Detects text regions in images and extracts text using EasyOCR.
Supports single image, batch processing, and live webcam mode.



"""

import cv2
import easyocr
import numpy as np
import argparse
import os
import json
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Supported image extensions
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

# EasyOCR supported languages (extend as needed)
DEFAULT_LANGUAGES = ["en"]

# Minimum confidence threshold to display/save a detection
CONFIDENCE_THRESHOLD = 0.3

# Bounding box color (BGR) and thickness
BBOX_COLOR = (0, 255, 0)
BBOX_THICKNESS = 2

# Text overlay font settings
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_COLOR = (0, 0, 255)
FONT_THICKNESS = 2


# ---------------------------------------------------------------------------
# OCR Engine
# ---------------------------------------------------------------------------

class OCRScanner:
    """
    Wraps EasyOCR to provide text detection and extraction utilities.
    Handles preprocessing, detection, annotation, and result export.
    """

    def __init__(self, languages=None, gpu=False):
        """
        Initialize the OCR reader.

        Args:
            languages (list): Language codes for EasyOCR, e.g. ['en', 'tr']
            gpu (bool): Use GPU acceleration if available
        """
        self.languages = languages or DEFAULT_LANGUAGES
        print(f"[INFO] Loading EasyOCR model — languages: {self.languages}")
        self.reader = easyocr.Reader(self.languages, gpu=gpu)
        print("[INFO] OCR model loaded successfully.")

    def preprocess(self, image):
        """
        Apply preprocessing to improve OCR accuracy.
        Steps: grayscale → denoise → adaptive threshold

        Args:
            image (np.ndarray): Input BGR image

        Returns:
            np.ndarray: Preprocessed grayscale image
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Denoise to reduce background noise
        denoised = cv2.fastNlMeansDenoising(gray, h=10)

        # Adaptive threshold for varying lighting conditions
        processed = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        return processed

    def detect(self, image, preprocess=True):
        """
        Run OCR on a single image.

        Args:
            image (np.ndarray): Input BGR image
            preprocess (bool): Apply preprocessing before OCR

        Returns:
            list: List of dicts with keys: bbox, text, confidence
        """
        target = self.preprocess(image) if preprocess else image
        raw_results = self.reader.readtext(target)

        results = []
        for bbox, text, confidence in raw_results:
            if confidence < CONFIDENCE_THRESHOLD:
                continue  # Skip low-confidence detections
            results.append({
                "bbox": bbox,          # [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
                "text": text.strip(),
                "confidence": round(confidence, 4)
            })

        return results

    def annotate(self, image, results):
        """
        Draw bounding boxes and detected text onto the image.

        Args:
            image (np.ndarray): Original BGR image
            results (list): Output from self.detect()

        Returns:
            np.ndarray: Annotated image
        """
        annotated = image.copy()

        for item in results:
            pts = np.array(item["bbox"], dtype=np.int32)

            # Draw bounding polygon
            cv2.polylines(annotated, [pts], isClosed=True,
                          color=BBOX_COLOR, thickness=BBOX_THICKNESS)

            # Put text label above the bounding box
            x, y = pts[0]
            label = f"{item['text']} ({item['confidence']:.2f})"
            cv2.putText(annotated, label, (x, y - 8),
                        FONT, FONT_SCALE, FONT_COLOR, FONT_THICKNESS)

        return annotated

    def extract_full_text(self, results):
        """
        Concatenate all detected text lines into a single string.

        Args:
            results (list): Output from self.detect()

        Returns:
            str: Full extracted text
        """
        return "\n".join([item["text"] for item in results])


# ---------------------------------------------------------------------------
# Processing Helpers
# ---------------------------------------------------------------------------

def process_image(scanner, image_path, output_dir, save_json=True):
    """
    Process a single image file: detect text, annotate, and save outputs.

    Args:
        scanner (OCRScanner): Initialized scanner instance
        image_path (str): Path to the input image
        output_dir (str): Directory to save annotated image and JSON
        save_json (bool): Whether to export results as JSON

    Returns:
        list: Detection results
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"[WARNING] Could not read image: {image_path}")
        return []

    print(f"[INFO] Processing: {image_path}")
    results = scanner.detect(image)

    # Annotate and save the output image
    annotated = scanner.annotate(image, results)
    stem = Path(image_path).stem
    out_image_path = os.path.join(output_dir, f"{stem}_ocr.jpg")
    cv2.imwrite(out_image_path, annotated)
    print(f"[INFO] Annotated image saved: {out_image_path}")

    # Optionally save JSON results
    if save_json:
        json_path = os.path.join(output_dir, f"{stem}_results.json")
        export_data = {
            "source": image_path,
            "timestamp": datetime.now().isoformat(),
            "detections": [
                {"text": r["text"], "confidence": r["confidence"]}
                for r in results
            ],
            "full_text": scanner.extract_full_text(results)
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        print(f"[INFO] JSON results saved: {json_path}")

    # Print extracted text to console
    print("\n--- Extracted Text ---")
    print(scanner.extract_full_text(results) or "(no text detected)")
    print("----------------------\n")

    return results


def process_batch(scanner, input_dir, output_dir):
    """
    Process all supported images in a directory.

    Args:
        scanner (OCRScanner): Initialized scanner instance
        input_dir (str): Directory containing input images
        output_dir (str): Directory to save all outputs
    """
    files = [
        f for f in Path(input_dir).iterdir()
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        print(f"[WARNING] No supported images found in: {input_dir}")
        return

    print(f"[INFO] Found {len(files)} image(s) to process.")
    for file in files:
        process_image(scanner, str(file), output_dir)


def process_webcam(scanner):
    """
    Run real-time OCR on webcam feed.
    Press 'q' to quit, 's' to save current frame result.

    Args:
        scanner (OCRScanner): Initialized scanner instance
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("[INFO] Webcam OCR started. Press 'q' to quit, 's' to save frame.")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        # Run OCR every 15 frames to reduce CPU load
        if frame_count % 15 == 0:
            results = scanner.detect(frame, preprocess=False)
            annotated = scanner.annotate(frame, results)
        else:
            annotated = frame  # Show raw frame between OCR runs

        cv2.imshow("OCR Scanner — Press Q to quit", annotated)
        key = cv2.waitKey(1) & 0xFF
        frame_count += 1

        if key == ord("q"):
            break
        elif key == ord("s"):
            # Save current frame on 's' keypress
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = f"webcam_capture_{timestamp}.jpg"
            cv2.imwrite(save_path, annotated)
            print(f"[INFO] Frame saved: {save_path}")

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="OCR Document Scanner — Extract text from images using EasyOCR"
    )
    parser.add_argument(
        "--mode", choices=["image", "batch", "webcam"],
        default="image", help="Processing mode (default: image)"
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to input image (mode=image) or directory (mode=batch)"
    )
    parser.add_argument(
        "--output", type=str, default="output",
        help="Output directory for annotated images and JSON (default: output)"
    )
    parser.add_argument(
        "--lang", nargs="+", default=["en"],
        help="OCR languages, e.g. --lang en tr (default: en)"
    )
    parser.add_argument(
        "--gpu", action="store_true",
        help="Enable GPU acceleration for EasyOCR"
    )
    parser.add_argument(
        "--no-json", action="store_true",
        help="Disable JSON result export"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Ensure output directory exists
    os.makedirs(args.output, exist_ok=True)

    # Initialize scanner
    scanner = OCRScanner(languages=args.lang, gpu=args.gpu)

    if args.mode == "webcam":
        process_webcam(scanner)

    elif args.mode == "batch":
        if not args.input:
            print("[ERROR] --input directory required for batch mode.")
            return
        process_batch(scanner, args.input, args.output)

    elif args.mode == "image":
        if not args.input:
            print("[ERROR] --input image path required for image mode.")
            return
        process_image(scanner, args.input, args.output,
                      save_json=not args.no_json)


if __name__ == "__main__":
    main()
