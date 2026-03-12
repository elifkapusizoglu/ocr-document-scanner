# OCR Document Scanner

A Python-based OCR tool that detects and extracts text from images using **EasyOCR** and **OpenCV**.  
Supports single image processing, batch processing, and real-time webcam mode.

---

## Features

- Text detection with bounding box annotation
- Preprocessing pipeline (grayscale → denoise → adaptive threshold) for better accuracy
- Multi-language support (English, Turkish, and 80+ more via EasyOCR)
- Three processing modes: single image, batch, webcam
- JSON export of detected text and confidence scores
- GPU acceleration support (optional)

---

## Project Structure

```
ocr-document-scanner/
├── src/
│   └── ocr_scanner.py      # Main OCR engine and CLI
├── samples/                # Put your test images here
├── output/                 # Annotated images and JSON results saved here
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/yourusername/ocr-document-scanner.git
cd ocr-document-scanner
pip install -r requirements.txt
```

---

## Usage

### Single Image
```bash
python src/ocr_scanner.py --mode image --input samples/document.jpg --output output
```

### Batch Processing (entire folder)
```bash
python src/ocr_scanner.py --mode batch --input samples/ --output output
```

### Real-Time Webcam
```bash
python src/ocr_scanner.py --mode webcam
```

### Multi-Language (e.g. English + Turkish)
```bash
python src/ocr_scanner.py --mode image --input samples/doc.jpg --lang en tr
```

### GPU Acceleration
```bash
python src/ocr_scanner.py --mode image --input samples/doc.jpg --gpu
```

---

## Output

For each processed image, the tool generates:
- `<filename>_ocr.jpg` — original image with bounding boxes and detected text
- `<filename>_results.json` — structured JSON with detected text and confidence scores

Example JSON output:
```json
{
  "source": "samples/document.jpg",
  "timestamp": "2026-03-12T14:00:00",
  "detections": [
    { "text": "Invoice #1042", "confidence": 0.9821 },
    { "text": "Total: $350.00", "confidence": 0.9543 }
  ],
  "full_text": "Invoice #1042\nTotal: $350.00"
}
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| EasyOCR | Text detection & recognition |
| OpenCV | Image preprocessing & annotation |
| NumPy | Array operations |

---

## License

MIT License — free to use and modify.
