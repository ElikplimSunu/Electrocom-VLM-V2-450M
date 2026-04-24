# Usage Examples

Practical examples for using your fine-tuned LFM2.5-VL-450M model.

## Table of Contents
- [Basic Detection](#basic-detection)
- [Visual Question Answering](#visual-question-answering)
- [Image Captioning](#image-captioning)
- [Batch Processing](#batch-processing)
- [Integration Examples](#integration-examples)

## Basic Detection

### Example 1: Detect All Components

```bash
# Using llama.cpp
./llama.cpp/llama-cli \
  -m outputs/model.Q4_K_M.gguf \
  --image ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg \
  -p "Inspect the image and detect all electronic components. Provide result as a valid JSON: [{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...]. Coordinates must be normalized to 0-1." \
  -n 512 \
  --temp 0.1
```

**Expected Output:**
```json
[
  {"label": "Arduino-Uno", "bbox": [0.25, 0.30, 0.65, 0.85]},
  {"label": "LED-Light", "bbox": [0.70, 0.15, 0.85, 0.25]},
  {"label": "Resistor", "bbox": [0.40, 0.20, 0.50, 0.28]}
]
```

### Example 2: Detect Specific Component Type

```bash
./llama.cpp/llama-cli \
  -m outputs/model.Q4_K_M.gguf \
  --image test_image.jpg \
  -p "Inspect the image and detect all Arduino boards. Provide result as a valid JSON: [{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...]. Coordinates must be normalized to 0-1." \
  -n 512 \
  --temp 0.1
```

### Example 3: Using Python Inference Script

```python
from inference_example import load_model, detect_components

# Load model
model, processor = load_model("./outputs/run-20260420-123456")

# Detect components
detections = detect_components(
    model, 
    processor, 
    "ElectroCom61/test/images/test.jpg"
)

# Print results
for det in detections:
    print(f"{det['label']}: {det['bbox']}")
```

## Visual Question Answering

### Example 4: Count Components

```bash
./llama.cpp/llama-cli \
  -m outputs/model.Q4_K_M.gguf \
  --image test_image.jpg \
  -p "How many Arduino boards are visible in this image?" \
  -n 128 \
  --temp 0.1
```

**Expected Output:**
```
2
```

### Example 5: Identify Component Types

```bash
./llama.cpp/llama-cli \
  -m outputs/model.Q4_K_M.gguf \
  --image test_image.jpg \
  -p "What types of sensors are present in this image?" \
  -n 256 \
  --temp 0.2
```

**Expected Output:**
```
The image contains an IR-Sensor and a Motion-Sensor.
```

### Example 6: Component Verification

```python
from inference_example import load_model, answer_question

model, processor = load_model("./outputs/run-20260420-123456")

questions = [
    "Is there an Arduino Uno in this image?",
    "How many LEDs are visible?",
    "What is the main microcontroller shown?"
]

for question in questions:
    answer = answer_question(model, processor, "test.jpg", question)
    print(f"Q: {question}")
    print(f"A: {answer}\n")
```

## Image Captioning

### Example 7: Generate Component Description

```bash
./llama.cpp/llama-cli \
  -m outputs/model.Q4_K_M.gguf \
  --image test_image.jpg \
  -p "Describe the electronic components visible in this image." \
  -n 256 \
  --temp 0.3
```

**Expected Output:**
```
This image shows 1 Arduino-Uno, 3 LED-Light, 2 Resistor, and 1 Breadboard.
```

### Example 8: Detailed Description

```python
from inference_example import load_model, generate_caption

model, processor = load_model("./outputs/run-20260420-123456")

caption = generate_caption(model, processor, "test.jpg")
print(f"Caption: {caption}")
```

## Batch Processing

### Example 9: Process Multiple Images

```python
import json
from pathlib import Path
from inference_example import load_model, detect_components

# Load model once
model, processor = load_model("./outputs/run-20260420-123456")

# Process all test images
test_images = Path("ElectroCom61/test/images").glob("*.jpg")
results = {}

for image_path in test_images:
    print(f"Processing {image_path.name}...")
    detections = detect_components(model, processor, str(image_path))
    results[image_path.name] = detections

# Save results
with open("batch_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"Processed {len(results)} images")
```

### Example 10: Batch Processing with llama.cpp

```bash
#!/bin/bash
# batch_process.sh

MODEL="outputs/model.Q4_K_M.gguf"
PROMPT="Inspect the image and detect all electronic components. Provide result as a valid JSON: [{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...]. Coordinates must be normalized to 0-1."

mkdir -p batch_results

for img in ElectroCom61/test/images/*.jpg; do
    basename=$(basename "$img" .jpg)
    echo "Processing $basename..."
    
    ./llama.cpp/llama-cli \
        -m "$MODEL" \
        --image "$img" \
        -p "$PROMPT" \
        -n 512 \
        --temp 0.1 \
        > "batch_results/${basename}.txt"
done

echo "Batch processing complete!"
```

## Integration Examples

### Example 11: REST API Server

```python
from flask import Flask, request, jsonify
from inference_example import load_model, detect_components
from PIL import Image
import io

app = Flask(__name__)

# Load model at startup
model, processor = load_model("./outputs/run-20260420-123456")

@app.route('/detect', methods=['POST'])
def detect():
    """Detect components in uploaded image."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    # Read image
    image_file = request.files['image']
    image = Image.open(io.BytesIO(image_file.read()))
    
    # Save temporarily
    temp_path = "/tmp/temp_image.jpg"
    image.save(temp_path)
    
    # Run detection
    detections = detect_components(model, processor, temp_path)
    
    return jsonify({
        'detections': detections,
        'count': len(detections)
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

**Usage:**
```bash
# Start server
python api_server.py

# Test with curl
curl -X POST -F "image=@test.jpg" http://localhost:5000/detect
```

### Example 12: Real-time Webcam Detection

```python
import cv2
from inference_example import load_model, detect_components
from PIL import Image
import numpy as np

# Load model
model, processor = load_model("./outputs/run-20260420-123456")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert to PIL Image
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Save temporarily
    temp_path = "/tmp/webcam_frame.jpg"
    image.save(temp_path)
    
    # Detect components
    detections = detect_components(model, processor, temp_path)
    
    # Draw bounding boxes
    height, width = frame.shape[:2]
    for det in detections:
        label = det['label']
        bbox = det['bbox']
        
        x1 = int(bbox[0] * width)
        y1 = int(bbox[1] * height)
        x2 = int(bbox[2] * width)
        y2 = int(bbox[3] * height)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Display
    cv2.imshow('Component Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Example 13: Component Inventory System

```python
from pathlib import Path
from collections import Counter
from inference_example import load_model, detect_components
import json

def create_inventory(image_folder: str, model_path: str):
    """Create an inventory of all components in a folder of images."""
    
    # Load model
    model, processor = load_model(model_path)
    
    # Process all images
    all_components = []
    image_paths = list(Path(image_folder).glob("*.jpg"))
    
    for image_path in image_paths:
        print(f"Processing {image_path.name}...")
        detections = detect_components(model, processor, str(image_path))
        
        for det in detections:
            all_components.append({
                'label': det['label'],
                'image': image_path.name,
                'bbox': det['bbox']
            })
    
    # Count components
    component_counts = Counter([c['label'] for c in all_components])
    
    # Create inventory report
    inventory = {
        'total_images': len(image_paths),
        'total_components': len(all_components),
        'component_counts': dict(component_counts),
        'details': all_components
    }
    
    # Save report
    with open('inventory_report.json', 'w') as f:
        json.dump(inventory, f, indent=2)
    
    print(f"\nInventory Summary:")
    print(f"Total images: {inventory['total_images']}")
    print(f"Total components: {inventory['total_components']}")
    print(f"\nTop 10 components:")
    for label, count in component_counts.most_common(10):
        print(f"  {label}: {count}")
    
    return inventory

# Usage
inventory = create_inventory(
    "ElectroCom61/test/images",
    "./outputs/run-20260420-123456"
)
```

### Example 14: Quality Control System

```python
from inference_example import load_model, detect_components, answer_question

def quality_check(image_path: str, expected_components: dict, model_path: str):
    """
    Check if an image contains the expected components.
    
    Args:
        image_path: Path to image
        expected_components: Dict of {component_name: expected_count}
        model_path: Path to fine-tuned model
    
    Returns:
        Dict with quality check results
    """
    model, processor = load_model(model_path)
    
    # Detect components
    detections = detect_components(model, processor, image_path)
    
    # Count detected components
    detected_counts = {}
    for det in detections:
        label = det['label']
        detected_counts[label] = detected_counts.get(label, 0) + 1
    
    # Compare with expected
    results = {
        'passed': True,
        'issues': []
    }
    
    for component, expected_count in expected_components.items():
        detected_count = detected_counts.get(component, 0)
        
        if detected_count != expected_count:
            results['passed'] = False
            results['issues'].append({
                'component': component,
                'expected': expected_count,
                'detected': detected_count
            })
    
    return results

# Usage
expected = {
    'Arduino-Uno': 1,
    'LED-Light': 3,
    'Resistor': 3
}

result = quality_check(
    "test_assembly.jpg",
    expected,
    "./outputs/run-20260420-123456"
)

if result['passed']:
    print("✓ Quality check passed!")
else:
    print("✗ Quality check failed:")
    for issue in result['issues']:
        print(f"  {issue['component']}: expected {issue['expected']}, got {issue['detected']}")
```

## Advanced Examples

### Example 15: Multi-Model Ensemble

```python
from inference_example import load_model, detect_components
from collections import defaultdict

def ensemble_detection(image_path: str, model_paths: list):
    """
    Run detection with multiple models and combine results.
    """
    all_detections = []
    
    for model_path in model_paths:
        model, processor = load_model(model_path)
        detections = detect_components(model, processor, image_path)
        all_detections.extend(detections)
    
    # Group by label and average bounding boxes
    grouped = defaultdict(list)
    for det in all_detections:
        grouped[det['label']].append(det['bbox'])
    
    # Average bounding boxes for each label
    final_detections = []
    for label, bboxes in grouped.items():
        avg_bbox = [
            sum(b[i] for b in bboxes) / len(bboxes)
            for i in range(4)
        ]
        final_detections.append({
            'label': label,
            'bbox': avg_bbox,
            'confidence': len(bboxes) / len(model_paths)
        })
    
    return final_detections

# Usage
models = [
    "./outputs/run-1",
    "./outputs/run-2",
    "./outputs/run-3"
]

detections = ensemble_detection("test.jpg", models)
```

### Example 16: Export to COCO Format

```python
import json
from pathlib import Path
from inference_example import load_model, detect_components

def export_to_coco(image_folder: str, model_path: str, output_path: str):
    """Export detections to COCO format."""
    
    model, processor = load_model(model_path)
    
    coco_data = {
        'images': [],
        'annotations': [],
        'categories': []
    }
    
    # Get unique categories
    categories = set()
    image_paths = list(Path(image_folder).glob("*.jpg"))
    
    # Process images
    annotation_id = 1
    for image_id, image_path in enumerate(image_paths, 1):
        # Add image info
        from PIL import Image
        img = Image.open(image_path)
        width, height = img.size
        
        coco_data['images'].append({
            'id': image_id,
            'file_name': image_path.name,
            'width': width,
            'height': height
        })
        
        # Detect components
        detections = detect_components(model, processor, str(image_path))
        
        for det in detections:
            categories.add(det['label'])
            
            # Convert bbox to COCO format (x, y, width, height)
            bbox = det['bbox']
            x = bbox[0] * width
            y = bbox[1] * height
            w = (bbox[2] - bbox[0]) * width
            h = (bbox[3] - bbox[1]) * height
            
            coco_data['annotations'].append({
                'id': annotation_id,
                'image_id': image_id,
                'category_id': list(categories).index(det['label']) + 1,
                'bbox': [x, y, w, h],
                'area': w * h,
                'iscrowd': 0
            })
            annotation_id += 1
    
    # Add categories
    for cat_id, cat_name in enumerate(sorted(categories), 1):
        coco_data['categories'].append({
            'id': cat_id,
            'name': cat_name,
            'supercategory': 'electronic_component'
        })
    
    # Save
    with open(output_path, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"Exported {len(coco_data['images'])} images with {len(coco_data['annotations'])} annotations")

# Usage
export_to_coco(
    "ElectroCom61/test/images",
    "./outputs/run-20260420-123456",
    "detections_coco.json"
)
```

## Tips for Best Results

1. **Use appropriate temperature:**
   - Detection: 0.1 (deterministic)
   - VQA: 0.1-0.2 (factual)
   - Captioning: 0.3-0.5 (creative)

2. **Adjust max tokens based on task:**
   - Detection: 512 tokens
   - VQA: 128 tokens
   - Captioning: 256 tokens

3. **Image preprocessing:**
   - Resize to 640x640 for best results
   - Ensure good lighting and focus
   - Avoid extreme angles

4. **Prompt engineering:**
   - Be specific about what you want
   - Use consistent format for JSON outputs
   - Include examples in prompts for better results

5. **Performance optimization:**
   - Use quantized models (Q4_K_M) for faster inference
   - Batch process images when possible
   - Cache model loading for multiple inferences
