"""
Prepare ElectroCom61 dataset for LFM2.5-VL-450M fine-tuning.
Converts YOLO format to JSONL format required by leap-finetune.
"""
import json
import os
from pathlib import Path
from typing import List, Dict, Any
import yaml
import modal

# Modal setup
app = modal.App("electrocom-data-prep")
volume = modal.Volume.from_name("electrocom-vlm", create_if_missing=True)

# Class names from data.yaml
CLASS_NAMES = [
    '1-5-Volt-Battery', '3-3-Volt-Battery', '7-Segment-Display', '9-Volt-Battery',
    'Arduino-Mega', 'Arduino-Nano', 'Arduino-Uno', 'BJT-Transistor', 'Bluetooth-Module',
    'Breadboard', 'Bridge-Rectifier', 'Buck-Converter', 'Buzzer', 'Capacitor-10mf',
    'Capacitor-470mf', 'DC-Motor', 'Diode', 'ESP32', 'ESP32-CAM', 'FT-232-USB-Serial-Module',
    'Film-Capacitor', 'Fuse', 'Fuse-Base', 'GSM-Module', 'Gas-Sensor', 'Heat-Sink',
    'High-Voltage-Ceramic-Capacitor', 'Humidity-Sensor', 'IC-Base-14-Pin', 'IC-Base-28-Pin',
    'IC-Chip', 'IGBT', 'IR-Sensor', 'Inductor', 'Keypad', 'LCD-Display', 'LDR-Sensor',
    'LED-Light', 'Low-Voltage-Ceramic-Capacitor', 'MLC-Capacitor', 'MOSFET', 'Motion-Sensor',
    'Motor-Driver', 'NTC-Thermistor', 'OLED-Display', 'Pin-Header', 'Push-Switch',
    'RFID-Scanner', 'Raindrops-Module', 'Relay-Module', 'Resistor', 'Rocker-Switch',
    'Servo-Motor', 'Soil-Moisture-Sensor', 'Sonar-Sensor', 'TCRT5000', 'Tact-Switch',
    'Taper-Potentiometer', 'Trimmer-Potentiometer', 'Water-Sensor', 'Zener-Diode'
]


def yolo_to_xyxy(x_center: float, y_center: float, width: float, height: float) -> List[float]:
    """Convert YOLO format (center x, center y, width, height) to xyxy format."""
    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2
    return [x1, y1, x2, y2]


def parse_yolo_label(label_path: Path) -> List[Dict[str, Any]]:
    """Parse YOLO format label file and return list of bounding boxes."""
    bboxes = []
    if not label_path.exists():
        return bboxes
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            
            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
            
            # Convert to xyxy format
            bbox = yolo_to_xyxy(x_center, y_center, width, height)
            
            bboxes.append({
                "label": CLASS_NAMES[class_id],
                "bbox": bbox
            })
    
    return bboxes


def create_grounding_sample(image_path: Path, label_path: Path) -> Dict[str, Any]:
    """Create a grounding task sample in the format expected by leap-finetune."""
    bboxes = parse_yolo_label(label_path)
    
    if not bboxes:
        return None
    
    # Create a natural language prompt for grounding
    unique_labels = list(set([bbox["label"] for bbox in bboxes]))
    if len(unique_labels) == 1:
        prompt = f"Inspect the image and detect all {unique_labels[0]} components."
    else:
        prompt = "Inspect the image and detect all electronic components."
    
    prompt += "\nProvide result as a valid JSON:\n[{\"label\": str, \"bbox\": [x1,y1,x2,y2]}, ...].\nCoordinates must be normalized to 0-1."
    
    return {
        "image": str(image_path),
        "conversations": [
            {
                "from": "human",
                "value": prompt
            },
            {
                "from": "gpt",
                "value": json.dumps(bboxes)
            }
        ]
    }


def create_vqa_sample(image_path: Path, label_path: Path) -> Dict[str, Any]:
    """Create a VQA task sample."""
    bboxes = parse_yolo_label(label_path)
    
    if not bboxes:
        return None
    
    # Count components by type
    component_counts = {}
    for bbox in bboxes:
        label = bbox["label"]
        component_counts[label] = component_counts.get(label, 0) + 1
    
    # Create question about component count
    if len(component_counts) > 0:
        # Pick the most common component
        most_common = max(component_counts.items(), key=lambda x: x[1])
        question = f"How many {most_common[0]} components are visible in this image?"
        answer = str(most_common[1])
        
        return {
            "image": str(image_path),
            "conversations": [
                {
                    "from": "human",
                    "value": question
                },
                {
                    "from": "gpt",
                    "value": answer
                }
            ]
        }
    
    return None


def create_caption_sample(image_path: Path, label_path: Path) -> Dict[str, Any]:
    """Create a captioning task sample."""
    bboxes = parse_yolo_label(label_path)
    
    if not bboxes:
        return None
    
    # Count components by type
    component_counts = {}
    for bbox in bboxes:
        label = bbox["label"]
        component_counts[label] = component_counts.get(label, 0) + 1
    
    # Create a descriptive caption
    components_list = [f"{count} {label}" for label, count in component_counts.items()]
    
    if len(components_list) == 1:
        caption = f"This image shows {components_list[0]}."
    elif len(components_list) == 2:
        caption = f"This image shows {components_list[0]} and {components_list[1]}."
    else:
        caption = f"This image shows {', '.join(components_list[:-1])}, and {components_list[-1]}."
    
    return {
        "image": str(image_path),
        "conversations": [
            {
                "from": "human",
                "value": "Describe the electronic components visible in this image."
            },
            {
                "from": "gpt",
                "value": caption
            }
        ]
    }


def process_split(split_name: str, task: str = "grounding", limit: int = None) -> List[Dict[str, Any]]:
    """Process a dataset split (train/test/valid) for a specific task."""
    base_path = Path("ElectroCom61") / split_name
    images_path = base_path / "images"
    labels_path = base_path / "labels"
    
    if not images_path.exists():
        print(f"Warning: {images_path} does not exist")
        return []
    
    samples = []
    image_files = sorted(images_path.glob("*.jpg"))
    
    if limit:
        image_files = image_files[:limit]
    
    for image_file in image_files:
        label_file = labels_path / (image_file.stem + ".txt")
        
        if task == "grounding":
            sample = create_grounding_sample(image_file, label_file)
        elif task == "vqa":
            sample = create_vqa_sample(image_file, label_file)
        elif task == "caption":
            sample = create_caption_sample(image_file, label_file)
        else:
            raise ValueError(f"Unknown task: {task}")
        
        if sample:
            samples.append(sample)
    
    print(f"Processed {len(samples)} samples for {split_name}/{task}")
    return samples


def save_jsonl(samples: List[Dict[str, Any]], output_path: Path):
    """Save samples to JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')
    print(f"Saved {len(samples)} samples to {output_path}")


# Local processing
def process_local(task: str = "all", limit: int = None):
    """Process dataset locally."""
    tasks = ["grounding", "vqa", "caption"] if task == "all" else [task]
    
    for task_name in tasks:
        print(f"\nProcessing task: {task_name}")
        
        # Process train split
        train_samples = process_split("train", task_name, limit)
        save_jsonl(train_samples, Path("data") / f"electrocom_{task_name}_train.jsonl")
        
        # Process test split (use as eval)
        eval_samples = process_split("test", task_name, limit)
        save_jsonl(eval_samples, Path("data") / f"electrocom_{task_name}_eval.jsonl")


# Modal processing
@app.function(
    volumes={"/data": volume},
    timeout=3600,
)
def process_modal(task: str = "all", limit: int = None):
    """Process dataset on Modal and save to volume."""
    import json
    from pathlib import Path
    
    tasks = ["grounding", "vqa", "caption"] if task == "all" else [task]
    
    for task_name in tasks:
        print(f"\nProcessing task: {task_name}")
        
        # Process train split
        train_samples = process_split("train", task_name, limit)
        output_path = Path("/data") / f"electrocom_{task_name}_train.jsonl"
        save_jsonl(train_samples, output_path)
        
        # Process test split (use as eval)
        eval_samples = process_split("test", task_name, limit)
        output_path = Path("/data") / f"electrocom_{task_name}_eval.jsonl"
        save_jsonl(eval_samples, output_path)
    
    volume.commit()
    print("\nData preparation complete! Files saved to Modal volume 'electrocom-vlm'")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare ElectroCom61 dataset for VLM fine-tuning")
    parser.add_argument("--task", choices=["grounding", "vqa", "caption", "all"], default="all",
                        help="Task to prepare data for")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of samples per split (for testing)")
    parser.add_argument("--modal", action="store_true",
                        help="Run on Modal instead of locally")
    
    args = parser.parse_args()
    
    if args.modal:
        print("Running data preparation on Modal...")
        with app.run():
            process_modal.remote(args.task, args.limit)
    else:
        print("Running data preparation locally...")
        process_local(args.task, args.limit)
