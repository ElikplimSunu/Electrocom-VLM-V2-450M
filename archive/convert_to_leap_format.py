"""
Convert ElectroCom61 JSONL format to leap-finetune VLM format.
"""
import json
from pathlib import Path

def convert_to_leap_format(input_file, output_file):
    """Convert from our format to leap-finetune VLM format."""
    converted = []
    
    with open(input_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            
            # Convert to leap-finetune format
            leap_format = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": data["image"]},
                            {"type": "text", "text": data["conversations"][0]["value"]}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": data["conversations"][1]["value"]}
                        ]
                    }
                ]
            }
            
            converted.append(leap_format)
    
    # Write to output
    with open(output_file, 'w') as f:
        for item in converted:
            f.write(json.dumps(item) + '\n')
    
    print(f"✓ Converted {len(converted)} samples: {input_file} -> {output_file}")

if __name__ == "__main__":
    # Convert all files
    files_to_convert = [
        ("data/electrocom_grounding_train.jsonl", "data/leap_electrocom_grounding_train.jsonl"),
        ("data/electrocom_grounding_eval.jsonl", "data/leap_electrocom_grounding_eval.jsonl"),
        ("data/electrocom_vqa_train.jsonl", "data/leap_electrocom_vqa_train.jsonl"),
        ("data/electrocom_vqa_eval.jsonl", "data/leap_electrocom_vqa_eval.jsonl"),
        ("data/electrocom_caption_train.jsonl", "data/leap_electrocom_caption_train.jsonl"),
        ("data/electrocom_caption_eval.jsonl", "data/leap_electrocom_caption_eval.jsonl"),
    ]
    
    for input_file, output_file in files_to_convert:
        convert_to_leap_format(input_file, output_file)
    
    print("\n✓ All files converted to leap-finetune format!")
