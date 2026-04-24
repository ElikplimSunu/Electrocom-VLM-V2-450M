import os, json
import yaml

def convert_yolo_to_vqa(images_folder, labels_folder, class_names, output_file):
    vqa_data = []

    for label_file in sorted(os.listdir(labels_folder)):
        if not label_file.endswith(".txt"):
            continue

        image_file = label_file.replace(".txt", ".jpg")
        image_path = os.path.join(images_folder, image_file)
        label_path = os.path.join(labels_folder, label_file)

        if not os.path.exists(image_path):
            continue

        components_in_image = set()
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0])
                    components_in_image.add(class_names[class_id])

        if not components_in_image:
            continue

        label_text = ", ".join(sorted(components_in_image))
        answer = f"This image contains the following electronic component(s): {label_text}."

        vqa_data.append({
            # ✅ Relative path — works on any computer, not just your Mac
            "image": image_path,
            "question": "What electronic components are in this image? Identify each one.",
            "answer": answer
        })

    with open(output_file, "w") as f:
        json.dump(vqa_data, f, indent=2)

    print(f"Saved {len(vqa_data)} entries to {output_file}")


with open("ElectroCom61/data.yaml") as f:
    config = yaml.safe_load(f)
class_names = config["names"]

convert_yolo_to_vqa("ElectroCom61/train/images", "ElectroCom61/train/labels", class_names, "train_vqa.json")
convert_yolo_to_vqa("ElectroCom61/valid/images", "ElectroCom61/valid/labels", class_names, "val_vqa.json")
convert_yolo_to_vqa("ElectroCom61/test/images",  "ElectroCom61/test/labels",  class_names, "test_vqa.json")