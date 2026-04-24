#!/bin/bash

# ElectroCom61 Model Testing Script
# Usage: ./test_electrocom.sh <image_path> [task_type]
# task_type: grounding (default), caption, vqa, identify

IMAGE_PATH="$1"
TASK="${2:-grounding}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

if [ -z "$IMAGE_PATH" ]; then
    echo -e "${RED}Error: No image path provided${NC}"
    echo ""
    echo "Usage: $0 <image_path> [task_type]"
    echo ""
    echo "Task types:"
    echo "  grounding  - Detect and locate components with bounding boxes (default)"
    echo "  caption    - Describe the component"
    echo "  vqa        - Answer questions about the component"
    echo "  identify   - Identify the component type"
    echo ""
    echo "Example:"
    echo "  $0 component.jpg grounding"
    echo "  $0 ../electronics-ai/claude/ElectroCom61/test/images/IMG20240219113649_jpg.rf.739000e43b9a609949208514a7f7a363.jpg grounding"
    exit 1
fi

if [ ! -f "$IMAGE_PATH" ]; then
    echo -e "${RED}Error: Image not found: $IMAGE_PATH${NC}"
    exit 1
fi

# Check if model files exist
if [ ! -f "electrocom-vlm-q4_k_m.gguf" ]; then
    echo -e "${RED}Error: Model file not found: electrocom-vlm-q4_k_m.gguf${NC}"
    echo "Please run ./download_and_convert.sh first"
    exit 1
fi

if [ ! -f "electrocom_vision.mmproj" ]; then
    echo -e "${RED}Error: Vision projector not found: electrocom_vision.mmproj${NC}"
    echo "Please run ./download_and_convert.sh first"
    exit 1
fi

# Set prompts based on task
case "$TASK" in
    grounding)
        SYSTEM_MSG="You are a helpful assistant specialized in detecting and locating electronic components. Provide precise bounding box coordinates in the format <box>[[x1,y1,x2,y2]]</box>."
        USER_MSG="Locate the electronic component in this image. Provide the bounding box coordinates."
        MAX_TOKENS=256
        ;;
    caption)
        SYSTEM_MSG="You are a helpful assistant specialized in describing electronic components in detail."
        USER_MSG="Describe the electronic component in this image. Include its type, appearance, and any visible characteristics."
        MAX_TOKENS=256
        ;;
    vqa)
        SYSTEM_MSG="You are a helpful assistant specialized in answering questions about electronic components."
        USER_MSG="What electronic component is shown in this image? Identify it and describe its characteristics, purpose, and typical applications."
        MAX_TOKENS=256
        ;;
    identify)
        SYSTEM_MSG="You are a helpful assistant specialized in identifying electronic components."
        USER_MSG="What type of electronic component is this? Provide the component name and category."
        MAX_TOKENS=128
        ;;
    *)
        echo -e "${RED}Unknown task: $TASK${NC}"
        echo "Available tasks: grounding, caption, vqa, identify"
        exit 1
        ;;
esac

# Build the full prompt with ChatML format
FULL_PROMPT="<|im_start|>system
${SYSTEM_MSG}<|im_end|>
<|im_start|>user
<image>
${USER_MSG}<|im_end|>
<|im_start|>assistant
"

# Display test info
echo ""
echo -e "${BLUE}========================================"
echo "ElectroCom61 Fine-tuned Model Test"
echo -e "========================================${NC}"
echo -e "${GREEN}Image:${NC} $(basename "$IMAGE_PATH")"
echo -e "${GREEN}Task:${NC}  $TASK"
echo -e "${GREEN}Model:${NC} electrocom-vlm-q4_k_m.gguf"
echo ""
echo -e "${YELLOW}Running inference...${NC}"
echo ""

# Run llama-cli
llama-cli \
  -m electrocom-vlm-q4_k_m.gguf \
  --mmproj electrocom_vision.mmproj \
  --image "$IMAGE_PATH" \
  -c 2048 \
  -p "$FULL_PROMPT" \
  -n $MAX_TOKENS \
  --temp 0.1 \
  --min-p 0.15 \
  --repeat-penalty 1.05 \
  --image-max-tokens 256 \
  --no-display-prompt

echo ""
echo -e "${BLUE}========================================${NC}"
echo ""
