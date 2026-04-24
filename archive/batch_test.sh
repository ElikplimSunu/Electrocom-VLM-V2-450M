#!/bin/bash

# Batch Testing Script for ElectroCom61 Model
# Tests multiple images and saves results

# Configuration
TEST_DIR="../electronics-ai/claude/ElectroCom61/test/images"
OUTPUT_DIR="./test_results"
NUM_IMAGES="${1:-10}"  # Default to 10 images, or use first argument

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo ""
echo -e "${BLUE}========================================"
echo "ElectroCom61 Batch Testing"
echo -e "========================================${NC}"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Check if test directory exists
if [ ! -d "$TEST_DIR" ]; then
    echo -e "${RED}Error: Test directory not found: $TEST_DIR${NC}"
    exit 1
fi

# Get test images
IMAGES=($(ls "$TEST_DIR"/*.jpg 2>/dev/null | head -$NUM_IMAGES))

if [ ${#IMAGES[@]} -eq 0 ]; then
    echo -e "${RED}Error: No images found in $TEST_DIR${NC}"
    exit 1
fi

echo -e "${GREEN}Testing ${#IMAGES[@]} images...${NC}"
echo -e "${GREEN}Output directory: $OUTPUT_DIR${NC}"
echo ""

# Test each image
for i in "${!IMAGES[@]}"; do
    img="${IMAGES[$i]}"
    basename=$(basename "$img")
    num=$((i + 1))
    
    echo -e "${YELLOW}[$num/${#IMAGES[@]}] Testing: $basename${NC}"
    
    # Run grounding test
    ./test_electrocom.sh "$img" grounding > "$OUTPUT_DIR/${basename%.jpg}_grounding.txt" 2>&1
    
    # Run identification test
    ./test_electrocom.sh "$img" identify > "$OUTPUT_DIR/${basename%.jpg}_identify.txt" 2>&1
    
    echo -e "${GREEN}   ✓ Results saved${NC}"
    echo ""
done

echo -e "${BLUE}========================================"
echo "Batch Testing Complete!"
echo -e "========================================${NC}"
echo ""
echo -e "${GREEN}Results saved in: $OUTPUT_DIR/${NC}"
echo ""
echo "View results:"
echo "  ls -lh $OUTPUT_DIR/"
echo "  cat $OUTPUT_DIR/*_grounding.txt"
echo ""

# Generate summary
echo -e "${YELLOW}Generating summary...${NC}"

cat > "$OUTPUT_DIR/SUMMARY.txt" << EOF
ElectroCom61 Batch Test Summary
================================
Date: $(date)
Images tested: ${#IMAGES[@]}
Model: electrocom-vlm-q4_k_m.gguf

Test Images:
EOF

for img in "${IMAGES[@]}"; do
    echo "  - $(basename "$img")" >> "$OUTPUT_DIR/SUMMARY.txt"
done

cat >> "$OUTPUT_DIR/SUMMARY.txt" << EOF

Results:
  - Grounding results: *_grounding.txt
  - Identification results: *_identify.txt

To view a specific result:
  cat $OUTPUT_DIR/<filename>_grounding.txt

To compare with ground truth:
  Compare the predicted bounding boxes with the corresponding .txt files in:
  ../electronics-ai/claude/ElectroCom61/test/labels/
EOF

echo -e "${GREEN}✓ Summary saved to: $OUTPUT_DIR/SUMMARY.txt${NC}"
echo ""
