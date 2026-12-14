import json
import math

# Path to your original data file
input_file = "data/CaseText_only/SCI_56k_single_5k_summarised.json"

print(f"Loading {input_file}...")
with open(input_file, 'r') as f:
    dataset = json.load(f)

# Split into 4 chunks
chunk_size = math.ceil(len(dataset) / 4)

for i in range(4):
    start = i * chunk_size
    end = (i + 1) * chunk_size
    chunk = dataset[start:end]
    
    # Save directly into the same folder so you can find them easily
    out_name = f"data/CaseText_only/dataset_chunk_{i+1}.json"
    with open(out_name, 'w') as f:
        json.dump(chunk, f)
    print(f"Created {out_name} with {len(chunk)} cases.")