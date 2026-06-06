import os
from datasets import load_dataset

print("Downloading and loading dataset from Hugging Face...")
# 1. Load the dataset
dataset = load_dataset("medwa126/GardensPointWalking")

# 2. Define your target local directory
output_base_dir = "data/GardensPoint"

print("Extracting images to disk...")
# 3. Loop through the dataset splits and save the images
for split_name in dataset.keys():
    split_data = dataset[split_name]
    
    for idx, sample in enumerate(split_data):
        img = sample['image']
        
        # Hugging Face imagefolder structures often use 'label' or an internal folder name.
        # We will group them by their split name or label to keep them organized.
        folder_label = str(sample.get('label', split_name))
        
        # Map numerical or string labels to clear folder names if needed,
        # otherwise it will just create folders matching the dataset structure.
        target_dir = os.path.join(output_base_dir, folder_label)
        os.makedirs(target_dir, exist_ok=True)
        
        # Save image as a standard JPEG
        img_path = os.path.join(target_dir, f"frame_{idx:05d}.jpg")
        img.save(img_path, "JPEG")

print(f"Done! All images have been extracted to: {output_base_dir}/")