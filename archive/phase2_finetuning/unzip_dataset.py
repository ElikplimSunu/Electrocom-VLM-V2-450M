import modal

app = modal.App("unzip-dataset")
volume = modal.Volume.from_name("electrocom-vlm")

@app.function(volumes={"/data": volume})
def unzip():
    import zipfile
    from pathlib import Path
    
    zip_path = Path("/data/electronic_detection.zip")
    extract_path = Path("/data/")
    
    print(f"Unzipping {zip_path} to {extract_path}...")
    
    if not zip_path.exists():
        print(f"Error: {zip_path} not found!")
        return

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    
    print("Unzip successful!")
    volume.commit()

@app.local_entrypoint()
def main():
    unzip.remote()
