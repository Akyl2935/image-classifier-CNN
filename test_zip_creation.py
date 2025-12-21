"""
Quick test to see what folders exist before creating zip.
"""
from pathlib import Path

root = Path('.').resolve()
print(f"Current working directory: {root}")
print("\nChecking for essential folders:")
print("-" * 50)

folders_to_check = ["src", "models", "results"]
for folder in folders_to_check:
    folder_path = root / folder
    if folder_path.exists():
        print(f"✅ {folder}/ EXISTS")
        if folder_path.is_dir():
            files = list(folder_path.rglob('*'))
            print(f"   Files found: {len([f for f in files if f.is_file()])}")
            for f in files:
                if f.is_file():
                    print(f"   - {f.relative_to(root)}")
    else:
        print(f"❌ {folder}/ NOT FOUND at {folder_path}")

