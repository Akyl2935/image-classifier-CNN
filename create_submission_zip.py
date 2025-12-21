"""
Create submission zip file for professor.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""

import zipfile
import os
from pathlib import Path

def create_submission_zip():
    """Create zip file with essential project files only."""
    zip_name = "Akyl_Abdrakhmanov_41984_DL_Lab01.zip"
    
    # Remove old zip if exists
    if os.path.exists(zip_name):
        os.remove(zip_name)
        print(f"Removed existing {zip_name}")
    
    # Get absolute path to project root
    root = Path(__file__).parent.resolve()
    
    print(f"Project root: {root}")
    
    # Essential files ONLY (explicitly list what's needed for submission)
    essential_files = [
        # Core scripts
        "train.py",
        "evaluate.py", 
        "infer.py",
        "predict_gui.py",
        "predict_image.py",
        "organize_data.py",
        "plot_training.py",
        # Documentation
        "README.md",
        "REPORT.md",
        "AUTHOR_INFO.txt",
        # Jupyter notebook
        "notebook.ipynb"
    ]
    
    # Essential directories
    essential_dirs = [
        "src",      # Dataset and model modules
        "models"    # Trained model weights
    ]
    
    # Exclude these helper/development files
    exclude_files = {
        "create_submission_zip.py",  # This script itself
        "CREATE_ZIP.bat",            # Batch helper
        "test_dataset.py",           # Testing script (optional)
        "DEMO_FOR_TEACHER.md",       # Helper doc
        "QUICK_START.md",            # Helper doc
        "START_HERE.md",             # Helper doc
        "ZIP_INSTRUCTIONS.md",       # Helper doc
        ".gitignore",
        ".DS_Store",
        ".vscode"  # VS Code settings
    }
    
    # Exclude directories (only exclude if in full path, not as substring)
    exclude_dir_names = {
        "__pycache__",
        ".git",
        "venv",
        ".venv",
        "data",
        "organize",
        ".vscode"
    }
    
    print(f"Creating {zip_name}...")
    print("Including only essential files for submission.")
    print("-" * 50)
    
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        files_added = 0
        
        # Add essential files explicitly
        for file_name in essential_files:
            file_path = root / file_name
            if file_path.exists() and file_path.is_file():
                try:
                    zipf.write(file_path, file_name)
                    print(f"✅ Added: {file_name}")
                    files_added += 1
                except Exception as e:
                    print(f"⚠️  Warning: Could not add {file_name}: {e}")
            else:
                print(f"⚠️  Warning: {file_name} not found (skipping)")
        
        # Add essential directories - EXPLICITLY
        print("\n" + "="*50)
        print("ADDING FOLDERS")
        print("="*50)
        
        for dir_name in essential_dirs:
            dir_path = root / dir_name
            print(f"\n🔍 Checking folder: {dir_name}")
            print(f"   Full path: {dir_path}")
            print(f"   Exists: {dir_path.exists()}")
            if dir_path.exists():
                print(f"   Is directory: {dir_path.is_dir()}")
            
            if not dir_path.exists():
                print(f"   ❌ ERROR: Folder does not exist!")
                continue
            
            if not dir_path.is_dir():
                print(f"   ❌ ERROR: Path exists but is not a directory!")
                continue
            
            # Get all files in directory - SIMPLE AND DIRECT
            all_files = []
            try:
                print(f"   Scanning {dir_path}...")
                # Use rglob to get all files recursively
                for item in dir_path.rglob('*'):
                    if item.is_file():
                        # Check if file path contains excluded directory name
                        item_str = str(item)
                        skip = False
                        for excluded in exclude_dir_names:
                            # Only skip if excluded name is a separate directory component
                            # e.g., skip if path contains "/__pycache__/" but not "/src/__pycache__/test.py"
                            if f'/{excluded}/' in item_str or f'\\{excluded}\\' in item_str:
                                skip = True
                                break
                        if not skip:
                            all_files.append(item)
                            print(f"   Found: {item.relative_to(root)}")
                                
            except Exception as e:
                print(f"   ❌ Error scanning directory: {e}")
                import traceback
                traceback.print_exc()
                continue
            
            print(f"   ✓ Found {len(all_files)} files to add")
            
            if len(all_files) == 0:
                print(f"   ❌ ERROR: No files found in {dir_name}/")
                print(f"   This is a problem - folder exists but no files!")
                continue
            
            # Add each file
            for file_path in all_files:
                try:
                    # Get relative path from root
                    relative_path = file_path.relative_to(root)
                    # Convert to forward slashes for zip
                    zip_path = str(relative_path).replace('\\', '/')
                    
                    # Write to zip
                    zipf.write(file_path, zip_path)
                    print(f"   ✅ {zip_path}")
                    files_added += 1
                except Exception as e:
                    print(f"   ❌ FAILED to add {file_path.name}: {e}")
            
            print(f"   ✓ Added {len(all_files)} files from {dir_name}/")
        
        # Add results folder if it exists (optional)
        results_dir = root / "results"
        if results_dir.exists():
            print(f"\n📁 Adding directory: results/")
            for file in results_dir.rglob('*'):
                if file.is_file():
                    try:
                        arcname = file.relative_to(root)
                        zipf.write(file, arcname)
                        print(f"   ✅ {arcname}")
                        files_added += 1
                    except Exception as e:
                        print(f"   ⚠️  Could not add {file}: {e}")
        
        if files_added == 0:
            raise Exception("ERROR: No files were added to the zip! Check paths.")
    
    # Verify zip was created and get file size
    if not os.path.exists(zip_name):
        raise Exception(f"Zip file {zip_name} was not created!")
    
    size_mb = os.path.getsize(zip_name) / (1024 * 1024)
    
    # Test zip integrity
    try:
        test_zip = zipfile.ZipFile(zip_name, 'r')
        test_zip.testzip()
        test_zip.close()
        print("-" * 50)
        print(f"✅ Successfully created: {zip_name}")
        print(f"   Size: {size_mb:.2f} MB")
        print(f"   Files added: {files_added}")
        print(f"   ✅ Zip file is valid and ready!")
        print(f"\n📦 Included Essential Files:")
        print(f"   ✓ Core Python scripts (train.py, evaluate.py, infer.py, etc.)")
        print(f"   ✓ Documentation (README.md, REPORT.md)")
        print(f"   ✓ Jupyter notebook (notebook.ipynb)")
        print(f"   ✓ src/ folder (dataset and model modules)")
        print(f"   ✓ models/ folder (trained model weights)")
        if results_dir.exists():
            print(f"   ✓ results/ folder (plots and metrics)")
        print(f"\n❌ Excluded (Development/Helper Files):")
        print(f"   ✗ create_submission_zip.py (this script)")
        print(f"   ✗ CREATE_ZIP.bat (helper)")
        print(f"   ✗ Helper documentation files (QUICK_START.md, etc.)")
        print(f"   ✗ venv/ (virtual environment)")
        print(f"   ✗ data/ (too large - mention in README where to get it)")
        print(f"   ✗ __pycache__/ (cache files)")
    except zipfile.BadZipFile:
        raise Exception(f"ERROR: Created zip file is corrupted! Please try again.")

if __name__ == "__main__":
    create_submission_zip()


