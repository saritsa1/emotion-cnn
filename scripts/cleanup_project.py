#!/usr/bin/env python3
"""
Project cleanup and organization script
"""
import os
import sys
import shutil
from pathlib import Path
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

class ProjectCleaner:
    """Clean up and organize project files"""
    
    def __init__(self):
        """Initialize cleaner"""
        self.project_root = Path(__file__).parent.parent
        
        # Files to keep (essential)
        self.essential_files = {
            "root": [
                "README.md",
                "DEPLOYMENT.md", 
                "QUICK_START.md",
                "requirements.txt",
                "action_plan.json"
            ],
            "core": [
                "utils.py",
                "ensemble.py", 
                "robust_detection.py",
                "explainability.py"
            ],
            "cli": [
                "train.py",
                "predict_ensemble.py",
                "webcam_robust.py"
            ],
            "api": [
                "main.py",
                "routes/",
                "schemas/",
                "middleware/"
            ],
            "web": [
                "app.py"
            ],
            "configs": [
                "settings.py",
                "config.yaml"
            ]
        }
        
        # Files to remove (duplicate/unused)
        self.files_to_remove = {
            "core": [
                "predict.py",  # Duplicate - replaced by predict_ensemble.py
                "predict_improved.py",  # Duplicate - replaced by ensemble
                "train.py",  # Duplicate - exists in cli/
                "train_transfer.py",  # Duplicate - integrated in cli/train.py
                "evaluate_model.py",  # Duplicate - integrated in test_balanced_dataset.py
                "gradcam.py"  # Duplicate - integrated in explainability.py
            ],
            "scripts": [
                "data_collection_guide.py",  # One-time guide, can be removed
                "download_free_datasets.py",  # Replaced by simple_free_dataset.py
                "free_dataset_collector.py"  # Replaced by simple_free_dataset.py
            ],
            "root": [
                "dataset_analysis_report.csv",  # Temporary analysis file
                "dataset_class_distribution.png",  # Temporary visualization
                "dataset_quality_analysis.png",  # Temporary visualization
                "dataset_collection_plan.json",  # Temporary planning file
                "datasets/",  # Empty directory
                "docs/",  # Empty directory
                "examples/",  # Empty directory
                "results/",  # Empty directory
                "src/",  # Empty directory
                "venv/",  # Virtual environment (user-specific)
                "__pycache__/"  # Python cache
            ]
        }
        
        # Directories to organize
        self.organization_plan = {
            "scripts/": {
                "keep": [
                    "analyze_dataset.py",
                    "improve_dataset.py", 
                    "simple_free_dataset.py",
                    "test_balanced_dataset.py",
                    "next_steps_guide.py"
                ],
                "move_to": {
                    "data/": [
                        "analyze_dataset.py",
                        "improve_dataset.py",
                        "simple_free_dataset.py"
                    ],
                    "testing/": [
                        "test_balanced_dataset.py"
                    ],
                    "guides/": [
                        "next_steps_guide.py"
                    ]
                }
            }
        }
    
    def analyze_project_structure(self):
        """Analyze current project structure"""
        print("PROJECT STRUCTURE ANALYSIS")
        print("="*50)
        
        # Count files by category
        categories = {}
        total_files = 0
        
        for root, dirs, files in os.walk(self.project_root):
            # Skip hidden directories
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            
            for file in files:
                if file.endswith('.py') or file.endswith('.md') or file.endswith('.json') or file.endswith('.yaml') or file.endswith('.txt'):
                    rel_path = os.path.relpath(os.path.join(root, file), self.project_root)
                    category = os.path.dirname(rel_path)
                    
                    if category not in categories:
                        categories[category] = []
                    categories[category].append(file)
                    total_files += 1
        
        print(f"Total files: {total_files}")
        print(f"\nFiles by category:")
        for category, files in sorted(categories.items()):
            print(f"  {category}: {len(files)} files")
            for file in files[:3]:  # Show first 3 files
                print(f"    - {file}")
            if len(files) > 3:
                print(f"    ... and {len(files) - 3} more")
        
        return categories
    
    def identify_duplicates(self):
        """Identify duplicate and unused files"""
        print("\nDUPLICATE/UNUSED FILES IDENTIFICATION")
        print("="*50)
        
        duplicates_found = []
        
        for category, files in self.files_to_remove.items():
            if category == "root":
                category_path = self.project_root
            else:
                category_path = self.project_root / category
            
            for file in files:
                if file.endswith('/'):
                    # Directory
                    dir_path = category_path / file.rstrip('/')
                    if dir_path.exists():
                        duplicates_found.append(str(dir_path))
                        print(f"  DIRECTORY: {dir_path}")
                else:
                    # File
                    file_path = category_path / file
                    if file_path.exists():
                        duplicates_found.append(str(file_path))
                        print(f"  FILE: {file_path}")
        
        print(f"\nTotal duplicates/unused files: {len(duplicates_found)}")
        return duplicates_found
    
    def create_clean_structure(self):
        """Create clean project structure"""
        print("\nCLEAN PROJECT STRUCTURE PLAN")
        print("="*50)
        
        clean_structure = {
            "/": {
                "README.md": "Project documentation",
                "DEPLOYMENT.md": "Deployment guide", 
                "QUICK_START.md": "Quick start guide",
                "requirements.txt": "Dependencies",
                "action_plan.json": "Project action plan"
            },
            "/core/": {
                "utils.py": "Core utilities and EmotionPredictor",
                "ensemble.py": "Ensemble learning system",
                "robust_detection.py": "Multi-pose and lighting handling",
                "explainability.py": "AI explainability (Grad-CAM)"
            },
            "/cli/": {
                "train.py": "Training CLI with balanced dataset support",
                "predict_ensemble.py": "Ensemble prediction CLI",
                "webcam_robust.py": "Robust real-time webcam detection"
            },
            "/api/": {
                "main.py": "FastAPI main application",
                "routes/": "API routes",
                "schemas/": "Pydantic schemas",
                "middleware/": "Custom middleware"
            },
            "/web/": {
                "app.py": "Streamlit web interface"
            },
            "/configs/": {
                "settings.py": "Configuration management",
                "config.yaml": "YAML configuration"
            },
            "/scripts/": {
                "data/": "Data collection and processing",
                "testing/": "Testing and evaluation",
                "guides/": "User guides and documentation"
            },
            "/model/": {
                "": "Trained models (.h5 files)"
            },
            "/balanced_free_dataset/": {
                "": "Balanced dataset for training/testing"
            }
        }
        
        for path, contents in clean_structure.items():
            print(f"\n{path}")
            for item, description in contents.items():
                if item:
                    print(f"  {item:<25} - {description}")
                else:
                    print(f"  {'':<25} - {description}")
        
        return clean_structure
    
    def generate_cleanup_script(self, output_file: str = "cleanup_commands.txt"):
        """Generate cleanup commands"""
        commands = []
        
        commands.append("#!/bin/bash")
        commands.append("# Project cleanup commands")
        commands.append("#")
        commands.append("# WARNING: This will permanently delete files!")
        commands.append("# Review before running!")
        commands.append("")
        
        # Remove duplicate files
        for category, files in self.files_to_remove.items():
            if category == "root":
                base_path = "."
            else:
                base_path = category
            
            for file in files:
                if file.endswith('/'):
                    commands.append(f"# Remove empty directory: {base_path}/{file.rstrip('/')}")
                    commands.append(f"rmdir '{base_path}/{file.rstrip('/')}' 2>/dev/null || true")
                else:
                    commands.append(f"# Remove duplicate file: {base_path}/{file}")
                    commands.append(f"rm -f '{base_path}/{file}'")
                commands.append("")
        
        # Organize scripts
        scripts_org = self.organization_plan.get("scripts/", {})
        for target_dir, files in scripts_org.get("move_to", {}).items():
            commands.append(f"# Create directory: scripts/{target_dir}")
            commands.append(f"mkdir -p 'scripts/{target_dir}'")
            for file in files:
                commands.append(f"# Move: scripts/{file} -> scripts/{target_dir}/{file}")
                commands.append(f"mv 'scripts/{file}' 'scripts/{target_dir}/{file}' 2>/dev/null || true")
            commands.append("")
        
        # Clean Python cache
        commands.append("# Clean Python cache files")
        commands.append("find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true")
        commands.append("find . -name '*.pyc' -delete 2>/dev/null || true")
        commands.append("")
        
        # Remove temporary files
        commands.append("# Remove temporary analysis files")
        commands.append("rm -f dataset_analysis_report.csv")
        commands.append("rm -f dataset_*.png")
        commands.append("rm -f dataset_collection_plan.json")
        commands.append("")
        
        with open(output_file, 'w') as f:
            f.write('\n'.join(commands))
        
        print(f"\nCleanup commands saved to: {output_file}")
        print("Review and run: bash cleanup_commands.txt")
    
    def execute_safe_cleanup(self):
        """Execute safe cleanup operations"""
        print("\nEXECUTING SAFE CLEANUP")
        print("="*50)
        
        removed_count = 0
        
        # Remove Python cache (safe)
        cache_removed = 0
        for root, dirs, files in os.walk(self.project_root):
            # Remove __pycache__ directories
            if '__pycache__' in dirs:
                cache_path = os.path.join(root, '__pycache__')
                try:
                    shutil.rmtree(cache_path)
                    cache_removed += 1
                    print(f"  Removed: {cache_path}")
                except:
                    pass
                dirs.remove('__pycache__')
            
            # Remove .pyc files
            for file in files:
                if file.endswith('.pyc'):
                    pyc_path = os.path.join(root, file)
                    try:
                        os.remove(pyc_path)
                        cache_removed += 1
                        print(f"  Removed: {pyc_path}")
                    except:
                        pass
        
        print(f"\nPython cache files removed: {cache_removed}")
        
        # Remove empty directories (safe)
        empty_dirs = []
        for root, dirs, files in os.walk(self.project_root, topdown=False):
            for dir_name in dirs:
                dir_path = os.path.join(root, dir_name)
                try:
                    if not os.listdir(dir_path):  # Empty directory
                        os.rmdir(dir_path)
                        empty_dirs.append(dir_path)
                        print(f"  Removed empty directory: {dir_path}")
                except:
                    pass
        
        print(f"\nEmpty directories removed: {len(empty_dirs)}")
        removed_count = cache_removed + len(empty_dirs)
        
        return removed_count
    
    def create_project_summary(self):
        """Create clean project summary"""
        summary = {
            "project_name": "Emotion CNN Detection System",
            "version": "2.0 - Balanced & Ensemble",
            "status": "Production Ready",
            "key_features": [
                "All 7 emotions detected",
                "Balanced dataset (6,104 images)",
                "Ensemble learning (2 models)",
                "Robust detection (multi-pose + lighting)",
                "100% free solution"
            ],
            "structure": {
                "core/": "Core functionality (utils, ensemble, robust detection)",
                "cli/": "Command line tools (train, predict, webcam)",
                "api/": "REST API endpoints",
                "web/": "Streamlit web interface",
                "configs/": "Configuration management",
                "scripts/": "Data processing and testing tools",
                "model/": "Trained models",
                "balanced_free_dataset/": "Balanced dataset"
            },
            "performance": {
                "accuracy": "45.66% overall",
                "emotions_detected": "7/7",
                "confidence": "76.96% average",
                "processing_time": "0.16s per image",
                "cost": "$0 (100% free)"
            },
            "next_steps": [
                "Test webcam robust detection",
                "Start API server",
                "Test web interface",
                "Train new models on balanced dataset"
            ]
        }
        
        with open('project_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\nProject summary created: project_summary.json")

def main():
    """Main cleanup function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Project cleanup and organization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--action',
        choices=['analyze', 'identify', 'plan', 'script', 'safe-clean', 'summary'],
        default='analyze',
        help='Cleanup action'
    )
    
    args = parser.parse_args()
    
    cleaner = ProjectCleaner()
    
    if args.action == 'analyze':
        cleaner.analyze_project_structure()
    
    elif args.action == 'identify':
        cleaner.identify_duplicates()
    
    elif args.action == 'plan':
        cleaner.create_clean_structure()
    
    elif args.action == 'script':
        cleaner.generate_cleanup_script()
    
    elif args.action == 'safe-clean':
        removed = cleaner.execute_safe_cleanup()
        print(f"\nSafe cleanup completed: {removed} items removed")
    
    elif args.action == 'summary':
        cleaner.create_project_summary()
    
    elif args.action == 'all':
        cleaner.analyze_project_structure()
        cleaner.identify_duplicates()
        cleaner.create_clean_structure()
        cleaner.generate_cleanup_script()
        cleaner.create_project_summary()

if __name__ == "__main__":
    main()
