#!/usr/bin/env python3
"""
Utility script to check the overlap between files in split configs and actual files in the data directory.

Usage:
    python scripts/check_dataset_overlap.py
    python scripts/check_dataset_overlap.py --split split_v1_large --data-dir /path/to/h5ads
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Set
import yaml


def get_files_in_directory(data_dir: str) -> Set[str]:
    """Get all .h5ad files in the data directory."""
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"Error: Data directory does not exist: {data_dir}")
        return set()
    
    files = {f.name for f in data_path.glob("*.h5ad")}
    return files


def get_files_from_split_config(split_config: Dict) -> Dict[str, List[str]]:
    """Extract filenames from split config."""
    split_files = {}
    for key, filenames in split_config.items():
        if filenames is not None:
            # Extract just the filename (handle both strings and lists)
            file_list = []
            for file in filenames:
                if isinstance(file, str) and file.strip():
                    # Remove any leading/trailing whitespace and comments
                    file = file.strip()
                    if file and not file.startswith('#'):
                        file_list.append(file)
            split_files[key] = file_list
        else:
            split_files[key] = []
    return split_files


def check_overlap(
    split_files: Dict[str, List[str]], 
    existing_files: Set[str],
    data_dir: str
) -> Dict[str, Dict]:
    """Check overlap between split config files and existing files."""
    results = {}
    
    for split_name, file_list in split_files.items():
        if not file_list:
            results[split_name] = {
                'total_in_config': 0,
                'found': 0,
                'missing': 0,
                'found_files': [],
                'missing_files': [],
                'coverage': 0.0
            }
            continue
        
        found_files = []
        missing_files = []
        
        for filename in file_list:
            full_path = os.path.join(data_dir, filename)
            if os.path.exists(full_path):
                found_files.append(filename)
            else:
                missing_files.append(filename)
        
        results[split_name] = {
            'total_in_config': len(file_list),
            'found': len(found_files),
            'missing': len(missing_files),
            'found_files': found_files,
            'missing_files': missing_files,
            'coverage': len(found_files) / len(file_list) * 100 if file_list else 0
        }
    
    return results


def print_results(results: Dict[str, Dict], split_name: str = None):
    """Print overlap results in a readable format."""
    print("\n" + "=" * 80)
    print("DATASET OVERLAP ANALYSIS")
    print("=" * 80)
    
    for key, stats in results.items():
        if split_name and key != split_name:
            continue
            
        print(f"\n{split_name or key.upper()} Split:")
        print(f"  Total files in config: {stats['total_in_config']}")
        print(f"  Files found: {stats['found']} ({stats['coverage']:.1f}%)")
        print(f"  Files missing: {stats['missing']} ({100 - stats['coverage']:.1f}%)")
        
        if stats['missing'] > 0:
            print(f"\n  Missing files ({min(10, len(stats['missing_files']))} of {stats['missing']}):")
            for missing_file in stats['missing_files'][:10]:
                print(f"    - {missing_file}")
            if len(stats['missing_files']) > 10:
                print(f"    ... and {len(stats['missing_files']) - 10} more")
        
        if stats['found'] > 0 and stats['found'] <= 20:
            print(f"\n  Found files:")
            for found_file in stats['found_files']:
                print(f"    ✓ {found_file}")
        elif stats['found'] > 20:
            print(f"\n  Found files (first 10 of {stats['found']}):")
            for found_file in stats['found_files'][:10]:
                print(f"    ✓ {found_file}")
            print(f"    ... and {stats['found'] - 10} more")
    
    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Check overlap between split config files and actual data directory"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="split_v1_large",
        help="Split config name (default: split_v1_large)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to h5ads directory (default: from config)"
    )
    parser.add_argument(
        "--project-path",
        type=str,
        default="/lotterlab/users/riccardo/ML_BIO/Bio_FMs/RNA/scConcept",
        help="Path to project root (default: /lotterlab/users/riccardo/ML_BIO/Bio_FMs/RNA/scConcept)"
    )
    parser.add_argument(
        "--list-all-available",
        action="store_true",
        help="Also list all available .h5ad files in the data directory"
    )
    
    args = parser.parse_args()
    
    # Get project directory
    project_path = Path(args.project_path).resolve()
    if not project_path.exists():
        print(f"Error: Project path does not exist: {project_path}")
        sys.exit(1)
    
    # Find the split config file
    split_config_path = project_path / "src" / "concept" / "conf" / "split" / f"{args.split}.yaml"
    if not split_config_path.exists():
        print(f"Error: Split config file not found: {split_config_path}")
        sys.exit(1)
    
    # Load split config directly
    try:
        with open(split_config_path, 'r') as f:
            split_config = yaml.safe_load(f)
    except Exception as e:
        print(f"Error loading split config: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Get data directory
    if args.data_dir:
        data_dir = args.data_dir
    else:
        # Try to get from default path
        default_data_dir = "/lotterlab/datasets/VCC/DATASETS/SCFM_datasets/cxg_raw_2023-12-15/h5ads"
        if os.path.exists(default_data_dir):
            data_dir = default_data_dir
        else:
            print(f"Error: Data directory not specified and default not found.")
            print(f"Please specify --data-dir or ensure {default_data_dir} exists")
            sys.exit(1)
    
    print(f"Data directory: {data_dir}")
    print(f"Split config: {args.split}")
    
    # Get all files in directory
    print("\nScanning data directory...")
    existing_files = get_files_in_directory(data_dir)
    print(f"Found {len(existing_files)} .h5ad files in data directory")
    
    if args.list_all_available:
        print("\nAll available files in data directory:")
        sorted_files = sorted(existing_files)
        for i, filename in enumerate(sorted_files, 1):
            print(f"  {i:4d}. {filename}")
    
    # Get files from split config
    split_files = get_files_from_split_config(split_config)
    
    # Check overlap
    results = check_overlap(split_files, existing_files, data_dir)
    
    # Print results
    print_results(results)
    
    # Summary
    print("\nSUMMARY:")
    total_in_config = sum(r['total_in_config'] for r in results.values())
    total_found = sum(r['found'] for r in results.values())
    total_missing = sum(r['missing'] for r in results.values())
    
    print(f"  Total files in all splits: {total_in_config}")
    print(f"  Total found: {total_found} ({total_found/total_in_config*100:.1f}%)" if total_in_config > 0 else "  Total found: 0")
    print(f"  Total missing: {total_missing} ({total_missing/total_in_config*100:.1f}%)" if total_in_config > 0 else "  Total missing: 0")
    print(f"  Files in directory but not in config: {len(existing_files) - total_found}")
    
    # Check for files in directory that aren't in config
    config_files = set()
    for file_list in split_files.values():
        config_files.update(file_list)
    
    files_not_in_config = existing_files - config_files
    if files_not_in_config:
        print(f"\n  Files in directory but NOT in any split config ({min(20, len(files_not_in_config))} of {len(files_not_in_config)}):")
        for filename in sorted(list(files_not_in_config))[:20]:
            print(f"    • {filename}")
        if len(files_not_in_config) > 20:
            print(f"    ... and {len(files_not_in_config) - 20} more")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
