#!/usr/bin/env python3
"""
MedMNIST to Neural Network Console (NNC) Dataset Converter

This script downloads MedMNIST datasets and converts them to NNC-compatible format:
- Saves images as PNG files
- Creates CSV files with image paths and labels (train.csv, val.csv, test.csv)
"""

import os
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import medmnist
from medmnist import INFO


def get_available_datasets():
    """Get list of available MedMNIST datasets"""
    return list(INFO.keys())


def download_and_convert_dataset(dataset_name, output_dir, download=True):
    """
    Download MedMNIST dataset and convert to NNC format

    Args:
        dataset_name: Name of the MedMNIST dataset (e.g., 'pathmnist', 'chestmnist')
        output_dir: Directory to save images and CSV files
        download: Whether to download the dataset
    """

    # Get dataset info
    info = INFO[dataset_name]
    print(f"\nDataset: {dataset_name}")
    print(f"Description: {info['description']}")
    print(f"Task: {info['task']}")
    print(f"Number of classes: {info['n_channels']} channels, {info['n_samples']} samples")

    # Get the dataset class
    DataClass = getattr(medmnist, info['python_class'])

    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    train_img_dir = os.path.join(output_dir, 'train')
    val_img_dir = os.path.join(output_dir, 'val')
    test_img_dir = os.path.join(output_dir, 'test')

    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(test_img_dir, exist_ok=True)

    # Download datasets
    print("\nDownloading datasets...")
    train_dataset = DataClass(split='train', download=download)
    val_dataset = DataClass(split='val', download=download)
    test_dataset = DataClass(split='test', download=download)

    def save_split(dataset, img_dir, csv_filename, split_name):
        """Save images and create CSV for a split"""
        print(f"\nProcessing {split_name} split ({len(dataset)} samples)...")

        csv_data = []

        for idx in tqdm(range(len(dataset))):
            img, label = dataset[idx]

            # Convert to PIL Image if needed
            if isinstance(img, np.ndarray):
                # Handle grayscale images
                if img.shape[-1] == 1:
                    img = img.squeeze()
                img = Image.fromarray(img.astype(np.uint8))

            # Save image
            img_filename = f"{idx:06d}.png"
            img_path = os.path.join(img_dir, img_filename)
            img.save(img_path)

            # Get label value
            if isinstance(label, np.ndarray):
                label_val = int(label[0])
            else:
                label_val = int(label)

            # Add to CSV data (relative path from output_dir)
            relative_img_path = os.path.join(split_name, img_filename)
            csv_data.append({
                'x:image': relative_img_path,
                'y:label': label_val
            })

        # Create CSV file
        df = pd.DataFrame(csv_data)
        csv_path = os.path.join(output_dir, csv_filename)
        df.to_csv(csv_path, index=False)
        print(f"Saved CSV: {csv_path}")
        print(f"Sample data:\n{df.head()}")

        return df

    # Process all splits
    train_df = save_split(train_dataset, train_img_dir, 'train.csv', 'train')
    val_df = save_split(val_dataset, val_img_dir, 'val.csv', 'val')
    test_df = save_split(test_dataset, test_img_dir, 'test.csv', 'test')

    # Print summary
    print("\n" + "="*60)
    print("Conversion completed!")
    print("="*60)
    print(f"Output directory: {output_dir}")
    print(f"\nDataset statistics:")
    print(f"  Training samples: {len(train_df)}")
    print(f"  Validation samples: {len(val_df)}")
    print(f"  Test samples: {len(test_df)}")
    print(f"  Total samples: {len(train_df) + len(val_df) + len(test_df)}")
    print(f"\nLabel distribution (training set):")
    print(train_df['y:label'].value_counts().sort_index())

    # Get actual image dimensions from first image
    first_img = train_dataset[0][0]
    if isinstance(first_img, np.ndarray):
        img_shape = first_img.shape
    else:
        img_shape = np.array(first_img).shape

    # Create a README file
    readme_path = os.path.join(output_dir, 'README.txt')
    with open(readme_path, 'w') as f:
        f.write(f"MedMNIST Dataset: {dataset_name}\n")
        f.write(f"="*60 + "\n\n")
        f.write(f"Description: {info['description']}\n")
        f.write(f"Task: {info['task']}\n")
        f.write(f"Number of classes: {len(train_df['y:label'].unique())}\n")
        f.write(f"Image shape: {img_shape}\n")
        f.write(f"Number of channels: {info['n_channels']}\n\n")
        f.write("Files:\n")
        f.write("  - train.csv: Training data\n")
        f.write("  - val.csv: Validation data\n")
        f.write("  - test.csv: Test data\n")
        f.write("  - train/: Training images\n")
        f.write("  - val/: Validation images\n")
        f.write("  - test/: Test images\n\n")
        f.write("For Neural Network Console:\n")
        f.write("  1. Open Neural Network Console\n")
        f.write("  2. Create a new project\n")
        f.write("  3. Go to DATASET tab\n")
        f.write("  4. Import train.csv for training\n")
        f.write("  5. Import val.csv for validation\n")
        f.write("  6. Create your neural network in EDIT tab\n")
        f.write("  7. Train your model in TRAINING tab\n")

    print(f"\nREADME created: {readme_path}")
    print("\n" + "="*60)


def main():
    parser = argparse.ArgumentParser(
        description='Convert MedMNIST dataset to Neural Network Console format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # List all available datasets
  python prepare_for_nnc.py --list

  # Convert PathMNIST dataset
  python prepare_for_nnc.py --dataset pathmnist --output ./pathmnist_nnc

  # Convert ChestMNIST dataset
  python prepare_for_nnc.py --dataset chestmnist --output ./chestmnist_nnc
        '''
    )

    parser.add_argument(
        '--list',
        action='store_true',
        help='List all available MedMNIST datasets'
    )

    parser.add_argument(
        '--dataset',
        type=str,
        help='Name of the MedMNIST dataset to convert (e.g., pathmnist, chestmnist)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='./output',
        help='Output directory for converted dataset (default: ./output)'
    )

    parser.add_argument(
        '--no-download',
        action='store_true',
        help='Do not download dataset (use cached data)'
    )

    args = parser.parse_args()

    # List available datasets
    if args.list:
        print("\nAvailable MedMNIST datasets:")
        print("="*60)
        for dataset_name in sorted(get_available_datasets()):
            info = INFO[dataset_name]
            print(f"\n{dataset_name}:")
            print(f"  Description: {info['description']}")
            print(f"  Task: {info['task']}")
            if 'n_samples' in info:
                n_samples = info['n_samples']
                if isinstance(n_samples, dict):
                    total = sum(n_samples.values())
                    print(f"  Total samples: {total} (train: {n_samples.get('train', 'N/A')}, val: {n_samples.get('val', 'N/A')}, test: {n_samples.get('test', 'N/A')})")
                else:
                    print(f"  Samples: {n_samples}")
        print("\n" + "="*60)
        return

    # Check if dataset is specified
    if not args.dataset:
        parser.error("Please specify --dataset or use --list to see available datasets")

    # Validate dataset name
    dataset_name = args.dataset.lower()
    if dataset_name not in get_available_datasets():
        print(f"Error: Unknown dataset '{dataset_name}'")
        print(f"Use --list to see available datasets")
        return

    # Convert dataset
    download_and_convert_dataset(
        dataset_name=dataset_name,
        output_dir=args.output,
        download=not args.no_download
    )


if __name__ == '__main__':
    main()
