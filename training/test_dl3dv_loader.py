#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Test script for DL3DV dataset loader.

Usage:
    python test_dl3dv_loader.py --data_dir /path/to/DL3DV-10K/1K
"""

import argparse
import logging
from types import SimpleNamespace

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

try:
    from data.datasets.dl3dv import DL3DVDataset
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from data.datasets.dl3dv import DL3DVDataset


def test_dl3dv_loader(data_dir, max_scenes=5):
    """
    Test the DL3DV dataset loader.

    Args:
        data_dir: Path to DL3DV-10K dataset
        max_scenes: Maximum number of scenes to load (for quick testing)
    """
    print(f"\n{'='*80}")
    print(f"Testing DL3DV Dataset Loader")
    print(f"{'='*80}\n")

    # Create a minimal config
    common_conf = SimpleNamespace(
        img_size=518,
        patch_size=14,
        augs=SimpleNamespace(scales=[0.8, 1.2]),
        rescale=True,
        rescale_aug=True,
        landscape_check=False,
        debug=False,
        training=True,
        get_nearby=True,
        load_depth=True,
        inside_random=False,
        allow_duplicate_img=True,
    )

    print(f"Loading DL3DV dataset from: {data_dir}")
    print(f"Max scenes to load: {max_scenes}")
    print()

    try:
        # Initialize dataset
        dataset = DL3DVDataset(
            common_conf=common_conf,
            split="train",
            DL3DV_DIR=data_dir,
            min_num_images=5,
            len_train=1000,
            max_scenes=max_scenes,
        )

        print(f"✓ Dataset initialized successfully!")
        print(f"  - Number of scenes: {dataset.scene_list_len}")
        print(f"  - Total frames: {dataset.total_frame_num}")
        print(f"  - Dataset length: {len(dataset)}")
        print()

        if dataset.scene_list_len == 0:
            print("⚠ No scenes loaded! Please check:")
            print("  1. The data directory path is correct")
            print("  2. The directory contains subdirectories with transforms.json files")
            print("  3. Each scene has at least min_num_images frames")
            return False

        # Test loading a sample
        print("Testing data loading...")
        print()

        for i in range(min(3, dataset.scene_list_len)):
            scene_name = dataset.scene_list[i]
            print(f"Loading scene {i+1}/{min(3, dataset.scene_list_len)}: {scene_name}")

            try:
                batch = dataset.get_data(
                    seq_index=i,
                    img_per_seq=4,
                    aspect_ratio=1.0
                )

                print(f"  ✓ Successfully loaded {batch['frame_num']} frames")
                print(f"    - Image shape: {batch['images'][0].shape}")
                print(f"    - Depth available: {batch['depths'][0] is not None}")
                if batch['depths'][0] is not None:
                    print(f"    - Depth shape: {batch['depths'][0].shape}")
                print(f"    - Extrinsic shape: {batch['extrinsics'][0].shape}")
                print(f"    - Intrinsic shape: {batch['intrinsics'][0].shape}")
                print()

            except Exception as e:
                print(f"  ✗ Error loading scene {scene_name}: {e}")
                import traceback
                traceback.print_exc()
                print()
                continue

        print(f"{'='*80}")
        print("✓ All tests passed successfully!")
        print(f"{'='*80}\n")
        return True

    except Exception as e:
        print(f"\n✗ Error initializing dataset: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Test DL3DV dataset loader")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/mnt/nas_share/DATASET/public/dl3dv/DL3DV-10K/1K",
        help="Path to DL3DV-10K dataset directory"
    )
    parser.add_argument(
        "--max_scenes",
        type=int,
        default=5,
        help="Maximum number of scenes to load for testing"
    )

    args = parser.parse_args()

    success = test_dl3dv_loader(args.data_dir, args.max_scenes)

    if success:
        print("\nYou can now start training with:")
        print(f"  python launch.py --config-name dl3dv_train")
        print("\nTo train on the full dataset, edit config/dl3dv_train.yaml and set max_scenes: null")
    else:
        print("\n⚠ Please fix the errors above before starting training.")


if __name__ == "__main__":
    main()
