# Training VGGT on DL3DV-10K Dataset

This guide explains how to train VGGT on the DL3DV-10K dataset.

## Dataset Overview

DL3DV-10K is a large-scale scene dataset containing 10,510 multi-view scenes with 51.2 million frames. The dataset uses NeRFStudio data format with COLMAP-calculated camera poses.

- **Website**: https://dl3dv-10k.github.io/DL3DV-10K/
- **GitHub**: https://github.com/DL3DV-10K/Dataset
- **Paper**: https://arxiv.org/abs/2312.16256

## Prerequisites

1. **Download the dataset**: Follow instructions at https://github.com/DL3DV-10K/Dataset
2. **Dataset format**: The dataset should contain scenes with `transforms.json` files (NeRFStudio format)
3. **Expected directory structure**:
   ```
   DL3DV-10K/1K/
   ├── scene_001/
   │   ├── transforms.json
   │   └── images/
   │       ├── frame_00001.jpg
   │       ├── frame_00002.jpg
   │       └── ...
   ├── scene_002/
   │   ├── transforms.json
   │   └── images/
   │       └── ...
   └── ...
   ```

## Quick Start

### 1. Test the Dataset Loader

Before starting training, verify that the dataset loader works correctly:

```bash
cd training
python test_dl3dv_loader.py --data_dir /mnt/nas_share/DATASET/public/dl3dv/DL3DV-10K/1K --max_scenes 5
```

This will:
- Load up to 5 scenes from the dataset
- Verify the data format is correct
- Display information about loaded scenes and frames

### 2. Configure the Training

Edit `config/dl3dv_train.yaml` to adjust settings:

```yaml
data:
  train:
    dataset:
      dataset_configs:
        - _target_: data.datasets.dl3dv.DL3DVDataset
          split: train
          DL3DV_DIR: /mnt/nas_share/DATASET/public/dl3dv/DL3DV-10K/1K  # Update this path
          min_num_images: 10      # Minimum frames per scene
          len_train: 100000       # Training dataset length
          max_scenes: null        # Set to small number (e.g., 10) for debugging, null for all scenes
```

**Important parameters**:
- `DL3DV_DIR`: Path to your DL3DV-10K dataset
- `min_num_images`: Minimum number of frames required per scene (default: 10)
- `max_scenes`: Limit number of scenes for debugging (set to `null` for full dataset)
- `len_train`: Virtual dataset length for training

### 3. Start Training

Launch training with the DL3DV configuration:

```bash
cd training
python launch.py --config-name dl3dv_train
```

For multi-GPU training:

```bash
python launch.py --config-name dl3dv_train
```

The launch script will automatically use all available GPUs with DistributedDataParallel (DDP).

### 4. Resume Training

To resume from a checkpoint, edit `config/dl3dv_train.yaml`:

```yaml
checkpoint:
  resume_checkpoint_path: logs/vggt_dl3dv_10k/ckpts/checkpoint_epoch_10.pth
  strict: False
```

Then launch training as usual.

## Dataset Loader Features

The DL3DVDataset class (`data/datasets/dl3dv.py`) includes:

- **Automatic scene discovery**: Finds all scenes with `transforms.json` files
- **NeRFStudio format support**: Reads camera parameters from transforms.json
- **Coordinate conversion**: Converts from NeRF/OpenGL to OpenCV convention
- **Depth support**: Loads depth maps if available (from `depth_file_path` in transforms.json)
- **Flexible camera parameters**: Supports both per-frame and global camera parameters
- **Robust path handling**: Tries multiple common path patterns for images

## Configuration Options

### Common Configuration (in dl3dv_train.yaml)

```yaml
common_config:
  img_size: 518              # Target image size (width)
  patch_size: 14             # Vision transformer patch size
  load_depth: True           # Load depth maps if available
  get_nearby: True           # Enable nearby frame sampling
  allow_duplicate_img: True  # Allow duplicate images in batch
  img_nums: [2, 24]          # Range of images per batch
```

### Dataset-Specific Configuration

```yaml
DL3DV_DIR: /path/to/DL3DV-10K/1K
min_num_images: 10     # Skip scenes with fewer frames
len_train: 100000      # Virtual dataset length
max_scenes: null       # Limit scenes (null = all scenes)
```

## Troubleshooting

### No scenes loaded

If the test script reports 0 scenes loaded:

1. **Check the path**: Verify `DL3DV_DIR` points to the correct directory
2. **Check structure**: Ensure subdirectories contain `transforms.json` files
3. **Check frame count**: Scenes with fewer than `min_num_images` frames are skipped
4. **Check logs**: Look for warnings about missing files or parsing errors

### Image paths not found

The loader tries multiple path patterns:
- `{scene_dir}/{file_path}`
- `{scene_dir}/images/{file_path}`
- `{scene_dir}/{file_path}.png`
- `{scene_dir}/{file_path}.jpg`

If images are in a different location, you may need to adjust the loader.

### Memory issues

If you run out of memory:

1. Reduce `max_img_per_gpu` in config (default: 48)
2. Reduce `img_size` (default: 518)
3. Set `max_scenes` to a smaller number
4. Enable gradient accumulation: set `accum_steps: 4` or higher

### Coordinate system issues

The loader converts from NeRF/OpenGL convention (used by DL3DV) to OpenCV convention (used by VGGT):
- **NeRF**: +X right, +Y up, +Z back
- **OpenCV**: +X right, +Y down, +Z forward

If you see strange camera poses, check the `nerf_matrix_to_opencv()` function in `dl3dv.py`.

## Training Tips

1. **Start small**: Test with `max_scenes: 10` to verify everything works
2. **Monitor logs**: Check `logs/vggt_dl3dv_10k/` for training progress
3. **Use TensorBoard**: View training metrics with `tensorboard --logdir logs/vggt_dl3dv_10k/tensorboard`
4. **Checkpoint frequently**: Default is every 5 epochs (`save_freq: 5`)
5. **Validate regularly**: Default is every 5 epochs (`val_epoch_freq: 5`)

## Combining with Other Datasets

You can train on multiple datasets simultaneously by adding them to `dataset_configs`:

```yaml
dataset:
  _target_: data.composed_dataset.ComposedDataset
  dataset_configs:
    - _target_: data.datasets.dl3dv.DL3DVDataset
      split: train
      DL3DV_DIR: /path/to/DL3DV-10K/1K
    - _target_: data.datasets.co3d.Co3dDataset
      split: train
      CO3D_DIR: /path/to/CO3D
      CO3D_ANNOTATION_DIR: /path/to/CO3D_ANNOTATION
```

## File Structure

New files added for DL3DV support:

```
training/
├── config/
│   └── dl3dv_train.yaml          # Training configuration for DL3DV
├── data/
│   └── datasets/
│       ├── __init__.py            # Updated with DL3DVDataset import
│       └── dl3dv.py               # DL3DV dataset loader
├── test_dl3dv_loader.py           # Test script
└── DL3DV_TRAINING.md              # This documentation
```

## References

- DL3DV-10K Paper: https://arxiv.org/abs/2312.16256
- NeRFStudio Docs: https://docs.nerf.studio/
- VGGT Paper: [Add link to VGGT paper]

## Support

If you encounter issues:

1. Run the test script: `python test_dl3dv_loader.py`
2. Check the logs in `logs/vggt_dl3dv_10k/`
3. Verify dataset format matches NeRFStudio convention
4. Open an issue on the VGGT repository with error details
