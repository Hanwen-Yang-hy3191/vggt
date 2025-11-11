# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import os.path as osp
import logging
import glob

import cv2
import random
import numpy as np

from data.dataset_util import *
from data.base_dataset import BaseDataset


def nerf_matrix_to_opencv(transform_matrix):
    """
    Convert NeRFStudio/OpenGL camera transform to OpenCV convention.

    NeRFStudio uses OpenGL convention: +X right, +Y up, +Z back
    OpenCV convention: +X right, +Y down, +Z forward

    Args:
        transform_matrix: 4x4 camera-to-world transform matrix in NeRF format

    Returns:
        extrinsic: 4x4 world-to-camera transform matrix in OpenCV format
    """
    # First, convert from OpenGL to OpenCV coordinate system
    # Flip Y and Z axes
    flip_yz = np.eye(4)
    flip_yz[1, 1] = -1
    flip_yz[2, 2] = -1

    # Apply the flip to get OpenCV-style camera-to-world
    c2w_opencv = transform_matrix @ flip_yz

    # Invert to get world-to-camera (extrinsic matrix)
    extrinsic = np.linalg.inv(c2w_opencv)

    return extrinsic


class DL3DVDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        split: str = "train",
        DL3DV_DIR: str = None,
        min_num_images: int = 10,
        len_train: int = 100000,
        len_test: int = 10000,
        max_scenes: int = None,
    ):
        """
        Initialize the DL3DV-10K Dataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            DL3DV_DIR (str): Directory path to DL3DV-10K data.
            min_num_images (int): Minimum number of images per sequence.
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
            max_scenes (int): Maximum number of scenes to load (for debugging).

        Raises:
            ValueError: If DL3DV_DIR is not specified.
        """
        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.load_depth = common_conf.load_depth
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img

        if DL3DV_DIR is None:
            raise ValueError("DL3DV_DIR must be specified.")

        if split == "train":
            self.len_train = len_train
        elif split == "test":
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        self.DL3DV_DIR = DL3DV_DIR
        self.min_num_images = min_num_images

        logging.info(f"DL3DV_DIR is {DL3DV_DIR}")

        # Load all scenes
        self.data_store = {}
        self.scene_list = []

        # Find all scenes (directories with transforms.json)
        scene_dirs = []
        for root, dirs, files in os.walk(DL3DV_DIR):
            if "transforms.json" in files:
                scene_dirs.append(root)

        if not scene_dirs:
            # If no transforms.json found, assume each subdirectory is a scene
            scene_dirs = [
                osp.join(DL3DV_DIR, d)
                for d in os.listdir(DL3DV_DIR)
                if osp.isdir(osp.join(DL3DV_DIR, d))
            ]
            logging.warning(f"No transforms.json found. Treating each subdirectory as a scene.")

        # Apply max_scenes limit if specified (useful for debugging)
        if max_scenes is not None:
            scene_dirs = scene_dirs[:max_scenes]

        logging.info(f"Found {len(scene_dirs)} potential scenes in {DL3DV_DIR}")

        # Load each scene's metadata
        total_frame_num = 0
        for scene_dir in scene_dirs:
            scene_name = osp.basename(scene_dir)

            # Try to load transforms.json
            transforms_file = osp.join(scene_dir, "transforms.json")
            if not osp.exists(transforms_file):
                # Try alternative locations
                transforms_file = osp.join(scene_dir, "transforms_train.json") if split == "train" else osp.join(scene_dir, "transforms_test.json")

            if not osp.exists(transforms_file):
                logging.warning(f"No transforms file found for scene {scene_name}, skipping")
                continue

            try:
                with open(transforms_file, 'r') as f:
                    transforms = json.load(f)
            except Exception as e:
                logging.error(f"Error loading transforms for scene {scene_name}: {e}")
                continue

            # Extract frames
            frames = transforms.get("frames", [])
            if len(frames) < min_num_images:
                logging.info(f"Scene {scene_name} has only {len(frames)} frames, skipping (min: {min_num_images})")
                continue

            # Store scene metadata
            scene_data = {
                "scene_dir": scene_dir,
                "transforms": transforms,
                "frames": frames,
                "num_frames": len(frames)
            }

            self.data_store[scene_name] = scene_data
            self.scene_list.append(scene_name)
            total_frame_num += len(frames)

        self.scene_list_len = len(self.scene_list)
        self.total_frame_num = total_frame_num

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: DL3DV Data size: {self.scene_list_len} scenes")
        logging.info(f"{status}: DL3DV Total frames: {total_frame_num}")
        logging.info(f"{status}: DL3DV Dataset length: {len(self)}")

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        """
        Retrieve data for a specific sequence/scene.

        Args:
            seq_index (int): Index of the sequence to retrieve.
            img_per_seq (int): Number of images per sequence.
            seq_name (str): Name of the sequence.
            ids (list): Specific IDs to retrieve.
            aspect_ratio (float): Aspect ratio for image processing.

        Returns:
            dict: A batch of data including images, depths, and other metadata.
        """
        if self.inside_random:
            seq_index = random.randint(0, self.scene_list_len - 1)

        if seq_name is None:
            seq_name = self.scene_list[seq_index]

        scene_data = self.data_store[seq_name]
        frames = scene_data["frames"]
        transforms = scene_data["transforms"]
        scene_dir = scene_data["scene_dir"]

        if ids is None:
            ids = np.random.choice(
                len(frames), img_per_seq, replace=self.allow_duplicate_img
            )

        selected_frames = [frames[i] for i in ids]

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        image_paths = []
        original_sizes = []

        # Extract camera parameters from transforms
        # Check for global camera parameters
        camera_angle_x = transforms.get("camera_angle_x", None)
        fl_x = transforms.get("fl_x", None)
        fl_y = transforms.get("fl_y", None)
        cx = transforms.get("cx", None)
        cy = transforms.get("cy", None)
        w = transforms.get("w", None)
        h = transforms.get("h", None)

        for frame in selected_frames:
            # Get image path
            file_path = frame.get("file_path", "")

            # Handle relative paths
            if not osp.isabs(file_path):
                # Try common path patterns
                possible_paths = [
                    osp.join(scene_dir, file_path),
                    osp.join(scene_dir, "images", file_path),
                    osp.join(scene_dir, file_path + ".png"),
                    osp.join(scene_dir, file_path + ".jpg"),
                    osp.join(scene_dir, "images", file_path + ".png"),
                    osp.join(scene_dir, "images", file_path + ".jpg"),
                ]

                image_path = None
                for path in possible_paths:
                    if osp.exists(path):
                        image_path = path
                        break

                if image_path is None:
                    logging.warning(f"Image not found for frame {file_path} in scene {seq_name}")
                    continue
            else:
                image_path = file_path

            # Read image
            try:
                image = read_image_cv2(image_path)
            except Exception as e:
                logging.error(f"Error reading image {image_path}: {e}")
                continue

            # Get image dimensions
            img_h, img_w = image.shape[:2]

            # Build intrinsic matrix
            # Try frame-specific parameters first, then fall back to global
            frame_fl_x = frame.get("fl_x", fl_x)
            frame_fl_y = frame.get("fl_y", fl_y)
            frame_cx = frame.get("cx", cx if cx is not None else img_w / 2.0)
            frame_cy = frame.get("cy", cy if cy is not None else img_h / 2.0)
            frame_w = frame.get("w", w if w is not None else img_w)
            frame_h = frame.get("h", h if h is not None else img_h)

            # Calculate focal length if not provided
            if frame_fl_x is None:
                if camera_angle_x is not None:
                    frame_fl_x = 0.5 * frame_w / np.tan(0.5 * camera_angle_x)
                else:
                    # Use a default FOV of 50 degrees
                    frame_fl_x = 0.5 * frame_w / np.tan(0.5 * np.deg2rad(50))

            if frame_fl_y is None:
                frame_fl_y = frame_fl_x  # Assume square pixels

            # Build intrinsic matrix (OpenCV format)
            intri_opencv = np.array([
                [frame_fl_x, 0, frame_cx],
                [0, frame_fl_y, frame_cy],
                [0, 0, 1]
            ], dtype=np.float32)

            # Get transform matrix (camera-to-world in NeRF format)
            transform_matrix = np.array(frame["transform_matrix"], dtype=np.float32)

            # Convert to OpenCV extrinsic (world-to-camera)
            extri_opencv = nerf_matrix_to_opencv(transform_matrix)

            # Handle depth if available and requested
            depth_map = None
            if self.load_depth:
                depth_path = frame.get("depth_file_path", None)
                if depth_path is not None:
                    if not osp.isabs(depth_path):
                        depth_path = osp.join(scene_dir, depth_path)

                    if osp.exists(depth_path):
                        try:
                            # DL3DV depths are typically in millimeters (16-bit or 32-bit)
                            depth_map = read_depth(depth_path, scale_adjustment=0.001)  # Convert mm to meters
                            depth_map = threshold_depth_map(
                                depth_map, min_percentile=-1, max_percentile=98
                            )
                        except Exception as e:
                            logging.warning(f"Error reading depth {depth_path}: {e}")
                            depth_map = None

            original_size = np.array(image.shape[:2])

            # Process the image using BaseDataset's processing pipeline
            (
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                world_coords_points,
                cam_coords_points,
                point_mask,
                _,
            ) = self.process_one_image(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
                filepath=image_path,
            )

            images.append(image)
            depths.append(depth_map)
            extrinsics.append(extri_opencv)
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            image_paths.append(image_path)
            original_sizes.append(original_size)

        set_name = "dl3dv"

        batch = {
            "seq_name": set_name + "_" + seq_name,
            "ids": ids,
            "frame_num": len(extrinsics),
            "images": images,
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": original_sizes,
        }
        return batch

    def __len__(self):
        return self.len_train
