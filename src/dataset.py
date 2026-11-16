"""
dataset.py
==========
Dataset loading, preprocessing, feature extraction, and augmentation pipeline for the
Multi-Feature Image Content Detection system.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    BATCH_SIZE,
    SEED,
    TOTAL_POSE_REL_DIM,
)
from src.human_analyzer import HumanAnalyzer

logger = logging.getLogger(__name__)


def build_augmentation_layer(seed: int = SEED) -> keras.Sequential:
    """
    Build a Keras Sequential appearance-only augmentation pipeline applied to training images.

    Augmentations Applied
    ---------------------
    - RandomContrast    : 20% contrast jitter
    - RandomBrightness  : 20% brightness jitter
    - RandomHue/Sat     : Color variations to prevent color shortcut bias
    - RandomGrayscale   : 20% chance to convert to grayscale to force shape learning

    Note: Geometric transformations (rotation, flip, zoom) are intentionally excluded
    to maintain strict spatial and coordinate alignment with extracted pose landmarks
    and localized human crop bounding boxes.
    """
    return keras.Sequential(
        [
            keras.layers.RandomContrast(factor=0.2, seed=seed),
            keras.layers.RandomBrightness(factor=0.2, seed=seed),
            keras.layers.Lambda(
                lambda x: tf.image.random_hue(x, max_delta=0.08, seed=seed),
                name="random_hue",
            ),
            keras.layers.Lambda(
                lambda x: tf.image.random_saturation(x, lower=0.6, upper=1.4, seed=seed),
                name="random_saturation",
            ),
            keras.layers.Lambda(
                lambda x: tf.cond(
                    tf.random.uniform([], seed=seed) < 0.2,
                    lambda: tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(x)),
                    lambda: x,
                ),
                name="random_grayscale",
            ),
        ],
        name="appearance_data_augmentation",
    )


class DatasetLoader:
    """
    Dataset loader producing multi-input tuples:
    ({"input_global": ..., "input_human": ..., "input_pose": ..., "has_human": ..., "has_pose": ...}, y)

    Supports both precomputed high-speed offline feature caching (.npz) and dynamic
    fallback loading.
    """

    def __init__(
        self,
        dataset_dir: str = "dataset_large",
        image_size: Tuple[int, int] = IMAGE_SIZE,
        batch_size: int = BATCH_SIZE,
        seed: int = SEED,
        cache_dir: Optional[Union[str, Path]] = None,
        use_cache: bool = True,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.image_size = image_size
        self.batch_size = batch_size
        self.seed = seed
        self.use_cache = use_cache

        base_project_dir = Path(__file__).resolve().parent.parent
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (base_project_dir / "features_cache")

        self._train_labels: Optional[np.ndarray] = None
        self._class_names: List[str] = CLASS_NAMES
        self.human_analyzer = HumanAnalyzer(image_size=self.image_size)

        self._validate_directory_structure()
        logger.info(
            "DatasetLoader initialised | dir=%s | cache_dir=%s | use_cache=%s | batch=%d",
            self.dataset_dir,
            self.cache_dir,
            self.use_cache,
            self.batch_size,
        )

    @property
    def class_names(self) -> List[str]:
        return self._class_names

    @property
    def num_classes(self) -> int:
        return len(self._class_names)

    def _validate_directory_structure(self) -> None:
        required_splits = ["train", "validation", "test"]
        for split in required_splits:
            split_path = self.dataset_dir / split
            if not split_path.exists():
                raise FileNotFoundError(
                    f"Expected split directory not found: {split_path}\n"
                    "Please organize your dataset as:\n"
                    "  dataset/{train,validation,test}/{Safe,Violence,NSFW}/"
                )

    def _process_image_path(
        self, file_path_bytes: bytes, label_idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Py-function worker loading image and performing human & pose feature analysis.
        """
        if hasattr(file_path_bytes, "numpy"):
            file_path_bytes = file_path_bytes.numpy()
        if isinstance(file_path_bytes, (bytes, np.bytes_)):
            path_str = file_path_bytes.decode("utf-8")
        elif isinstance(file_path_bytes, np.ndarray):
            item = file_path_bytes.item()
            path_str = item.decode("utf-8") if isinstance(item, (bytes, np.bytes_)) else str(item)
        else:
            path_str = str(file_path_bytes)

        img_bgr = cv2.imread(path_str)
        if img_bgr is None:
            # Fallback for unreadable file
            img_rgb = np.zeros((*self.image_size, 3), dtype=np.float32)
            analysis = {
                "has_human": 0.0,
                "has_pose": 0.0,
                "human_crop": np.zeros((*self.image_size, 3), dtype=np.float32),
                "pose_rel_vector": np.zeros((TOTAL_POSE_REL_DIM,), dtype=np.float32),
            }
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_rgb = cv2.resize(img_rgb, (self.image_size[1], self.image_size[0]))
            img_rgb = img_rgb.astype(np.float32) / 255.0

            analysis = self.human_analyzer.analyze(img_rgb)

        one_hot = np.zeros((self.num_classes,), dtype=np.float32)
        one_hot[label_idx] = 1.0

        return (
            img_rgb,
            analysis["human_crop"],
            analysis["pose_rel_vector"],
            np.array([analysis["has_human"]], dtype=np.float32),
            np.array([analysis["has_pose"]], dtype=np.float32),
            one_hot,
        )

    def precompute_cache(self, split: str, force: bool = False) -> Path:
        """
        Precompute and cache all extracted human appearances, pose keypoints,
        and relationship vectors to disk (.npz) for high-speed training.
        """
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"{split}_features.npz"
        if cache_file.exists() and not force:
            logger.info("Cache already exists for '%s' at %s", split, cache_file)
            return cache_file

        split_dir = self.dataset_dir / split
        file_paths = []
        labels = []
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        for cls_idx, cls_name in enumerate(self._class_names):
            cls_dir = split_dir / cls_name
            if cls_dir.exists():
                for p in sorted(cls_dir.iterdir()):
                    if p.is_file() and p.suffix.lower() in valid_exts:
                        file_paths.append(str(p.resolve()))
                        labels.append(cls_idx)

        total = len(file_paths)
        logger.info("Precomputing features for split='%s' (%d images)...", split, total)

        global_images = np.zeros((total, *self.image_size, 3), dtype=np.uint8)
        human_crops = np.zeros((total, *self.image_size, 3), dtype=np.uint8)
        pose_rel_vectors = np.zeros((total, TOTAL_POSE_REL_DIM), dtype=np.float32)
        has_humans = np.zeros((total, 1), dtype=np.float32)
        has_poses = np.zeros((total, 1), dtype=np.float32)

        try:
            from tqdm import tqdm
            iterator = tqdm(enumerate(zip(file_paths, labels)), total=total, desc=f"Caching {split}")
        except ImportError:
            iterator = enumerate(zip(file_paths, labels))

        for idx, (path_str, lbl) in iterator:
            img_bgr = cv2.imread(path_str)
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (self.image_size[1], self.image_size[0]))
            global_images[idx] = img_resized

            img_float = img_resized.astype(np.float32) / 255.0
            analysis = self.human_analyzer.analyze(img_float)

            crop_uint8 = np.clip(analysis["human_crop"] * 255.0, 0, 255).astype(np.uint8)
            human_crops[idx] = crop_uint8
            pose_rel_vectors[idx] = analysis["pose_rel_vector"]
            has_humans[idx] = [analysis["has_human"]]
            has_poses[idx] = [analysis["has_pose"]]

        np.savez_compressed(
            str(cache_file),
            file_paths=np.array(file_paths),
            labels=np.array(labels, dtype=np.int32),
            global_images=global_images,
            human_crops=human_crops,
            pose_rel_vectors=pose_rel_vectors,
            has_humans=has_humans,
            has_poses=has_poses,
        )
        logger.info(
            "Saved feature cache for '%s' to %s (size: %.2f MB)",
            split,
            cache_file,
            cache_file.stat().st_size / (1024 * 1024),
        )
        return cache_file

    def precompute_all_caches(self, force: bool = False) -> Dict[str, Path]:
        """Precompute features for train, validation, and test splits."""
        results = {}
        for split in ["train", "validation", "test"]:
            results[split] = self.precompute_cache(split, force=force)
        return results

    def _load_split(
        self,
        split: str,
        shuffle: bool = False,
        augment: bool = False,
    ) -> tf.data.Dataset:
        """
        Load a single dataset split into a multi-input tf.data.Dataset.
        Uses cached .npz features if available; otherwise falls back to dynamic worker.
        """
        cache_file = self.cache_dir / f"{split}_features.npz"
        if self.use_cache and cache_file.exists():
            logger.info("Loading split='%s' from high-speed cache: %s", split, cache_file)
            data = np.load(str(cache_file), allow_pickle=True)
            labels = data["labels"]
            if split == "train":
                self._train_labels = np.array(labels, dtype=np.int32)

            one_hot = tf.one_hot(labels, depth=self.num_classes)
            inputs_dict = {
                "input_global": data["global_images"],
                "input_human": data["human_crops"],
                "input_pose": data["pose_rel_vectors"],
                "has_human": data["has_humans"],
                "has_pose": data["has_poses"],
            }

            AUTOTUNE = tf.data.AUTOTUNE
            ds = tf.data.Dataset.from_tensor_slices((inputs_dict, one_hot))

            def normalize_inputs(inputs, y):
                inputs["input_global"] = tf.cast(inputs["input_global"], tf.float32) / 255.0
                inputs["input_human"] = tf.cast(inputs["input_human"], tf.float32) / 255.0
                return inputs, y

            ds = ds.map(normalize_inputs, num_parallel_calls=AUTOTUNE)

            if shuffle:
                ds = ds.shuffle(buffer_size=min(len(labels), 10000), seed=self.seed)

            if augment:
                aug_layer = build_augmentation_layer(self.seed)

                def aug_fn(inputs, y):
                    inputs["input_global"] = aug_layer(inputs["input_global"], training=True)
                    inputs["input_human"] = aug_layer(inputs["input_human"], training=True)
                    return inputs, y

                ds = ds.map(aug_fn, num_parallel_calls=AUTOTUNE)

            ds = ds.batch(self.batch_size).prefetch(buffer_size=AUTOTUNE)
            logger.info("Successfully loaded split='%s' from cache with %d samples.", split, len(labels))
            return ds

        logger.info(
            "Cache not found for split='%s' at %s. Falling back to dynamic pipeline. (Run precompute_cache to accelerate training 10x-20x)",
            split,
            cache_file,
        )
        split_dir = self.dataset_dir / split
        file_paths: List[str] = []
        labels: List[int] = []

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        for cls_idx, cls_name in enumerate(self._class_names):
            cls_dir = split_dir / cls_name
            if cls_dir.exists():
                for p in cls_dir.iterdir():
                    if p.is_file() and p.suffix.lower() in valid_exts:
                        file_paths.append(str(p.resolve()))
                        labels.append(cls_idx)

        if split == "train":
            self._train_labels = np.array(labels, dtype=np.int32)

        file_ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
        if shuffle:
            file_ds = file_ds.shuffle(buffer_size=len(file_paths), seed=self.seed)

        def map_fn(path, lbl):
            out = tf.py_function(
                func=self._process_image_path,
                inp=[path, lbl],
                Tout=[
                    tf.float32,
                    tf.float32,
                    tf.float32,
                    tf.float32,
                    tf.float32,
                    tf.float32,
                ],
            )
            g, h, p, hh, hp, y = out
            g.set_shape((*self.image_size, 3))
            h.set_shape((*self.image_size, 3))
            p.set_shape((TOTAL_POSE_REL_DIM,))
            hh.set_shape((1,))
            hp.set_shape((1,))
            y.set_shape((self.num_classes,))

            inputs_dict = {
                "input_global": g,
                "input_human": h,
                "input_pose": p,
                "has_human": hh,
                "has_pose": hp,
            }
            return inputs_dict, y

        AUTOTUNE = tf.data.AUTOTUNE
        ds = file_ds.map(map_fn, num_parallel_calls=AUTOTUNE)

        if augment:
            aug_layer = build_augmentation_layer(self.seed)

            def aug_fn(inputs, y):
                inputs["input_global"] = aug_layer(inputs["input_global"], training=True)
                inputs["input_human"] = aug_layer(inputs["input_human"], training=True)
                return inputs, y

            ds = ds.map(aug_fn, num_parallel_calls=AUTOTUNE)

        ds = ds.batch(self.batch_size).prefetch(buffer_size=AUTOTUNE)
        logger.info("Loaded split='%s' with %d samples.", split, len(file_paths))
        return ds

    def get_datasets(
        self,
    ) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Build and return train, validation, and test datasets.
        """
        train_ds = self._load_split("train", shuffle=True, augment=True)
        val_ds = self._load_split("validation", shuffle=False, augment=False)
        test_ds = self._load_split("test", shuffle=False, augment=False)
        return train_ds, val_ds, test_ds

    def compute_class_weights(self) -> Dict[int, float]:
        """
        Compute balanced class weights.
        """
        if self._train_labels is None:
            raise RuntimeError("Call get_datasets() first to populate labels.")

        unique_classes = np.unique(self._train_labels)
        weights = compute_class_weight(
            class_weight="balanced",
            classes=unique_classes,
            y=self._train_labels,
        )
        class_weight_dict = {int(cls): float(w) for cls, w in zip(unique_classes, weights)}
        logger.info("Computed class weights: %s", class_weight_dict)
        return class_weight_dict

    def get_class_distribution(self) -> Dict[str, int]:
        """
        Count samples per class in training set.
        """
        if self._train_labels is None:
            raise RuntimeError("Call get_datasets() first.")

        distribution: Dict[str, int] = {}
        for idx, name in enumerate(self._class_names):
            distribution[name] = int(np.sum(self._train_labels == idx))

        logger.info("Class distribution: %s", distribution)
        return distribution


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description="Dataset utility & precompute feature caching.")
    parser.add_argument("--dataset_dir", default="dataset_large", help="Dataset directory.")
    parser.add_argument("--cache_dir", default="features_cache", help="Directory to save precomputed feature caches.")
    parser.add_argument("--precompute_cache", action="store_true", help="Precompute and save .npz feature caches.")
    parser.add_argument("--force", action="store_true", help="Force recomputation even if cache exists.")
    args = parser.parse_args()

    loader = DatasetLoader(dataset_dir=args.dataset_dir, cache_dir=args.cache_dir)
    if args.precompute_cache:
        print(f"Precomputing feature cache for dataset: {args.dataset_dir} -> {args.cache_dir}")
        loader.precompute_all_caches(force=args.force)
        print("Feature cache precomputation COMPLETE!")
    else:
        print("DatasetLoader verified. Run with --precompute_cache to generate cache files.")

