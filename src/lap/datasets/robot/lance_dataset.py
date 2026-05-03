"""LANCE-specific dataset implementation."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Iterator

import lance
import pyarrow.compute as pc
import tensorflow as tf

from lap.datasets.base_dataset import BaseRobotDataset
from lap.datasets.output_schema import TrajectoryOutputBuilder
from lap.datasets.registry import register_dataset
from lap.datasets.utils.helpers import NormalizationType
from lap.datasets.utils.helpers import state_encoding_to_type

if TYPE_CHECKING:
    from lap.training.config import DataConfig


@register_dataset(name="lance")
class LanceRobotDataset(BaseRobotDataset):
    """Dataset implementation for LANCE formatted data.

    This dataset reads from two LANCE datasets:
    1. A curated dataset (containing metadata, scores, and chunk filters)
    2. A main dataset (containing the actual observations and actions)

    It uses tf.data.Dataset.from_generator to stream data from the LANCE files.
    """

    # We do not use wrist rotation by default for Lance, but this could be configured
    NEEDS_WRIST_ROTATION: bool = False

    def __init__(
        self,
        *,  # Force keyword-only arguments
        data_dir: str,  # Expected to be comma-separated: curated_ds_path,main_ds_path
        config: DataConfig,
        action_horizon: int = 16,
        action_dim: int = 32,
        state_dim: int = 10,
        num_parallel_reads: int = -1,
        num_parallel_calls: int = -1,
        seed: int = 0,
        split: str = "train",
        action_proprio_normalization_type: NormalizationType = NormalizationType.NORMAL,
        standalone: bool = False,
        shuffle: bool = False,
        batch_size: int = 1,
        max_samples: int | None = None,
        enable_prediction_training: bool = False,
        pred_prob: float = 0.2,
        primary_pred_prob: float = 0.5,
    ):
        # We parse the data_dir as a comma-separated list of paths:
        # e.g., "gs://bucket/curated_ds,gs://bucket/main_ds"
        paths = data_dir.split(",")
        if len(paths) >= 2:
            self.curated_path = paths[0]
            self.main_path = paths[1]
        else:
            # Fallback if only one path is provided
            logging.warning(f"Expected 2 paths for Lance dataset (curated,main), got: {data_dir}")
            self.curated_path = data_dir
            self.main_path = data_dir

        super().__init__(
            dataset_name="lance",
            data_dir=data_dir,
            config=config,
            action_dim=action_dim,
            action_horizon=action_horizon,
            action_proprio_normalization_type=action_proprio_normalization_type,
            num_parallel_reads=num_parallel_reads,
            num_parallel_calls=num_parallel_calls,
            seed=seed,
            split=split,
            standalone=standalone,
            shuffle=shuffle,
            batch_size=batch_size,
            max_samples=max_samples,
            enable_prediction_training=enable_prediction_training,
            pred_prob=pred_prob,
            primary_pred_prob=primary_pred_prob,
            state_dim=state_dim,
        )

    def build_dataset_builder(self, ds_name: str, data_dir: str) -> Any:
        class DummyBuilder:
            def __init__(self):
                class DummyInfo:
                    def __init__(self):
                        self.name = "lance"
                        self.full_name = "lance"
                self.info = DummyInfo()
        return DummyBuilder()

    def _generator(self) -> Iterator[dict]:
        """Generator function that yields trajectories from LANCE datasets."""
        try:
            curated_ds = lance.dataset(self.curated_path)
            main_ds = lance.dataset(self.main_path)
        except Exception as e:
            logging.error(f"Failed to open LANCE datasets: {e}")
            return

        # Load curated data in batches to avoid OOM, and filter by has_wrist_cam if it exists
        valid_chunks = {}
        for batch in curated_ds.scanner(columns=["episode_uuid", "chunk_in_episode", "instruction", "has_wrist_cam"]).to_batches():
            for row_idx in range(batch.num_rows):
                has_wrist = batch.column("has_wrist_cam")[row_idx].as_py()
                if not has_wrist:
                    continue
                ep_id = batch.column("episode_uuid")[row_idx].as_py()
                chunk_id = batch.column("chunk_in_episode")[row_idx].as_py()
                instr = batch.column("instruction")[row_idx].as_py()
                valid_chunks[(ep_id, chunk_id)] = instr

        main_scanner = main_ds.scanner(columns=[
            "episode_uuid", "chunk_in_episode",
            "obs/positions/core", "obs/positions/left_hand", "obs/positions/right_hand",
            "action/q_target/core", "action/q_target/left_hand", "action/q_target/right_hand",
            "obs/camera/left_image_256", "obs/camera/left_image_capture_ns"
        ])

        for batch in main_scanner.to_batches():
            for row_idx in range(batch.num_rows):
                ep_id = batch.column("episode_uuid")[row_idx].as_py()
                chunk_id = batch.column("chunk_in_episode")[row_idx].as_py()

                if (ep_id, chunk_id) not in valid_chunks:
                    continue

                instruction = valid_chunks[(ep_id, chunk_id)]

                core_pos = batch.column("obs/positions/core")[row_idx].as_py()
                left_hand_pos = batch.column("obs/positions/left_hand")[row_idx].as_py()
                right_hand_pos = batch.column("obs/positions/right_hand")[row_idx].as_py()

                # Determine chunk length correctly: schema says obs/camera/left_image_capture_ns is size CHUNK_LEN
                capture_ns = batch.column("obs/camera/left_image_capture_ns")[row_idx].as_py()
                chunk_len = len(capture_ns)

                if isinstance(instruction, str):
                    instruction = [instruction] * chunk_len
                elif isinstance(instruction, list) and len(instruction) == 1:
                    instruction = instruction * chunk_len

                num_core_motors = len(core_pos) // chunk_len if chunk_len > 0 else 0
                num_left_motors = len(left_hand_pos) // chunk_len if chunk_len > 0 else 0
                num_right_motors = len(right_hand_pos) // chunk_len if chunk_len > 0 else 0

                state_core_tf = tf.reshape(tf.constant(core_pos, dtype=tf.float32), [chunk_len, num_core_motors])
                state_left_tf = tf.reshape(tf.constant(left_hand_pos, dtype=tf.float32), [chunk_len, num_left_motors])
                state_right_tf = tf.reshape(tf.constant(right_hand_pos, dtype=tf.float32), [chunk_len, num_right_motors])
                state_tf = tf.concat([state_core_tf, state_left_tf, state_right_tf], axis=1)

                core_act = batch.column("action/q_target/core")[row_idx].as_py()
                left_hand_act = batch.column("action/q_target/left_hand")[row_idx].as_py()
                right_hand_act = batch.column("action/q_target/right_hand")[row_idx].as_py()

                act_core_tf = tf.reshape(tf.constant(core_act, dtype=tf.float32), [chunk_len, num_core_motors])
                act_left_tf = tf.reshape(tf.constant(left_hand_act, dtype=tf.float32), [chunk_len, num_left_motors])
                act_right_tf = tf.reshape(tf.constant(right_hand_act, dtype=tf.float32), [chunk_len, num_right_motors])
                action_tf = tf.concat([act_core_tf, act_left_tf, act_right_tf], axis=1)

                left_image_256 = batch.column("obs/camera/left_image_256")[row_idx].as_py()

                # If image is a single binary string, we yield it as shape=().
                # If it's a list of bytes, we yield it as shape=(None,).
                image_tf = tf.constant(left_image_256, dtype=tf.string)

                yield {
                    "action": action_tf,
                    "state": state_tf,
                    "image": image_tf,
                    "language_instruction": tf.constant(instruction, dtype=tf.string),
                    "trajectory_id": tf.constant(ep_id.hex() + f"_{chunk_id}", dtype=tf.string),
                    "language_action": tf.constant([], dtype=tf.float32),
                }

    def build_dataset(self, builder: Any) -> tf.data.Dataset:
        """Build tf.data.Dataset using a generator."""

        output_signature = {
            "action": tf.TensorSpec(shape=(None, None), dtype=tf.float32),
            "state": tf.TensorSpec(shape=(None, None), dtype=tf.float32),
            "image": tf.TensorSpec(shape=None, dtype=tf.string),  # accept scalar (video) or array (list of images)
            "language_instruction": tf.TensorSpec(shape=(None,), dtype=tf.string),
            "trajectory_id": tf.TensorSpec(shape=(), dtype=tf.string),
            "language_action": tf.TensorSpec(shape=(None,), dtype=tf.float32),
        }

        dataset = tf.data.Dataset.from_generator(
            self._generator,
            output_signature=output_signature
        )

        if not self.want_val:
            import jax
            dataset = dataset.shard(jax.process_count(), jax.process_index())

        def reshape_chunk(traj):
            chunk_len = tf.shape(traj["language_instruction"])[0]

            # Action and state are already correctly shaped in the generator now

            # If image is a scalar string (video), we assume downstream transforms (e.g. decode_video) will handle it.
            # However, standard pipeline expects image sequence to have length chunk_len.
            # If the dataset provides a list of images, we just reshape it.
            # If it's a single video blob, the RLDS pipeline expects the decoder to process it.
            # Let's ensure if it is a list of strings, it has shape [chunk_len]
            if traj["image"].shape.ndims != 0:
                traj["image"] = tf.reshape(traj["image"], [chunk_len])

            traj["trajectory_id"] = tf.repeat(tf.expand_dims(traj["trajectory_id"], 0), chunk_len)
            traj["language_action"] = tf.zeros([chunk_len, 0], dtype=tf.float32)

            return traj

        dataset = dataset.map(reshape_chunk, num_parallel_calls=self.num_parallel_calls)

        # Apply optimized options
        dataset = dataset.with_options(self._get_dataset_ops())
        return dataset

    def apply_restructure(self):
        """Restructure LANCE trajectory to standardized format."""

        def restructure(traj):
            if self.standardize_fn is not None:
                traj = self.standardize_fn(traj)

            actions = traj["action"]
            traj_len = tf.shape(actions)[0]

            state_type_str = state_encoding_to_type(self.config.state_encoding)

            observation = {
                self.spec.primary_image_key: traj["image"],
                self.spec.wrist_image_key: tf.repeat("", traj_len),
                self.spec.wrist_image_right_key: tf.repeat("", traj_len),
                "state": tf.cast(traj["state"], tf.float32),
            }

            output = TrajectoryOutputBuilder.build_robot_trajectory(
                observation=observation,
                actions=actions,
                language_action=traj["language_action"],
                prompt=traj["language_instruction"],
                trajectory_id=traj["trajectory_id"],
                dataset_name=self.dataset_name,
                traj_len=traj_len,
                is_bimanual=True,  # LANCE has left_hand and right_hand
                state_type=state_type_str,
                has_wrist_image=False,
                needs_wrist_rotation=self.NEEDS_WRIST_ROTATION,
                is_navigation=False,
            )

            # TrajectoryOutputBuilder outputs language_instruction, rename it back to prompt for the rest of pipeline
            output["prompt"] = output.pop("language_instruction")

            return output

        self.dataset = self.dataset.traj_map(restructure, self.num_parallel_calls)

    def get_traj_identifier(self):
        """Trajectory ID is already set in generator."""
        pass

    def apply_traj_filters(self, action_key="actions"):
        """Apply trajectory-level filters."""
        def is_nonzero_length(traj):
            return tf.shape(traj[action_key])[0] > 0

        def has_any_instruction(traj):
            # Check prompt instead of language_instruction since it was renamed in apply_restructure
            instr = traj["prompt"]
            instr = tf.reshape(instr, [-1])
            instr = tf.strings.strip(instr)
            return tf.reduce_any(tf.strings.length(instr) > 0)

        self.dataset = self.dataset.filter(has_any_instruction)
        self.dataset = self.dataset.filter(is_nonzero_length)

    def apply_frame_filters(self):
        """Apply frame-level filters."""
        def _non_empty_prompt(frame: dict) -> tf.Tensor:
            p = tf.strings.strip(frame["prompt"])
            return tf.strings.length(p) > 0

        self.dataset = self.dataset.filter(_non_empty_prompt)

    def apply_repack_transforms(self):
        """Repack trajectory fields for final output format."""
        super().apply_repack_transforms()

        def _pop_and_rename_keys(traj):
            # prompt is already set in apply_restructure
            return traj

        self.dataset = self.dataset.traj_map(_pop_and_rename_keys, self.num_parallel_calls)
