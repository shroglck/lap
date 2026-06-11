# Inference Modifications for 14-DOF Actions and 20-DOF States

This document outlines the modifications required to run inference on a physical robot (e.g., DROID) when evaluating a model that was trained with **14-DOF actions** and **20-DOF states**, using the provided evaluation scripts.

Because the model expects higher-dimensional inputs and produces higher-dimensional outputs than the physical DROID robot (which operates on 7-DOF: 3 positional, 3 rotational, 1 gripper), you must pad the observation state sent to the server and slice the actions received from the server.

## 1. Client-Side: Padding the Observation State (20-DOF)
The evaluation script on the robot client (`scripts/real_robot/shared.py`) is responsible for compiling the current robot state into an observation dictionary. You need to pad the 7-DOF state to 20-DOF by appending 13 zeros.

**File to modify:** `scripts/real_robot/shared.py`

Locate the `_extract_observation` method in `BaseEvalRunner`. Currently, it builds the state as follows:

```python
        return {
            "right_image": side_image,
            "wrist_image": wrist_image,
            "cartesian_position": cartesian_position,
            "joint_position": np.asarray(robot_state["joint_positions"]),
            "gripper_position": np.asarray(gripper_position),
            "state": np.concatenate([cartesian_position, gripper_position]),
            "euler": euler,
        }
```

**Modification:** Add padding to the `state` key so it has a length of 20.

```python
<<<<<<< SEARCH
        return {
            "right_image": side_image,
            "wrist_image": wrist_image,
            "cartesian_position": cartesian_position,
            "joint_position": np.asarray(robot_state["joint_positions"]),
            "gripper_position": np.asarray(gripper_position),
            "state": np.concatenate([cartesian_position, gripper_position]),
            "euler": euler,
        }
=======
        # DROID native state is 7-DOF (6-DOF cartesian + 1-DOF gripper)
        # Pad with 13 zeros to reach the model's expected 20-DOF state
        native_state = np.concatenate([cartesian_position, gripper_position])
        padded_state = np.pad(native_state, (0, max(0, 20 - len(native_state))), mode='constant')

        return {
            "right_image": side_image,
            "wrist_image": wrist_image,
            "cartesian_position": cartesian_position,
            "joint_position": np.asarray(robot_state["joint_positions"]),
            "gripper_position": np.asarray(gripper_position),
            "state": padded_state,
            "euler": euler,
        }
>>>>>>> REPLACE
```

## 2. Server-Side: Updating Model Action Dimensions
When starting the server (`scripts/serve_policy.py`), the model loads `LAPConfig` (or similar) from the checkpoint. Depending on your configuration, you may need to ensure the policy server explicitly knows it is decoding 14-DOF actions and handling 20-DOF states.

**File to modify (if not set in checkpoint config):** `src/lap/models/lap_config.py`

```python
<<<<<<< SEARCH
    # Set the model specific defaults.
    action_dim: int = 7
    # State dim; when None, falls back to action_dim (preserves legacy behavior).
    state_dim: int | None = None
=======
    # Set the model specific defaults.
    action_dim: int = 14
    # State dim; when None, falls back to action_dim (preserves legacy behavior).
    state_dim: int | None = 20
>>>>>>> REPLACE
```
*(Note: If your checkpoint's `config.json` already specifies `action_dim=14` and `state_dim=20`, you can skip modifying the source code config directly.)*

### Language Action Formats
If your model was trained using a verbose action format (e.g., text descriptions instead of VLA0 numeric bins), ensure `src/lap/policies/lang_action_formats.py` is capable of parsing the additional 7 DOFs out of the text.
If your model was trained with the VLA0 format, ensure the VLA0 schema defines the `action_dim`:

```python
# In src/lap/policies/lang_action_formats.py
VLA0_CHUNKED_FORMAT = VLA0ActionFormat(
    name="vla0_chunked",
    num_bins=1000,
    action_horizon=10,
    action_dim=14, # <-- Update this if it defaults to 7
)
```

## 3. Client-Side: Slicing the 14-DOF Action Prediction (7-DOF Execution)
When the policy server returns an action chunk to the robot, it will be 14-DOF. The real robot only expects the first 7 DOFs for execution. You need to slice the returned response before it is post-processed.

**File to modify:** `scripts/real_robot/shared.py`

Locate the `get_action_from_response` method.

```python
<<<<<<< SEARCH
    def get_action_from_response(self, response, curr_obs):
        curr_pos = np.asarray(curr_obs["cartesian_position"][:3], dtype=float)
        curr_rpy = np.asarray(curr_obs["euler"], dtype=float)
        return self.action_postprocessor.process_response(
            response,
            curr_pos=curr_pos,
            curr_rpy=curr_rpy,
            gripper_postprocess_fn=lambda action: self.process_gripper_action(action, curr_obs),
            orientation_interpolator_fn=interpolate_rpy,
        )
=======
    def get_action_from_response(self, response, curr_obs):
        curr_pos = np.asarray(curr_obs["cartesian_position"][:3], dtype=float)
        curr_rpy = np.asarray(curr_obs["euler"], dtype=float)

        # The model returns 14-DOF actions. We only want the first 7-DOF for DROID execution.
        if "actions" in response:
            actions = np.asarray(response["actions"])
            if actions.ndim == 2 and actions.shape[-1] > 7:
                response["actions"] = actions[:, :7]
            elif actions.ndim == 1 and actions.shape[-1] > 7:
                response["actions"] = actions[:7]

        return self.action_postprocessor.process_response(
            response,
            curr_pos=curr_pos,
            curr_rpy=curr_rpy,
            gripper_postprocess_fn=lambda action: self.process_gripper_action(action, curr_obs),
            orientation_interpolator_fn=interpolate_rpy,
        )
>>>>>>> REPLACE
```

## Summary of Execution Flow
1. DROID environment reads hardware and gets a 7-DOF state.
2. `_extract_observation` pads the state to 20-DOF and sends it via WebSocket.
3. Policy server receives the 20-DOF state, runs the VLM forward pass, and parses text tokens into a 14-DOF action vector (via `lang_action_formats.py` & `output_transforms.py`).
4. Server returns the 14-DOF action array via WebSocket.
5. `get_action_from_response` intercepts the response, slices the first 7 dimensions (`actions[:, :7]`).
6. The 7-DOF action is sent to the `ActionChunkPostProcessor` which converts deltas to absolute goals.
7. Finally, `env.step(action)` executes the motion on the real robot.
