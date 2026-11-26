"""RoboTwin bimanual relative position transform.

Converts absolute 16-dim ee-pose actions to relative (delta) representation
for xyz position only (rotation and gripper stay absolute).

Action/State format:
    [left_xyz(3), left_quat(4), left_grip(1),
     right_xyz(3), right_quat(4), right_grip(1)]

forward:  absolute → relative (training)
backward: relative → absolute (inference)
"""

from typing import Dict, List


class RoboTwinRelativePositionTransform:
    """Bimanual relative position transform for RoboTwin 16-dim eepose actions.

    xyz (indices 0:3 and 8:11) are converted to deltas w.r.t. the first observed state;
    quaternion and gripper dimensions are left unchanged.
    """

    LEFT_XYZ_SLICE = slice(0, 3)
    RIGHT_XYZ_SLICE = slice(8, 11)

    def __init__(self, action_keys: List[str], state_keys: List[str]):
        """
        Args:
            action_keys: keys in batch["action"] to transform, e.g. ["action_eepose"]
            state_keys: corresponding keys in batch["state"] for the base pose,
                        e.g. ["observation.state_eepose"]
        """
        assert len(action_keys) == len(state_keys)
        self.action_keys = action_keys
        self.state_keys = state_keys

    def forward(self, batch: Dict) -> Dict:
        """absolute → relative (training time)."""
        if "action" not in batch:
            return batch
        for action_key, state_key in zip(self.action_keys, self.state_keys):
            action = batch["action"][action_key]   # [..., T_action, 16]
            state = batch["state"][state_key]      # [..., T_state, 16]
            base = state[..., :1, :]               # first observed frame (current obs)
            result = action.clone()
            result[..., self.LEFT_XYZ_SLICE] = action[..., self.LEFT_XYZ_SLICE] - base[..., self.LEFT_XYZ_SLICE]
            result[..., self.RIGHT_XYZ_SLICE] = action[..., self.RIGHT_XYZ_SLICE] - base[..., self.RIGHT_XYZ_SLICE]
            batch["action"][action_key] = result
        return batch

    def backward(self, batch: Dict) -> Dict:
        """relative → absolute (inference time)."""
        for action_key, state_key in zip(self.action_keys, self.state_keys):
            action = batch["action"][action_key]
            state = batch["state"][state_key]
            base = state[..., :1, :]               # first observed frame (current obs)
            result = action.clone()
            result[..., self.LEFT_XYZ_SLICE] = (
                action[..., self.LEFT_XYZ_SLICE] + base[..., self.LEFT_XYZ_SLICE]
            )
            result[..., self.RIGHT_XYZ_SLICE] = (
                action[..., self.RIGHT_XYZ_SLICE] + base[..., self.RIGHT_XYZ_SLICE]
            )
            batch["action"][action_key] = result
        return batch
