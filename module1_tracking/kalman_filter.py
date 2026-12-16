"""Custom constant-velocity Kalman filter implemented from scratch using NumPy."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from module1_tracking.geometry import cxcywh_to_xyxy, xyxy_to_cxcywh


class ConstantVelocityKalmanFilter:
    """8-state constant-velocity Kalman filter for 2D bounding boxes.

    State vector x:       [cx, cy, w, h, vx, vy, vw, vh]^T
    Measurement vector z: [cx, cy, w, h]^T
    """

    def __init__(
        self,
        initial_bbox_xyxy: Sequence[float] | np.ndarray,
        dt: float = 0.1,
        process_pos_std: float = 4.0,
        process_size_std: float = 2.0,
        process_vel_std: float = 25.0,
        process_size_vel_std: float = 8.0,
        meas_pos_std: float = 4.0,
        meas_size_std: float = 4.0,
    ) -> None:
        self.dt = float(dt)
        self.process_pos_std = float(process_pos_std)
        self.process_size_std = float(process_size_std)
        self.process_vel_std = float(process_vel_std)
        self.process_size_vel_std = float(process_size_vel_std)

        cx, cy, w, h = xyxy_to_cxcywh(initial_bbox_xyxy)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Initial covariance: moderate uncertainty on position/size, high on initial velocity.
        self.P = np.diag([25.0, 25.0, 25.0, 25.0, 400.0, 400.0, 100.0, 100.0]).astype(
            np.float64
        )

        # Observation matrix H maps 8D state -> 4D [cx, cy, w, h] measurement.
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        # Measurement noise covariance R.
        self.R = np.diag(
            [
                meas_pos_std**2,
                meas_pos_std**2,
                meas_size_std**2,
                meas_size_std**2,
            ]
        ).astype(np.float64)

        self._identity = np.eye(8, dtype=np.float64)

    def _transition_matrix(self, dt: float) -> np.ndarray:
        F = np.eye(8, dtype=np.float64)
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt
        return F

    def _process_noise_matrix(self, dt: float) -> np.ndarray:
        scale = max(dt / 0.1, 1e-3)
        q_diag = np.array(
            [
                (self.process_pos_std * scale) ** 2,
                (self.process_pos_std * scale) ** 2,
                (self.process_size_std * scale) ** 2,
                (self.process_size_std * scale) ** 2,
                (self.process_vel_std * scale) ** 2,
                (self.process_vel_std * scale) ** 2,
                (self.process_size_vel_std * scale) ** 2,
                (self.process_size_vel_std * scale) ** 2,
            ],
            dtype=np.float64,
        )
        return np.diag(q_diag)

    def predict(self, dt: float | None = None) -> np.ndarray:
        """Advance state and covariance forward by dt seconds and return predicted xyxy box."""
        step_dt = self.dt if dt is None else float(dt)
        F = self._transition_matrix(step_dt)
        Q = self._process_noise_matrix(step_dt)

        self.x = F @ self.x
        # Guard against degenerate negative box dimensions during long coasting.
        self.x[2] = max(4.0, float(self.x[2]))
        self.x[3] = max(4.0, float(self.x[3]))
        self.P = F @ self.P @ F.T + Q
        return self.bbox_xyxy

    def update(self, bbox_xyxy: Sequence[float] | np.ndarray) -> np.ndarray:
        """Correct state and covariance using an observed [x1, y1, x2, y2] detection."""
        z = xyxy_to_cxcywh(bbox_xyxy)
        innovation = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ innovation)
        self.x[2] = max(4.0, float(self.x[2]))
        self.x[3] = max(4.0, float(self.x[3]))

        # Joseph stabilized covariance update preserves symmetry and positive semi-definiteness.
        I_KH = self._identity - (K @ self.H)
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.bbox_xyxy

    @property
    def bbox_xyxy(self) -> np.ndarray:
        """Current state converted to [x1, y1, x2, y2]."""
        return cxcywh_to_xyxy(self.x[:4])

    @property
    def center(self) -> tuple[float, float]:
        """Current state center (cx, cy) in pixels."""
        return (float(self.x[0]), float(self.x[1]))

    @property
    def velocity(self) -> tuple[float, float]:
        """Current estimated velocity (vx, vy) in pixels/second."""
        return (float(self.x[4]), float(self.x[5]))

    @property
    def speed(self) -> float:
        """Current estimated speed magnitude in pixels/second."""
        return float(np.hypot(self.x[4], self.x[5]))
