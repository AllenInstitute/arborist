"""
Created on Wed June 11 12:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Code for applying data augmentation to 3D space curves.

"""

import dataclasses
import random

import numpy as np
from scipy.spatial.transform import Rotation


def _sample_rotation_matrix(max_angle=np.pi):
    """Samples a 3x3 rotation matrix (Haar-uniform on SO(3) when max_angle >= pi)."""
    if max_angle >= np.pi:
        return Rotation.random().as_matrix()
    axis = np.random.randn(3)
    axis /= np.linalg.norm(axis)
    angle = random.uniform(-max_angle, max_angle)
    return Rotation.from_rotvec(axis * angle).as_matrix()


class TreeSampleTransforms:
    """
    Applies random 3D rotation, mirroring, and Gaussian jitter directly to a
    precomputed TreeSample.

    Topology and tree distances (hops, cable, distal_hops, distal_cable, lca,
    parents) are invariant to rigid transforms and are shared without copying;
    only the curve finite differences and root-frame endpoints are
    rotated/mirrored.
    """

    def __init__(self, max_angle=np.pi, sigma=0.5, p=0.5):
        self.max_angle = max_angle
        self.sigma = sigma
        self.p = p

    def __call__(self, tree_sample):
        mat = np.eye(3, dtype=np.float32)
        if random.random() <= self.p:
            mat = _sample_rotation_matrix(self.max_angle).astype(np.float32)

        for axis in (0, 1, 2):
            if random.random() <= self.p:
                mat[axis] = -mat[axis]

        mt = mat.T
        add_jitter = self.sigma > 0 and random.random() <= self.p
        curves = []
        for c in tree_sample.curves:
            rot_c = (np.asarray(c, dtype=np.float32) @ mt)
            if add_jitter and len(rot_c) > 1:
                rot_c = rot_c.copy()
                rot_c[1:] += np.random.normal(
                    0.0, self.sigma, size=rot_c[1:].shape
                ).astype(np.float32)
            curves.append(rot_c)

        endpoints = tree_sample.endpoints @ mt
        return dataclasses.replace(
            tree_sample, curves=curves, endpoints=endpoints
        )


class GraphTransforms:
    """
    Applies a sequence of transforms to all node coordinates of a subgraph.

    Unlike CurveTransforms (which acts on one curve at a time), this class
    operates on the full (N_nodes, 3) node_xyz array of a rooted subgraph so
    that every curve in the graph receives the same rotation and mirror flip,
    preserving inter-curve spatial relationships.
    """

    def __init__(self):
        self.transforms = [
            RandomRotation3D(),
            RandomMirror3D(),
            RandomJitter3D(),
        ]

    def __call__(self, xyz):
        """
        Parameters
        ----------
        xyz : numpy.ndarray
            Shape (N, 3) — coordinates of all nodes in the subgraph.

        Returns
        -------
        numpy.ndarray
            Augmented coordinates, same shape.
        """
        for transform in self.transforms:
            xyz = transform(xyz)
        return xyz


class CurveTransforms:
    """
    Class that applies a sequence of transforms to a 3D space curve.
    """

    def __init__(self):
        """
        Initializes a CurveTransforms instance that applies augmentation to
        a 3D space curve.
        """
        self.transforms = [
            RandomRotation3D(),
            RandomMirror3D(),
            RandomJitter3D(),
        ]

    def __call__(self, curve):
        """
        Applies transforms to the input curve.

        Parameters
        ----------
        curve : numpy.ndarray
            Array of shape (N, 3) representing N points in 3D space (x, y, z).
        """
        # Check whether to reverse path
        if random.random() > 0.5:
            curve = np.flip(curve, axis=0)

        # Apply transforms
        for transform in self.transforms:
            curve = transform(curve)
        return curve


# --- Noise Transforms ---
class RandomJitter3D:
    """
    Randomly adds Gaussian noise to each point in a 3D curve.
    """

    def __init__(self, sigma=0.5, p=0.5):
        """
        Initializes a RandomJitter3D transformer.

        Parameters
        ----------
        sigma : float, optional
            Standard deviation of the Gaussian noise. Default is 0.1.
        p : float, optional
            Probability of applying the transform. Default is 0.5.
        """
        self.sigma = sigma
        self.p = p

    def __call__(self, curve):
        """
        Applies random jitter to the input curve.

        Parameters
        ----------
        curve : numpy.ndarray
            Array of shape (N, 3) representing N points in 3D space.

        Returns
        -------
        numpy.ndarray
            Jittered curve of shape (N, 3).
        """
        if random.random() > self.p:
            return curve
        noise = np.random.normal(0, self.sigma, size=curve.shape)
        return curve + noise


# --- Geometric Transforms ---
class RandomRotation3D:
    """
    Applies a random 3D rotation to a curve about a random axis.
    """

    def __init__(self, max_angle=np.pi, p=0.5):
        """
        Initializes a RandomRotation3D transformer.

        Parameters
        ----------
        max_angle : float, optional
            Maximum rotation angle in radians. Default is pi (full rotation).
        p : float, optional
            Probability of applying the transform. Default is 0.5.
        """
        self.max_angle = max_angle
        self.p = p

    def _rotation_matrix(self, axis, angle):
        """
        Computes the Rodrigues rotation matrix for a given axis and angle.

        Parameters
        ----------
        axis : numpy.ndarray
            Unit vector of shape (3,) representing the rotation axis.
        angle : float
            Rotation angle in radians.

        Returns
        -------
        numpy.ndarray
            Rotation matrix of shape (3, 3).
        """
        c, s = np.cos(angle), np.sin(angle)
        x, y, z = axis
        return np.array(
            [
                [
                    c + x * x * (1 - c),
                    x * y * (1 - c) - z * s,
                    x * z * (1 - c) + y * s,
                ],
                [
                    y * x * (1 - c) + z * s,
                    c + y * y * (1 - c),
                    y * z * (1 - c) - x * s,
                ],
                [
                    z * x * (1 - c) - y * s,
                    z * y * (1 - c) + x * s,
                    c + z * z * (1 - c),
                ],
            ]
        )

    def __call__(self, curve):
        """
        Applies a random rotation to the input curve about its centroid.

        Parameters
        ----------
        curve : numpy.ndarray
            Array of shape (N, 3) representing N points in 3D space.

        Returns
        -------
        numpy.ndarray
            Rotated curve of shape (N, 3).
        """
        if random.random() > self.p:
            return curve
        R = _sample_rotation_matrix(self.max_angle)
        centroid = curve.mean(axis=0)
        return (curve - centroid) @ R.T + centroid


class RandomMirror3D:
    """
    Randomly mirrors a 3D curve along one or more axes about its centroid.
    """

    def __init__(self, axes=(0, 1, 2), p=0.5):
        """
        Initializes a RandomMirror3D transformer.

        Parameters
        ----------
        axes : Tuple[int], optional
            Axes to consider for mirroring. Default is (0, 1, 2).
        p : float, optional
            Per-axis probability of mirroring. Default is 0.5.
        """
        self.axes = axes
        self.p = p

    def __call__(self, curve):
        """
        Applies random mirroring to the input curve.

        Parameters
        ----------
        curve : numpy.ndarray
            Array of shape (N, 3) representing N points in 3D space.

        Returns
        -------
        numpy.ndarray
            Mirrored curve of shape (N, 3).
        """
        curve = curve.copy()
        centroid = curve.mean(axis=0)
        for axis in self.axes:
            if random.random() > self.p:
                continue
            curve[:, axis] = 2 * centroid[axis] - curve[:, axis]
        return curve
