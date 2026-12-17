"""
Created on Wed June 11 12:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Data augmentation for 3D space curves, rooted subgraphs, and TreeSamples.

"""

import dataclasses
import random

import numpy as np
from scipy.spatial.transform import Rotation


def sample_orthogonal_matrix(
    max_angle=np.pi, axes=(0, 1, 2), p_rot=0.5, p_mirror=0.5
):
    """Samples a 3x3 orthogonal matrix from random SO(3) rotation and flips."""
    mat = np.eye(3, dtype=np.float32)
    if random.random() <= p_rot:
        if max_angle >= np.pi:
            mat = Rotation.random().as_matrix().astype(np.float32)
        else:
            axis = np.random.randn(3)
            axis /= np.linalg.norm(axis)
            angle = random.uniform(-max_angle, max_angle)
            mat = Rotation.from_rotvec(axis * angle).as_matrix().astype(
                np.float32
            )
    for axis in axes:
        if random.random() <= p_mirror:
            mat[axis] = -mat[axis]
    return mat


class TreeSampleTransforms:
    """
    Applies random 3D rotation, mirroring, and consistent coordinate jitter
    directly to a precomputed TreeSample.

    Topology and tree distances (prox/distal hops and cable, lca, parents) are
    invariant to rigid transforms and are shared without copying.
    """

    def __init__(self, max_angle=np.pi, sigma=0.5, p=0.5):
        """Instantiates a TreeSampleTransforms pipeline."""
        self.max_angle = max_angle
        self.sigma = sigma
        self.p = p

    def __call__(self, tree_sample):
        """Returns an augmented TreeSample sharing immutable topology."""
        mt = sample_orthogonal_matrix(
            self.max_angle, p_rot=self.p, p_mirror=self.p
        ).T
        add_jitter = self.sigma > 0 and random.random() <= self.p
        endpoints = tree_sample.positions.endpoints @ mt

        # Jitter coordinates consistently across junctions and endpoints
        node_noise = None
        if add_jitter and len(tree_sample.parents) > 1:
            node_noise = np.zeros(
                (len(tree_sample.parents), 3), dtype=np.float32
            )
            node_noise[1:] = np.random.normal(
                0.0, self.sigma, size=(len(tree_sample.parents) - 1, 3)
            ).astype(np.float32)
            prox_idx = np.maximum(tree_sample.parents, 0)
            endpoints = endpoints.copy()
            endpoints[:, 0] += node_noise[prox_idx]
            endpoints[:, 1] += node_noise

        curves = []
        for k, c in enumerate(tree_sample.curves):
            rot_c = np.asarray(c, dtype=np.float32) @ mt
            if node_noise is not None and len(rot_c) > 1:
                noise = np.random.normal(
                    0.0, self.sigma, size=rot_c.shape
                ).astype(np.float32)
                noise[0] = node_noise[tree_sample.parents[k + 1]]
                noise[-1] = node_noise[k + 1]
                rot_c = rot_c.copy()
                rot_c[1:] += np.diff(noise, axis=0)
            curves.append(rot_c)

        positions = dataclasses.replace(
            tree_sample.positions, endpoints=endpoints
        )
        return dataclasses.replace(
            tree_sample, curves=curves, positions=positions
        )


class GraphTransforms:
    """Applies shared rotation, mirroring, and jitter to (N, 3) coords."""

    def __init__(self, max_angle=np.pi, sigma=0.5, p=0.5):
        """Instantiates a GraphTransforms pipeline."""
        self.max_angle = max_angle
        self.sigma = sigma
        self.p = p

    def __call__(self, xyz):
        """Returns augmented (N, 3) coordinates."""
        mt = sample_orthogonal_matrix(
            self.max_angle, p_rot=self.p, p_mirror=self.p
        ).T
        centroid = xyz.mean(axis=0)
        out = (xyz - centroid) @ mt + centroid
        if self.sigma > 0 and random.random() <= self.p:
            out = out + np.random.normal(0.0, self.sigma, size=out.shape)
        return out


class CurveTransforms(GraphTransforms):
    """Applies random path reversal plus rotation, mirroring, and jitter."""

    def __call__(self, curve):
        """Returns an augmented (N, 3) curve."""
        if random.random() > 0.5:
            curve = np.flip(curve, axis=0)
        return super().__call__(curve)
