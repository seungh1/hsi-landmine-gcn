# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 09:24:17 2026

@author: Seung Hwan
"""
from __future__ import annotations

import warnings 
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional
 
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import spectral.io.envi as envi
from spectral import imshow
import spectral as sp
from spectral import *
 
from sklearn.neighbors import kneighbors_graph, NearestNeighbors
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import LocallyLinearEmbedding, SpectralEmbedding
from sklearn.decomposition import PCA

from scipy.sparse import diags, eye, csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

 
class SchrodingerEigenmap:
    
    def __init__(
       self,
       n_components: int = 10,
       n_neighbors: int = 20,
       alpha_hat: float = 0.11,
       metric: str = "sad",
       neighborhood_hops: int = 2,
    ):
        if metric not in ("sad", "euclidean"):
            raise ValueError("metric must be 'sad' (spectral angle) or 'euclidean'")
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.alpha_hat = alpha_hat
        self.metric = metric
        self.neighborhood_hops = neighborhood_hops
        
        self.W_ = None
        self.D_ = None
        self.L_ = None
        self.V_ = None
        self.alpha_ = None
        self.eigvals_ = None
        self.embedding_ = None      
        self.target_index_ = None
        self.n_labeled_ = None      
        self.n_pixels_ = None      
        self.n_graph_components_ = None  
        
    def _build_graph(self, Xa: np.ndarray) -> csr_matrix:
        n = Xa.shape[0]
        k = self.n_neighbors
 
        sk_metric = "cosine" if self.metric == "sad" else "euclidean"
        nbrs = NearestNeighbors(n_neighbors=k, metric=sk_metric).fit(Xa)
        dist, idx = nbrs.kneighbors()        
 
        if self.metric == "sad":
           
            dist = np.arccos(np.clip(1.0 - dist, -1.0, 1.0))
 
        sigma = np.maximum(dist[:, -1], 1e-12)
 
        r = np.repeat(np.arange(n), k)
        c = idx.ravel()
        d = dist.ravel()
        w = np.exp(-(d ** 2) / (sigma[r] * sigma[c]))   
 
        W = csr_matrix((w, (r, c)), shape=(n, n))

        return W.maximum(W.T).tocsr()
    
    def _target_neighborhood(self, W: csr_matrix, target_idx: int) -> np.ndarray:
        """Boolean mask: target node plus nodes within `neighborhood_hops` hops."""
        A = (W > 0).astype(np.int32)
        mask = np.zeros(W.shape[0], dtype=bool)
        mask[target_idx] = True
        for _ in range(self.neighborhood_hops):
            mask |= (A @ mask.astype(np.int32)) > 0
        return mask
    
    def fit(self, X: np.ndarray, target_signature: np.ndarray) -> "SchrodingerEigenmap":
        X = np.asarray(X, dtype=np.float64)
        sig = np.asarray(target_signature, dtype=np.float64).ravel()
 

        Xa = np.vstack([X, sig[None, :]])
        n = Xa.shape[0]
        self.n_pixels_ = n - 1
        self.target_index_ = n - 1
 

        W = self._build_graph(Xa)
 
        n_cc, cc_labels = connected_components(W, directed=False)
        self.n_graph_components_ = int(n_cc)
        if n_cc > 1:
            tgt_size = int((cc_labels == cc_labels[self.target_index_]).sum())
            warnings.warn(
                f"Augmented graph has {n_cc} connected components; the target's "
                f"component has only {tgt_size} of {n} nodes. Scores for that "
                f"component will saturate. Consider increasing n_neighbors.",
                RuntimeWarning,
            )
 
        degrees = np.maximum(np.asarray(W.sum(axis=1)).ravel(), 1e-12)
        D = diags(degrees, format="csc")
        L = (D - W).tocsr()
 

        mask = self._target_neighborhood(W, self.target_index_)
        self.n_labeled_ = int(mask.sum())
        V = diags(mask.astype(np.float64), format="csr")
 

        self.alpha_ = self.alpha_hat * degrees.sum() / self.n_labeled_
        S = (L + self.alpha_ * V).tocsc()
 
        eigvals, eigvecs = eigsh(S, k=self.n_components, M=D, sigma=0, which="LM")
        order = np.argsort(eigvals)
 
        self.W_, self.D_, self.L_, self.V_ = W, D, L, V
        self.eigvals_ = eigvals[order]
        self.embedding_ = eigvecs[:, order]
        return self
 
    def detect(self) -> np.ndarray:
        """T_SE = 1 / ||Phi_i|| for every IMAGE pixel (injected target dropped)."""
        if self.embedding_ is None:
            raise RuntimeError("Call fit() first.")
        norms = np.linalg.norm(self.embedding_, axis=1)
        T = 1.0 / np.maximum(norms, 1e-12)
        return T[: self.n_pixels_]
 
    def detection_map(self, rows: int, cols: int) -> np.ndarray:
        return self.detect().reshape(rows, cols)
    
    @staticmethod
    def plot(
        T_img: np.ndarray,
        threshold: Optional[float] = None,
        percentile: float = 99.9,
        title: str = "Schrodinger Eigenmaps detection map",
    ):
        """
        Scores span orders of magnitude (1/||Phi|| blows up near the origin),
        so the map is shown on a log10 scale. The paper's threshold (1000) is
        tied to its eigenvector normalization and scene size, so if no
        threshold is given the `percentile`-th score is used instead.
        """
        thr = threshold if threshold is not None else np.percentile(T_img, percentile)
 
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        im = axes[0].imshow(np.log10(np.maximum(T_img, 1e-12)), cmap="viridis")
        axes[0].set_title(title + " (log10 T)")
        plt.colorbar(im, ax=axes[0], fraction=0.046)
 
        axes[1].imshow(T_img >= thr, cmap="gray")
        axes[1].set_title(f"Detections (T >= {thr:.3g})")
        plt.tight_layout()
        plt.show()
    
class ACE: 
    
    def __init__(self, X, target):
        self.X = X
        self.target = target
        self.ace = None
        
    def ACE_compute(self):
        self.ace = sp.ace(self.X, self.target)
        
        return self.ace
    
    @staticmethod
    def reshape_to_image(Y: np.ndarray, rows: int, cols: int) -> np.ndarray:
        return Y.reshape(rows, cols)
    
    def plot(self, cropped_cube: np.ndarray, ace_img: np.ndarray, ref_band: int = 25):
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(cropped_cube[:, :, ref_band], cmap="gray")
        axes[0].set_title("Reference Band")
 
        im = axes[1].imshow(ace_img, cmap = 'viridis', norm=colors.LogNorm())
        axes[1].set_title("ACE Detection Map")
        cbar = plt.colorbar(im, ax=axes[1])
        plt.show()
        
def plot(X: np.ndarray, title=None, r=109, g=69, b=28):
        
    rgb_image = np.dstack((
        X[:, :, r],
        X[:, :, g],
        X[:, :, b]
    ))
    
    rgb_image = (rgb_image - rgb_image.min()) / (rgb_image.max() - rgb_image.min())
    
    plt.figure(figsize=(12, 5))
    plt.imshow(rgb_image)
    plt.title(title, fontsize=14)
    plt.xlabel("Pixels")
    plt.ylabel("Pixels")
    plt.show()
    
def histogram(Y_img, ground_truth, td_name):
    
    threshold = 0.50
    
    scores_1d = np.asarray(Y_img, dtype=float).ravel()
    is_target = np.asarray(ground_truth).ravel() == 1
    
    target_scores = scores_1d[is_target]
    bg_scores = scores_1d[~is_target]
    
    tp_mask = is_target & (scores_1d >= threshold)
    fn_mask = is_target & (scores_1d < threshold)
    fp_mask = (~is_target) & (scores_1d >= threshold)
    tn_mask = (~is_target) & (scores_1d < threshold)
    
    tp_scores = scores_1d[tp_mask]
    
    fig, ax = plt.subplots(figsize=(9, 5))
    
    x_min = float(scores_1d.min())
    x_max = float(scores_1d.max())
    bins = np.linspace(x_min, x_max, 1000)
    
    ax.hist(
        bg_scores,
        bins=bins,
        color="lightgray",
        edgecolor="gray",
        alpha=0.85,
        label=f"Background (GT=0, n={bg_scores.size})",
    )
    ax.hist(
        target_scores,
        bins=bins,
        color="orange",
        edgecolor="darkorange",
        alpha=0.9,
        label=f"Target (GT=1, n={target_scores.size})",
    )
    
    # Vertical threshold line
    ax.axvline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=1.8,
        label=f"Threshold = {threshold:.2f}",
    )
    
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.8)
        
    summary_text = (
        f"TP: {tp_mask.sum()}  |  FP: {fp_mask.sum()}\n"
        f"FN: {fn_mask.sum()}  |  TN: {tn_mask.sum()}"
    )
    ax.text(
        0.98,
        0.96,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", fc="whitesmoke", ec="silver"),
    )
    
    ax.set_xlabel("Detection Score")
    ax.set_ylabel("Pixel Count (Log Scale)")
    ax.set_title(f"{td_name} Detection Scores Histogram — Threshold = {threshold}")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.show()
    
    
# Main pipeline
def main():
    data_dir = "C:/Users/Seung Hwan/Documents/RIT/Research/Data/InGARSS/pfm1-hsi-benchmark/"
 
    # Load and crop HSI cube
    hsi_data_pfm1 = np.load(data_dir + "hsi_data_pfm1.npy")
    ground_truth = np.load(data_dir + "class_map_numpy.npy")
    target = np.load(data_dir + "target_spectrum.npy")
    
    # pfm1_cropped = hsi_data_pfm1
    pfm1_cropped = hsi_data_pfm1[160:280,1:130,:]
    gt_cropped = ground_truth[160:280,1:130]
    
    rows, cols, bands = pfm1_cropped.shape
    
    # plot(hsi_data_pfm1, "Image of Original Data")
    # plot(pfm1_cropped, "Image of Original Data")
 
    X = pfm1_cropped.reshape(-1, bands).astype(np.float32)

    # Run SE
    
    detector_SE = SchrodingerEigenmap(
            n_components=5,        
            n_neighbors=10,         
            alpha_hat=0.11,          
            metric="sad",          
            neighborhood_hops=2,
        )
    
    detector_SE.fit(X, target)
    
    Y_se_img = detector_SE.detection_map(rows, cols)
    detector_SE.plot(Y_se_img)
    Y_se_img_norm = Y_se_img / Y_se_img.max()
    histogram(Y_se_img_norm, gt_cropped, "SE")
    
    # Run ACE 

    ace = ACE(X, target)
    detector_ace = ace.ACE_compute()
    Y_ace_img = ace.reshape_to_image(detector_ace, rows, cols)
    ace.plot(pfm1_cropped, Y_ace_img)
    histogram(Y_ace_img, gt_cropped, "ACE")

 
if __name__ == "__main__":
    main()    
            
        
        
        
        
        
        
        
        
        
        
        
        
        
    