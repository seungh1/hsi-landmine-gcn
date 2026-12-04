# -*- coding: utf-8 -*-
"""
Created on Wed Sep 23 10:02:41 2026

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
 
from sklearn.neighbors import kneighbors_graph, NearestNeighbors
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import LocallyLinearEmbedding, SpectralEmbedding
from sklearn.decomposition import PCA

from scipy.sparse import diags, eye, csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

# Laplacian Eigenmaps
class LaplacianEigenmap:
 
    def __init__(self, n_components, n_neighbors):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.le = None
 
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.le = SpectralEmbedding(
            n_components=self.n_components,       
            affinity='nearest_neighbors',
            n_neighbors=self.n_neighbors,
            n_jobs=-1
        )
        
        self.Y = self.le.fit_transform(X)
        return self.Y
  
    @staticmethod
    def reshape_to_image(Y: np.ndarray, rows: int, cols: int) -> np.ndarray:
        return Y.reshape(rows, cols, Y.shape[1])
 
    # Locally Linear Embedding (LLE)
class LocalLinearEmbedding:
    
    def __init__(self, n_components, n_neighbors):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.lle = None
    
    def fit_transform(self, X: np.ndarray):
        self.lle = LocallyLinearEmbedding(
            n_neighbors = self.n_neighbors,
            n_components = self.n_components,
            method='standard',   # other options: 'modified', 'hessian', 'ltsa'
            n_jobs=-1
        )
        
        self.Y = self.lle.fit_transform(X)
        return self.Y
    
    @staticmethod        
    def reshape_to_image(Y: np.ndarray, rows: int, cols: int) -> np.ndarray:
        return Y.reshape(rows, cols, Y.shape[1])
    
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
        
        # populated after fit()
        self.W_ = None
        self.D_ = None
        self.L_ = None
        self.V_ = None
        self.alpha_ = None
        self.eigvals_ = None
        self.embedding_ = None      # (m+1, n_components); last row = target
        self.target_index_ = None
        self.n_labeled_ = None      # nodes labeled in V (target + neighborhood)
        self.n_pixels_ = None       # m, image pixels (excludes injected target)
        self.n_graph_components_ = None   # connected components of the augmented graph
        
    def _build_graph(self, Xa: np.ndarray) -> csr_matrix:
        n = Xa.shape[0]
        k = self.n_neighbors
 
        sk_metric = "cosine" if self.metric == "sad" else "euclidean"
        nbrs = NearestNeighbors(n_neighbors=k, metric=sk_metric).fit(Xa)
        dist, idx = nbrs.kneighbors()          # excludes each point itself
 
        if self.metric == "sad":
            # sklearn returns 1 - cos(theta); convert to the angle itself
            dist = np.arccos(np.clip(1.0 - dist, -1.0, 1.0))
 
        # Self-tuning (local) scale: sigma_i = distance to i's k-th neighbor
        sigma = np.maximum(dist[:, -1], 1e-12)
 
        r = np.repeat(np.arange(n), k)
        c = idx.ravel()
        d = dist.ravel()
        w = np.exp(-(d ** 2) / (sigma[r] * sigma[c]))     # heat kernel, Eq. (1)
 
        W = csr_matrix((w, (r, c)), shape=(n, n))
        # connect i-j if either is among the other's kNN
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
 
        # 1. inject the target signature as the last node
        Xa = np.vstack([X, sig[None, :]])
        n = Xa.shape[0]
        self.n_pixels_ = n - 1
        self.target_index_ = n - 1
 
        # 2. graph, degree matrix, Laplacian
        W = self._build_graph(Xa)
 
        # Diagnostic: if the target's node ends up in a component cut off from
        # the rest of the scene, S is block diagonal and the target's component
        # is (numerically) exactly zero in every low eigenvector. T = 1/||Phi||
        # then saturates, and the "detection map" is only connected-component
        # membership rather than a graded similarity to the target.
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
 
        # 3. barrier potential on the target and its neighborhood
        mask = self._target_neighborhood(W, self.target_index_)
        self.n_labeled_ = int(mask.sum())
        V = diags(mask.astype(np.float64), format="csr")
 
        # 4. Schrodinger operator, alpha = alpha_hat * tr(L) / tr(V)
        #    (tr(L) = sum of degrees since diag(W) = 0)
        self.alpha_ = self.alpha_hat * degrees.sum() / self.n_labeled_
        S = (L + self.alpha_ * V).tocsc()
 
        # 5. generalized eigenproblem S phi = lambda D phi. S is positive
        #    definite here (V penalizes the constant vector), so shift-invert
        #    at sigma=0 is well posed.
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
    
# ROI-based GMLC classifier
@dataclass
class ROIClassifier:
   
    class_boxes: Dict[str, Tuple[int, int, int, int]]
    reg_param: float = 0.01
    priors: Optional[np.ndarray] = None
 
    scaler: StandardScaler = field(init=False, default_factory=StandardScaler)
    clf: QuadraticDiscriminantAnalysis = field(init=False, default=None)
    class_names: list = field(init=False, default_factory=list)
 
    def __post_init__(self):
        self.class_names = list(self.class_boxes.keys())
 
    def _extract_training_samples(self, Y_img: np.ndarray):
        n_components = Y_img.shape[-1]
        Y_train_list, y_train_list = [], []
 
        for i, (r0, r1, c0, c1) in enumerate(self.class_boxes.values()):
            box = Y_img[r0:r1, c0:c1, :].reshape(-1, n_components)
            Y_train_list.append(box)
            y_train_list.append(np.full(box.shape[0], i))
 
        return np.vstack(Y_train_list), np.concatenate(y_train_list)
 
    def fit(self, Y_img: np.ndarray) -> "ROIClassifier":
        Y_train, y_train = self._extract_training_samples(Y_img)
 
        # Equal priors by default so imbalanced ROI box sizes don't bias
        # the classifier toward whichever class has the most pixels.
        n_classes = len(self.class_names)
        priors = self.priors if self.priors is not None else np.full(n_classes, 1.0 / n_classes)
 
        Y_train_scaled = self.scaler.fit_transform(Y_train)
 
        self.clf = QuadraticDiscriminantAnalysis(
            reg_param=self.reg_param,
            priors=priors,
            store_covariance=True,
        )
        self.clf.fit(Y_train_scaled, y_train)
 
        print(f"Training accuracy: {self.clf.score(Y_train_scaled, y_train):.4f}")
        return self
 
    def predict(self, Y_img: np.ndarray) -> np.ndarray:
        rows, cols, n_components = Y_img.shape
        Y_flat = Y_img.reshape(-1, n_components)
        Y_flat_scaled = self.scaler.transform(Y_flat)
        y_pred = self.clf.predict(Y_flat_scaled)
        return y_pred.reshape(rows, cols)
 
    def fit_predict(self, Y_img: np.ndarray) -> np.ndarray:
        return self.fit(Y_img).predict(Y_img)
 
    def plot(self, cropped_cube: np.ndarray, classified_img: np.ndarray, ref_band: int = 25):
        
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(cropped_cube[:, :, ref_band], cmap="gray")
        axes[0].set_title("Reference band")
 
        im = axes[1].imshow(classified_img)
        axes[1].set_title("GMLC classification (LE space)")
        cbar = plt.colorbar(im, ax=axes[1], ticks=range(len(self.class_names)))
        cbar.ax.set_yticklabels(self.class_names)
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
 
        # im = axes[1].imshow(ace_img)
        # im = axes[1].imshow(np.log10(np.maximum(ace_img, 1e-12)), cmap="viridis")
        im = axes[1].imshow(ace_img, cmap = 'viridis', norm=colors.LogNorm())
        axes[1].set_title("ACE Detection Map")
        cbar = plt.colorbar(im, ax=axes[1])
        plt.show()
        
 
# Background spectral library loader
class BackgroundLibrary:
 
    def __init__(self, file_map: Dict[str, Tuple[str, int]], scale: float = 10000.0):
        self.file_map = file_map
        self.scale = scale
        self.means: Dict[str, np.ndarray] = {}
        self._load()
 
    def _load(self):
        for name, (hdr_path, row_idx) in self.file_map.items():
            lib = envi.open(hdr_path)
            self.means[name] = lib.spectra[row_idx, :] / self.scale
 
    def __getitem__(self, name: str) -> np.ndarray:
        return self.means[name]
    
# Error mapping
class ErrorMapper:
 
    def __init__(self, metric: str = "l2"):
        if metric not in ("l2", "l1", "mse"):
            raise ValueError("metric must be one of: 'l2', 'l1', 'mse'")
        self.metric = metric
 
    def _reduce(self, diff: np.ndarray) -> np.ndarray:
        if self.metric == "l2":
            return np.linalg.norm(diff, axis=1)
        if self.metric == "l1":
            return np.mean(np.abs(diff), axis=1)
        return np.mean(diff ** 2, axis=1)  # mse
 
    def compute(
        self,
        cube: np.ndarray,
        classified_img: np.ndarray,
        class_means: Dict[str, np.ndarray],
    ) -> np.ndarray:
        
        rows, cols, _ = cube.shape
        error_map = np.full((rows, cols), np.nan)
 
        for i, mean_spectrum in enumerate(class_means.values()):
            r_idx, c_idx = np.where(classified_img == i)
            if r_idx.size == 0:
                continue
            diff = cube[r_idx, c_idx, :] - mean_spectrum
            error_map[r_idx, c_idx] = self._reduce(diff)
 
        return error_map
 
    def plot(self, cropped_cube: np.ndarray, error_map: np.ndarray, title, ref_band: int = 25):
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(cropped_cube[:, :, ref_band], cmap="gray")
        axes[0].set_title("Reference band")
        
        im = axes[1].imshow(error_map, cmap="viridis")
        plt.colorbar(im, label="L2 error from class mean")
        axes[1].set_title(title)
        plt.show()
                

def plot(X: np.ndarray, title=None):
        
    imshow(X, cmap='viridis')        
    plt.suptitle(title)
    plt.xlabel("Pixels")
    plt.ylabel("Pixels")

    plt.show()
    

# Main pipeline
def main():
    data_dir = "C:/Users/Seung Hwan/Documents/RIT/Research/Data/AVON/"
 
    # ---- 1. Load and crop the HSI cube -------------------------------
    img = envi.open(data_dir + "0920-1701_pol_ref_geo.hdr")
    cropped_cube = img[530:668, 326:506, :] / 10000
    # cropped_cube = img[4004:4051,634:701,:] / 10000
    
    plot(cropped_cube, "Image of Original Data")
 
    rows, cols, bands = cropped_cube.shape
    X = cropped_cube.reshape(-1, bands).astype(np.float32)
 
    # # # ---- 2a. Laplacian Eigenmaps embedding -----------------------------
    # le = LaplacianEigenmap(n_components=5, n_neighbors=10)
    # Y_le = le.fit_transform(X)
    # Y_le_img = le.reshape_to_image(Y_le, rows, cols)
    # plot(Y_le_img, "Image of Laplacian Eigenmaps Output")
 
    # # # ---- 2b. Local Linear Embedding (LLE) -------------------------------
    # lle = LocalLinearEmbedding(n_components=5, n_neighbors=10)
    # Y_lle = lle.fit_transform(X)
    # Y_lle_img = lle.reshape_to_image(Y_lle, rows, cols)
    # plot(Y_lle_img, "Image of Locally Linear Embedding Output")
    
    # # ---- 2c. Schrodinger Eigenmap (SE) -------------------------------

    tgt_lib = BackgroundLibrary(
        {"target": (data_dir + "TGT panel.hdr", 2)}, scale=10000
    )
    tgt_signature = tgt_lib["target"]
    
    detector = SchrodingerEigenmap(
            n_components=5,        # paper: 10-12 from the Gram-matrix estimate
            n_neighbors=10,          # paper tried 4, 20, and adaptive k
            alpha_hat=0.11,         # paper's default scaling
            metric="sad",           # spectral angle did better than Euclidean
            neighborhood_hops=2,
        )
    
    detector.fit(X, tgt_signature)
    
    T_img = detector.detection_map(rows, cols)
    SchrodingerEigenmap.plot(T_img)
    
    # ---- 3. ROI BG  ------------------------------
    
    bg_select = 1
    
    if bg_select == 1:
        # 1701
        class_boxes = {
            "grass": (9, 35, 92, 162),
            "dirt road": (114, 137, 21, 23),
            "cement road": (129, 137, 31, 38),
            "tree": (47, 56, 42, 54),
            "shadow": (21, 25, 27, 34),
            "cal white": (99, 103, 121, 125),
            "cal black": (97, 101, 112, 116),
            "panel 1": (122, 123, 145, 146),
            "panel 2": (124, 124, 151, 152),
            "panel 3": (125, 126, 157, 157),
            "sp panel 1:": (120, 121, 161, 162),
            "sp panel 2": (111, 112, 149, 150),
            "sp panel 3": (111, 114, 167, 170)
        }
        
    else:
        # 1646
        class_boxes = {
            "grass": (23, 33, 8, 17),
            "dirt road": (29, 46, 30, 31),
            "cement road": (33, 39, 39, 40),
            "tree": (20, 24, 58, 61),
        }
        
    # ---- 3a. Non-reduced reflectance ACE (LE)  ------------------------------

    ace = ACE(X, tgt_signature)
    detector_ace = ace.ACE_compute()
    Y_ace_img = ace.reshape_to_image(detector_ace, rows, cols)
    ace.plot(cropped_cube, Y_ace_img)

    
    # # ---- 3b. ROI-based GMLC classification (LE)  ------------------------------

    # classifier_le = ROIClassifier(class_boxes, reg_param=0.01)
    # classified_le_img = classifier_le.fit_predict(Y_le_img)
    # classifier_le.plot(cropped_cube, classified_le_img)
 
    # # ---- 3c. ROI-based GMLC classification (LLE)  ------------------------------
    
    # classifier_lle = ROIClassifier(class_boxes, reg_param=0.01)
    # classified_lle_img = classifier_lle.fit_predict(Y_lle_img)
    # classifier_lle.plot(cropped_cube, classified_lle_img)
        
    # # ---- 4. Load background reference spectra --------------------------
    bg_files = {
        "grass": (data_dir + "BG Vegetation Mean.hdr", 2),
        "dirt_road": (data_dir + "BG Dirt Road Mean.hdr", 2),
        "cement_road": (data_dir + "BG Cement Mean.hdr", 2),
        "tree": (data_dir + "BG Tree Mean.hdr", 2),
    }
    background = BackgroundLibrary(bg_files, scale=10000.0)
 
    # NOTE: class_means order must match classified_img's integer labels
    # (0=vegetation, 1=dirt road, 2=cement road, 3=tree), matching class_boxes above.
    class_means = {
        "grass": background["grass"],
        "dirt_road": background["dirt_road"],
        "cement_road": background["cement_road"],
        "tree": background["tree"],
    }
 
    # # ---- 5a. Error map (LE) ----------------------------------------------------
    # error_mapper_le = ErrorMapper(metric="l2")
    # error_map_le = error_mapper_le.compute(cropped_cube, classified_le_img, class_means)
    # error_mapper_le.plot(cropped_cube, error_map_le, title="LE Per-pixel error of assigned class mean")
 
    # # ---- 5b. Error map (LLE) ----------------------------------------------------
    # error_mapper_lle = ErrorMapper(metric="l2")
    # error_map_lle = error_mapper_lle.compute(cropped_cube, classified_lle_img, class_means)
    # error_mapper_lle.plot(cropped_cube, error_map_lle, title="LLE Per-pixel error of assigned class mean")

 
if __name__ == "__main__":
    main()    
    
    