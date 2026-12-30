"""Zero-shot SAM-Road on our 24-band mosaics (no fine-tune).

RGB composite is bands 16,8,3 (same as the existing preview). Output is
road/intersection probability maps plus a vector graph from the official
City-scale checkpoint.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import rasterio
import scipy.spatial
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
SAM_ROAD = ROOT / "sam_road"
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(SAM_ROAD / "sam"))
sys.path.insert(0, str(SAM_ROAD))

from erase_util import DEFAULT_TIF_DIR as DEFAULT_DIR, read_nearest, stretch, valid_of  # noqa: E402
from utils import load_config  # noqa: E402
from model import SAMRoad  # noqa: E402
from paths import RESULT_01  # noqa: E402

OUT = RESULT_01
FARM_BEST = ROOT / "finetune_runs" / "best_ckpt.txt"
RGB_BANDS = (16, 8, 3)
PATCH = 512
STRIDE = 256
MAX_SIDE = 1400
BATCH = 1


def nms_points(points: np.ndarray, scores: np.ndarray, radius: float) -> np.ndarray:
    if points.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    order = np.argsort(scores)[::-1]
    pts = points[order]
    sc = scores[order]
    kept = np.ones(len(pts), dtype=bool)
    tree = scipy.spatial.KDTree(pts)
    for i, p in enumerate(pts):
        if not kept[i]:
            continue
        nbr = tree.query_ball_point(p, r=radius)
        keep_nbr = sc[nbr] > 1.0
        kept[nbr] = keep_nbr
        kept[i] = True
    return pts[kept]


def points_from_mask(mask: np.ndarray, threshold_u8: float) -> tuple[np.ndarray, np.ndarray]:
    rcs = np.column_stack(np.where(mask > threshold_u8))
    if rcs.size == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    xys = rcs[:, ::-1].astype(np.float32)
    scores = mask[mask > threshold_u8].astype(np.float32)
    return xys, scores


def extract_graph_points(keypoint_mask, road_mask, config) -> np.ndarray:
    kp, ks = points_from_mask(keypoint_mask, config.ITSC_THRESHOLD * 255)
    k0 = nms_points(kp, ks, config.ITSC_NMS_RADIUS)
    rp, rs = points_from_mask(road_mask, config.ROAD_THRESHOLD * 255)
    k1 = nms_points(rp, rs, config.ROAD_NMS_RADIUS)
    if k0.size == 0 and k1.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if k0.size == 0:
        cand, sc = k1, np.zeros((k1.shape[0],), dtype=np.float32)
    elif k1.size == 0:
        cand, sc = k0, np.ones((k0.shape[0],), dtype=np.float32)
    else:
        cand = np.concatenate([k0, k1], axis=0)
        sc = np.concatenate(
            [np.ones((k0.shape[0],), dtype=np.float32), np.zeros((k1.shape[0],), dtype=np.float32)]
        )
    return nms_points(cand, sc, config.ROAD_NMS_RADIUS)


def pad_min(img: np.ndarray, min_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    ph, pw = max(h, min_size), max(w, min_size)
    if (ph, pw) == (h, w):
        return img
    out = np.zeros((ph, pw) + img.shape[2:], dtype=img.dtype)
    out[:h, :w] = img
    return out


def patch_windows(h: int, w: int, patch: int, stride: int) -> list[tuple[int, int, int, int]]:
    def starts(length: int) -> list[int]:
        if length <= patch:
            return [0]
        xs = list(range(0, length - patch + 1, stride))
        last = length - patch
        if xs[-1] != last:
            xs.append(last)
        return xs

    boxes = []
    for y in starts(h):
        for x in starts(w):
            boxes.append((x, y, x + patch, y + patch))
    return boxes


def overlay_rgb(rgb: np.ndarray, road_u8: np.ndarray, nodes_xy, edges) -> np.ndarray:
    vis = rgb.copy()
    heat = road_u8.astype(np.float32) / 255.0
    mag = np.array([255, 0, 255], dtype=np.float32)
    vis = vis.astype(np.float32)
    vis = vis * (1.0 - 0.45 * heat[..., None]) + mag * (0.45 * heat[..., None])
    vis = np.clip(vis, 0, 255).astype(np.uint8)
    for a, b in edges:
        p0 = (int(nodes_xy[a, 0]), int(nodes_xy[a, 1]))
        p1 = (int(nodes_xy[b, 0]), int(nodes_xy[b, 1]))
        cv2.line(vis, p0, p1, (0, 255, 255), 1, cv2.LINE_AA)
    for x, y in nodes_xy.astype(int):
        cv2.circle(vis, (int(x), int(y)), 1, (0, 255, 0), -1)
    return vis


def infer_one(net, rgb_u8: np.ndarray, valid: np.ndarray, config, device: torch.device):
    h0, w0 = rgb_u8.shape[:2]
    img = pad_min(rgb_u8, PATCH)
    h, w = img.shape[:2]
    boxes = patch_windows(h, w, PATCH, STRIDE)
    fused_k = torch.zeros((h, w), dtype=torch.float32, device=device)
    fused_r = torch.zeros((h, w), dtype=torch.float32, device=device)
    count = torch.zeros((h, w), dtype=torch.float32, device=device)
    feats: list[torch.Tensor] = []

    for i in range(0, len(boxes), BATCH):
        batch_boxes = boxes[i : i + BATCH]
        patches = []
        for x0, y0, x1, y1 in batch_boxes:
            patches.append(torch.from_numpy(img[y0:y1, x0:x1].astype(np.float32)))
        batch = torch.stack(patches, 0).to(device, non_blocking=False)
        with torch.no_grad():
            mask_scores, patch_feat = net.infer_masks_and_img_features(batch)
        feats.append(patch_feat)
        for j, (x0, y0, x1, y1) in enumerate(batch_boxes):
            fused_k[y0:y1, x0:x1] += mask_scores[j, :, :, 0]
            fused_r[y0:y1, x0:x1] += mask_scores[j, :, :, 1]
            count[y0:y1, x0:x1] += 1
        print(f"  masks {min(i + BATCH, len(boxes))}/{len(boxes)}", flush=True)

    fused_k = (fused_k / count.clamp(min=1))[:h0, :w0]
    fused_r = (fused_r / count.clamp(min=1))[:h0, :w0]
    fused_k = (fused_k * 255).to(torch.uint8).cpu().numpy()
    fused_r = (fused_r * 255).to(torch.uint8).cpu().numpy()
    fused_k[~valid] = 0
    fused_r[~valid] = 0

    graph_points = extract_graph_points(fused_k, fused_r, config)
    if graph_points.shape[0] == 0:
        return fused_k, fused_r, graph_points, np.zeros((0, 2), dtype=np.int32)

    try:
        import rtree
    except ImportError as exc:
        raise SystemExit("rtree is required for topology") from exc

    idx = rtree.index.Index()
    for i, (x, y) in enumerate(graph_points):
        idx.insert(i, (float(x), float(y), float(x), float(y)))

    edge_scores: dict[tuple[int, int], float] = defaultdict(float)
    edge_counts: dict[tuple[int, int], float] = defaultdict(float)

    for bi, batch_boxes in enumerate(
        [boxes[i : i + BATCH] for i in range(0, len(boxes), BATCH)]
    ):
        topo_data = {"points": [], "pairs": [], "valid": []}
        maps = []
        for x0, y0, x1, y1 in batch_boxes:
            hit = list(idx.intersection((x0, y0, x1, y1)))
            local = {p: a for p, a in enumerate(hit)}
            maps.append(local)
            pts = graph_points[hit] - np.array([[x0, y0]], dtype=np.float32) if hit else np.zeros((0, 2), dtype=np.float32)
            n = pts.shape[0]
            if n == 0:
                pairs = np.zeros((0, config.MAX_NEIGHBOR_QUERIES, 2), dtype=np.int64)
                valid = np.zeros((0, config.MAX_NEIGHBOR_QUERIES), dtype=bool)
            else:
                tree = scipy.spatial.KDTree(pts)
                _d, knn = tree.query(
                    pts,
                    k=min(config.MAX_NEIGHBOR_QUERIES + 1, n),
                    distance_upper_bound=config.NEIGHBOR_RADIUS,
                )
                if knn.ndim == 1:
                    knn = knn[:, None]
                knn = knn[:, 1:] if knn.shape[1] > 1 else np.zeros((n, 0), dtype=int)
                if knn.shape[1] < config.MAX_NEIGHBOR_QUERIES:
                    pad = n * np.ones((n, config.MAX_NEIGHBOR_QUERIES - knn.shape[1]), dtype=int)
                    knn = np.concatenate([knn, pad], axis=1)
                src = np.tile(np.arange(n)[:, None], (1, config.MAX_NEIGHBOR_QUERIES))
                valid = knn < n
                tgt = np.where(valid, knn, src)
                pairs = np.stack([src, tgt], axis=-1)
            topo_data["points"].append(pts)
            topo_data["pairs"].append(pairs)
            topo_data["valid"].append(valid)

        length = max(x.shape[0] for x in topo_data["points"])
        if length == 0:
            continue
        collated = {}
        for key, xs in topo_data.items():
            collated[key] = np.stack(
                [
                    np.pad(x, [(0, length - x.shape[0])] + [(0, 0)] * (len(x.shape) - 1))
                    for x in xs
                ],
                axis=0,
            )
        batch_feat = feats[bi]
        with torch.no_grad():
            scores = net.infer_toponet(
                batch_feat,
                torch.tensor(collated["points"], device=device, dtype=torch.float32),
                torch.tensor(collated["pairs"], device=device),
                torch.tensor(collated["valid"], device=device),
            )
        scores = torch.where(torch.isnan(scores), -100.0, scores).squeeze(-1).cpu().numpy()
        bsz, ns, npair = scores.shape
        for b in range(bsz):
            for s in range(ns):
                for p in range(npair):
                    if not collated["valid"][b, s, p]:
                        continue
                    a, c = collated["pairs"][b, s, p]
                    if a not in maps[b] or c not in maps[b]:
                        continue
                    e = (maps[b][int(a)], maps[b][int(c)])
                    edge_scores[e] += float(scores[b, s, p])
                    edge_counts[e] += 1.0

    pred_edges = []
    for e, s in edge_scores.items():
        if s / edge_counts[e] > config.TOPO_THRESHOLD:
            pred_edges.append(e)
    pred_edges = np.array(pred_edges, dtype=np.int32).reshape(-1, 2)
    return fused_k, fused_r, graph_points, pred_edges
