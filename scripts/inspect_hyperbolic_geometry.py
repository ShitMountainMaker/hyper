#!/usr/bin/env python
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.components.hyperbolic_utils import project_to_poincare_ball
from src.modules.clustering.residual_quantization import ResidualQuantization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect hyperbolic geometry for a semantic-id checkpoint.")
    parser.add_argument("--label", required=True)
    parser.add_argument("--ckpt-path", required=True)
    parser.add_argument("--embedding-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-pairs-per-type", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_embeddings(path: str) -> torch.Tensor:
    tensor = torch.load(path, map_location="cpu")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected tensor at {path}, got {type(tensor)}")
    if tensor.dim() != 2:
        raise ValueError(f"Expected a 2D tensor at {path}, got shape {tuple(tensor.shape)}")
    # Semantic embedding tensors are sometimes stored as D x N.
    if tensor.shape[0] <= 4096 and tensor.shape[1] > tensor.shape[0]:
        tensor = tensor.t().contiguous()
    return tensor.float()


def load_model(ckpt_path: str, device: torch.device) -> ResidualQuantization:
    model = ResidualQuantization.load_from_checkpoint(ckpt_path, map_location=device, strict=False)
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def compute_quantized_geometry(
    model: ResidualQuantization,
    embeddings: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    all_cluster_ids: List[torch.Tensor] = []
    all_poincare_embeddings: List[torch.Tensor] = []

    regularizer = getattr(model, "hierarchy_regularizer", None)
    projector = getattr(regularizer, "projector", None)
    max_ball_norm = float(getattr(regularizer, "max_ball_norm", 0.99))
    eps = float(getattr(regularizer, "eps", 1e-6))
    if projector is None:
        raise ValueError("Model has no hierarchy_regularizer projector; cannot inspect hyperbolic geometry.")

    for start in range(0, embeddings.size(0), batch_size):
        end = min(start + batch_size, embeddings.size(0))
        batch_embeddings = embeddings[start:end].to(device)
        normalized = model.normalization_layer(batch_embeddings)
        encoded = model.encoder(normalized)
        cluster_ids, _, quantized_embeddings, _ = model.forward(encoded)
        projected = projector(quantized_embeddings.float())
        poincare_embeddings = project_to_poincare_ball(
            projected,
            max_norm=max_ball_norm,
            eps=eps,
        )
        all_cluster_ids.append(cluster_ids.cpu())
        all_poincare_embeddings.append(poincare_embeddings.cpu())

    return torch.cat(all_cluster_ids, dim=0), torch.cat(all_poincare_embeddings, dim=0)


def build_groups(cluster_ids: torch.Tensor, depth: int) -> Dict[Tuple[int, ...], List[int]]:
    groups: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for idx, prefix in enumerate(cluster_ids[:, :depth].tolist()):
        groups[tuple(prefix)].append(idx)
    return groups


def sample_full_collision_pairs(
    cluster_ids: torch.Tensor,
    max_pairs: int,
    rng: random.Random,
) -> List[Tuple[int, int]]:
    groups = build_groups(cluster_ids, cluster_ids.size(1))
    sampled: List[Tuple[int, int]] = []
    keys = list(groups.keys())
    rng.shuffle(keys)
    for key in keys:
        indices = groups[key]
        if len(indices) < 2:
            continue
        work = indices[:]
        rng.shuffle(work)
        for left_idx in range(len(work)):
            for right_idx in range(left_idx + 1, len(work)):
                sampled.append((work[left_idx], work[right_idx]))
                if len(sampled) >= max_pairs:
                    return sampled
    return sampled


def sample_sibling_pairs(
    cluster_ids: torch.Tensor,
    max_pairs: int,
    rng: random.Random,
) -> List[Tuple[int, int]]:
    num_hierarchies = cluster_ids.size(1)
    if num_hierarchies < 2:
        return []
    parent_groups = build_groups(cluster_ids, num_hierarchies - 1)
    sampled: List[Tuple[int, int]] = []
    parents = list(parent_groups.keys())
    rng.shuffle(parents)
    for parent in parents:
        indices = parent_groups[parent]
        by_leaf: Dict[int, List[int]] = defaultdict(list)
        for idx in indices:
            by_leaf[int(cluster_ids[idx, -1].item())].append(idx)
        leaves = list(by_leaf.keys())
        if len(leaves) < 2:
            continue
        for _ in range(min(2000, max_pairs)):
            leaf_a, leaf_b = rng.sample(leaves, 2)
            left = rng.choice(by_leaf[leaf_a])
            right = rng.choice(by_leaf[leaf_b])
            if left != right:
                sampled.append((min(left, right), max(left, right)))
                if len(sampled) >= max_pairs:
                    return sampled
    return list(dict.fromkeys(sampled))


def sample_other_pairs(
    cluster_ids: torch.Tensor,
    max_pairs: int,
    rng: random.Random,
) -> List[Tuple[int, int]]:
    num_items, num_hierarchies = cluster_ids.shape
    sampled: List[Tuple[int, int]] = []
    seen = set()
    attempts = 0
    max_attempts = max_pairs * 50
    while len(sampled) < max_pairs and attempts < max_attempts:
        left, right = rng.sample(range(num_items), 2)
        if left > right:
            left, right = right, left
        if (left, right) in seen:
            attempts += 1
            continue
        lcp = 0
        for depth in range(num_hierarchies):
            if cluster_ids[left, depth].item() == cluster_ids[right, depth].item():
                lcp += 1
            else:
                break
        if lcp <= num_hierarchies - 2:
            sampled.append((left, right))
            seen.add((left, right))
        attempts += 1
    return sampled


def poincare_pair_distance(embeddings: torch.Tensor, pairs: Sequence[Tuple[int, int]], eps: float = 1e-6) -> torch.Tensor:
    if not pairs:
        return torch.empty(0)
    left = embeddings[[i for i, _ in pairs]]
    right = embeddings[[j for _, j in pairs]]
    left_norm_sq = left.pow(2).sum(dim=-1)
    right_norm_sq = right.pow(2).sum(dim=-1)
    diff_norm_sq = (left - right).pow(2).sum(dim=-1)
    denom = (1 - left_norm_sq).clamp_min(eps) * (1 - right_norm_sq).clamp_min(eps)
    argument = 1 + 2 * diff_norm_sq / denom.clamp_min(eps)
    return torch.acosh(argument.clamp_min(1 + eps))


def pair_angles(embeddings: torch.Tensor, pairs: Sequence[Tuple[int, int]]) -> torch.Tensor:
    if not pairs:
        return torch.empty(0)
    left = embeddings[[i for i, _ in pairs]]
    right = embeddings[[j for _, j in pairs]]
    left = torch.nn.functional.normalize(left, dim=-1)
    right = torch.nn.functional.normalize(right, dim=-1)
    cosine = (left * right).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cosine))


def prefix_centroid_norms(embeddings: torch.Tensor, cluster_ids: torch.Tensor) -> Dict[int, List[float]]:
    result: Dict[int, List[float]] = {}
    for depth in range(1, cluster_ids.size(1) + 1):
        groups = build_groups(cluster_ids, depth)
        norms = []
        for indices in groups.values():
            centroid = embeddings[indices].mean(dim=0)
            norms.append(float(torch.norm(centroid, p=2).item()))
        result[depth] = norms
    return result


def saturation_stats(
    norms: torch.Tensor,
    pair_norms: Dict[str, torch.Tensor],
    max_ball_norm: float,
) -> Dict[str, Dict[str, float]]:
    thresholds = {
        "0.90x": 0.90 * max_ball_norm,
        "0.95x": 0.95 * max_ball_norm,
        "0.98x": 0.98 * max_ball_norm,
    }
    summary: Dict[str, Dict[str, float]] = {"overall": {}, "pairs": {}}
    for name, threshold in thresholds.items():
        summary["overall"][name] = float((norms >= threshold).float().mean().item())
    for pair_type, endpoint_max in pair_norms.items():
        summary["pairs"][pair_type] = {}
        for name, threshold in thresholds.items():
            summary["pairs"][pair_type][name] = float((endpoint_max >= threshold).float().mean().item())
    return summary


def save_norm_histogram(norms: torch.Tensor, output_path: Path, title: str) -> None:
    plt.figure(figsize=(7, 4))
    plt.hist(norms.numpy(), bins=50, color="#2f5be7", alpha=0.85)
    plt.xlabel("Poincare norm")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_depth_norm_plot(depth_norms: Dict[int, List[float]], output_path: Path, title: str) -> None:
    depths = sorted(depth_norms.keys())
    means = [sum(depth_norms[d]) / max(len(depth_norms[d]), 1) for d in depths]
    plt.figure(figsize=(7, 4))
    plt.plot(depths, means, marker="o", color="#e4572e")
    plt.xlabel("Prefix depth")
    plt.ylabel("Mean prefix-centroid norm")
    plt.title(title)
    plt.xticks(depths)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_boundary_bar(summary: Dict[str, Dict[str, float]], output_path: Path, title: str) -> None:
    pair_types = ["overall", "full_collision", "sibling", "others"]
    threshold_names = ["0.90x", "0.95x", "0.98x"]
    values = []
    for pair_type in pair_types:
        src = summary["overall"] if pair_type == "overall" else summary["pairs"].get(pair_type, {})
        values.append([src.get(name, 0.0) for name in threshold_names])

    x = range(len(pair_types))
    width = 0.22
    plt.figure(figsize=(8, 4))
    for idx, threshold_name in enumerate(threshold_names):
        plt.bar(
            [i + (idx - 1) * width for i in x],
            [row[idx] for row in values],
            width=width,
            label=threshold_name,
        )
    plt.xticks(list(x), pair_types)
    plt.ylabel("Saturation ratio")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_sibling_angle_hist(angles: torch.Tensor, output_path: Path, title: str) -> None:
    plt.figure(figsize=(7, 4))
    plt.hist(angles.numpy(), bins=50, color="#3ba99c", alpha=0.85)
    plt.xlabel("Sibling angular separation (degrees)")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def summarize_tensor(values: torch.Tensor) -> Dict[str, float]:
    if values.numel() == 0:
        return {}
    return {
        "mean": float(values.mean().item()),
        "median": float(values.median().item()),
        "p90": float(torch.quantile(values, 0.9).item()),
        "p95": float(torch.quantile(values, 0.95).item()),
        "max": float(values.max().item()),
    }


def write_markdown(summary: Dict, output_path: Path) -> None:
    lines = [
        f"# Hyperbolic Geometry Inspection: {summary['label']}",
        "",
        f"- num_items: `{summary['num_items']}`",
        f"- num_hierarchies: `{summary['num_hierarchies']}`",
        f"- max_ball_norm: `{summary['max_ball_norm']}`",
        "",
        "## Norm Summary",
        "",
    ]
    for key, value in summary["norm_summary"].items():
        lines.append(f"- {key}: `{value:.6f}`")
    lines.extend(["", "## Boundary Saturation", ""])
    for scope, values in summary["boundary_saturation"].items():
        lines.append(f"### {scope}")
        for key, value in values.items():
            if isinstance(value, dict):
                lines.append(f"- {key}: `{json.dumps(value)}`")
            else:
                lines.append(f"- {key}: `{value}`")
        lines.append("")
    lines.extend(["## Pair Distance Summary", ""])
    for pair_type, stats in summary["pair_distance_summary"].items():
        lines.append(f"- {pair_type}: `{json.dumps(stats)}`")
    lines.extend(["", "## Sibling Angle Summary", ""])
    for key, value in summary["sibling_angle_summary"].items():
        lines.append(f"- {key}: `{value:.6f}`")
    output_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    embeddings = load_embeddings(args.embedding_path)
    model = load_model(args.ckpt_path, device=device)
    cluster_ids, poincare_embeddings = compute_quantized_geometry(
        model=model,
        embeddings=embeddings,
        batch_size=args.batch_size,
        device=device,
    )

    norms = torch.norm(poincare_embeddings, dim=-1)
    num_hierarchies = cluster_ids.size(1)
    regularizer = model.hierarchy_regularizer
    max_ball_norm = float(getattr(regularizer, "max_ball_norm", 0.99))

    full_pairs = sample_full_collision_pairs(cluster_ids, args.max_pairs_per_type, rng)
    sibling_pairs = sample_sibling_pairs(cluster_ids, args.max_pairs_per_type, rng)
    other_pairs = sample_other_pairs(cluster_ids, args.max_pairs_per_type, rng)

    full_dist = poincare_pair_distance(poincare_embeddings, full_pairs)
    sibling_dist = poincare_pair_distance(poincare_embeddings, sibling_pairs)
    other_dist = poincare_pair_distance(poincare_embeddings, other_pairs)
    sibling_angles = pair_angles(poincare_embeddings, sibling_pairs)

    def pair_endpoint_max_norm(pairs: Sequence[Tuple[int, int]]) -> torch.Tensor:
        if not pairs:
            return torch.empty(0)
        left = norms[[i for i, _ in pairs]]
        right = norms[[j for _, j in pairs]]
        return torch.maximum(left, right)

    saturation = saturation_stats(
        norms=norms,
        pair_norms={
            "full_collision": pair_endpoint_max_norm(full_pairs),
            "sibling": pair_endpoint_max_norm(sibling_pairs),
            "others": pair_endpoint_max_norm(other_pairs),
        },
        max_ball_norm=max_ball_norm,
    )

    depth_norms = prefix_centroid_norms(poincare_embeddings, cluster_ids)

    save_norm_histogram(norms, output_dir / "norm_hist.png", f"{args.label}: Poincare norm distribution")
    save_depth_norm_plot(depth_norms, output_dir / "depth_norm.png", f"{args.label}: prefix-centroid norm by depth")
    save_boundary_bar(saturation, output_dir / "boundary_saturation.png", f"{args.label}: boundary saturation")
    if sibling_angles.numel() > 0:
        save_sibling_angle_hist(
            sibling_angles,
            output_dir / "sibling_angle_hist.png",
            f"{args.label}: sibling angular separation",
        )

    summary = {
        "label": args.label,
        "num_items": int(cluster_ids.size(0)),
        "num_hierarchies": int(num_hierarchies),
        "max_ball_norm": max_ball_norm,
        "norm_summary": summarize_tensor(norms),
        "pair_distance_summary": {
            "full_collision": summarize_tensor(full_dist),
            "sibling": summarize_tensor(sibling_dist),
            "others": summarize_tensor(other_dist),
        },
        "sibling_angle_summary": summarize_tensor(sibling_angles),
        "boundary_saturation": saturation,
        "depth_norm_summary": {
            str(depth): {
                "count": len(values),
                "mean": float(sum(values) / max(len(values), 1)),
                "max": float(max(values) if values else 0.0),
            }
            for depth, values in depth_norms.items()
        },
        "sample_counts": {
            "full_collision_pairs": len(full_pairs),
            "sibling_pairs": len(sibling_pairs),
            "other_pairs": len(other_pairs),
        },
    }

    (output_dir / "geometry_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_markdown(summary, output_dir / "geometry_summary.md")


if __name__ == "__main__":
    main()
