import argparse
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

@dataclass
class ManhattanEdge:
    start: np.ndarray
    end: np.ndarray
    direction: np.ndarray
    outward_normal: np.ndarray
    length: float


@dataclass
class SamplePoint:
    position: np.ndarray
    normal: np.ndarray
    edge_idx: int


@dataclass
class Statistics:
    distances_nm: np.ndarray
    mean_epe: float
    mean_signed: float
    std_abs: float
    min_dist: float
    max_dist: float

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="EPE Calculator."
    )
    p.add_argument("--target", "-t", required=True, help="Target layout PNG (Manhattan, binary)")
    p.add_argument("--resist", "-r", required=True, help="Resist contour PNG (curved, binary)")
    p.add_argument("--scale", "-s", type=float, default=1.0, help="Physical scale in nm/pixel (default: 1.0)")
    p.add_argument("--num-points", "-n", type=int, default=40, help="Number of evaluation points (default: 40)")
    p.add_argument("--plot", "-p", action="store_true", help="Show matplotlib visualization")
    p.add_argument("--save-plot", default=None, metavar="PATH", help="Save plot to file (PNG/PDF/SVG)")
    p.add_argument("--output", "-o", default=None, help="Write .epe file to PATH instead of stdout")
    p.add_argument("--max-search", type=int, default=200, help="Max pixel search distance for ray intersection (default: 200)")
    p.add_argument("--subpixel", action="store_true", help="Enable sub-pixel precision (i-0.5)")
    p.add_argument("--quiet", "-q", action="store_true", help="Suppress per-point table, print summary only")
    return p.parse_args()

def load_images(target_path: str, resist_path: str) -> Tuple[np.ndarray, np.ndarray]:
    target = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE)
    resist = cv2.imread(resist_path, cv2.IMREAD_GRAYSCALE)

    if target is None:
        raise ValueError(f"Cannot read target image: {target_path}")
    if resist is None:
        raise ValueError(f"Cannot read resist image: {resist_path}")
    if target.shape != resist.shape:
        raise ValueError(
            f"Image dimension mismatch: target {target.shape} vs resist {resist.shape}"
        )

    for name, img in [("target", target), ("resist", resist)]:
        if not np.all(np.isin(img, [0, 255])):
            warnings.warn(f"{name} image has non-binary values – thresholding at 128")
            img[:] = np.where(img >= 128, 255, 0).astype(np.uint8)

    return target, resist

def extract_contours(binary_img: np.ndarray) -> List[np.ndarray]:
    contours, hierarchy = cv2.findContours(
        binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    result = []
    for c in contours:
        c = c.squeeze(1)  # (N,1,2) -> (N,2)
        if c.ndim != 2 or c.shape[0] < 4:
            warnings.warn(f"Skipping degenerate contour with {c.shape[0] if c.ndim==2 else 0} points")
            continue
        result.append(c.astype(np.float64))
    if not result:
        raise ValueError("No valid contours found in image")
    return result

def extract_manhattan_edges(contour: np.ndarray) -> List[ManhattanEdge]:
    N = len(contour)
    d = contour[(np.arange(N) + 1) % N] - contour

    corner_mask = np.any(d != np.roll(d, 1, axis=0), axis=1)
    corner_indices = np.where(corner_mask)[0]

    if len(corner_indices) < 2:
        warnings.warn("Contour has fewer than 2 corners; skipping")
        return []

    corner_indices = np.sort(corner_indices)
    num_corners = len(corner_indices)

    edges: List[ManhattanEdge] = []
    for j in range(num_corners):
        i_start = corner_indices[j]
        i_end = corner_indices[(j + 1) % num_corners]

        start = contour[i_start]
        end = contour[i_end]
        vec = end - start
        length = np.linalg.norm(vec)

        if length < 2.0:
            continue  # skip tiny edges

        dx, dy = vec
        if abs(dy) < 0.5:
            # Horizontal edge
            direction = np.array([np.sign(dx), 0.0])
        elif abs(dx) < 0.5:
            # Vertical edge
            direction = np.array([0.0, np.sign(dy)])
        else:
            warnings.warn(f"Non-Manhattan segment at index {j}: vec=({dx:.1f},{dy:.1f}), skipping")
            continue

        outward_normal = np.array([direction[1], -direction[0]])

        edges.append(ManhattanEdge(
            start=start,
            end=end,
            direction=direction,
            outward_normal=outward_normal,
            length=length,
        ))

    if not edges:
        raise ValueError("No Manhattan edges extracted – is target truly axis-aligned?")

    return edges

def determine_outward_normals(edges: List[ManhattanEdge], target_img: np.ndarray) -> None:
    H, W = target_img.shape

    for e in edges:
        mid = (e.start + e.end) / 2.0
        probe = mid + 2.0 * e.outward_normal
        px, py = int(round(probe[0])), int(round(probe[1]))

        # Clamp to image bounds
        px = max(0, min(px, W - 1))
        py = max(0, min(py, H - 1))

        if target_img[py, px] == 255:
            e.outward_normal = -e.outward_normal
        elif target_img[py, px] != 0:
            warnings.warn(
                f"Ambiguous outward normal at edge midpoint ({mid[0]:.1f},{mid[1]:.1f}); "
                "keeping CCW-based candidate"
            )

def sample_uniformly(edges: List[ManhattanEdge], num_points: int) -> List[SamplePoint]:
    total_length = sum(e.length for e in edges)
    if total_length <= 0:
        raise ValueError("Total edge perimeter is zero")

    spacing = total_length / num_points
    distance = spacing / 2.0

    points: List[SamplePoint] = []
    for idx, e in enumerate(edges):
        while distance < e.length and len(points) < num_points:
            t = distance / e.length
            pos = e.start + t * (e.end - e.start)
            points.append(SamplePoint(position=pos, normal=e.outward_normal.copy(), edge_idx=idx))
            distance += spacing
        distance -= e.length

    if len(points) < num_points:
        warnings.warn(f"Only {len(points)}/{num_points} points placed (total_length={total_length:.1f})")

    return points

def find_contour_intersection(
    pt: np.ndarray,
    normal: np.ndarray,
    resist_img: np.ndarray,
    max_search: int,
    subpixel: bool,
) -> float:
    H, W = resist_img.shape

    sx = int(round(pt[0]))
    sy = int(round(pt[1]))
    sx = max(0, min(sx, W - 1))
    sy = max(0, min(sy, H - 1))

    start_val = int(resist_img[sy, sx])

    if start_val == 255:
        walk_dir = normal  # walk outward
        sign = +1.0
    else:  # start_val == 0
        walk_dir = -normal  # walk inward
        sign = -1.0

    for i in range(1, max_search + 1):
        x = int(round(pt[0] + i * walk_dir[0]))
        y = int(round(pt[1] + i * walk_dir[1]))

        if x < 0 or x >= W or y < 0 or y >= H:
            # Hit image boundary – no contour found
            warnings.warn(
                f"Ray reached image boundary at step {i} "
                f"(pt=({pt[0]:.1f},{pt[1]:.1f}), normal=({normal[0]:.1f},{normal[1]:.1f}))"
            )
            return sign * float(max_search)

        val = int(resist_img[y, x])
        if val != start_val:
            dist = i - 0.5 if subpixel else float(i)
            return sign * dist

    warnings.warn(
        f"No resist contour found within {max_search} px "
        f"(pt=({pt[0]:.1f},{pt[1]:.1f}), normal=({normal[0]:.1f},{normal[1]:.1f}))"
    )
    return sign * float(max_search)


def compute_all_distances(
    sample_points: List[SamplePoint],
    resist_img: np.ndarray,
    max_search: int,
    subpixel: bool,
) -> List[float]:
    return [
        find_contour_intersection(sp.position, sp.normal, resist_img, max_search, subpixel)
        for sp in sample_points
    ]

def compute_statistics(distances_px: List[float], scale_nm_per_px: float) -> Statistics:
    arr_nm = np.array(distances_px) * scale_nm_per_px
    abs_nm = np.abs(arr_nm)
    return Statistics(
        distances_nm=arr_nm,
        mean_epe=float(np.mean(abs_nm)),
        mean_signed=float(np.mean(arr_nm)),
        std_abs=float(np.std(abs_nm, ddof=1)) if len(arr_nm) > 1 else 0.0,
        min_dist=float(np.min(arr_nm)),
        max_dist=float(np.max(arr_nm)),
    )

def format_output(
    target_path: str,
    resist_path: str,
    sample_points: List[SamplePoint],
    distances_px: List[float],
    stats: Statistics,
    scale: float,
    subpixel: bool,
) -> str:
    lines: List[str] = []
    lines.append("# EPE Calculation Results")
    lines.append(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"# Target: {target_path}")
    lines.append(f"# Resist: {resist_path}")
    lines.append(f"# Scale: {scale:.3f} nm/pixel")
    lines.append(f"# Evaluation points: {len(sample_points)}")
    lines.append(f"# Sub-pixel precision: {'enabled (i-0.5)' if subpixel else 'disabled (integer px)'}")
    lines.append("#")
    lines.append(
        f"{'#':>2s}  {'id':>4s}  {'x (px)':>9s}  {'y (px)':>9s}  "
        f"{'normal_x':>9s}  {'normal_y':>9s}  {'dist (px)':>10s}  {'dist (nm)':>10s}"
    )
    lines.append(
        f"{'#':>2s}  {'---':>4s}  {'---------':>9s}  {'--------':>9s}  "
        f"{'---------':>9s}  {'---------':>9s}  {'----------':>10s}  {'----------':>10s}"
    )

    for i, (sp, d_px) in enumerate(zip(sample_points, distances_px), start=1):
        d_nm = d_px * scale
        lines.append(
            f"{'':>2s}  {i:>4d}  {sp.position[0]:>9.2f}  {sp.position[1]:>9.2f}  "
            f"{sp.normal[0]:>9.4f}  {sp.normal[1]:>9.4f}  "
            f"{d_px:>10.3f}  {d_nm:>10.3f}"
        )

    lines.append("#")
    lines.append("# Statistics:")
    lines.append(f"#   Mean EPE (absolute):       {stats.mean_epe:>10.3f} nm")
    lines.append(f"#   Mean signed EPE:           {stats.mean_signed:>10.3f} nm")
    lines.append(f"#   Std dev of absolute errors:{stats.std_abs:>10.3f} nm")
    lines.append(f"#   Min signed distance:       {stats.min_dist:>10.3f} nm")
    lines.append(f"#   Max signed distance:       {stats.max_dist:>10.3f} nm")

    return "\n".join(lines)


def print_results(output_path: Optional[str], text: str, quiet: bool) -> None:
    if output_path:
        with open(output_path, "w") as f:
            f.write(text + "\n")
        if not quiet:
            print(f"Results written to {output_path}")
    else:
        if quiet:
            # In quiet mode, print only the statistics block
            for line in text.split("\n"):
                if line.startswith("# Statistics:") or any(
                    line.startswith(f"#   {k}") for k in ["Mean", "Std", "Min", "Max"]
                ):
                    print(line)
        else:
            print(text)

def plot_results(
    target_img: np.ndarray,
    resist_img: np.ndarray,
    target_contours: List[np.ndarray],
    resist_contours: List[np.ndarray],
    edges: List[ManhattanEdge],
    sample_points: List[SamplePoint],
    distances_px: List[float],
    stats: Statistics,
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)
    (ax1, ax2), (ax3, ax4) = axes

    # --- Subplot 1: Input overview ---
    ax1.set_title("Input Overlay")
    target_rgb = np.stack([target_img // 2, np.zeros_like(target_img), target_img // 2], axis=-1).astype(np.float64) / 255
    resist_rgb = np.stack([resist_img, resist_img // 2, np.zeros_like(resist_img)], axis=-1).astype(np.float64) / 255
    overlay = np.clip(target_rgb * 0.4 + resist_rgb * 0.4, 0, 1)
    ax1.imshow(overlay)
    ax1.set_xlabel("Target (purple) + Resist (orange)")

    # --- Subplot 2: Contours ---
    ax2.set_title("Extracted Contours")
    ax2.imshow(np.zeros_like(target_img), cmap="gray", vmin=0, vmax=1)
    for e in edges:
        ax2.plot([e.start[0], e.end[0]], [e.start[1], e.end[1]], "b-", linewidth=2)
    for rc in resist_contours:
        ax2.plot(rc[:, 0], rc[:, 1], "orange", linewidth=0.8)
    ax2.plot([], [], "b-", linewidth=2, label="Target edges")
    ax2.plot([], [], "orange", linewidth=0.8, label="Resist contour")
    ax2.legend(loc="upper right")
    ax2.set_aspect("equal")

    # --- Subplot 3: EPE Detail (zoomed to largest edge) ---
    ax3.set_title("EPE Detail (largest edge)")
    largest_idx = max(range(len(edges)), key=lambda i: edges[i].length)
    largest_edge = edges[largest_idx]
    margin = 50
    x_min = max(0, int(min(largest_edge.start[0], largest_edge.end[0])) - margin)
    x_max = min(target_img.shape[1], int(max(largest_edge.start[0], largest_edge.end[0])) + margin)
    y_min = max(0, int(min(largest_edge.start[1], largest_edge.end[1])) - margin)
    y_max = min(target_img.shape[0], int(max(largest_edge.start[1], largest_edge.end[1])) + margin)
    ax3.set_xlim(x_min, x_max)
    ax3.set_ylim(y_max, y_min)  # flip y for image coords

    # Draw resist image faintly in background
    ax3.imshow(resist_img, cmap="gray", alpha=0.25, extent=[0, target_img.shape[1], target_img.shape[0], 0])

    # Draw all target edges
    for e in edges:
        ax3.plot([e.start[0], e.end[0]], [e.start[1], e.end[1]], "b-", linewidth=2)

    # Draw sample points, normals, and intersections on the largest edge
    for sp, d_px in zip(sample_points, distances_px):
        if sp.edge_idx != largest_idx:
            # Only show points on the largest edge for clarity
            if (x_min <= sp.position[0] <= x_max and y_min <= sp.position[1] <= y_max):
                ax3.plot(sp.position[0], sp.position[1], "ro", markersize=3, alpha=0.3)
            continue
        ax3.plot(sp.position[0], sp.position[1], "ro", markersize=5)

        # Intersection point = sample_point + distance * normal
        inter = sp.position + d_px * sp.normal
        ax3.plot(inter[0], inter[1], "gx", markersize=8, markeredgewidth=1.5)

        # Arrow from sample to intersection
        ax3.annotate(
            "",
            xy=(inter[0], inter[1]),
            xytext=(sp.position[0], sp.position[1]),
            arrowprops=dict(arrowstyle="->", color="red", lw=1.0),
        )

    ax3.set_aspect("equal")

    # --- Subplot 4: Error histogram ---
    ax4.set_title(
        f"Signed EPE Distribution\n"
        f"Mean EPE = {stats.mean_epe:.2f} nm,  "
        f"Mean Signed = {stats.mean_signed:.2f} nm,  "
        f"Std = {stats.std_abs:.2f} nm"
    )
    distances_nm = stats.distances_nm
    ax4.hist(distances_nm, bins=min(10, max(5, len(distances_nm) // 4)), edgecolor="black", alpha=0.7)
    ax4.axvline(x=0, color="gray", linestyle="--", linewidth=1, label="zero")
    ax4.axvline(x=stats.mean_signed, color="red", linestyle="--", linewidth=1, label=f"mean signed ({stats.mean_signed:.2f})")
    ax4.set_xlabel("Signed distance (nm)")
    ax4.set_ylabel("Count")
    ax4.legend()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] Plot saved to {save_path}", file=sys.stderr)

    if show:
        plt.show(block=True)

def main() -> None:
    args = parse_args()

    target, resist = load_images(args.target, args.resist)

    t_contours = extract_contours(target)
    r_contours = extract_contours(resist)

    all_edges: List[ManhattanEdge] = []
    for c in t_contours:
        all_edges.extend(extract_manhattan_edges(c))
    print(f"[INFO] Extracted {len(all_edges)} Manhattan edges from {len(t_contours)} target contour(s)", file=sys.stderr)

    determine_outward_normals(all_edges, target)

    points = sample_uniformly(all_edges, args.num_points)
    print(f"[INFO] Placed {len(points)} sample points (total perimeter = {sum(e.length for e in all_edges):.1f} px)", file=sys.stderr)

    subpixel = args.subpixel
    distances_px = compute_all_distances(points, resist, args.max_search, subpixel)

    stats = compute_statistics(distances_px, args.scale)

    text = format_output(args.target, args.resist, points, distances_px, stats, args.scale, subpixel)
    print_results(args.output, text, args.quiet)

    if args.plot or args.save_plot:
        plot_results(target, resist, t_contours, r_contours, all_edges,
                     points, distances_px, stats,
                     save_path=args.save_plot, show=args.plot)
        if not args.plot:
            plt.close("all")


if __name__ == "__main__":
    main()
