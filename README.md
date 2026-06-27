## An EPE Calculation Tool

### Definition of EPE
\[
\mathrm{EPE} = \frac{1}{N_l} \sum_{i=1}^{N_l} |l_i|
\]
where \( l_i \) is the signed distance from evaluation point \( i \) on the target edge to the resist contour, measured along the normal to the target edge.  
The absolute value gives the average edge placement error; a signed mean \(\frac{1}{N_l}\sum l_i\) is also useful (positive = resist outside target, negative = inside).

### Input / Output

#### Input
Two PNG images, provided as file paths:

1. **Target layout image** (e.g., `target.png`)
   - Binary image (black background, white polygons).
   - Contains the intended Manhattan (horizontal/vertical) layout shapes.
   - All edges are assumed to be strictly axis-aligned (no diagonal edges).
   - The image is processed to extract the contour(s) of all white regions.

2. **Resist contour image** (e.g., `resist.png`)
   - Binary image (black background, white shape).
   - Represents the simulated resist contour, which may be curved (non‑Manhattan).
   - The contour is extracted as the boundary between black and white regions.

Both images must have the **same pixel dimensions** and represent the same physical scale.

#### Output
- Print to stdout:
  - A `.epe` file with all distances of 40 points