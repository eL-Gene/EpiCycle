"""The hand-kept half of the feature catalogue guide.

``build_feature_catalogue.py`` writes ``docs/guides/step3_feature_catalogue.md``
from three sources: the feature table ``docs/research/FEATURE_CATALOG.csv``
(category, definition, units, the QC-score and notebook flags), the page's own
feature groups (``napari_epicycle/segmentation/analysis_widget.py``) and this
file, which holds what neither of those can: each feature's equation as
matplotlib mathtext (drawn to a picture, since the help window has no LaTeX),
its one plain sentence, its units as the window shows them and a line on what a
high or a low value means.

Every feature the page can show has an entry here (a test holds it).  An entry:

- ``plain``: one sentence, what the feature measures, for a biologist reading
  cold.
- ``math``: a list of mathtext lines (no ``$``; each line is one row of the
  picture), or ``WORDS`` when the definition reads best in words; ``words``
  then holds it.
- ``where``: optional, the picture's symbols in words.
- ``units``: one of the ``U_*`` phrases below, or a phrase of its own.
- ``reading``: optional, what high and low values mean, with typical values
  where the feature has them.
- ``family``: the feature shares one block with others (``FAMILIES``).

The equations follow the code that computes them
(``napari_epicycle/fusion_reconstruction/qc_features.py``), not the tooltips:
four tooltips state a different formula from the code (``TOOLTIP_DRIFT``).
"""

WORDS = "words"

U_VOL = "µm³ (voxels when the voxel size is unknown)"
U_LEN = "µm (voxels when the voxel size is unknown)"
U_AREA = "µm² (voxels when the voxel size is unknown)"
U_NONE = "none"
U_01 = "none, 0 to 1"
U_COUNT = "a count"
U_GRID = "voxels, always (measured on the voxel grid)"
U_SLICE = "voxels per slice, always (measured on the voxel grid)"
U_INT = "the image's grey levels"
U_Z = "robust z units: 1 is about one spread from typical"

#: tooltips (``_FEATURE_DESCRIPTIONS``) whose formula differs from the code; the
#: catalogue states the code's formula.  Kept here so the drift is on record.
TOOLTIP_DRIFT = {
    "true_sphericity": "the tooltip gives 36πV²/S³, the cube of what is computed",
    "roughness": "the tooltip divides by the convex hull's surface; the code "
                 "divides by the surface of a ball of the same volume",
    "inertia_elongation": "the tooltip gives I0/I2; the code takes its square root",
    "inertia_flatness": "the tooltip gives I1/I2 and calls high disc-like; the code "
                        "computes the square root of I1/I0, high for a ball or a rod",
}

ENTRIES = {
    # ---------------------------------------------------------------- Morphology
    "area": dict(
        plain="The object's volume: its voxels times the volume of one voxel.",
        math=[r"V = N_{\mathrm{vox}}\ s_z\, s_y\, s_x"],
        where="N is the object's voxel count and s the voxel size along Z, Y and X.",
        units=U_VOL,
        reading="About twice the typical volume: possibly two objects merged. Far "
                "below it: a fragment."),
    "area_filled": dict(
        plain="The volume once every cavity sealed inside the object is filled in.",
        math=WORDS,
        words="The object's voxels plus every background voxel it encloses, times "
              "the volume of one voxel.",
        units=U_VOL,
        reading="Equal to the volume for a solid object; larger when the object "
                "encloses a cavity."),
    "equivalent_diameter": dict(
        plain="The diameter of a ball with the object's volume.",
        math=[r"D_{\mathrm{eq}} = \left(\dfrac{6V}{\pi}\right)^{1/3}"],
        units=U_LEN,
        reading="A size as a length: 1000 µm³ is a ball about 12.4 µm across."),
    "extent": dict(
        plain="How much of its bounding box the object fills.",
        math=[r"\mathrm{extent} = \dfrac{V}{V_{\mathrm{box}}}"],
        where="The bounding box is the smallest box, square to Z, Y and X, that "
              "holds the object.",
        units=U_01,
        reading="A ball fills about 0.52 of its box. Below 0.3: an L-shaped or "
                "sprawling object, possibly a merge. Above 0.7: a block-like one."),
    "euler_number": dict(
        plain="A count of the object's pieces and cavities, less its tunnels.",
        math=[r"\chi = \mathrm{pieces} + \mathrm{cavities} - \mathrm{tunnels}"],
        units=U_COUNT,
        reading="1 for a solid object in one piece. Below 1: a tunnel runs through "
                "it, often where two objects were joined. Above 1: an enclosed "
                "cavity or a second piece."),
    "bbox_volume": dict(
        plain="The volume of the object's bounding box.",
        math=[r"V_{\mathrm{box}} = b_z\, b_y\, b_x"],
        where="b is the box's edge along Z, Y and X.",
        units=U_VOL),
    "compactness": dict(
        plain="The same number as extent, kept for older tables.",
        math=[r"\mathrm{compactness} = \dfrac{V}{V_{\mathrm{box}}}"],
        units=U_01,
        reading="Read extent instead; for a true compactness, see "
                "discrete_compactness."),
    "fill_ratio": dict(
        plain="The volume over the filled volume: how solid the object is.",
        math=[r"\mathrm{fill\ ratio} = \dfrac{V}{V_{\mathrm{filled}}}"],
        units=U_01,
        reading="1 for a solid object; below 1 when it encloses a cavity."),
    # --------------------------------------------------------------------- Shape
    "sphericity": dict(
        plain="The surface of a ball of the object's volume over the surface of "
              "the object's bounding box.",
        math=[r"\mathrm{sphericity} = \dfrac{4\pi r_{\mathrm{eq}}^{2}}"
              r"{2\,(b_z b_y + b_y b_x + b_z b_x)},\qquad r_{\mathrm{eq}} = "
              r"\dfrac{D_{\mathrm{eq}}}{2}"],
        units=U_NONE,
        reading="A ball reads about 0.52 and a filled cube 0.81, the most an object "
                "can reach. Low: a thin or sprawling object. It reads the box, not "
                "the surface; true_sphericity reads the surface."),
    "aspect_ratio": dict(
        plain="The bounding box's longest edge over its shortest.",
        math=[r"\mathrm{aspect\ ratio} = \dfrac{\max(b_z, b_y, b_x)}"
              r"{\min(b_z, b_y, b_x)}"],
        units=U_NONE,
        reading="About 1: a compact object. Above 3: very elongated, possibly two "
                "objects merged end to end. A flat object scores high too."),
    "z_span": dict(
        plain="How far the object reaches along Z.",
        math=[r"z_{\mathrm{span}} = b_z"],
        units=U_LEN,
        reading="Unusually tall: possibly two objects stacked one above the other."),
    "z_elongation": dict(
        plain="The object's height over its wider side in the XY plane.",
        math=[r"z_{\mathrm{elong}} = \dfrac{b_z}{\max(b_y, b_x)}"],
        units=U_NONE,
        reading="Above 1: taller than wide. With a large z_span, a sign of two "
                "objects stacked along Z."),
    "xy_elongation": dict(
        plain="The bounding box's longer side in the XY plane over its shorter "
              "one.",
        math=[r"xy_{\mathrm{elong}} = \dfrac{\max(b_y, b_x)}{\min(b_y, b_x)}"],
        units=U_NONE,
        reading="1: square in the XY plane. Above 2: elongated sideways, possibly "
                "two objects side by side."),
    "ellipsoid_solidity": dict(
        plain="The object's volume over the volume of the ellipsoid with the same "
              "spread of mass.",
        math=[r"\mathrm{ellipsoid\ solidity} = \dfrac{V}{\frac{4}{3}\pi\, a b c}",
              r"a^2 = \frac{5}{2}(I_0 + I_1 - I_2),\ \ b^2 = \frac{5}{2}"
              r"(I_0 - I_1 + I_2),\ \ c^2 = \frac{5}{2}(I_1 + I_2 - I_0)"],
        where="I₀ ≥ I₁ ≥ I₂ are the eigenvalues of the object's inertia tensor; "
              "a ≥ b ≥ c are the semi-axes of the solid ellipsoid with the same "
              "eigenvalues.",
        units=U_NONE,
        reading="About 1 for an ellipsoid-like object. Well below 1: the hallmark "
                "of a dumbbell, two lobes joined by a neck. Blank for an object "
                "one voxel thin, which has no ellipsoid to fit."),
    "discrete_compactness": dict(
        plain="How cube-like the object's voxels are, from the voxel faces it "
              "shows to the outside.",
        math=[r"C_d = \dfrac{n - A_v / 6}{n - n^{2/3}}"],
        where="n is the object's voxel count and A_v the number of its voxel faces "
              "that meet a voxel outside it (Bribiesca, 2008).",
        units=U_01,
        reading="1 for a perfect cube, about 0.85 for a ball, about 0.5 for a thin "
                "rod, 0 for one voxel. Low while true_sphericity looks fine: a "
                "ragged, voxel-thin object."),
    "major_axis_z_angle": dict(
        plain="The angle between the object's longest axis and the Z axis.",
        math=[r"\theta = \arccos\,\left|\,\mathbf{v}_{\mathrm{major}} \cdot "
              r"\hat{\mathbf{z}}\,\right|"],
        where="v is the unit vector along the longest axis: the inertia tensor's "
              "eigenvector of its smallest eigenvalue.",
        units="degrees, 0 to 90",
        reading="0°: standing upright along Z. 90°: lying in the XY plane."),
    "inertia_elongation": dict(
        plain="How elongated the object's mass is, whichever way it points.",
        math=[r"\mathrm{inertia\ elongation} = \sqrt{I_0 / I_2}"],
        where="I₀ ≥ I₁ ≥ I₂ are the eigenvalues of the object's inertia tensor.",
        units=U_NONE,
        reading="1 for a ball, about 1.4 for a flat disc, large for a rod. Merges "
                "along any axis raise it. Blank for an object one voxel thin, "
                "which has no ellipsoid to fit."),
    "inertia_flatness": dict(
        plain="The middle eigenvalue of the inertia tensor over the largest, "
              "under a square root.",
        math=[r"\mathrm{inertia\ flatness} = \sqrt{I_1 / I_0}"],
        where="I₀ ≥ I₁ are the two largest eigenvalues of the inertia tensor.",
        units="none, about 0.71 to 1",
        reading="1 for a ball or a rod; down to about 0.71 for a flat disc, and "
                "never lower (I₁ is always at least half of I₀). Read it with "
                "inertia_elongation: high elongation and 1 is a rod."),
    "axis_major_length": dict(
        plain="The length of the longest axis of the object's inertia ellipsoid.",
        math=[r"L_{\mathrm{major}} = 2a"],
        where="a is the largest semi-axis, as under ellipsoid_solidity.",
        units=U_LEN),
    "axis_minor_length": dict(
        plain="The length of the shortest axis of the object's inertia ellipsoid.",
        math=[r"L_{\mathrm{minor}} = 2c"],
        where="c is the smallest semi-axis, as under ellipsoid_solidity.",
        units=U_LEN),
    # --------------------------------------------------------------- Orientation
    "major_axis_z": dict(family="major_axis"),
    "major_axis_y": dict(family="major_axis"),
    "major_axis_x": dict(family="major_axis"),
    "mid_axis_z": dict(family="mid_axis"),
    "mid_axis_y": dict(family="mid_axis"),
    "mid_axis_x": dict(family="mid_axis"),
    "minor_axis_z": dict(family="minor_axis"),
    "minor_axis_y": dict(family="minor_axis"),
    "minor_axis_x": dict(family="minor_axis"),
    "inertia_eigval_major": dict(
        plain="The largest eigenvalue of the object's inertia tensor.",
        math=[r"I_0 = \dfrac{a^2 + b^2}{5}"],
        where="For a solid ellipsoid with semi-axes a ≥ b ≥ c: the inertia about "
              "the shortest axis.",
        units=U_AREA),
    "inertia_eigval_mid": dict(
        plain="The middle eigenvalue of the object's inertia tensor.",
        math=[r"I_1 = \dfrac{a^2 + c^2}{5}"],
        units=U_AREA),
    "inertia_eigval_minor": dict(
        plain="The smallest eigenvalue of the object's inertia tensor.",
        math=[r"I_2 = \dfrac{b^2 + c^2}{5}"],
        where="The inertia about the longest axis: small for a long object.",
        units=U_AREA),
    # ------------------------------------------------------------------- Surface
    "surface_area": dict(
        plain="The area of a triangle mesh laid over the object's surface.",
        math=WORDS,
        words="The marching-cubes mesh of the object (scikit-image), with the "
              "voxel size, summed over its triangles.",
        units=U_AREA,
        reading="Large for the volume: a folded or ragged surface."),
    "true_sphericity": dict(
        plain="The surface of a ball of the object's volume over the object's own "
              "surface.",
        math=[r"\Psi = \dfrac{\pi^{1/3}\,(6V)^{2/3}}{S}"],
        where="S is the surface area.",
        units=U_01,
        reading="1 for a perfect ball; a ball of voxels reads about 0.9. Below "
                "0.5: a very irregular surface, often a merge."),
    "roughness": dict(
        plain="The object's surface over the surface of a ball of the same volume.",
        math=[r"\mathrm{roughness} = \dfrac{S}{4\pi r_{\mathrm{eq}}^{2}},\qquad "
              r"r_{\mathrm{eq}} = \left(\dfrac{3V}{4\pi}\right)^{1/3}"],
        units="none, 1 or more",
        reading="1: smooth like a ball. Above 2: very rough, likely a merge. It "
                "is 1 over true_sphericity: the same information."),
    "solidity": dict(
        plain="How much of its convex hull, its shrink-wrap, the object fills.",
        math=[r"\mathrm{solidity} = \dfrac{V}{V_{\mathrm{hull}}}"],
        where="The hull is fitted to at most 1500 of the object's surface voxels.",
        units="none, about 0 to 1",
        reading="Above 0.8: a compact object. Below 0.6: a strong merge signal, "
                "such as a dumbbell's waist. A compact object can read a little "
                "above 1: the hull runs through the surface voxels' centres."),
    # --------------------------------------------------------------- Probability
    "prob_mean": dict(
        plain="The object's mean probability: how sure the reconstruction was.",
        math=[r"\bar p = \dfrac{1}{|M|}\sum_{v \in M} p_v"],
        where="M is the object's voxels and p the probability file's value at a "
              "voxel.",
        units=U_01,
        reading="Low: few views supported this object."),
    "prob_p10": dict(
        plain="The probability below which the object's least sure tenth of "
              "voxels fall.",
        math=[r"p_{10} = \mathrm{10th\ percentile\ of}\ \{p_v : v \in M\}"],
        units=U_01,
        reading="Low while prob_mean is fine: one part of the object is poorly "
                "supported."),
    "prob_std": dict(
        plain="How much the probability varies across the object.",
        math=[r"\sigma_p = \mathrm{std}\ \{p_v : v \in M\}"],
        units=U_NONE,
        reading="High: some parts well supported, others not."),
    "prob_boundary_mean": dict(
        plain="The mean probability on the object's outer shell.",
        math=[r"\bar p_{\partial} = \dfrac{1}{|\partial M|}\sum_{v \in "
              r"\partial M} p_v"],
        where="The shell ∂M is the object less the object shrunk by one voxel.",
        units=U_01),
    "prob_interior_mean": dict(
        plain="The mean probability inside the shell.",
        math=[r"\bar p_{\mathrm{in}} = \dfrac{1}{|M \setminus \partial M|}"
              r"\sum_{v \in M \setminus \partial M} p_v"],
        units=U_01),
    "prob_boundary_drop": dict(
        plain="How much surer the reconstruction was inside the object than at "
              "its edge.",
        math=[r"\Delta p = \bar p_{\mathrm{in}} - \bar p_{\partial}"],
        units="none, −1 to 1",
        reading="Positive: a sure core and softer edges. About 0: even "
                "throughout. Negative: an edge surer than the core, unusual."),
    "prob_weighted_volume": dict(
        plain="The probability summed over the object's box and a margin around "
              "it: a soft volume.",
        math=[r"V_{\mathrm{soft}} = \sum_{v \in B_{+3}} p_v"],
        where="B₊₃ is the object's bounding box grown by 3 voxels on every side, "
              "so the probability around the object counts too.",
        units=U_GRID),
    "prob_soft_hard_ratio": dict(
        plain="The soft volume over the object's voxel count.",
        math=[r"R = \dfrac{V_{\mathrm{soft}}}{|M|}"],
        units="none, 0 or more",
        reading="Well below 1: the object claims voxels the probability does not "
                "support. Well above 1: probability around the object that it "
                "does not cover."),
    "prob_boundary_entropy": dict(
        plain="How unsure the reconstruction was on the object's shell.",
        math=[r"\bar H_{\partial} = \dfrac{1}{|\partial M|}\sum_{v \in \partial M}"
              r" H(p_v)",
              r"H(p) = -p\ln p - (1 - p)\ln(1 - p)"],
        where="H is 0 at a probability of 0 or 1, and largest, ln 2 ≈ 0.69, at "
              "0.5.",
        units="nats, 0 to 0.69",
        reading="High: the reconstruction was unsure where the boundary lies."),
    "prob_mask_entropy": dict(
        plain="How unsure the reconstruction was across the whole object.",
        math=[r"\bar H = \dfrac{1}{|M|}\sum_{v \in M} H(p_v)"],
        units="nats, 0 to 0.69"),
    "prob_edge_gradient": dict(
        plain="How sharply the probability falls at the object's edge.",
        math=[r"\bar G_{\partial} = \dfrac{1}{|\partial M|}\sum_{v \in \partial M}"
              r" |\nabla p_v|"],
        where="The gradient is taken over the whole probability volume.",
        units="per voxel",
        reading="High: a sharp, well-placed edge. Low: a diffuse one."),
    "prob_edge_gradient_std": dict(
        plain="How even the edge's sharpness is around the object.",
        math=[r"\sigma_G = \mathrm{std}\ \{|\nabla p_v| : v \in \partial M\}"],
        units="per voxel",
        reading="High: sharp in places, diffuse in others."),
    # ----------------------------------------------------------------- Neighbors
    "neighbor_count": dict(
        plain="How many other objects lie within a few voxels of this one.",
        math=WORDS,
        words="The object is grown one voxel at a time, up to 5 voxels (the "
              "neighbour radius of QC Settings); each other object the growing "
              "rings reach counts once.",
        units=U_COUNT,
        reading="Packed epithelium: about 4 to 8. 0: an isolated fragment. Very "
                "high: a large merged object."),
    "nearest_neighbor_distance": dict(
        plain="The gap to the nearest other object, in voxels.",
        math=[r"d_{\mathrm{nn}} = \min_{L'}\ r^{*}(L, L')"],
        where="r*(L, L′) is the first growth radius at which object L reaches "
              "object L′.",
        units=U_GRID,
        reading="1: touching. 2 to 4: typical where objects do not touch. One more "
                "than the radius (6 by default): no neighbour found."),
    "max_contact_fraction": dict(
        plain="The share of the object's growth rings taken by its most touched "
              "neighbour.",
        math=[r"f_{\max} = \max_{L'}\ \dfrac{c(L, L')}{N_{\mathrm{shell}}}"],
        where="c(L, L′) counts the ring voxels that fall on L′; N_shell counts "
              "every ring voxel.",
        units=U_01,
        reading="Above 0.5: half the object faces one neighbour; the two may be "
                "pieces of one cell."),
    "background_fraction": dict(
        plain="The share of the object's growth rings that falls on background.",
        math=[r"f_{\mathrm{bg}} = \dfrac{N_{\mathrm{bg}}}{N_{\mathrm{shell}}}"],
        units=U_01,
        reading="High: an object at the tissue's edge, or an isolated fragment."),
    "nn_count_r1": dict(
        plain="How many objects touch this one directly.",
        math=[r"\#\{L' : r^{*}(L, L') = 1\}"],
        units=U_COUNT),
    "nn_count_r3": dict(
        plain="How many objects lie within 3 voxels.",
        math=[r"\#\{L' : r^{*}(L, L') \leq 3\}"],
        units=U_COUNT),
    "nn_birth_median": dict(
        plain="The typical gap to the object's neighbours.",
        math=[r"\mathrm{median}_{L'}\ r^{*}(L, L')"],
        units=U_GRID),
    "nn_birth_std": dict(
        plain="How much the gaps to the neighbours vary.",
        math=[r"\mathrm{std}_{L'}\ r^{*}(L, L')"],
        units=U_GRID,
        reading="Low: evenly packed. High: some neighbours close, others far."),
    "nn_accumulation_rate": dict(
        plain="How fast neighbours appear as the object grows outward.",
        math=WORDS,
        words="The slope of a straight line fitted to the count of neighbours "
              "reached by each radius, from 1 to 5.",
        units="neighbours per voxel",
        reading="Steep: dense tissue. Flat: a sparse region."),
    "nn_accumulation_knee": dict(
        plain="The radius by which the object has reached 80 % of its neighbours.",
        math=[r"\min\ \{r : n(r) \geq 0.8\, n(5)\}"],
        where="n(r) is the count of neighbours reached by radius r.",
        units=U_GRID,
        reading="Early: tightly packed. Late: scattered neighbours."),
    "mean_neighbor_size_ratio": dict(
        plain="The object's volume over its neighbours' mean volume.",
        math=[r"\dfrac{V_L}{\mathrm{mean}_{L'}\ V_{L'}}"],
        units=U_NONE,
        reading="Above 2: much larger than its neighbours, a merge signal. Below "
                "0.5: a fragment signal."),
    "neighbor_size_cv": dict(
        plain="How much the neighbours' volumes vary.",
        math=[r"\mathrm{CV} = \dfrac{\mathrm{std}_{L'}\ V_{L'}}"
              r"{\mathrm{mean}_{L'}\ V_{L'}}"],
        units=U_NONE,
        reading="High: the object sits between objects of very different sizes."),
    "contact_weighted_neighbor_size_ratio": dict(
        plain="The object's volume over its neighbours' volume, each neighbour "
              "weighted by how much it touches.",
        math=[r"\dfrac{V_L \sum_{L'} c_{LL'}}{\sum_{L'} c_{LL'}\, V_{L'}}"],
        where="c counts the ring voxels that fall on each neighbour.",
        units=U_NONE),
    # ----------------------------------------------------------- Neighbor layers
    "basal_neighbor_count": dict(
        plain="How many neighbours the object touches in the bottom third of its "
              "height.",
        math=WORDS,
        words="Neighbours reached within the lowest third of the object's Z range. "
              "Low Z always counts as basal here: the Z orientation setting is "
              "not read by the neighbour features.",
        units=U_COUNT),
    "apical_neighbor_count": dict(
        plain="How many neighbours the object touches in the top third of its "
              "height.",
        math=WORDS,
        words="Neighbours reached within the highest third of the object's Z "
              "range.",
        units=U_COUNT),
    "neighbor_z_turnover": dict(
        plain="How different the neighbours at the bottom are from those at the "
              "top.",
        math=[r"1 - \dfrac{|N_{\mathrm{basal}} \cap N_{\mathrm{apical}}|}"
              r"{|N_{\mathrm{basal}} \cup N_{\mathrm{apical}}|}"],
        units=U_01,
        reading="0: the same neighbours all the way up. 1: completely different "
                "ones."),
    "neighbor_persistence_ratio": dict(
        plain="The share of the neighbours met at both the bottom and the top.",
        math=[r"\dfrac{|N_{\mathrm{basal}} \cap N_{\mathrm{apical}}|}"
              r"{N_{\mathrm{total}}}"],
        units=U_01,
        reading="High: side-by-side columnar packing. Low: contacts that share "
                "only part of the height."),
    # ------------------------------------------------------------------ Skeleton
    "skeleton_branches": dict(
        plain="The number of branches of the object's skeleton.",
        math=[r"\mathrm{branches} = \mathrm{branch\ points} + 1"],
        where="The skeleton is the ridge of the object's distance map; a branch "
              "point is a skeleton voxel with more than two skeleton neighbours.",
        units=U_COUNT,
        reading="1: a simple shape. 2 or more: branched, possibly a merge."),
    "skeleton_nodes": dict(
        plain="The number of branch points of the skeleton.",
        math=WORDS,
        words="Skeleton voxels with more than two skeleton neighbours among the "
              "26 around them.",
        units=U_COUNT),
    "skeleton_length": dict(
        plain="The number of voxels on the skeleton.",
        math=WORDS,
        words="The voxels where the object's distance map peaks, at a distance "
              "above 1 voxel.",
        units=U_GRID,
        reading="Long for the volume: an elongated or branched object."),
    # ------------------------------------------------------------- Cross-Section
    "apical_area": dict(
        plain="The object's mean slice area in the top fifth of its height.",
        math=[r"\mathrm{mean}\ \{A(z) : z\ \mathrm{in\ the\ top\ 20\%}\}"],
        where="A(z) is the object's voxel count in slice z. Low Z counts as the "
              "bottom (basal) unless Z is flipped.",
        units=U_SLICE),
    "basal_area": dict(
        plain="The object's mean slice area in the bottom fifth of its height.",
        math=[r"\mathrm{mean}\ \{A(z) : z\ \mathrm{in\ the\ bottom\ 20\%}\}"],
        units=U_SLICE),
    "apical_basal_area_ratio": dict(
        plain="The top's area over the bottom's.",
        math=[r"\dfrac{A_{\mathrm{apical}}}{A_{\mathrm{basal}}}"],
        units=U_NONE,
        reading="Below 0.5: a pyramid. About 1: a column. Above 2: an inverted "
                "pyramid."),
    "max_cross_section_z_relative": dict(
        plain="Where along its height the object is widest.",
        math=[r"\dfrac{\arg\max_z A(z) - z_{\min}}{z_{\max} - z_{\min}}"],
        units=U_01,
        reading="0: widest at the bottom. 0.5: a barrel. 1: widest at the top."),
    "cross_section_taper": dict(
        plain="Whether the object narrows or widens going up.",
        math=WORDS,
        words="The slope of a straight line fitted to the slice area A(z) against "
              "the height, scaled from 0 at the bottom to 1 at the top.",
        units="voxels per slice, over the object's height",
        reading="Negative: narrows upward, a pyramid. About 0: a column. "
                "Positive: widens upward."),
    "cross_section_bulge": dict(
        plain="How far the slice areas stray from that straight line.",
        math=[r"\mathrm{bulge} = \dfrac{\mathrm{RMS\ of\ the\ line's\ residuals}}"
              r"{\mathrm{mean}\ A(z)}"],
        units=U_NONE,
        reading="High: a vase, a barrel or a dumbbell; a waist is a merge sign."),
    # ---------------------------------------------------------------- Composites
    "qc_score": dict(
        plain="How unusual the object is next to the other objects of its patch, "
              "over the ticked features.",
        math=[r"\mathrm{QC} = \dfrac{1}{K}\sum_{k=1}^{K} |\tilde z_k|"],
        where="The whole account is in the section The QC score.",
        units=U_Z,
        reading="0: typical on every ticked feature. In a patch of ordinary "
                "objects most scores sit between about 0.5 and 1.2."),
    "merge_signal": dict(
        plain="How merge-like the object is: how far six features sit out on "
              "their merge side, averaged.",
        math=[r"\dfrac{1}{K}\sum_{k} \max(w_k\, z_k,\ 0),\qquad w_k = \pm 1"],
        where="The features and their merge side: boundary over interior "
              "brightness (low), inertia_elongation (high), skeleton_branches "
              "(high), euler_number (low), cross_section_bulge (high), "
              "mean_neighbor_size_ratio (high). z is the feature's robust z, "
              "with no log step.",
        units=U_Z,
        reading="0: nothing merge-like. High: suspicious, worth a look."),
    "fragment_signal": dict(
        plain="How fragment-like the object is, worked out as merge_signal is.",
        math=[r"\dfrac{1}{K}\sum_{k} \max(w_k\, z_k,\ 0)"],
        where="The features and their fragment side: area (low), neighbor_count "
              "(low), background_fraction (high), mean_neighbor_size_ratio (low).",
        units=U_Z,
        reading="0: nothing fragment-like. High: suspicious."),
    "boundary_confidence": dict(
        plain="How sure the reconstruction was of the object's boundary.",
        math=[r"\dfrac{z(\bar G_{\partial}) - z(\bar H_{\partial}) + "
              r"z(\bar p_{\partial})}{3}"],
        where="The robust z of prob_edge_gradient, prob_boundary_entropy and "
              "prob_boundary_mean.",
        units=U_Z,
        reading="High is good: a sharp, sure edge. Blank without a probability "
                "file."),
    "shape_abnormality": dict(
        plain="How unusual the object's shape is, worked out as merge_signal is.",
        math=[r"\dfrac{1}{K}\sum_{k} \max(w_k\, z_k,\ 0)"],
        where="The features and their unusual side: apical_basal_area_ratio "
              "(high), cross_section_taper (high), inertia_elongation (high), "
              "true_sphericity (low).",
        units=U_Z),
    # ------------------------------------------------------------------ Position
    "centroid-0": dict(family="centroid"),
    "centroid-1": dict(family="centroid"),
    "centroid-2": dict(family="centroid"),
    # ----------------------------------------------------- Overlap with other run
    "match_count": dict(family="match"),
    "match_id": dict(family="match"),
    "match_overlap": dict(family="match"),
    "match_shared": dict(family="match"),
    "match_minor_ratio": dict(family="match"),
}

#: features that share one block: its heading and its entry
FAMILIES = {
    "major_axis": dict(
        heading="major_axis_z, major_axis_y, major_axis_x",
        plain="The direction of the object's longest axis: the Z, Y and X parts "
              "of a unit vector.",
        math=[r"\mathbf{v}_{\mathrm{major}} = (v_z,\ v_y,\ v_x),\qquad "
              r"|\mathbf{v}_{\mathrm{major}}| = 1"],
        where="The inertia tensor's eigenvector of its smallest eigenvalue. An "
              "axis has no front, so the signs may flip from object to object.",
        units="none, −1 to 1"),
    "mid_axis": dict(
        heading="mid_axis_z, mid_axis_y, mid_axis_x",
        plain="The direction of the object's middle axis, in the same form.",
        math=WORDS,
        words="The inertia tensor's eigenvector of its middle eigenvalue.",
        units="none, −1 to 1"),
    "minor_axis": dict(
        heading="minor_axis_z, minor_axis_y, minor_axis_x",
        plain="The direction of the object's shortest axis, in the same form.",
        math=WORDS,
        words="The inertia tensor's eigenvector of its largest eigenvalue.",
        units="none, −1 to 1"),
    "centroid": dict(
        heading="centroid-0, centroid-1, centroid-2",
        plain="Where the object sits: its centre along Z, Y and X.",
        math=[r"\bar{\mathbf{x}} = \dfrac{1}{N}\sum_{v \in M} \mathbf{x}_v"],
        where="In voxels of the patch, whatever the voxel size.",
        units=U_GRID),
    "match": dict(
        heading="match_count, match_id, match_overlap, match_shared, "
                "match_minor_ratio",
        plain="Five columns that compare each object with another run of the "
              "same patch.",
        math=WORDS,
        words="They need two runs, so no run measures them alone.",
        units="see QC Features",
        link=("Comparing with another run",
              "step3_curation_qc_features.md#comparing-with-another-run")),
}

#: the per-channel columns: suffix -> the definition in words (a table)
CHANNEL_WORDS = {
    "_intensity_mean": "Mean brightness over the object's voxels.",
    "_intensity_median": "Median brightness over the object's voxels.",
    "_intensity_std": "Standard deviation of the brightness over the object.",
    "_intensity_min": "The darkest voxel in the object.",
    "_intensity_max": "The brightest voxel in the object.",
    "_intensity_sum": "The brightness summed over the object's voxels.",
    "_intensity_cv": "Standard deviation over mean (0 when the mean is 0).",
    "_boundary_intensity_mean": "Mean brightness on the 2-voxel outer shell.",
    "_interior_intensity_mean": "Mean brightness inside that shell.",
    "_boundary_interior_ratio": "Shell over inside (the inside floored at "
                                "0.000001).",
    "_z_intensity_variation": "Standard deviation, across the object's slices, "
                              "of each slice's mean brightness.",
}

#: the equation drawn under the channel table
CHANNEL_MATH = [
    r"R = \dfrac{\bar I_{\partial}}{\bar I_{\mathrm{in}}},\qquad "
    r"\partial M = M \setminus \mathrm{shrink}(M,\ 2\ \mathrm{voxels})"]
