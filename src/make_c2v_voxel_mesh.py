"""Cell-centred voxel data from the C2V_brain dataset (github.com/Vaezi92/C2V_brain): one cell per voxel block.

make_c2v_mesh.py puts the mesh vertices at the voxel centres (data on Q1 dofs). The permeability
inversion (invert_permeability_c2v.py) instead takes the data as voxel values, DG_0 on the cells,
and compares them with c at the cell centroids. So here each cell is a block of s x s x s voxels
(s = --stride; s = 1: one cell per voxel), and its data are the means over the brain voxels in the
block. Unlike the stride of make_c2v_mesh.py, which keeps every s-th voxel, this uses all voxels.
A block is kept if at least half of its voxels are in the brain (mask_brain_Vent.mat).

Writes data/C2V_brain/<csv stem>_voxels_stride<s>.npz with
    origin_mm, block_mm        corner of block (0, 0, 0) and the block size (mm)
    blocks                     (M, 3) integer index of each kept block (the cells)
    brain_fraction             (M,) fraction of each block's voxels in the brain
    c                          (T, M) mean concentration of each snapshot c@t=0 ... c@t=T-1
    log_k, p, u, D             means (log k: mean of log k, the geometric mean) for evaluation only

Run:  pixi run python src/make_c2v_voxel_mesh.py [--csv <file>] [--stride 4]
"""

import argparse
import pathlib

import numpy as np
import numpy.typing as npt
import pandas
import scipy.io

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/C2V_brain"))
parser.add_argument("--csv", default="Realistic_permeableTwoSource_noVent_structured.csv")
parser.add_argument("--stride", type=int, default=4, help="voxels per block and axis")
args = parser.parse_args()
s = args.stride

# ---------------------------------------------------------------------------------------------
# Voxel grid, brain mask and data (one CSV row per brain voxel)
# ---------------------------------------------------------------------------------------------
grid = scipy.io.loadmat(args.data_dir / "mask_brain_Vent.mat")
mask = grid["mask"].astype(bool)  # (nx, ny, nz), axis order x, y, z
origin = grid["origin_mm"].ravel()  # centre of voxel (0, 0, 0)
h = grid["voxel_size_mm"].ravel()
print(f"voxel grid {mask.shape}, spacing {h} mm, {mask.sum()} brain voxels")

table = pandas.read_csv(args.data_dir / args.csv, engine="c")
ijk = np.rint((table[["x(mm)", "y(mm)", "z(mm)"]].to_numpy() - origin) / h).astype(np.int64)
assert mask[tuple(ijk.T)].all() and len(ijk) == mask.sum(), "CSV rows do not match the mask"
c_columns = [name for name in table.columns if name.startswith("c@t=")]
print(f"{len(table)} rows, {len(c_columns)} snapshots")

# ---------------------------------------------------------------------------------------------
# Blocks: block b holds voxels s*b ... s*b + s - 1 per axis. Means over the brain voxels of a block.
# ---------------------------------------------------------------------------------------------
n_blocks = -(-np.array(mask.shape) // s)  # ceil
block_of_row = np.ravel_multi_index(tuple((ijk // s).T), n_blocks)
count = np.bincount(block_of_row, minlength=n_blocks.prod())
kept = np.flatnonzero(count >= s**3 / 2)  # at least half of the block in the brain
print(f"{n_blocks.prod()} blocks, {len(kept)} kept (spacing {s * h[0]:.2g} mm)")


def block_mean(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The mean of per-row values over the brain voxels of each kept block.

    Args:
        values: One value per CSV row (brain voxel).

    Returns:
        The mean of each kept block, shape (len(kept),).
    """
    return np.bincount(block_of_row, weights=values, minlength=n_blocks.prod())[kept] / count[kept]


c = np.stack([block_mean(table[column].to_numpy(dtype=np.float64)) for column in c_columns])
out = args.data_dir / f"{pathlib.Path(args.csv).stem}_voxels_stride{s}.npz"
np.savez(
    out,
    origin_mm=origin - h / 2,  # corner of voxel (0, 0, 0) = corner of block (0, 0, 0)
    block_mm=s * h,
    blocks=np.stack(np.unravel_index(kept, n_blocks), axis=1),
    brain_fraction=count[kept] / s**3,
    c=c,
    log_k=block_mean(np.log(table["k(m^2)"].to_numpy())),
    p=block_mean(table["p(Pa)"].to_numpy()),
    u=np.stack([block_mean(table[column].to_numpy()) for column in ["u(m/s)", "v(m/s)", "w(m/s)"]], axis=1),
    D=block_mean(table["D(m^2/s)"].to_numpy()),
)
print(f"wrote {out}")
