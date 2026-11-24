"""Hexahedral brain mesh and data arrays from the C2V_brain dataset (github.com/Vaezi92/C2V_brain).

The data sit on the centres of a 0.1 mm voxel grid, restricted to the brain (mask_brain_Vent.mat).
The mesh puts one vertex at every voxel centre and one hexahedron between every 2x2x2 block of
in-brain voxels, so each data point is exactly one Q1 dof: no interpolation of the data. The mesh
is unstructured in the DOLFINx sense (only the brain's cells are stored). Voxels that belong to
no such block (thin protrusions) are dropped.

Writes data/C2V_brain/<csv stem>[_stride<s>].vtkhdf (VTKHDF, via io4dolfinx; opens in ParaView):
    the mesh (mm), and point data u (m/s), D (m^2/s), k (m^2), p (Pa) at time 0, and the
    concentration c at times 0, 1, ..., T-1 (the snapshots c@t=0 ... c@t=T-1).
Read it in parallel with io4dolfinx.read_mesh and io4dolfinx.read_point_data.

Run:  pixi run python src/make_c2v_mesh.py [--csv <file>] [--stride 4]
"""

import argparse
import pathlib

from mpi4py import MPI

import basix.ufl
import dolfinx
import io4dolfinx
import numpy as np
import pandas
import scipy.io
import ufl

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path("data/C2V_brain"))
parser.add_argument("--csv", default="Realistic_permeableTwoSource_noVent_structured.csv")
parser.add_argument("--stride", type=int, default=1, help="keep every s-th voxel per axis (coarse test meshes)")
args = parser.parse_args()

# ---------------------------------------------------------------------------------------------
# Voxel grid and brain mask
# ---------------------------------------------------------------------------------------------
grid = scipy.io.loadmat(args.data_dir / "mask_brain_Vent.mat")
mask = grid["mask"].astype(bool)  # (nx, ny, nz), axis order x, y, z
origin = grid["origin_mm"].ravel()
h = grid["voxel_size_mm"].ravel()
assert np.allclose(grid["x_mm"].ravel(), origin[0] + h[0] * np.arange(mask.shape[0]))
print(f"voxel grid {mask.shape}, spacing {h} mm, {mask.sum()} brain voxels")

# ---------------------------------------------------------------------------------------------
# Data: one CSV row per brain voxel. Find each row's voxel from its coordinates.
# ---------------------------------------------------------------------------------------------
table = pandas.read_csv(args.data_dir / args.csv, engine="c")
xyz = table[["x(mm)", "y(mm)", "z(mm)"]].to_numpy()
ijk = np.rint((xyz - origin) / h).astype(np.int64)
assert np.allclose(origin + ijk * h, xyz, atol=1e-6), "CSV points are not voxel centres"
assert mask[tuple(ijk.T)].all() and len(ijk) == mask.sum(), "CSV rows do not match the mask"
row_of_voxel = np.full(mask.shape, -1, dtype=np.int64)
row_of_voxel[tuple(ijk.T)] = np.arange(len(ijk))
c_columns = [name for name in table.columns if name.startswith("c@t=")]
print(f"{len(table)} rows, {len(c_columns)} snapshots: {c_columns[0]} ... {c_columns[-1]}")

# ---------------------------------------------------------------------------------------------
# Coarsen (optional): keep every s-th voxel. The mesh spacing becomes s * h.
# ---------------------------------------------------------------------------------------------
s = args.stride
mask = mask[::s, ::s, ::s]
row_of_voxel = row_of_voxel[::s, ::s, ::s]

# ---------------------------------------------------------------------------------------------
# Hexahedra: a cell for every 2x2x2 block of brain voxels, with vertices at the voxel centres.
# DOLFINx orders hexahedron vertices as a tensor product, x fastest:
#   (0,0,0) (1,0,0) (0,1,0) (1,1,0) (0,0,1) (1,0,1) (0,1,1) (1,1,1)
# ---------------------------------------------------------------------------------------------
corners = [(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)]
nx, ny, nz = (n - 1 for n in mask.shape)
block_in_brain = np.logical_and.reduce([mask[i : i + nx, j : j + ny, k : k + nz] for i, j, k in corners])
cell_origin = np.argwhere(block_in_brain)  # (M, 3), lower corner voxel of each cell

vertex_of_voxel = np.full(mask.shape, -1, dtype=np.int64)
used = np.zeros(mask.shape, dtype=bool)
for i, j, k in corners:
    used[tuple((cell_origin + (i, j, k)).T)] = True
used_voxels = np.argwhere(used)
vertex_of_voxel[tuple(used_voxels.T)] = np.arange(len(used_voxels))
cells = np.stack([vertex_of_voxel[tuple((cell_origin + corner).T)] for corner in corners], axis=1)

rows = row_of_voxel[tuple(used_voxels.T)]  # CSV row of each vertex
points = xyz[rows]
print(
    f"mesh: {len(cells)} hexahedra, {len(points)} vertices, spacing {s * h[0]:.2g} mm; "
    f"{mask.sum() - len(points)} voxels in no cell dropped"
)

# ---------------------------------------------------------------------------------------------
# Write mesh and data. The point data are written from the same (serial) mesh as the mesh itself,
# so io4dolfinx.read_point_data matches them to whatever partition reads the mesh back.
# ---------------------------------------------------------------------------------------------
coordinate_element = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
mesh = dolfinx.mesh.create_mesh(MPI.COMM_SELF, cells=cells, x=points, e=coordinate_element)
vertex_of_dof = np.empty(mesh.geometry.index_map().size_local, dtype=np.int64)  # Q1: dofs are vertices
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
vertex_of_dof[V.dofmap.list] = mesh.geometry.input_global_indices[mesh.geometry.dofmaps[0]]

out = args.data_dir / (pathlib.Path(args.csv).stem + (f"_stride{s}" if s > 1 else "") + ".vtkhdf")
io4dolfinx.write_mesh(out, mesh, backend="vtkhdf")


def write(name, values, time):
    """Point data: values[i] belongs to vertex i of points."""
    space = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, values.shape[1:]))
    f = dolfinx.fem.Function(space, name=name)
    f.x.array[:] = values[rows][vertex_of_dof].ravel()
    io4dolfinx.write_point_data(out, f, time=time, mode=io4dolfinx.FileMode.append, backend_args=None, backend="vtkhdf")


write("u", table[["u(m/s)", "v(m/s)", "w(m/s)"]].to_numpy(), 0.0)
for name, column in [("D", "D(m^2/s)"), ("k", "k(m^2)"), ("p", "p(Pa)")]:
    write(name, table[column].to_numpy(), 0.0)
for t, column in enumerate(c_columns):
    write("c", table[column].to_numpy(dtype=np.float64), float(t))
print(f"wrote {out}")
