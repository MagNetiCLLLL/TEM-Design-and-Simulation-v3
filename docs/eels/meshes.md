# Fixed FEM meshes for Normal B measurements

Keep these partitions fixed while changing magnet excitation, detector settings, particle count or specimen conditions. A mesh study requires an explicit request and separate outputs. Do not promote a candidate to an operating profile automatically.

| Region | Operating partition | Checks |
| --- | --- | --- |
| Gun electrostatics | 649 × 3,058 axisymmetric grid, clipped to 1,985,768 vertices and 3,867,149 triangles | Electrodes, insulation, tip cuts, parent cells, axes and interpolation maps |
| Installed magnetic column | 398,354 vertices and 2,369,149 tetrahedra with second-order basis functions | Native Netgen volume, material regions, source order, coil supports and installed field identity |
| Dual-gap condensers | 143,269 nodes and 284,760 P1 triangles, 0.5 mm pitch and 170 mm padding | Ordered axes, triangular connectivity and iron and winding partitions |
| Round projection lenses | 150 × 1,241 grid, 369,520 P1 triangles | Axes, connectivity, pole sections, permeability and coil supports |
| Image corrector and wound objective insert | 91 × 19 × 1,230 grid, 1,990,980 Q1 cells | Radial, azimuthal and axial partitions, occupied and empty objective regions, sector constraints and interface degrees of freedom |
| EELS | 1,249 transverse nodes, 2,234 triangles, 321 axial planes, 4,096 sublayers per span | Ordered mesh, winding boundaries, axial subdivision, boundary mask and outer vacuum interpolation stencil |

The 28,404 transport planes between gun exit and specimen are checked separately. These planes sample the field for ray integration. They do not count as elements of the magnetic solve. The EELS condensed system retains 400,929 nodes and 714,880 macro prisms. All 31 winding modes share the same 3D operator. New field solves recompute the potentials.

## What is locked

* The [illumination manifest](../../configs/physics/fem_inputs/illumination-mesh-v1.json) identifies the installed mesh and the geometry-derived grids. A Normal B rebuild uses the existing native mesh with fresh winding amplitudes. The dual-gap assembly must reproduce the ordered mesh and region signatures.
* The [projector archive](../../configs/physics/fem_inputs/projector-mesh-v1.npz) fixes both sets of axes. The solvers check the cells and material assignments before the measurement. Imaging, diffraction and the dedicated EELS relay share the installed geometry.
* The [spectrometer archive](../../configs/physics/fem_inputs/eels-mesh-v1.npz) supplies the actual transverse connectivity, axial partition and interpolation weights. Reuse of a computed field requires matching inputs and arrays. The locked setting requests three BLAS threads in the magnetic solve.

The archives above contain mesh inputs and checks. No specimen landing, detector count, winding fit or output spectrum is copied into a fresh exposure. The standard GUI offers no operating mesh slider. The command line rejects a different operating mesh. Research code that changes the projector or EELS partition must explicitly opt into experimental meshes. The mesh export tools create candidates separately.

## Comparing measurements

Use the same verified column and the same field archive for a paired comparison. This also holds source IDs, particle weights, Si events, entrance angles, and the projector currents fixed. Compare the stored field identities and the physical detector readout independently. Old detector archives remain available for historical viewing. Rebuild a column without the new illumination and projector records before reusing it in a fresh exposure.

A mesh identity is a reproducibility check. It cannot establish convergence. In particular, the [independent EELS transverse-mesh test](fixed/README.md) remains unresolved. Differences in floating-point libraries and hardware can also change numerical solves on identical meshes. Track mesh signatures and numerical field checks separately.
