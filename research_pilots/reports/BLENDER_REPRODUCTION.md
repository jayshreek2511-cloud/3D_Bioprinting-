# Blender reproduction

The audit's 1,188,340-byte Blender v400 file was copied to simulation/working.blend. Its SHA-256 matched the original. Installed Blender **5.2.3 LTS** opened it with automatic script execution disabled. The host exposed 24 logical CPUs, about 67.9 GB RAM, about 805.6 GB free disk at check time, and an NVIDIA RTX PRO 4500 Blackwell with 32,623 MiB reported memory. Cycles used six CPU rendering threads. The EEVEE test used the original engine. [Authors' release](https://zenodo.org/records/13981630)

The source scene has ten objects including the nozzle Cylinder, Cylinder.001 mesh emitter, Liquid Domain, Plane, and several path objects, including Spiral and Polygon. The inspection manifest records the actual constraints, object dimensions and shaders. The source uses a FLIP liquid mesh, resolution 50, frames 1–1,000 at 24 fps, 700 × 700, a perspective camera with 26.91 mm virtual focal length, a 36 mm sensor width, and Sun energy 5. Authored dimensions and scale are Blender units. There is no calibrated simulated nozzle bore in physical units. The original cache pointed at a host-specific temporary directory.

| Run | Tested configuration | Result |
|---|---|---|
| Smoke | Frames 1–24, resolution 32, 210 × 210 Cycles | All operators completed. Scale 3 and 4 produced liquid meshes. Scale 2 rendered the 8-vertex/6-face domain cage and was excluded. Initial bakes took approximately 0.48–1.01 s. The monitored replay used about 345 MB peak working set. |
| Extended | Frames 1–96, resolution 50, 700 × 700 Cycles | All three scales produced valid liquid meshes. Bakes took 7.4–8.0 s, with 4.1–16.9 MB cache before freeing in the initial run. The monitored replay used about 611 MB peak working set. |
| EEVEE | Frames 1–96, scale 3, resolution 50 and original 700 × 700 camera setup | Frame 96 rendered successfully. Process wall time 32.4 s and sampled peak working set 913 MB. |
| Transition and matched controls | Frames 1–96, resolution 50, Cycles | Step run 23.9 s and peak 577 MB. Fixed controls 39.9 s and peak 600 MB. |
| Infill | Frames 1–405, scale 3, resolution 50, Cycles | Three sampled frames rendered. Process 51.3 s and peak 612 MB. |

Times are local. Full process working set was sampled for each run mode. Initial runs have stage timings and cache sizes. Simulation caches were redirected to per-bake directories and freed after acquisition. Background render PNGs preserve the 700 px original canvas in larger runs. The example crop removes 100 px at each edge and resizes to 224 px, matching the shape of the released preprocessing. The clear ring, gray background and bright filament resemble official line samples. The pilot covers a narrow portion of the path and omits randomized color, rotations, JPEG artifacts and original bake provenance. Pixel-identical reproduction of any released JPEG remains unsupported.

## Frame ordering

The original loop reads scale before calling frame_set for the image it writes. A local replay inserted ten scale keyframes with Python seed 13939763 and evaluated both read orders across frames 1–1,000. The old and aligned labels disagree at frames **90, 113, 237, 250, 529, 576, 737, 750 and 875**. The first frame is already set to 1. Subsequent iterations can use the prior frame's scale at threshold crossings. The pilot renderer moves to the intended frame before logging scale and nominal class. The original script and scene remain untouched. The exact effect on released JPEGs remains unknown without the source bake and frame IDs.
