# Simulation assets

Simulation assets are supplied separately from this source repository. Copy a
prepared asset bundle into `assets/` at the repository root, preserving its
USD references, textures and URDF mesh directories. A public download URL has
not been provided yet.

## Required layout

```text
assets/
  logistics/table/table.usd
  usd/robots/
    A2D_RuiYan_D405/A2D_RuiYan_D405.urdf
    A2D_RuiYan_D405_Fixed/A2D_RuiYan_D405_Fixed.usd
    InspiredHand_RuiYan/Version_3.0/
      RuiYan_Hand_Right_Mimic/RuiYan_Hand_Right_Mimic.urdf
  usd/rigid_objects/
    A10V1/usd/A10.usd
    A10V1/usd/A10_base_link.usda
    DGN_5k/<object-directory>/object.usd
```

The default collector uses A10V1. The V30 object roster and scales are listed
in `src/dexgrasplab/rl/data/dgn_train_manifest.json`; its A10 entries use
`A10_base_link.usda`. The robot overlay in `resources/` references the local
base USD above. Companion meshes and textures must be copied with each asset.

Alternative collection catalogs live in `src/dexgrasplab/sim/scenes/` and can
be selected with `--target-catalog-path`. Catalog paths are relative to the
repository root. The full DGN catalog is optional for the default A10 run.

The old `assets_light.zip` bundle alone is insufficient: it does not contain
`A2D_RuiYan_D405_Fixed`. Add that complete robot directory separately.

The V30 checkpoint and reset-pool metadata are included in Git. HDF5 datasets,
large simulation assets and training logs are not. Acquire assets through their
providers; this repository does not replace their original distribution terms.
