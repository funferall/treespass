# Treespass

3D trees from airborne LiDAR, a tree version of [eavesdrip](https://github.com/funferall/eavesdrip).
Laser pulses trespass through gaps in the canopy; Treespass follows them in, finds each tree, measures
its crown and places a tree of the right kind there, in the same 3D Tiles frame as eavesdrip's buildings.

## What it makes

For one area (a core box plus a 30 m halo):

| Output | What it is |
| --- | --- |
| `trees.json`, `trees.gpkg` | One record per tree: trunk position, ground height, tree height, crown base, crown width (major/minor), lean, a measured crown envelope (16 directions × 1 m bands), 47 structure features, crown polygon, species type with its source and confidence |
| `trees_<season>/tileset.json` | 3D Tiles 1.1. Every tree is an instance (`EXT_mesh_gpu_instancing`) of its type's static asset, scaled to its measured crown width and height, with per-tree attributes (`EXT_instance_features` + `EXT_structural_metadata`). Seasons: spring, summer, autumn, winter |
| `shells/tileset.json` | The measured crown shells (LOD2) with trunks, one closed mesh per tree, picking by feature id (`EXT_mesh_features`) |
| viewer folder | A three.js page with the trees, shells, seasons, a type legend and per-tree details; eavesdrip buildings and ground in the same frame can be dropped in |

## How it works

1. **Points.** USGS 3DEP EPT (MassGIS 2021 flight, leaf-off, about 15 pts/m²) cut to the box and reprojected
   to NAD83(2011) / UTM 19N, NAVD88 heights. Any LAS/LAZ with ASPRS classes works.
2. **Ground.** 0.5 m DTM from class 2: lowest return per cell, pits more than 1 m below the local median
   dropped, gaps filled, smoothed.
3. **Vegetation.** Medium and high vegetation (classes 4, 5). Low vegetation (class 3) is added only where it sits
   under a medium or high return in the same 1 m column (`--low under`, the default), which adds trunk and
   lower-crown returns without turning hedges and shrubs into trees. `--low none` and `--low all` are there to compare.
   On Kendall Square: none 808 trees, under 815, all 839; trunks placed from low returns 34%, 43%, 45%.
4. **Trees.** Canopy height model (max, closing, Gaussian σ 1 cell = 0.5 m); tree tops are local maxima with a
   suppression radius of 1 m + 0.1 × height, kept between 1.5 and 4 m (`segment.TOP`); with an inventory, its trunks
   seed the tops. Watershed on the CHM splits the crowns.
5. **Measurements.** Trunk (inventory, else the median of the lowest returns, kept within a quarter of the
   height of the top), height, crown base, envelope, crown diameters (PCA), lean and 47 structure features.
6. **Species type.** Twelve types that look different from above and in 3D, plus "generic":
   maple, oak, locust (with ash and other fine-leaved trees), elm, linden, plane, pear, cherry, ginkgo, birch,
   pine, arborvitae. The type comes from the inventory where a tree matches it, else from a gradient-boosted model
   trained on blind runs matched to an inventory, else "generic" when the model is not sure enough.
   The model uses the LiDAR structure features and, when the run has them, leaf-on NAIP colour features
   (`naip`: the year nearest the LiDAR flight from Planetary Computer, shifted up to 6 m to line up with the crowns).
7. **Assets.** One static asset per type and season, grown by space colonization inside the type's crown
   shape, with bark and foliage colours per season (blossom for pear and cherry in spring). Unit size: each tree
   instance is scaled to its measured crown width and height and turned to a random heading.
8. **Placement.** Through eavesdrip's geodesy (`eavesdrip` submodule, pinned): NAD83(2011) + NAVD88 to ITRF2014
   in an ENU frame at the box centre, with the GEOID18 grid, or a constant geoid separation when the grid is not at hand.

## Use

```
git clone --recurse-submodules https://github.com/funferall/treespass.git
pip install -r requirements.txt

python -m treespass fetch  --box 327950,4692050,328400,4692500 --out work/kendall.laz
python -m treespass run    --laz work/kendall.laz --core 327950,4692050,328400,4692500 --out work/kendall \
                           --inventory trees.gpkg --genus-field genus --id-field TreeID --dbh-field dbh_in \
                           --model work/types.joblib
python -m treespass naip   --run work/kendall            # leaf-on colour features (needs a model trained with them)
python -m treespass types  --run work/kendall --model work/types.joblib
python -m treespass export --run work/kendall --out work/kendall_tiles --geoid-grid us_noaa_g2018u0.tif
python -m treespass viewer --run work/kendall --out work/kendall_view --geoid-grid us_noaa_g2018u0.tif \
                           --extra buildings.glb ground.glb
python -m treespass verify --run work/blind_run --inventory trees.gpkg --dbh-field dbh_in
python -m treespass train  --runs work/t1 work/t2 --inventory trees.gpkg --out work/types.joblib

# forests: tighter crown split, then evergreen or deciduous and a forest tree model per tree
python -m treespass run    --laz work/leominster.laz --core 265800,4711600,266300,4712100 --out work/leominster \
                           --method forest
python -m treespass forest --run work/leominster --ortho "coq2021/*.jp2" --leaf-model work/leaf.joblib
python -m treespass viewer --run work/leominster --out work/leominster_view --geoid -29.0 --ground work/leominster.laz
python -m treespass train-leaf --runs work/t1 work/t2 --inventory trees.gpkg --out work/leaf.joblib

# forest structure and change (METHODS.md): DTM, DSM, nDSM, pit-free CHM, cover, understory, stems, biomass
python -m treespass structure --run work/leominster --laz work/leominster.laz --dem be_19TBH265710.tif
python -m treespass vintages  --run work/leominster        # summer NAIP years: crown condition, lasting canopy loss
python -m treespass voxels    --run work/leominster --laz work/leominster.laz   # 3D plant area, gaps, layering
```

The GEOID18 grid is `https://cdn.proj.org/us_noaa_g2018u0.tif`. Without it, `--geoid -28.4` is good to a few
decimetres in Cambridge and matches the Kendall Square test buildings.

## How well it works (Cambridge, December 2026)

Checked against the Cambridge street tree inventory, matching within 3 m.

| Test | Result |
| --- | --- |
| Kendall Square with inventory seeds (450 m box) | 1,048 trees; 294 of 348 inventory trees found (84%) |
| Neighborhood Nine, blind (no inventory) | 2,320 trees; 370 of 643 inventory trees found (58%), trunk offset median 1.6 m; dense street rows still merge into one crown |
| Species type, leave-one-area-out over 8 blind areas (2,649 matched trees) | right 36% (top 3: 66%); pine 70%, locust 53%, maple 47%, oak 39%, cherry 33%, the rest 12% or less |
| Species type, Neighborhood Nine blind | right 35% |

Leaf-on NAIP 2021 lifts type accuracy from 33% (LiDAR only) to 37%; the 30 cm NAIP 2023 did worse (34%).
Less CHM smoothing was the biggest gain for blind tree finding (48% to 58% in Neighborhood Nine).
Trunks from low-vegetation return density were tried and dropped (at best 27% within 1.5 m).

## Forests (Leominster State Forest, December 2026)

`--method forest` is the same reverse watershed (markers at canopy tops, flooding the inverted canopy height
model) with less smoothing (0.5 m) and a smaller top-finding radius (1 to 3 m), tuned on simulated plots.
`treespass forest` then calls each tree evergreen or deciduous and gives it one of six forest models
(white pine, hemlock, spruce or fir, oak, maple, birch forms), each in three crown-base heights. The form is
picked from leaf habit and crown shape; it is a look, not a species identification.

Evergreen or deciduous comes from two leaf-off signals, both from spring 2021: how far LiDAR pulses get through
the crown, and how green the crown is in the MassGIS 15 cm leaf-off photo (`leafoff.py`, registered for relief
displacement per area). A two-group mixture is fitted per area. A model trained on Cambridge street trees
(0.93 AUC there, leaving one area out) called far too few evergreens in the forest, so it is only the fallback.

There is no public stem map for a Massachusetts forest inside the 2021 LiDAR (Harvard Forest is outside it), so:

| Check | Result |
| --- | --- |
| Simulated plots with known trees (6 plots, 2,121 canopy crowns, 20 pts/m², leaf-off hardwoods and conifers) | forest split finds 70% of crowns with 90% precision (F1 0.79, IoU 0.68); city settings find 58% (F1 0.72). Misses are mostly neighbours merged; even with perfect tree tops the watershed reaches only about 75 to 80% |
| Leominster State Forest, 500 m box, 25 ha | 8,919 trees (357 per ha); median crown 4.6 m across for trees over 15 m tall |
| Evergreen share against NOAA C-CAP 2016 forest type (30 m, independent) | 81% of crown area evergreen in C-CAP evergreen forest cells, 26% in deciduous forest cells; 0.93 AUC separating the two |
| Cambridge inventory, where the mixture could be used | 0.90 AUC, but street areas with few evergreens split the wrong way, so it is not used there |

In leaf-off hardwood stands the photo suggests some crowns are split in two; conifer stands look right.

## Forest structure and change (December 2026)

`treespass structure` builds the 0.5 m ground (DTM), surface (DSM), object height (nDSM) and pit-free canopy height
(CHM, Khosravipour et al. 2014) models, and a 10 m grid of canopy cover (three ways), understory density
(normalized relative point density, Campbell et al. 2018), canopy stems per ha and above-ground biomass (Jucker et al.
2017 from height and crown width). `--method forest` now splits crowns on the pit-free CHM.
`treespass vintages` lines up every summer NAIP year with the LiDAR canopy, flags crowns that are lost or weak
against their peers, and maps canopy loss that lasts, with the 2021 biomass it took. METHODS.md has the references,
the checks and the limits; in short, for a 1 km box at Leominster:

| Measure | Result |
| --- | --- |
| DTM vs MassGIS 2021 0.5 m bare-earth DEM | RMSE 0.18 m, median error 0.02 m |
| Crown finding on simulated plots, pit-free vs old CHM | F1 0.82 vs 0.79 (20 pts/m²), 0.80 vs 0.77 (8 pts/m²) |
| Canopy cover above 2 m | CHM 97% at 1 m (Meta 1 m map 97%); leaf-off first returns only 63% |
| Canopy stems | 352 per ha (canopy trees only; FIA counts about 1,300 per ha of all stems over 2.5 cm) |
| Above-ground biomass | 131 Mg/ha (Jucker); likely low by up to a third against Massachusetts carbon figures |
| Photo canopy map vs LiDAR, each summer NAIP year | balanced agreement 0.67 to 0.88 in closed forest |

Summer photos can show canopy that disappears and crowns that turn grey, not growth inside standing forest; that
needs a second LiDAR flight.

## Voxels (December 2026)

`treespass voxels --run <run> --laz <laz>` (after `structure`) cuts the run into 2 m x 2 m x 1 m voxels and estimates
plant area density in each from the share of pulses that stop there (MacArthur-Horn / Beer-Lambert, as in leafR and
lidR), with voxels that too few pulses reach marked unsampled rather than empty. Per 10 m cell it writes plant area
index, shrub-layer and understory plant area, gap probability by height, foliage height diversity and canopy volume
classes (Lefsky et al. 1999) to `structure/voxels.tif`, the voxels to `voxels.npz` and the profiles and grain test
to `voxels.json`. At Leominster: 12.5 pulses per m², mean plant area index 1.27 (leaf-off: mostly wood in hardwoods,
needles in conifers, so not summer LAI), 60% of pulses reach 2.5 m, evergreen crowns hold 67% of the plant area on 48%
of the crown area. METHODS.md explains the voxel size and what leaf-off LiDAR can and cannot support.

## Tests

`python -m pytest tests`
