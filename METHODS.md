# Forest structure and change: methods

How `treespass structure` and `treespass vintages` work, which published method each step follows, how it was
checked, and what it cannot tell you. Checks are from a 1 km box in Leominster State Forest (88 ha of forest,
MassGIS / USGS 3DEP 2021 LiDAR, leaf-off, about 26 returns per m²) unless said otherwise. A fuller write-up with
discussion lives in the project's methods document; this file is the short version that travels with the code.

## Surfaces: DTM, DSM, nDSM, CHM (`ecology.surfaces`)

| Surface | How | Source |
| --- | --- | --- |
| DTM | Delaunay TIN of ground returns (class 2), 0.5 m cells | standard; Means 2000, Hudak 2012 |
| DSM | highest first return per cell, gaps TIN-filled | standard |
| nDSM | DSM minus DTM, all objects | standard |
| CHM | pit-free: TINs of first returns above 0, 2, 5, 10 ... 30 m, triangles over 1.5 m dropped, stacked by maximum; buildings set to 0 | Khosravipour et al. 2014 |

Checks: the DTM is 0.02 m below the MassGIS 2021 0.5 m bare-earth DEM (RMSE 0.18 m, median absolute 0.02 m;
0.16 m under canopy, 0.25 m in the open, where the DEM's breaklines differ). On simulated plots the pit-free
CHM lifted tree-finding F1 from 0.79 to 0.82 at 20 pts/m² and from 0.77 to 0.80 at 8 pts/m² (the forest split's
smoothing was retuned to b = 0.10 for it). Against the Meta/WRI 1 m global CHM (Tolan et al. 2024) heights agree
in the median (18.1 vs 18.0 m where both exceed 5 m) but only loosely cell by cell (10 m r 0.39).

## Canopy cover (`ecology.cover`, 10 m cells)

Three measures, because the literature uses all three and they differ a lot in leaf-off LiDAR:

- `cover_first`: share of first returns above 2 m, the vertical canopy cover estimator of Korhonen et al. 2011.
- `cover_all`: share of all returns above 2 m.
- `cover_chm`: share of CHM cells above 2 m.

Leominster: 0.63, 0.48 and 0.93. Leaf-off pulses pass through bare hardwood crowns, so return-based cover is
well below leaf-on cover (Wasser et al. 2013 found the same); the CHM measure is the one to compare with
photo or summer canopy maps (Meta CHM cover above 2 m: 0.97 vs our 0.97 at 1 m).

## Tree count (`segment.py --method forest`, `ecology.per_cell`)

Marker watershed on the inverted pit-free CHM (Kaartinen et al. 2012 compare this family of methods). Leominster:
352 canopy trees per ha above 3 m (31,108 in the box). That counts crowns that reach the canopy; FIA counts all
stems over 2.5 cm (about 1,300 per ha in Massachusetts, USDA FS 2020), so LiDAR counts are expected to be far
lower. Hidden understory stems are not found (Hamraz et al. 2017 is the line of work that tries).

## Understory (`ecology.nrd`, 10 m cells)

Normalized relative point density (Campbell et al. 2018): returns in a height band divided by returns at or below
it, for 0.15 to 1.85 m (`nrd_under`), 1.85 to 5 m (`nrd_mid`), 5 to 10 m (`nrd_sub`). Blank where under 10 returns
reach the band. Check against the leaf-off 15 cm photo in hardwood cells (less than 10% evergreen crowns above):
`nrd_under` ranks with photo greenness at Spearman 0.29, the other bands not at all. Leaf-off greenness under bare
hardwoods is mostly evergreen shrubs and saplings (mountain laurel, hemlock), so this checks evergreen understory
only.

## Biomass (`ecology.tree_biomass`, `agb_mg_ha` band)

Per tree, from LiDAR height and crown diameter:

- Jucker et al. 2017, global height × crown-diameter models (Eq. 7, angiosperm or gymnosperm by leaf habit).
- Chojnacky et al. 2014 by form group, with diameter from Jucker Eq. 6.

Leominster: 131 Mg/ha (Jucker) and 99 Mg/ha (Chojnacky). Massachusetts forest-carbon figures (live tree carbon
about 44 t C/acre, MassWildlife / USDA) work out to roughly 160 to 200 Mg/ha above ground, so both are low; missed
understory stems and merged crowns both push the sum down. Treat per-hectare biomass as an index good to within
about a third, not an inventory.

## Crown health from 4-band photos (`vintages.crown_condition`, `evergreen_winter`)

NAIP (2012 to 2025, summer flights 0.3 to 1 m) is registered to the LiDAR CHM per year by correlating the
near-infrared with the CHM (shifts up to 7 m). Each crown's mean NDVI is turned into a robust z-score within its leaf
habit and year rather than tested against fixed NDVI thresholds (Monahan et al. 2022 show crown colour in
4-band aerial photos tracks crown health; Pasquarella et al. 2018 map defoliation as departure from a normal year), because sun angle, season and sensor differ every year.

- `lost or dead since 2021`: at least 8 m tall in 2021 and z below -3 in every later year (28 crowns at Leominster;
  the ones checked by eye are grey in the 2023 and 2025 photos).
- `persistently weak`: z below -2 in two or more years (1,014). Most of the ones checked by eye are shaded or
  half-hidden crowns, not sick ones; treat as a list to look at.
- `winter_pale`: evergreen crowns pale in the leaf-off 15 cm photo (162).

NAIP is too coarse and too variable for species-specific decline (oak defoliation in 2016 did not show at this site).

## Change across photo years (`vintages.run_vintages`)

A random forest is trained per site on the photo year closest to the LiDAR (balanced classes, spatial block
cross-validation, balanced accuracy 0.74 in closed forest), then run on every year. A 10 m cell counts as lost only
when its canopy share drops by at least half, stays down in every later year, and (for losses after 2021) the LiDAR
had canopy there. Loss biomass is the 2021 LiDAR biomass of those cells; for losses before 2021 the median intact
biomass is used. Dips that do not last are reported as the noise floor.

Results, 2012 to 2025: Leominster 0.4 ha of lasting loss (34 Mg of biomass); a second 100 ha site 5 km east with a
residential edge 2.0 ha (172 Mg), against roughly 3 to 4 Mg/ha/yr of growth from statewide figures. A raw NDVI
difference between NAIP 2016 and 2023 showed about 20 ha of "loss" at that site that the per-year model correctly
rejects (the 2023 photo is just paler there). At the residential site some "lost or dead" crowns sit next to roofs
and pools, where registration errors mimic loss; mask those before trusting the flag there.

What photos alone cannot measure: growth in standing forest (height and biomass change without canopy loss), thinning
under a closed canopy, and anything the LiDAR did not see. Repeat LiDAR does this (Hudak et al. 2012); Massachusetts has
only one dense flight so far.

## Voxels: plant area in 3D (`voxels.py`, `treespass voxels`)

**What it is.** The 1 km box is cut into 2 m x 2 m x 1 m voxels from 0.5 m above ground to 50 m. Each return counts
1 / (number of returns of its pulse), so every pulse adds up to one. For each voxel the share of pulses that reach
its top and stop inside it gives plant area density (PAD, m² of leaf and wood per m³) by the gap-probability form of
the MacArthur-Horn (1969) / Beer-Lambert model, PAD = ln(N in / N out) / (G dz) with G = 0.5 (random leaf angles).
This is the method used for leaf area density profiles from airborne LiDAR in leafR and lidR (Almeida et al. 2019;
Kamoske et al. 2019). From the voxels, per 10 m cell: plant area index (PAI, all of PAD summed), plant area of the shrub
layer (0.5–2.5 m) and of the understory (0.5–5.5 m), gap probability at 2.5, 5.5, 10.5 and 20.5 m (the share of
straight-down light, and of pulses, that get that far), foliage height diversity (Shannon index of PAD over 1 m
layers, MacArthur & MacArthur 1961), the height of the densest layer, and canopy volume classes (Lefsky et al. 1999):
filled voxels in the top 65% of each column's filled voxels (euphotic), filled voxels below them (oligophotic), empty
voxels under the column top (closed gap) and empty space above it up to the cell's tallest column (open gap).

**Occlusion.** A voxel that fewer than 5 pulses reach is marked unsampled, not empty: nothing can be said about it
(Béland et al. 2019). Pulses are treated as vertical, because the MassGIS 2021 copy read through EPT has no scan angle,
GPS time or flight line; true ray tracing (AMAPVox and similar tools) needs those. At the usual ±20° scan a vertical
path through a layer is at most 6% shorter than the real one, so PAD is a few percent high at the swath edges.

**Voxel size.** At Leominster the flight has 12.5 pulses per m² (14 first returns per m²). The grain test
(`voxels.json`):

| Column width | Pulses per column (median) | Voxels below 10 m that too few pulses reach | Mean PAI |
| --- | --- | --- | --- |
| 1 m | 12.5 | 18.5% | 1.14 |
| 2 m | 50 | 5.1% | 1.32 |
| 5 m | 313 | 2.0% | 1.31 |
| 10 m | 1,246 | 1.7% | 1.27 |

1 m columns lose almost a fifth of the lower canopy to too few pulses, which also drags PAI down; 2 m keeps 95% of it
and is the finest grain that agrees with 5 and 10 m pooling. Almeida et al. (2019) found stable profiles at grains under
10 m with more than 15 pulses per m², so the 10 m cell metrics here sit inside their range and the 2 m voxels are a
picture to look at more than a measurement to trust voxel by voxel. 1 m layers match the heights the profile methods use.

**What leaf-off LiDAR can and cannot support.** The flight was in March–April 2021, before leaf-out. In deciduous crowns
PAD is mostly bark and twigs (wood area); in evergreen crowns it is needles plus wood. So at Leominster evergreen
crowns cover 48% of the crown area but hold 67% of the plant area, and the vertical profile under deciduous crowns
peaks lower (around 15 m) than under evergreens (around 21 m). This is the right data for: where evergreen foliage and
shrubs are (mountain laurel, hemlock regeneration), the woody skeleton of the canopy, where light reaches the forest
floor in early spring, and layering. It cannot give summer leaf area index, summer shade, or habitat measures that
depend on leaves, which need a leaf-on flight; PAI here (1.27 mean) is not comparable with summer leaf area index. G, clumping and the unknown scan angle each move PAD by a constant factor that a field PAI
measurement could correct (Almeida et al. 2019).

**Checks.**
- Plant area index ranks with first-return canopy cover across 10 m cells (Spearman 0.92) and with biomass (0.63), as
  it should, since all three track how much stops the pulses.
- Understory: voxel understory plant area ranks with the point-density understory index (NRD, 0.69 for 0.5–5.5 m).
  Against green ground in the April 2021 leaf-off photo, in cells with almost no evergreen canopy, the shrub layer
  (0.5–2.5 m) ranks at 0.23, a little below NRD (0.29), and 0.5–5.5 m only at 0.13: the photo sees low evergreen
  shrubs, and taller saplings and stems add plant area it cannot see. So the voxels add units (m²/m²) and placement in
  3D, not better shrub detection. Leaf-off data is the right season for this (Hill & Broughton 2009).
- The second test site (100 ha, residential edge) gives PAI 0.93, shrub-layer plant area 0.06 and the same grain
  pattern (1 m columns leave 12.5% of the lower canopy unsampled, 2 m 3.2%).

**Results at Leominster (1 km box).** Gap probability: 0.60 of pulses reach 2.5 m, 0.69 reach 10.5 m and 0.89 reach
20.5 m. Foliage height diversity median 2.79. Canopy volume per m² of ground: 7.1 m³ euphotic, 3.1 oligophotic, 8.9 closed
gap, 3.5 open gap. Unsampled voxels under the canopy top: 0.1% at 10 m cells.

## References

- Campbell, M. J. et al. 2018. Quantifying understory vegetation density using small-footprint airborne lidar. Remote Sensing of Environment 215: 330–342. doi:10.1016/j.rse.2018.06.023
- Chojnacky, D. C., Heath, L. S., Jenkins, J. C. 2014. Updated generalized biomass equations for North American tree species. Forestry 87: 129–151. doi:10.1093/forestry/cpt053
- Almeida, D. R. A. et al. 2019. Optimizing the remote detection of tropical rainforest structure with airborne lidar: leaf area profile sensitivity to pulse density and spatial sampling. Remote Sensing 11: 92. doi:10.3390/rs11010092
- Armston, J. et al. 2013. Direct retrieval of canopy gap probability from airborne waveform lidar. Remote Sensing of Environment 134: 24–38.
- Béland, M. et al. 2019. On promoting the use of lidar systems in forest ecosystem research. Forest Ecology and Management 450: 117484. doi:10.1016/j.foreco.2019.117484
- Hamraz, H., Contreras, M. A., Zhang, J. 2017. Vertical stratification of forest canopy for segmentation of understory trees within small-footprint airborne LiDAR point clouds. Scientific Reports. doi:10.1038/s41598-017-07200-0
- Hill, R. A., Broughton, R. K. 2009. Mapping the understorey of deciduous woodland from leaf-on and leaf-off airborne LiDAR data: a case study in lowland Britain. ISPRS Journal of Photogrammetry and Remote Sensing 64: 223–233. doi:10.1016/j.isprsjprs.2008.12.004
- Hudak, A. T. et al. 2012. Quantifying aboveground forest carbon pools and fluxes from repeat LiDAR surveys. Remote Sensing of Environment 123: 25–40.
- Jucker, T. et al. 2017. Allometric equations for integrating remote sensing imagery into forest monitoring programmes. Global Change Biology 23: 177–190. doi:10.1111/gcb.13388
- Kamoske, A. G. et al. 2019. Leaf area density from airborne LiDAR: comparing sensors and resolutions in a temperate broadleaf forest ecosystem. Forest Ecology and Management 433: 364–375. doi:10.1016/j.foreco.2018.11.017
- Kaartinen, H. et al. 2012. An international comparison of individual tree detection and extraction using airborne laser scanning. Remote Sensing 4: 950–974. doi:10.3390/rs4040950
- Khosravipour, A. et al. 2014. Generating pit-free canopy height models from airborne lidar. PE&RS 80: 863–872. doi:10.14358/PERS.80.9.863
- Korhonen, L. et al. 2011. Airborne discrete-return LIDAR data in the estimation of vertical canopy cover, angular canopy closure and leaf area index. Remote Sensing of Environment 115: 1065–1080. doi:10.1016/j.rse.2010.12.011
- Lefsky, M. A. et al. 1999. Lidar remote sensing of the canopy structure and biophysical properties of Douglas-fir western hemlock forests. Remote Sensing of Environment 70: 339–361.
- MacArthur, R. H., Horn, H. S. 1969. Foliage profile by vertical measurements. Ecology 50: 802–804.
- MacArthur, R. H., MacArthur, J. W. 1961. On bird species diversity. Ecology 42: 594–598.
- Means, J. E. et al. 2000. Predicting forest stand characteristics with airborne scanning lidar. PE&RS 66: 1367–1371.
- Monahan, W. B. et al. 2022. A spectral three-dimensional color space model of tree crown health. PLoS ONE 17: e0272360. doi:10.1371/journal.pone.0272360
- Pasquarella, V. J., Elkinton, J. S., Bradley, B. A. 2018. Extensive gypsy moth defoliation in Southern New England characterized using Landsat satellite observations. Biological Invasions. doi:10.1007/s10530-018-1778-0
- Tolan, J. et al. 2024. Very high resolution canopy height maps from RGB imagery using self-supervised vision transformer and convolutional decoder trained on aerial lidar. Remote Sensing of Environment 300: 113888.
- USDA Forest Service 2020. Forests of Massachusetts, 2019. Resource Update FS-239.
- Wasser, L. et al. 2013. Influence of vegetation structure on lidar-derived canopy height and fractional cover in forested riparian buffers during leaf-off and leaf-on conditions. PLoS ONE 8: e54776. doi:10.1371/journal.pone.0054776
