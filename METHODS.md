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

## References

- Campbell, M. J. et al. 2018. Quantifying understory vegetation density using small-footprint airborne lidar. Remote Sensing of Environment 215: 330–342. doi:10.1016/j.rse.2018.06.023
- Chojnacky, D. C., Heath, L. S., Jenkins, J. C. 2014. Updated generalized biomass equations for North American tree species. Forestry 87: 129–151. doi:10.1093/forestry/cpt053
- Hamraz, H., Contreras, M. A., Zhang, J. 2017. Vertical stratification of forest canopy for segmentation of understory trees within small-footprint airborne LiDAR point clouds. Scientific Reports. doi:10.1038/s41598-017-07200-0
- Hudak, A. T. et al. 2012. Quantifying aboveground forest carbon pools and fluxes from repeat LiDAR surveys. Remote Sensing of Environment 123: 25–40.
- Jucker, T. et al. 2017. Allometric equations for integrating remote sensing imagery into forest monitoring programmes. Global Change Biology 23: 177–190. doi:10.1111/gcb.13388
- Kaartinen, H. et al. 2012. An international comparison of individual tree detection and extraction using airborne laser scanning. Remote Sensing 4: 950–974. doi:10.3390/rs4040950
- Khosravipour, A. et al. 2014. Generating pit-free canopy height models from airborne lidar. PE&RS 80: 863–872. doi:10.14358/PERS.80.9.863
- Korhonen, L. et al. 2011. Airborne discrete-return LIDAR data in the estimation of vertical canopy cover, angular canopy closure and leaf area index. Remote Sensing of Environment 115: 1065–1080. doi:10.1016/j.rse.2010.12.011
- Means, J. E. et al. 2000. Predicting forest stand characteristics with airborne scanning lidar. PE&RS 66: 1367–1371.
- Monahan, W. B. et al. 2022. A spectral three-dimensional color space model of tree crown health. PLoS ONE 17: e0272360. doi:10.1371/journal.pone.0272360
- Pasquarella, V. J., Elkinton, J. S., Bradley, B. A. 2018. Extensive gypsy moth defoliation in Southern New England characterized using Landsat satellite observations. Biological Invasions. doi:10.1007/s10530-018-1778-0
- Tolan, J. et al. 2024. Very high resolution canopy height maps from RGB imagery using self-supervised vision transformer and convolutional decoder trained on aerial lidar. Remote Sensing of Environment 300: 113888.
- USDA Forest Service 2020. Forests of Massachusetts, 2019. Resource Update FS-239.
- Wasser, L. et al. 2013. Influence of vegetation structure on lidar-derived canopy height and fractional cover in forested riparian buffers during leaf-off and leaf-on conditions. PLoS ONE 8: e54776. doi:10.1371/journal.pone.0054776
