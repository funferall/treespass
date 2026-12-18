"""python -m treespass <command> ...   (fetch, run, naip, train, types, assets, export, viewer, verify)"""

import argparse
import json
import sys


def _box(s):
    v = [float(x) for x in s.replace(",", " ").split()]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("box is xmin,ymin,xmax,ymax")
    return v


def _inv(a):
    if not a.inventory:
        return None
    return dict(path=a.inventory, fields=dict(genus_field=a.genus_field, id_field=a.id_field, dbh_field=a.dbh_field))


def main(argv=None):
    p = argparse.ArgumentParser(prog="treespass", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="cut LiDAR from the USGS 3DEP EPT (MA 2021) to a LAZ")
    f.add_argument("--box", type=_box, required=True, help="xmin,ymin,xmax,ymax in --crs")
    f.add_argument("--halo", type=float, default=30.0)
    f.add_argument("--crs", type=int, default=6348)
    f.add_argument("--ept", default=None, help="EPT root URL (default: MA_CentralEastern_1_2021)")
    f.add_argument("--out", required=True)

    def inv_args(q):
        q.add_argument("--inventory", help="tree inventory (any OGR point layer) for seeds, types and checks")
        q.add_argument("--genus-field", default="genus")
        q.add_argument("--id-field", default=None)
        q.add_argument("--dbh-field", default=None)

    r = sub.add_parser("run", help="find, measure and type the trees of one area")
    r.add_argument("--laz", nargs="+", required=True)
    r.add_argument("--core", type=_box, required=True, help="area to keep, xmin,ymin,xmax,ymax")
    r.add_argument("--halo", type=float, default=30.0)
    r.add_argument("--low", choices=["none", "under", "all"], default="under",
                   help="low vegetation (class 3): none, only under medium/high returns (default), or all")
    r.add_argument("--model", help="species-type model (.joblib) from `train`")
    r.add_argument("--method", choices=["urban", "forest"], default="urban",
                   help="crown split settings: urban street trees, or closed forest canopy")
    r.add_argument("--surface", choices=["max", "pitfree"], default=None,
                   help="canopy surface for the crown split (default: max for urban, pitfree for forest)")
    r.add_argument("--crs", type=int, default=6348)
    r.add_argument("--out", required=True)
    inv_args(r)

    t = sub.add_parser("train", help="train the species-type model from blind runs and an inventory")
    t.add_argument("--runs", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--threshold", type=float, default=0.35)
    inv_args(t)

    n = sub.add_parser("naip", help="add leaf-on NAIP colour features to a run (Planetary Computer)")
    n.add_argument("--run", required=True)
    n.add_argument("--year", type=int, default=None, help="NAIP year (default: the one closest to --near)")
    n.add_argument("--near", type=int, default=2021, help="LiDAR flight year")

    y = sub.add_parser("types", help="(re)assign species types in a run with a trained model")
    y.add_argument("--run", required=True)
    y.add_argument("--model", required=True)

    fo = sub.add_parser("forest", help="evergreen or deciduous per tree, then a forest tree model per tree")
    fo.add_argument("--run", required=True)
    fo.add_argument("--ortho", default=None, help="leaf-off 4-band photos (glob), e.g. MassGIS 2021 15 cm JP2s")
    fo.add_argument("--leaf-model", default=None, help="trained evergreen model, used where the mixture cannot be")

    lf = sub.add_parser("train-leaf", help="train the evergreen-or-deciduous model from blind runs and an inventory")
    lf.add_argument("--runs", nargs="+", required=True)
    lf.add_argument("--out", required=True)
    inv_args(lf)

    st = sub.add_parser("structure", help="DTM, DSM, nDSM, pit-free CHM, canopy cover, understory, stems and biomass")
    st.add_argument("--run", required=True)
    st.add_argument("--laz", required=True, nargs="+")
    st.add_argument("--dem", default=None, help="bare-earth DEM GeoTIFF(s) (glob) to check the ground model against")
    st.add_argument("--cell", type=float, default=10.0)

    vx = sub.add_parser("voxels", help="3D plant area density, gap probability, canopy volume and layering (needs structure)")
    vx.add_argument("--run", required=True)
    vx.add_argument("--laz", required=True, nargs="+")
    vx.add_argument("--res", type=float, default=2.0, help="voxel width in metres (height is 1 m)")
    vx.add_argument("--cell", type=float, default=10.0)

    vi = sub.add_parser("vintages", help="canopy, crown condition and biomass change across NAIP years")
    vi.add_argument("--run", required=True)
    vi.add_argument("--chm", default=None, help="CHM GeoTIFF (default <run>/structure/chm.tif)")
    vi.add_argument("--years", type=int, nargs="*", default=None, help="NAIP years (default: every summer year)")
    vi.add_argument("--anchor", type=int, default=None, help="year the canopy classifier learns from")
    vi.add_argument("--cell", type=float, default=10.0)

    a = sub.add_parser("assets", help="write the static tree assets (GLB per type and season)")
    a.add_argument("--out", required=True)

    def frame_args(q):
        g = q.add_mutually_exclusive_group(required=True)
        g.add_argument("--geoid-grid", help="NOAA GEOID18 grid us_noaa_g2018u0.tif")
        g.add_argument("--geoid", type=float, help="constant geoid separation in m (Cambridge about -28.4)")
        q.add_argument("--crs", default=None, help="compound CRS, default EPSG:<run crs>+5703")

    e = sub.add_parser("export", help="3D Tiles 1.1: instanced trees per season and measured crown shells")
    e.add_argument("--run", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--cell", type=float, default=500.0)
    e.add_argument("--seasons", default="summer,autumn,winter,spring")
    e.add_argument("--no-shells", action="store_true")
    frame_args(e)

    v = sub.add_parser("viewer", help="three.js viewer folder for one run")
    v.add_argument("--run", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--extra", nargs="*", default=[], help="GLBs in the same ENU frame (eavesdrip buildings, ground)")
    v.add_argument("--title", default=None)
    v.add_argument("--ground", default=None, help="LAZ to build a bare-earth ground mesh from (class 2)")
    frame_args(v)

    c = sub.add_parser("verify", help="compare a blind run with an inventory")
    c.add_argument("--run", required=True)
    c.add_argument("--radius", type=float, default=3.0)
    inv_args(c)

    a_ = p.parse_args(argv)
    if a_.cmd == "fetch":
        from .lidar import EPT_MA_2021, class_counts, fetch_ept, write_laz

        b = a_.box
        box = (b[0] - a_.halo, b[1] - a_.halo, b[2] + a_.halo, b[3] + a_.halo)
        P = fetch_ept(box, crs=a_.crs, url=a_.ept or EPT_MA_2021)
        write_laz(P, a_.out, a_.crs)
        print(json.dumps(dict(points=len(P["x"]), classes=class_counts(P))))
    elif a_.cmd == "run":
        from .run import run
        from .species import TypeModel

        model = TypeModel.load(a_.model) if a_.model else None
        meta, _ = run(a_.laz, a_.out, a_.core, halo=a_.halo, low=a_.low, inventory=_inv(a_), model=model, crs=a_.crs,
                      method=a_.method, surface=a_.surface)
        print(json.dumps(meta))
    elif a_.cmd == "train":
        from .train import train

        if not a_.inventory:
            sys.exit("train needs --inventory")
        r = train(a_.runs, a_.inventory, a_.out, threshold=a_.threshold,
                  fields=dict(genus_field=a_.genus_field))
        print(json.dumps({k: v for k, v in r["cv_leave_one_area_out"].items() if k != "per_type"}))
    elif a_.cmd == "naip":
        from .naip import add_to_run

        print(json.dumps(add_to_run(a_.run, year=a_.year, near=a_.near)))
    elif a_.cmd == "types":
        from .run import retype

        print(json.dumps(retype(a_.run, a_.model)))
    elif a_.cmd == "forest":
        from .run import forest

        print(json.dumps(forest(a_.run, a_.ortho, a_.leaf_model)))
    elif a_.cmd == "structure":
        from .ecology import structure

        structure(a_.run, a_.laz, dem=a_.dem, cell=a_.cell)
    elif a_.cmd == "voxels":
        from .voxels import voxels

        voxels(a_.run, a_.laz, res=a_.res, cell=a_.cell)
    elif a_.cmd == "vintages":
        import os

        from .vintages import run_vintages

        run_vintages(a_.run, a_.chm or os.path.join(a_.run, "structure", "chm.tif"), years=a_.years,
                     anchor=a_.anchor, cell=a_.cell)
    elif a_.cmd == "train-leaf":
        from .train import train_leaf

        if not a_.inventory:
            sys.exit("train-leaf needs --inventory")
        r = train_leaf(a_.runs, a_.inventory, a_.out, fields=dict(genus_field=a_.genus_field))
        print(json.dumps(r["cv_leave_one_area_out"]))
    elif a_.cmd == "assets":
        from .assets import build_all

        print(json.dumps(build_all(a_.out)))
    elif a_.cmd == "export":
        from .export import export

        print(json.dumps(export(a_.run, a_.out, crs=a_.crs, grid=a_.geoid_grid, geoid=a_.geoid, cell=a_.cell,
                                seasons=a_.seasons.split(","), shells=not a_.no_shells), indent=1))
    elif a_.cmd == "viewer":
        from .viewer import build

        print(build(a_.run, a_.out, grid=a_.geoid_grid, geoid=a_.geoid, crs=a_.crs, extras=a_.extra, title=a_.title,
                    ground=a_.ground))
    elif a_.cmd == "verify":
        from .verify import verify

        if not a_.inventory:
            sys.exit("verify needs --inventory")
        print(json.dumps(verify(a_.run, a_.inventory, fields=dict(genus_field=a_.genus_field, id_field=a_.id_field,
                                                                 dbh_field=a_.dbh_field), radius=a_.radius), indent=1))


if __name__ == "__main__":
    main()
