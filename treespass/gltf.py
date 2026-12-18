"""Small glTF 2.0 / GLB writer: lit or unlit meshes with normals and vertex colours, plus
EXT_mesh_gpu_instancing, EXT_instance_features and EXT_structural_metadata for per-tree attributes.
No dependencies beyond numpy."""

import json
import struct

import numpy as np

FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125


def srgb_to_linear(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def normals(pos, idx):
    """Area-weighted vertex normals of an indexed triangle mesh."""
    t = idx.reshape(-1, 3)
    fn = np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]])
    n = np.zeros_like(pos)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 0, n / np.maximum(ln, 1e-12), [0, 1, 0]).astype(np.float32)


class GLB:
    def __init__(self, generator="Treespass"):
        self.bin = bytearray()
        self.doc = dict(asset=dict(version="2.0", generator=generator), scene=0, scenes=[dict(nodes=[])],
                        nodes=[], meshes=[], accessors=[], bufferViews=[], materials=[])
        self.used = set()

    def _view(self, data, target=None):
        while len(self.bin) % 8:
            self.bin += b"\0"
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if target:
            v["target"] = target
        self.bin += data
        self.doc["bufferViews"].append(v)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, arr, comp, typ, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        a = dict(bufferView=self._view(arr.tobytes(), target), componentType=comp, count=len(arr), type=typ)
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"] = np.atleast_1d(arr.min(0)).astype(float).tolist()
            a["max"] = np.atleast_1d(arr.max(0)).astype(float).tolist()
        self.doc["accessors"].append(a)
        return len(self.doc["accessors"]) - 1

    def material(self, name, double=False, rough=0.9, unlit=False, color=(1, 1, 1, 1)):
        m = dict(name=name, doubleSided=double, pbrMetallicRoughness=dict(
            baseColorFactor=list(srgb_to_linear(color[:3])) + [float(color[3])], metallicFactor=0.0,
            roughnessFactor=rough))
        if unlit:
            m["extensions"] = {"KHR_materials_unlit": {}}
            self.used.add("KHR_materials_unlit")
        self.doc["materials"].append(m)
        return len(self.doc["materials"]) - 1

    def mesh(self, prims, name=None):
        P = []
        for p in prims:
            pos = np.asarray(p["pos"], np.float32)
            at = dict(POSITION=self.accessor(pos, FLOAT, "VEC3", 34962, minmax=True))
            if p.get("nrm") is not None:
                at["NORMAL"] = self.accessor(np.asarray(p["nrm"], np.float32), FLOAT, "VEC3", 34962)
            if p.get("col") is not None:
                c = (srgb_to_linear(np.asarray(p["col"])[:, :3]) * 255 + 0.5).astype(np.uint8)
                c = np.c_[c, np.full(len(c), 255, np.uint8)]
                at["COLOR_0"] = self.accessor(c, UBYTE, "VEC4", 34962, normalized=True)
            q = dict(attributes=at, material=p["mat"], mode=4)
            if p.get("fid") is not None:
                at["_FEATURE_ID_0"] = self.accessor(np.asarray(p["fid"], np.float32), FLOAT, "SCALAR", 34962)
                f = dict(featureCount=int(len(np.unique(p["fid"]))), attribute=0)
                if p.get("table") is not None:
                    f["propertyTable"] = p["table"]
                q["extensions"] = {"EXT_mesh_features": {"featureIds": [f]}}
                self.used.add("EXT_mesh_features")
            if p.get("idx") is not None:
                q["indices"] = self.accessor(np.asarray(p["idx"], np.uint32), UINT, "SCALAR", 34963)
            P.append(q)
        self.doc["meshes"].append(dict(primitives=P, **({"name": name} if name else {})))
        return len(self.doc["meshes"]) - 1

    def node(self, mesh=None, name=None, matrix=None, extras=None, children=None, root=True, **ext):
        n = {}
        if mesh is not None:
            n["mesh"] = mesh
        if name:
            n["name"] = name
        if matrix is not None:
            n["matrix"] = [float(v) for v in matrix]
        if extras:
            n["extras"] = extras
        if children:
            n["children"] = children
        if ext:
            n["extensions"] = ext
        self.doc["nodes"].append(n)
        i = len(self.doc["nodes"]) - 1
        if root:
            self.doc["scenes"][0]["nodes"].append(i)
        return i

    def instances(self, mesh, T, R, S, feature_ids=None, name=None, property_table=None):
        """One node drawing `mesh` at every row of T (translation), R (xyzw quaternion), S (scale)."""
        attrs = dict(TRANSLATION=self.accessor(np.asarray(T, np.float32), FLOAT, "VEC3"),
                     ROTATION=self.accessor(np.asarray(R, np.float32), FLOAT, "VEC4"),
                     SCALE=self.accessor(np.asarray(S, np.float32), FLOAT, "VEC3"))
        ext = {"EXT_mesh_gpu_instancing": {"attributes": attrs}}
        self.used.add("EXT_mesh_gpu_instancing")
        if feature_ids is not None:
            attrs["_FEATURE_ID_0"] = self.accessor(np.asarray(feature_ids, np.float32), FLOAT, "SCALAR")
            f = dict(featureCount=int(len(np.unique(feature_ids))), attribute=0)
            if property_table is not None:
                f["propertyTable"] = property_table
            ext["EXT_instance_features"] = {"featureIds": [f]}
            self.used.add("EXT_instance_features")
        return self.node(mesh, name=name, **ext)

    def property_table(self, name, columns):
        """columns: dict name -> list (strings, floats or ints). Builds EXT_structural_metadata schema + table."""
        n = len(next(iter(columns.values())))
        props, cls = {}, {}
        for k, vals in columns.items():
            vals = list(vals)
            if all(isinstance(v, str) for v in vals):
                b = [v.encode() for v in vals]
                off = np.cumsum([0] + [len(x) for x in b]).astype(np.uint32)
                props[k] = dict(values=self._view(b"".join(b) or b"\0"), stringOffsets=self._view(off.tobytes()))
                cls[k] = dict(type="STRING")
            else:
                a = np.asarray(vals, np.float32)
                props[k] = dict(values=self._view(a.tobytes()))
                cls[k] = dict(type="SCALAR", componentType="FLOAT32")
        md = self.doc.setdefault("extensions", {}).setdefault("EXT_structural_metadata", {
            "schema": {"id": "treespass", "classes": {}}, "propertyTables": []})
        md["schema"]["classes"][name] = dict(properties=cls)
        md["propertyTables"].append(dict(name=name, **{"class": name}, count=n, properties=props))
        self.used.add("EXT_structural_metadata")
        return len(md["propertyTables"]) - 1

    def write(self, path):
        d = dict(self.doc)
        if not d["materials"]:
            d.pop("materials")
        if self.used:
            d["extensionsUsed"] = sorted(self.used)
        d["buffers"] = [dict(byteLength=len(self.bin))]
        js = json.dumps(d, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        bn = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bn)))
            f.write(struct.pack("<II", len(js), 0x4E4F534A))
            f.write(js)
            f.write(struct.pack("<II", len(bn), 0x004E4942))
            f.write(bn)


def read_glb(path):
    """Return (json, binary chunk) of a GLB, for checks and for copying meshes between files."""
    b = open(path, "rb").read()
    jl = struct.unpack("<I", b[12:16])[0]
    js = json.loads(b[20 : 20 + jl])
    bl = struct.unpack("<I", b[20 + jl : 24 + jl])[0]
    return js, b[28 + jl : 28 + jl + bl]
