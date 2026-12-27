#!/usr/bin/env python3
"""OBJ/ZIP to Garmin vehicle SRF. Python CPU renderer, no Blender needed."""
import argparse
import io
import math
import os
import posixpath
import queue
import shlex
import struct
import tempfile
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from PIL import Image, ImageFilter

__version__ = '0.2.0'
MAGIC = b'GARMIN BITMAP 01'
SIZES = (80, 70)
RESAMPLE = Image.Resampling.LANCZOS


def u32(*v):
    return struct.pack('<' + 'I' * len(v), *v)


def encode_srf(sheets):
    """Encode the two sprite strips using the observed SRF 2.20 layout. The file contains separate inverted alpha and RGB565 planes, aligned to 512 bytes."""
    # Preserve the metadata and plane headers observed in the reference format.
    out = bytearray(MAGIC + u32(4, 4, 2, 5, 3) + b'578' + u32(6, 4) + b'2.20' + u32(7, 12) + b'006-D0578-04')
    if len(sheets) != len(SIZES):
        raise ValueError('Exactly two sprite strips are required')
    for size, sheet in zip(SIZES, sheets):
        a = np.asarray(sheet.convert('RGBA'), dtype=np.uint16)
        h, w = a.shape[:2]
        n = h * w
        if (h, w) != (size, size * 36):
            raise ValueError('Invalid sprite strip size')
        out += u32(0, 16, 0) + struct.pack('<HHBB', h, w, 16, 8)
        out += struct.pack('<IIHI', w * 2, 0x000B0000, 0, n)
        alpha = (128 - (a[:, :, 3] * 128 + 127) // 255).astype('uint8')
        rgb = (a[:, :, 0] * 31 + 127) // 255 << 11 | (a[:, :, 1] * 63 + 127) // 255 << 5 | (a[:, :, 2] * 31 + 127) // 255
        rgb[alpha == 128] = 0
        out += alpha.tobytes() + u32(1, n * 2) + rgb.astype('<u2').tobytes()
    pad = -len(out) % 512
    if not pad:
        pad = 512
    out += b'\xff' * (pad - 1) + b'\x01'
    return bytes(out)


def decode_srf(data):
    """Decode the two supported sprite strips. Metadata fields are length-prefixed; only the 80/70-pixel 36-heading layout is accepted."""
    if not data.startswith(MAGIC):
        raise ValueError('Not a Garmin SRF file')
    p = 28
    for _ in range(3):
        tag, length = struct.unpack_from('<II', data, p)
        p += 8 + length
    sheets = []
    for expected in SIZES:
        h, w, cb, ab, stride, flags, res, n = struct.unpack_from('<HHBBIIHI', data, p + 12)
        if (h, w, cb, ab, stride, n) != (expected, expected * 36, 16, 8, expected * 72, h * w):
            raise ValueError(f'Unsupported SRF image: {w} × {h}, {cb}/{ab} bit')
        p += 32
        a = np.frombuffer(data, dtype=np.uint8, count=n, offset=p).astype(np.int32)
        tag, count = struct.unpack_from('<II', data, p + n)
        if tag != 1 or count != 2 * n or a.max() > 128:
            raise ValueError('Invalid image data')
        c = np.frombuffer(data, dtype='<u2', count=n, offset=p + n + 8).astype(np.int32)
        img = np.stack([(c >> 11) * 255 // 31, (c >> 5 & 63) * 255 // 63, (c & 31) * 255 // 31, ((128 - a) * 255 + 64) // 128], axis=-1).astype('uint8').reshape(h, w, 4)
        sheets.append(Image.fromarray(img))
        p += 3 * n + 8
    return sheets


class Assets:
    """Read an OBJ and its relative materials directly from disk or a ZIP archive without extracting archive members."""

    def __init__(self, path, member=None):
        self.path = Path(path)
        self.z = None
        if self.path.suffix.lower() == '.zip':
            self.z = zipfile.ZipFile(path)
            self.names = {n.replace('\\', '/'): n for n in self.z.namelist() if not n.endswith('/')}
            self.obj_names = sorted((n for n in self.names if n.lower().endswith('.obj') and (not n.startswith('__MACOSX/'))))
            if not self.obj_names:
                self.z.close()
                raise ValueError('No OBJ file in the ZIP archive')
            self.obj = member or self.obj_names[0]
            if self.obj not in self.obj_names:
                self.z.close()
                raise ValueError('Selected OBJ not found in the ZIP archive')
        else:
            self.obj = self.path.name
            self.obj_names = [self.obj]

    def close(self):
        if self.z:
            self.z.close()

    def read(self, name):
        if self.z:
            entry = self.z.getinfo(self.names[name])
            if entry.file_size > 200000000:
                raise ValueError('ZIP entry exceeds the size limit')
            return self.z.read(entry)
        root = self.path.parent.resolve()
        dest = (root / name).resolve()
        if not dest.is_relative_to(root):
            raise ValueError('File is outside the model directory')
        return dest.read_bytes()

    def resolve(self, base, name):
        name = name.strip().strip('"').replace('\\', '/')
        candidate = posixpath.normpath(posixpath.join(posixpath.dirname(base), name))
        if self.z:
            if candidate in self.names:
                return candidate
            matches = [n for n in self.names if n.casefold() == candidate.casefold()]
            if len(matches) == 1:
                return matches[0]
            matches = [n for n in self.names if posixpath.basename(n).casefold() == posixpath.basename(name).casefold()]
            if len(matches) == 1:
                return matches[0]
        return candidate


@dataclass
class Material:
    color: tuple = (0.8, 0.8, 0.8)
    texture: object = None


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    normals: np.ndarray
    matids: np.ndarray
    materials: list
    info: str


def load_model(path, member=None):
    """Parse Wavefront geometry and diffuse materials, triangulate faces, and normalize the model about its bounding-box center."""
    a = Assets(path, member)
    try:
        vs = []
        uv = []
        ns = []
        faces = []
        textures = []
        normals = []
        mids = []
        mats = {'': Material()}
        current = ''
        warnings = []

        def mtl(name):
            try:
                lines = a.read(name).decode('utf-8-sig', errors='replace').splitlines()
            except (OSError, KeyError, ValueError):
                warnings.append('Missing MTL: ' + name)
                return
            mat = None
            for line in lines:
                bits = line.strip().split(None, 1)
                if len(bits) < 2 or bits[0].startswith('#'):
                    continue
                k, val = bits
                if k == 'newmtl':
                    mat = mats.setdefault(val, Material())
                elif mat is not None and k == 'Kd':
                    mat.color = tuple((float(x) for x in val.split()[:3]))
                elif mat is not None and k == 'map_Kd':
                    try:
                        ref = val if not val.startswith('-') else shlex.split(val)[-1]
                        im = Image.open(io.BytesIO(a.read(a.resolve(name, ref))))
                        im.thumbnail((2048, 2048))
                        mat.texture = np.array(im.convert('RGBA'))
                    except Exception:
                        warnings.append('Missing or invalid texture: ' + val)

        def idx(s, length):
            if not s:
                return -1
            q = int(s)
            r = q - 1 if q > 0 else length + q
            if q == 0 or not 0 <= r < length:
                raise ValueError('Invalid OBJ index')
            return r
        for line in a.read(a.obj).decode('utf-8-sig', errors='replace').splitlines():
            line = line.split('#', 1)[0].strip()
            if not line:
                continue
            bits = line.split(None, 1)
            if len(bits) < 2:
                continue
            k, val = bits
            p = val.split()
            if k == 'v':
                vs.append([float(x) for x in p[:3]])
            elif k == 'vt':
                uv.append([float(x) for x in p[:2]])
            elif k == 'vn':
                ns.append([float(x) for x in p[:3]])
            elif k == 'mtllib':
                name = a.resolve(a.obj, val)
                try:
                    a.read(name)
                    mtl(name)
                except (KeyError, OSError, ValueError):
                    for ref in shlex.split(val):
                        mtl(a.resolve(a.obj, ref))
            elif k == 'usemtl':
                current = val
                mats.setdefault(current, Material())
            elif k == 'f':
                corners = []
                for t in p:
                    fields = (t.split('/') + ['', ''])[:3]
                    if not fields[0]:
                        raise ValueError('Face corner is missing a vertex index')
                    corners.append([idx(fields[0], len(vs)), idx(fields[1], len(uv)), idx(fields[2], len(ns))])
                for i in range(1, len(corners) - 1):
                    tri = [corners[0], corners[i], corners[i + 1]]
                    faces.append([x[0] for x in tri])
                    textures.append([x[1] for x in tri])
                    normals.append([x[2] for x in tri])
                    mids.append(current)
        v = np.asarray(vs, dtype=np.float32)
        f = np.asarray(faces, dtype=np.int32)
        if not len(f) or not np.isfinite(v).all():
            raise ValueError('OBJ contains no valid faces')
        v -= (v.min(0) + v.max(0)) / 2
        span = np.ptp(v, axis=0).max()
        if span <= 0:
            raise ValueError('Model has zero extent')
        v /= span
        texidx = np.array(textures)
        uvdata = np.zeros((len(f), 3, 2), np.float32)
        if uv:
            good = texidx >= 0
            uvdata[good] = np.asarray(uv)[texidx[good]]
        normidx = np.array(normals)
        face_normal = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        normdata = np.repeat(face_normal[:, None, :], 3, axis=1)
        if ns:
            good = normidx >= 0
            normdata[good] = np.array(ns)[normidx[good]]
        normdata /= np.maximum(np.linalg.norm(normdata, axis=2, keepdims=True), 1e-10)
        keys = list(mats)
        material_index = {key: i for i, key in enumerate(keys)}
        msg = f'{a.obj} · {len(v):,} vertices · {len(f):,} triangles · {sum((m.texture is not None for m in mats.values()))} textures'
        if warnings:
            msg += '\n' + '; '.join(dict.fromkeys(warnings))
        return Mesh(v, f, uvdata, normdata, np.array([material_index[x] for x in mids]), list(mats.values()), msg)
    finally:
        a.close()


@dataclass(frozen=True)
class Settings:
    axis: str = 'Y'
    yaw: float = 0
    elevation: float = 35
    overhead: float = 90
    fill: float = 82
    outline: bool = True
    aa: int = 2


def transform(mesh, axis):
    """Convert the selected up axis into the renderer’s right-handed Y-up coordinate system."""
    if axis == 'Z':
        return (mesh.vertices[:, [0, 2, 1]] * [1, 1, -1], mesh.normals[:, :, [0, 2, 1]] * [1, 1, -1])
    if axis == 'X':
        return (mesh.vertices[:, [1, 0, 2]] * [-1, 1, 1], mesh.normals[:, :, [1, 0, 2]] * [-1, 1, 1])
    return (mesh.vertices, mesh.normals)


def camera(angle, elev):
    """Construct a world-to-camera basis for a heading and elevation."""
    t, e = np.radians([angle, elev])
    right = np.array([-np.cos(t), 0, np.sin(t)])
    forward = np.array([-np.sin(t) * np.cos(e), np.sin(e), -np.cos(t) * np.cos(e)])
    up = np.cross(forward, right)
    return np.stack((right, up, forward), axis=1)


def fit(v, elev, fill, size, aa):
    """Compute a conservative, heading-independent orthographic scale."""
    radius = np.linalg.norm(v[:, [0, 2]], axis=1)
    e = math.radians(elev)
    vertical = np.abs(v[:, 1]) * abs(math.cos(e)) + radius * abs(math.sin(e))
    extent = max(radius.max(), vertical.max(), 1e-06)
    return size * aa * fill / 100 / (2 * extent)


def render(mesh, s, angle=0, top=False):
    """Rasterize one textured, lit sprite with a vectorized depth buffer and optional supersampling."""
    size = 70 if top else 80
    aa = s.aa
    dim = size * aa
    elev = s.overhead if top else s.elevation
    v, norm = transform(mesh, s.axis)
    cam = camera(angle + s.yaw, elev)
    p = v @ cam
    scale = fit(v, elev, s.fill, size, aa)
    p[:, :2] *= scale
    p[:, 0] += dim / 2
    p[:, 1] = dim / 2 - p[:, 1]
    tri = p[mesh.faces]
    low = np.maximum(np.ceil(tri[:, :, :2].min(1) - 0.5).astype(int), 0)
    high = np.minimum(np.floor(tri[:, :, :2].max(1) - 0.5).astype(int), dim - 1)
    span = np.maximum(high - low + 1, 0)
    counts = span[:, 0] * span[:, 1]
    zbuf = np.full(dim * dim, -np.inf)
    winner = np.full(dim * dim, -1, dtype=int)
    weights = np.zeros((dim * dim, 3))
    ids = np.flatnonzero(counts)
    # Vectorized bounding-box sampling with a bounded number of pixel candidates.
    start = 0
    while start < len(ids):
        batch = ids[start:start + 512]
        cumulative = np.cumsum(counts[batch])
        limit = max(1, int(np.searchsorted(cumulative, 500000, side='right')))
        batch = batch[:limit]
        start += len(batch)
        c = counts[batch]
        tid = np.repeat(batch, c)
        loc = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        x = low[tid, 0] + loc % span[tid, 0]
        y = low[tid, 1] + loc // span[tid, 0]
        t = tri[tid]
        a = t[:, 0, :2]
        u = t[:, 1, :2] - a
        w = t[:, 2, :2] - a
        q = np.stack((x + 0.5, y + 0.5), axis=1) - a
        den = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            b = (q[:, 0] * w[:, 1] - q[:, 1] * w[:, 0]) / den
            c1 = (u[:, 0] * q[:, 1] - u[:, 1] * q[:, 0]) / den
            a1 = 1 - b - c1
        good = (a1 >= -1e-07) & (b >= -1e-07) & (c1 >= -1e-07) & (abs(den) > 1e-10)
        if not good.any():
            continue
        ww = np.stack((a1[good], b[good], c1[good]), 1)
        ti = tid[good]
        pix = y[good] * dim + x[good]
        z = (tri[ti, :, 2] * ww).sum(1)
        # Keep the nearest sample per pixel, then compare with previous batches.
        order = np.lexsort((-z, pix))
        pix = pix[order]
        first = np.r_[True, pix[1:] != pix[:-1]]
        ii = order[first]
        pix = pix[first]
        near = z[ii] > zbuf[pix]
        ii = ii[near]
        pix = pix[near]
        zbuf[pix] = z[ii]
        winner[pix] = ti[ii]
        weights[pix] = ww[ii]
    pix = np.flatnonzero(winner >= 0)
    ti = winner[pix]
    ww = weights[pix]
    rgba = np.zeros((dim * dim, 4), np.uint8)
    if len(pix):
        uv = (mesh.uv[ti] * ww[:, :, None]).sum(1)
        nn = (norm[ti] * ww[:, :, None]).sum(1) @ cam
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-08)
        nn[nn[:, 2] < 0] *= -1
        light = np.array([-0.35, 0.65, 0.68])
        light /= np.linalg.norm(light)
        shade = 0.62 + 0.38 * np.maximum(nn @ light, 0)
        m = mesh.matids[ti]
        for j in np.unique(m):
            ix = np.flatnonzero(m == j)
            mat = mesh.materials[j]
            if mat.texture is not None:
                tex = mat.texture
                th, tw = tex.shape[:2]
                xy = uv[ix] % 1
                tx = np.minimum((xy[:, 0] * tw).astype(int), tw - 1)
                ty = np.minimum(((1 - xy[:, 1]) * th).astype(int), th - 1)
                col = tex[ty, tx].astype(float)
            else:
                col = np.tile([*np.clip(mat.color, 0, 1) * 255, 255], (len(ix), 1))
            col[:, :3] *= shade[ix, None]
            rgba[pix[ix]] = np.clip(col, 0, 255).astype(np.uint8)
    im = Image.fromarray(rgba.reshape(dim, dim, 4))
    if aa > 1:
        im = im.resize((size, size), RESAMPLE)
    if s.outline:
        alpha = im.getchannel('A')
        edge = alpha.filter(ImageFilter.MaxFilter(3))
        bg = Image.new('RGBA', im.size, (255, 255, 255, 0))
        bg.putalpha(edge)
        im = Image.alpha_composite(bg, im)
    return im


def export(mesh, s, progress=lambda n: None):
    """Render 36 headings for each map view, encode the SRF and verify that it decodes."""
    sheets = []
    for top, size in [(False, 80), (True, 70)]:
        sheet = Image.new('RGBA', (size * 36, size))
        for i in range(36):
            sheet.paste(render(mesh, s, i * 10, top), (i * size, 0))
            progress(i + 1 + 36 * top)
        sheets.append(sheet)
    data = encode_srf(sheets)
    decode_srf(data)
    return (data, sheets)


def save_atomic(path, data):
    """Write a new file via a uniquely named temporary file in the same directory."""
    p = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=p.parent, prefix=p.name + '.', delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(data)
        os.replace(tmp, p)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def contact_sheet(sheets):
    """Arrange the two sprite strips into a compact, human-readable grid."""
    im = Image.new('RGBA', (80 * 12, 80 * 3 + 70 * 3), (70, 78, 82, 255))
    y = 0
    for sheet, size in zip(sheets, SIZES):
        for i in range(36):
            frame = sheet.crop((i * size, 0, (i + 1) * size, size))
            im.alpha_composite(frame, (i % 12 * 80, y + i // 12 * size))
        y += size * 3
    return im


def gui():
    """Launch the desktop application. Full exports and file imports run off the UI thread."""
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk

    root = tk.Tk()
    root.title(f"Garmin SRF Studio {__version__}")
    root.geometry("1000x720")
    root.minsize(890, 650)
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure("TButton", padding=7)
    style.configure("Title.TLabel", font=("Sans", 19, "bold"))
    style.configure("Accent.TButton", background="#176c87", foreground="white",
                    font=("Sans", 10, "bold"), padding=(16, 9))
    style.map("Accent.TButton", background=[("disabled", "#a9b5b9"),
              ("active", "#12566c")])
    main = ttk.Frame(root, padding=18)
    main.pack(fill="both", expand=True)
    header = ttk.Frame(main)
    header.pack(fill="x")
    ttk.Label(header, text="Garmin SRF Studio", style="Title.TLabel").pack(side="left")
    ttk.Label(header, text=f"v{__version__}", foreground="#536372").pack(side="right")
    ttk.Label(main, text="Turn 3D models into custom navigation vehicle icons.",
              foreground="#536372").pack(anchor="w", pady=(2, 15))

    source = tk.StringVar(value="No model loaded")
    info = tk.StringVar(value="Open an OBJ file or a ZIP archive containing materials and textures.")
    status = tk.StringVar(value="Ready")
    filebar = ttk.Frame(main)
    filebar.pack(fill="x")
    ttk.Label(filebar, textvariable=source).pack(side="left", fill="x", expand=True)
    ttk.Label(main, textvariable=info, wraplength=860,
              foreground="#536372").pack(fill="x", pady=(8, 12))

    model = None
    sourcepath = None
    busy = False
    events = queue.Queue()
    pending = None
    closing = False

    body = ttk.Frame(main)
    body.pack(fill="both", expand=True)
    controls = ttk.LabelFrame(body, text="Model and camera", padding=12)
    controls.pack(side="left", fill="y", padx=(0, 16))
    previews = ttk.Frame(body)
    previews.pack(side="left", fill="both", expand=True)

    axis = tk.StringVar(value="Y")
    yaw = tk.DoubleVar(value=0)
    elev = tk.DoubleVar(value=35)
    top = tk.DoubleVar(value=90)
    fill = tk.DoubleVar(value=82)
    outline = tk.BooleanVar(value=True)
    angle = tk.DoubleVar(value=0)
    aa = tk.StringVar(value="2")
    png = tk.BooleanVar(value=True)
    canvases = []

    def settings():
        return Settings(axis.get(), yaw.get(), elev.get(), top.get(),
                        fill.get(), outline.get(), int(aa.get()))

    def redraw(*_):
        nonlocal pending
        pending = None
        if model is None or busy or closing:
            return
        try:
            s = settings()
            heading = round(angle.get() / 10) * 10
            for is_top, cv in zip((False, True), canvases):
                im = render(model, s, heading, is_top)
                n = im.width
                p = np.indices((n, n))
                checker = (p[0] // 8 + p[1] // 8) % 2
                rgb = np.where(checker[:, :, None], [231, 236, 232], [197, 211, 201]).astype("uint8")
                bg = Image.fromarray(rgb).convert("RGBA")
                bg.alpha_composite(im)
                photo = ImageTk.PhotoImage(bg.resize((220, 220), Image.Resampling.NEAREST))
                cv.delete("all")
                cv.create_image(110, 110, image=photo)
                cv.image = photo
            status.set(f"Heading: {heading}°  |  0° should show the rear of the model.")
        except Exception as exc:
            status.set(f"Preview error: {exc}")

    def schedule(*_):
        nonlocal pending
        if pending is not None:
            root.after_cancel(pending)
        pending = root.after(100, redraw)

    def slider(parent, label, var, low, high, suffix="°", length=240):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(10, 0))
        ttk.Label(row, text=label).pack(side="left")
        value = tk.StringVar()
        ttk.Label(row, textvariable=value).pack(side="right")

        def change(*_):
            value.set(f"{var.get():.0f}{suffix}")
            schedule()

        var.trace_add("write", change)
        change()
        ttk.Scale(parent, from_=low, to=high, variable=var, length=length).pack(fill="x")

    ttk.Label(controls, text="OBJ up axis").pack(anchor="w")
    ttk.Combobox(controls, textvariable=axis, values=["Y", "Z", "X"],
                 state="readonly", width=10).pack(anchor="w")
    axis.trace_add("write", schedule)
    slider(controls, "Model rotation", yaw, -180, 180)
    slider(controls, "3D camera elevation", elev, 15, 75)
    slider(controls, "2D camera elevation", top, 30, 90)
    slider(controls, "Icon size", fill, 35, 94, suffix="%")
    ttk.Checkbutton(controls, text="White outline", variable=outline,
                    command=schedule).pack(anchor="w", pady=(12, 3))
    row = ttk.Frame(controls)
    row.pack(fill="x", pady=5)
    ttk.Label(row, text="Supersampling").pack(side="left")
    ttk.Combobox(row, textvariable=aa, values=["1", "2", "3"], width=4,
                 state="readonly").pack(side="right")
    aa.trace_add("write", schedule)

    def reset():
        if busy:
            return
        for var, value in [(axis, "Y"), (yaw, 0), (elev, 35), (top, 90),
                           (fill, 82), (outline, True), (aa, "2"), (angle, 0)]:
            var.set(value)
        schedule()

    ttk.Button(controls, text="Reset settings", command=reset).pack(fill="x", pady=(12, 0))
    pair = ttk.Frame(previews)
    pair.pack(fill="x", pady=(8, 0))
    for title, size in [("3D map", 80), ("2D map", 70)]:
        frame = ttk.Frame(pair)
        frame.pack(side="left", expand=True)
        ttk.Label(frame, text=f"{title}  ·  {size} × {size} px").pack(pady=(0, 8))
        cv = tk.Canvas(frame, width=220, height=220, bg="#e4ebe4", highlightthickness=0)
        cv.pack()
        cv.create_text(110, 110, text="No preview", fill="#536372")
        canvases.append(cv)
    slider(previews, "Preview heading", angle, 0, 350, length=400)
    row = ttk.Frame(previews)
    row.pack(fill="x", pady=4)
    for n in (0, 90, 180, 270):
        ttk.Button(row, text=f"{n}°", command=lambda a=n: angle.set(a)).pack(
            side="left", expand=True, fill="x", padx=2)
    ttk.Label(previews, text="Tip: Lower the 2D camera elevation to 45–65° for tall figures.",
              foreground="#536372", wraplength=480).pack(anchor="w", pady=12)

    bottom = ttk.Frame(main)
    bottom.pack(fill="x", pady=(12, 0))
    bar = ttk.Progressbar(bottom, maximum=72)
    bar.pack(fill="x", pady=(0, 5))
    ttk.Label(bottom, textvariable=status, wraplength=850).pack(anchor="w")
    buttons = ttk.Frame(bottom)
    buttons.pack(fill="x", pady=(8, 0))
    ttk.Checkbutton(buttons, text="Save PNG overview alongside SRF", variable=png).pack(side="left")

    def set_busy(value):
        nonlocal busy
        busy = value
        openbtn.configure(state="disabled" if busy else "normal")
        savebtn.configure(state="normal" if not busy and model is not None else "disabled")

    def choose(*_):
        if busy:
            return
        path = filedialog.askopenfilename(filetypes=[
            ("3D models", "*.zip *.obj"), ("ZIP archives", "*.zip"),
            ("Wavefront OBJ", "*.obj"), ("All files", "*")])
        if not path:
            return
        try:
            a = Assets(path)
            names = a.obj_names
            a.close()
            member = None
            if len(names) > 1:
                dialog = tk.Toplevel(root)
                dialog.title("Choose an OBJ model")
                dialog.transient(root)
                dialog.grab_set()
                lst = tk.Listbox(dialog, width=70, height=min(12, len(names)))
                lst.pack(padx=10, pady=10)
                for name in names:
                    lst.insert("end", name)
                lst.selection_set(0)
                choice = []

                def select(*_):
                    if lst.curselection():
                        choice.append(names[lst.curselection()[0]])
                        dialog.destroy()

                ttk.Button(dialog, text="Open", command=select).pack(pady=(0, 10))
                lst.bind("<Double-1>", select)
                dialog.bind("<Return>", select)
                dialog.bind("<Escape>", lambda _: dialog.destroy())
                root.wait_window(dialog)
                if not choice:
                    return
                member = choice[0]
            set_busy(True)
            status.set("Loading model…")

            def worker():
                try:
                    events.put(("loaded", (Path(path), load_model(path, member))))
                except Exception as exc:
                    events.put(("error", ("Import failed", str(exc))))

            threading.Thread(target=worker, daemon=True).start()
        except Exception as exc:
            messagebox.showerror("Import failed", str(exc))

    def start(*_):
        if busy or model is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".srf",
            initialfile=sourcepath.stem + ".srf", filetypes=[("Garmin SRF", "*.srf")])
        if not path:
            return
        if Path(path).suffix.lower() != ".srf":
            path += ".srf"
        s, also, m = settings(), png.get(), model
        set_busy(True)
        bar["value"] = 0
        status.set("Rendering 72 views…")

        def worker():
            try:
                data, sheets = export(m, s, lambda n: events.put(("progress", n)))
                save_atomic(path, data)
                if also:
                    try:
                        contact_sheet(sheets).save(Path(path).with_suffix(".preview.png"))
                    except Exception as exc:
                        events.put(("warning", (path, str(exc))))
                        return
                events.put(("done", path))
            except Exception as exc:
                events.put(("error", ("Export failed", str(exc))))

        threading.Thread(target=worker, daemon=True).start()

    openbtn = ttk.Button(filebar, text="Open OBJ / ZIP…", command=choose)
    openbtn.pack(side="right")
    savebtn = ttk.Button(buttons, text="Export SRF…", command=start,
                         style="Accent.TButton", state="disabled")
    savebtn.pack(side="right")

    def poll():
        nonlocal model, sourcepath
        if closing:
            return
        try:
            while True:
                k, v = events.get_nowait()
                if k == "progress":
                    bar["value"] = v
                    status.set(f"Rendering view {v} of 72…")
                elif k == "loaded":
                    sourcepath, model = v
                    source.set(sourcepath.name)
                    info.set(model.info)
                    set_busy(False)
                    bar["value"] = 0
                    schedule()
                elif k == "done":
                    set_busy(False)
                    status.set(f"Saved: {v}")
                    messagebox.showinfo("Export complete",
                        f"SRF saved successfully.\n\n{v}\n\n"
                        "Copy the file to your device's Vehicle folder and select it in the map settings.")
                elif k == "warning":
                    set_busy(False)
                    status.set(f"SRF saved: {v[0]}")
                    messagebox.showwarning("SRF saved", f"The PNG overview could not be saved:\n{v[1]}")
                else:
                    set_busy(False)
                    status.set(f"{v[0]}: {v[1]}")
                    messagebox.showerror(*v)
        except queue.Empty:
            pass
        root.after(100, poll)

    def close():
        nonlocal closing
        if busy and not messagebox.askyesno("Operation in progress", "Close the application anyway?"):
            return
        closing = True
        root.destroy()

    root.bind("<Control-o>", choose)
    root.bind("<Control-s>", start)
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(100, poll)
    root.mainloop()


def main(argv=None):
    """Desktop launcher and command-line interface."""
    parser = argparse.ArgumentParser(description="Convert OBJ models into Garmin SRF vehicle icons.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("gui", help="Launch the desktop interface (default)")
    p = sub.add_parser("convert", help="Convert an OBJ or ZIP archive")
    p.add_argument("input", help="Input OBJ or ZIP file")
    p.add_argument("output", help="Output SRF file")
    p.add_argument("--member", help="OBJ filename within the ZIP archive")
    p.add_argument("--axis", choices=["X", "Y", "Z"], default="Y", help="Model up axis (default: Y)")
    p.add_argument("--yaw", type=float, default=0, help="Model rotation in degrees")
    p.add_argument("--elevation", type=float, default=35, help="3D camera elevation in degrees")
    p.add_argument("--overhead", type=float, default=90, help="2D camera elevation in degrees")
    p.add_argument("--fill", type=float, default=82, help="Icon fill percentage")
    p.add_argument("--aa", type=int, choices=[1, 2, 3], default=2, help="Supersampling factor")
    p.add_argument("--no-outline", action="store_true", help="Disable the white border")
    p.add_argument("--preview", action="store_true", help="Save a PNG overview")
    p = sub.add_parser("inspect", help="Decode a supported SRF file")
    p.add_argument("input", help="Input SRF")
    p.add_argument("--preview", metavar="PNG", help="Save a PNG overview")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "convert":
            if not (0 <= args.elevation <= 90 and 0 <= args.overhead <= 90
                    and 0 < args.fill <= 96 and math.isfinite(args.yaw)):
                parser.error("Camera elevations: 0–90°, fill: >0–96%, yaw must be finite.")
            m = load_model(args.input, args.member)
            print(m.info)
            s = Settings(args.axis, args.yaw, args.elevation, args.overhead, args.fill,
                         not args.no_outline, args.aa)
            data, sheets = export(m, s, lambda n: print(f"\rRendering {n}/72", end="", flush=True))
            save_atomic(args.output, data)
            if args.preview:
                contact_sheet(sheets).save(Path(args.output).with_suffix(".preview.png"))
            print(f"\n{args.output}: {len(data):,} bytes")
        elif args.cmd == "inspect":
            sheets = decode_srf(Path(args.input).read_bytes())
            print("Garmin SRF: " + ", ".join(f"{im.width}x{im.height}" for im in sheets))
            if args.preview:
                contact_sheet(sheets).save(args.preview)
        else:
            gui()
    except (OSError, ValueError, KeyError, struct.error, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
