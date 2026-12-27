"""Regression tests for SRF encoding, inspection, OBJ import and rendering."""
import tempfile
import unittest
import zipfile
from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image

from srf_studio import (
    Assets, Settings, SIZES, decode_srf, encode_srf, export, load_model, render,
    save_atomic,
)

ROOT = Path(__file__).resolve().parents[1]
# A small asymmetric tetrahedron, textured using a fixture generated in the test.
OBJ = """mtllib model.mtl
v -1 -1 -1
v 1 -1 -1
v 0 1 -0.5
v 0 -0.5 1
vt 0 0
vt 1 0
vt 0.5 1
usemtl red
f 1/1 2/2 3/3
f 1/1 4/2 2/3
f 2/1 4/2 3/3
f -2/1 -1/2 -4/3
"""


class SRFTests(unittest.TestCase):
    def test_roundtrip(self):
        sheets = []
        for n in SIZES:
            a = np.zeros((n, n * 36, 4), dtype=np.uint8)
            a[5:20, 5:20] = [255, 0, 0, 255]
            a[20:35, 20:35] = [0, 255, 255, 127]
            sheets.append(Image.fromarray(a))
        data = encode_srf(sheets)
        self.assertEqual(len(data), 1220608)
        self.assertEqual(data, encode_srf(decode_srf(data)))

    def test_invalid_signature(self):
        with self.assertRaises(ValueError):
            decode_srf(b"not an SRF file")

    def test_wrong_number_of_strips(self):
        with self.assertRaises(ValueError):
            encode_srf([])

    def test_nutcracker_example(self):
        data = (ROOT / "examples" / "nutcracker.srf").read_bytes()
        self.assertEqual(data, encode_srf(decode_srf(data)))
        for sheet, n in zip(decode_srf(data), SIZES):
            for i in range(36):
                alpha = np.asarray(sheet.crop((i*n, 0, (i+1)*n, n)))[:, :, 3]
                self.assertGreater(np.count_nonzero(alpha), 50)
                self.assertEqual(int(alpha[0, :].max()), 0)
                self.assertEqual(int(alpha[-1, :].max()), 0)


class ImportAndRenderTests(unittest.TestCase):
    def test_textured_zip_to_srf(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "model.zip"
            image = BytesIO()
            Image.new("RGB", (4, 4), (240, 40, 30)).save(image, format="PNG")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("models/model.obj", OBJ)
                z.writestr("models/model.mtl", "newmtl red\nmap_Kd red.png\n")
                z.writestr("models/red.png", image.getvalue())
                z.writestr("other.obj", OBJ)
            model = load_model(archive, "models/model.obj")
            self.assertEqual(len(model.faces), 4)
            self.assertEqual(sum(m.texture is not None for m in model.materials), 1)
            im = np.asarray(render(model, Settings(outline=False), 0))
            opaque = im[:, :, 3] == 255
            self.assertGreater(opaque.sum(), 50)
            self.assertGreater(im[:, :, 0][opaque].mean(), im[:, :, 1][opaque].mean())
            progress = []
            data, sheets = export(model, Settings(aa=1), progress.append)
            self.assertEqual(progress, list(range(1, 73)))
            self.assertEqual([im.size for im in sheets], [(2880, 80), (2520, 70)])
            decoded = decode_srf(data)
            for sheet, n in zip(decoded, SIZES):
                for i in range(36):
                    self.assertGreater(np.count_nonzero(np.asarray(sheet)[:, i*n:(i+1)*n, 3]), 0)
            out = Path(d) / "model.srf"
            save_atomic(out, data)
            self.assertEqual(out.read_bytes(), data)

    def test_empty_zip(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "empty.zip"
            with zipfile.ZipFile(archive, "w"):
                pass
            with self.assertRaisesRegex(ValueError, "No OBJ"):
                Assets(archive)

    def test_plain_obj(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.obj"
            path.write_text(OBJ.replace("mtllib model.mtl\n", ""), encoding="utf-8")
            model = load_model(path)
            self.assertEqual(len(model.faces), 4)


if __name__ == "__main__":
    unittest.main()
