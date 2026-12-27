# Garmin SRF Studio

**Create custom Garmin vehicle icons from 3D models — directly on Linux.**

Garmin SRF Studio is an independent desktop tool that converts Wavefront OBJ models, including ZIP archives with MTL materials and textures, into Garmin vehicle bitmap files (`.srf`). It renders the required 72 directional views locally, without Blender, a GPU renderer, or an online conversion service.

![Nutcracker example showing all 36 3D views and all 36 2D views](examples/nutcracker-preview.png)

*Example: a textured Nutcracker figure rendered into 72 directional sprites. The ready-to-try SRF is in [examples/nutcracker.srf](examples/nutcracker.srf).*

## Features

- Import OBJ files or ZIP archives containing OBJ, MTL and textures.
- Select a model when an archive contains multiple OBJ files.
- Automatically load diffuse materials, UV coordinates and `map_Kd` textures.
- Preview the 3D map and 2D map icons before export.
- Adjust the model's up axis, rotation, camera angles, scale, supersampling and outline.
- Generate all 36 headings for each map view in one export.
- Optionally save a PNG contact sheet of all 72 frames.
- Inspect compatible existing SRF files through the command line.
- Run entirely offline, using a CPU-based renderer.

## Quick start

Requires Python 3.10 or later, NumPy, Pillow and Tkinter for the GUI.

### Debian, Ubuntu and KDE neon

Download the repository or extract the release ZIP, then open a terminal in the project directory.

```bash
sudo apt install python3 python3-tk python3-numpy python3-pil python3-pil.imagetk
bash start.sh
```

No additional Python packages are needed when the distribution packages meet the minimum versions below.

### Using a Python virtual environment

Install Tkinter through your distribution's package manager first (for example, `sudo apt install python3-tk python3-venv` on Debian-based systems).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
garmin-srf-studio
```

The Python dependencies are NumPy 1.24+ and Pillow 9.1+. The command-line interface does not require Tkinter.

## Using the application

1. Click **Open OBJ / ZIP** and select a model. Keep the MTL and image files together with the OBJ, or place them all in a single ZIP.
2. Select the model's up axis (Y, Z or X). Adjust **Model rotation** until heading 0° shows the rear and 180° shows the front.
3. Adjust the camera elevations, icon size, white outline and supersampling. The two previews show the actual sprite sizes, enlarged for easier inspection.
4. Use **Preview heading** to check how the icon looks when the vehicle turns.
5. Click **Export SRF**. Optionally save the PNG overview for inspection.

**Tip:** For tall objects such as the Nutcracker, a 2D camera elevation of 45–65° often looks better than a perfectly vertical view (90°).

Keyboard shortcuts: **Ctrl+O** to open a model, **Ctrl+S** to export.

### Copy the icon to a Garmin device

1. Connect the navigation device to your computer.
2. Locate its existing `Vehicle` folder (on some devices, `Garmin/Vehicle`).
3. Copy the new SRF into that folder under a unique filename. Do not overwrite any original files.
4. Safely disconnect the device; restart it if necessary.
5. Select the vehicle icon in the device's map settings. Menu names vary by model.

SRF Studio never writes directly to a navigation device. Device compatibility is experimental: only the PC-side format and rendering have been validated so far. The physical DriveSmart 66 test is still pending.

## Command-line interface

Run these commands from the repository root, or replace `python3 srf_studio.py` with `garmin-srf-studio` after installing the package.

```bash
# Convert a ZIP archive and save a PNG overview
python3 srf_studio.py convert model.zip vehicle.srf --preview

# Convert a Z-up model, rotate it and tilt the 2D view
python3 srf_studio.py convert model.obj vehicle.srf --axis Z --yaw 180 --overhead 55

# Choose one OBJ within a multi-model ZIP
python3 srf_studio.py convert collection.zip vehicle.srf --member models/car.obj

# Decode an existing supported SRF and create an overview
python3 srf_studio.py inspect examples/nutcracker.srf --preview views.png

# List the available options
python3 srf_studio.py convert --help
```

## SRF format

The exporter implements the structure observed in a working Garmin SRF 2.20 reference file supplied for development.

| Property | Value |
| --- | --- |
| Signature | `GARMIN BITMAP 01` |
| Format version | 2.20 |
| 3D sprite strip | 2880 × 80 px (36 frames of 80 × 80 px) |
| 2D sprite strip | 2520 × 70 px (36 frames of 70 × 70 px) |
| Heading step | 10° |
| Pixel format | Little-endian RGB565 |
| Transparency | Separate inverted alpha plane, 0–128 |
| File size | 1,220,608 bytes |
| Alignment | 512 bytes |

The supplied reference was decoded and re-encoded byte-for-byte in the original implementation. The proprietary reference asset itself is not distributed with this repository. For background on SRF sprite strips, see the [Netpbm pamtosrf manual](https://netpbm.sourceforge.net/doc/pamtosrf.html).

## Current limitations

- The exporter specifically targets the observed SRF 2.20 layout. Other versions and sprite dimensions are not yet supported.
- The internal metadata identifiers (`578`, `006-D0578-04`) are currently constant. Whether devices use these identifiers for duplicate detection is not yet known; test one custom icon first.
- This is a static, orthographic renderer. It supports diffuse color and textures, basic lighting and fan-triangulated faces, not a full PBR pipeline, animation, complex concave polygons or layered transparency.
- Large or highly detailed models may take longer to preview or render. The displayed icon is deliberately limited to the small device sprite sizes.
- GUI behavior and physical device acceptance still need testing on actual hardware. The test suite checks the renderer, import pipeline and SRF structure.

## Development

```bash
python3 -m unittest discover -s tests -v
```

The project includes a GitHub Actions workflow to run the tests on Python 3.10 and 3.12. To report a device compatibility issue, include the device model, software version, SRF Studio version and whether the file appears in the vehicle selector. Do not attach proprietary Garmin assets or personal navigation data.

## Credits and licensing

The Nutcracker example is derived from a CC0 model by Grab3D. The original source-model license and origin notice are preserved in [examples/LICENSE.txt](examples/LICENSE.txt).

A software license for the application has not yet been selected. The CC0 notice applies to the example asset, not the application source code.

Garmin SRF Studio is an independent project. It is not affiliated with, sponsored by or endorsed by Garmin. Garmin and DriveSmart are used only to describe compatibility.
