# ShapeForge

Turn a raster image into a Photoshop custom shape (`.csh`).

Import an image, look at the preview, click **OK**, and load the `.csh` in Photoshop. Corners stay sharp and strokeable, and the **Fewer points** slider keeps the curve light instead of flooding it with straight-line points.

## Download

Get the ready-to-run Windows app from the [v1.0.1 release](https://github.com/TXFDA001/ShapeForge/releases/latest):

1. Download `ShapeForge-Windows.zip`.
2. Unzip it anywhere.
3. Double-click `ShapeForge.exe`.

No install and no Python needed. If Windows shows the blue "Windows protected your PC" box, click **More info**, then **Run anyway**. The app is not code-signed, so Windows asks once.

Works on 64-bit Windows 10 and 11.

## How to use

1. Click **Import Image…** and pick a PNG, JPG, WEBP, GIF, BMP or TIF file. You can also paste an image with **Ctrl+V** or pick a file with **Ctrl+O**.
2. Wait a moment. The preview shows the shape it found.
   - **Options** opens the settings: target colour, tolerance, smooth ↔ detail, ignore specks, close gaps, fewer points, shape name and an optional `.svg` copy.
   - **Pick colour on preview** makes a shape from any colour you click in the image.
   - **Preview** switches between the traced result, the mask and the original with the outline on top.
   - Scroll the mouse wheel on the preview to zoom in and out around the pointer.
3. Click **OK — Export .csh** and choose a file name.

By default the save dialog opens in an `output` folder next to `ShapeForge.exe`.

The app remembers dark or light mode between runs.

## Load the shape in Photoshop

Choose the **Custom Shape** tool, open the shape picker, click the gear icon, choose **Load Shapes…** and select your `.csh` file.

## Run from source

Requires Python 3.13 on Windows.

```bat
pip install -r requirements.txt
ShapeForge.bat
```

Or directly:

```bat
python ShapeForge.pyw
```

The development dependencies are Pillow, NumPy and `potracer==0.0.4`. Tkinter comes with the standard Python installer for Windows.

## Command line

The same launcher also works as a console tool:

```bat
python ShapeForge.pyw --cli logo.png logo.csh --target white --detail 0.55 --simplify 0.5 --svg
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `image` | — | Source image path |
| `output` | — | Output `.csh` path |
| `--name` | image file name | Shape name shown in Photoshop |
| `--target` | `white` | Pixels to trace: `white`, `black` or `alpha` |
| `--tolerance` | auto | 0–255 colour distance; the default uses Otsu's method |
| `--detail` | `0.55` | 0 = loose and smooth, 1 = hug the pixels |
| `--speck` | `8` | Ignore blobs up to this area in square pixels |
| `--gaps` | `0` | Morphological close radius in pixels |
| `--simplify` | `0.5` | 0 = keep every knot, 1 = fewest points |
| `--max-side` | `2500` | Cap the traced resolution |
| `--svg` | off | Also write an `.svg` preview next to the `.csh` |

Exit code 0 means the shape was written. Exit code 2 means nothing was traced for that image and option set.

## How it works

- `app/tracer.py` builds a boolean mask from the chosen target colour (or the alpha channel), removes specks and closes gaps. [potrace](https://potrace.sourceforge.net/) (through the pure-Python `potracer` port) vectorises the mask into cubic Bézier contours. A refit pass then splits the outline at true corners, fits least-squares cubics between them and merges knots while the fitted curve stays close to the original outline. That keeps sharp corners sharp and lets the **Fewer points** setting cut knot counts without changing the silhouette.
- `app/csh.py` reads and writes the Photoshop `.csh` container. Its writer was verified byte for byte against Photoshop 2023's own `Default Custom Shapes.csh` (54 shapes) and `Legacy Shapes and More.csh` (671 shapes) libraries, so exported files use Adobe's exact layout.
- `app/gui.py` is the Tkinter window: import, preview, options, theme memory and pointer-anchored zoom.
- `ShapeForge.pyw` is the entry point for both the GUI and `--cli`.

## Verify the shape writer

With Photoshop 2023 installed in its default folder:

```bat
python tools/verify_csh.py
```

The script round-trips Adobe's preset libraries and requires byte-identical output, then round-trips synthetic curved and holed shapes. It prints `FAILURES: 0` when everything passes.

## Build the Windows app

```bat
pip install pyinstaller==6.22.3
python -m PyInstaller --noconfirm --clean --onefile --windowed --name ShapeForge --distpath output/_build/dist --workpath output/_build/work --specpath output/_build ShapeForge.pyw
```

The exe lands in `output/_build/dist/ShapeForge.exe`. The release zip holds:

```
ShapeForge/
  ShapeForge.exe
  README.txt
```

## Notes

- The `.exe` is unsigned. SmartScreen may warn on first launch.
- Use high-resolution source images for the cleanest curves.
- Save the `.csh` file to disk before sending it to someone else.