# ADSL brand

<img src="social-preview.png" alt="The ADSL cat beside the ADSL wordmark" width="640">

**The idea.** The mark is the lab's tuxedo cat. Its white blaze is a histogram: every column stands on the
chin, and together they draw a normal curve. The mark, the wordmark and the live office all use square pixels.

| File | Use |
|---|---|
| `logo-light.svg`, `logo-dark.svg` | Logo with the full name, for light and dark backgrounds; at least 96 px high |
| `mark.svg`, `icon-512.png` | The cat alone: icons and avatars |
| `wordmark.svg` | The name alone, in one color |
| `social-preview.png` | GitHub's social preview (Settings, Social preview) |
| `src/adsl/dashboard/static/favicon.ico` | Browser tab: 16, 32 and 48 px |

| Color | Hex | Where |
|---|---|---|
| Ink | `#1f2229` | Fur and letters |
| White | `#ffffff` | Blaze; letters on dark backgrounds |
| Window sky | `#8fc7ee` | Background of the mark |
| Eye lime | `#c8e05a` | Eyes only |
| Nose pink | `#f2a0a8` | Nose only |

**Name.** Write "ADSL" in capitals. The logo carries "Autonomous Data Science Lab"; in text, add it on first mention, because ADSL is also an
internet connection technology.

**Rules.** Keep at least two pixels of the drawing free around the logo. Scale the mark in multiples of 16 px.
Keep its sky background, and do not rotate, smooth or recolor it.

To change the drawing, edit the grids in `build.py` and run `python docs/brand/build.py` (needs Pillow). If the
letters change, copy the new path from `wordmark.svg` into the dashboard's `index.html`.
