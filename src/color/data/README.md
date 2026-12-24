# Palette data and notices

These files contain consecutive RGB8 triples ordered from position 0 to 1.
They are vendored data. No upstream code runs at build time or at runtime.

- **Magma, Inferno, Plasma, Viridis** — Nathaniel J. Smith, Stefan van der Walt
  and, for Viridis, Eric Firing. [BIDS colormap source](https://github.com/BIDS/colormap/blob/bc549477db0c12b54a5928087552ad2cf274980f/colormaps.py).
  Released under [CC0 1.0](CC0-1.0). Each file is the corresponding
  256-row data array converted from unit floats by floor(255 × channel + 0.5).
- **Turbo** — Copyright 2019 Google LLC. Author Anton Mikhailov.
  [Original table](https://gist.github.com/mikhailov-work/ee72ba4191942acecc03fe6da94fc73f/dccf2856de98e3c60c7f0ac8acf3c33d9726dfb8).
  [Apache 2.0](Apache-2.0). Modified by converting the 256 rows of
  turbo_colormap_data to packed bytes with the same rounding.
- **Spectral** — ColorBrewer by Cynthia Brewer, Mark Harrower and The
  Pennsylvania State University. [Source](https://github.com/axismaps/colorbrewer/blob/7d135fc4e19eda73f2eb1bf55fcdf4a04fe4881f/export/colorbrewer.json)
  and [upstream license](https://github.com/axismaps/colorbrewer/blob/7d135fc4e19eda73f2eb1bf55fcdf4a04fe4881f/LICENCE.txt).
  [Apache 2.0](Apache-2.0). Modified by extracting Spectral's 11 RGB triples
  from the JSON strings in their original red-to-purple order. Relief
  interpolates the discrete colors to form a continuous ramp.

Inlet, grayscale and the triangular Jet formula are implemented directly in Zig.
For Oklab conversion see [Björn Ottosson's published matrices](https://bottosson.github.io/posts/oklab/).
