# Shipped brushes

These folders are loaded at runtime by the brush picker (the folder library in
`src/brushes.rs`): each subfolder becomes a category and every `.gbr`/`.png`
inside is offered as a texture stamp. Drop your own files in here (or point the
`PIXFORGE_BRUSHES` env var elsewhere) to extend the library.

## Sources & licenses

| Category | Source | License |
| --- | --- | --- |
| `Spot`, `Stroke`, `Spiky`, `Grain` | [gimp-brush-collection](https://github.com/vascoalexander/gimp-brush-collection) by Vasco Alexander Basque | CC0 1.0 |

All packs permit free use. The app's built-in brush tips (Round, Square,
Diamond, Chalk, Splotch, Splatter, Stipple, Scratches, Grain) and the material
library's patterns are generated deterministically in code and carry no
third-party license.
