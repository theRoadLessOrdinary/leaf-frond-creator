
## Notes copied from Claude memory (2026-12-06)

## project_inkscape_leaf_frond_creator

Built 2026-10-27 in the Flatpak extensions folder, `leaf-frond-creator/` (leaf_frond_creator.inx/.py). Menu: Map's Edge Tools > Paths. Deliberately NOT on the Tool Panel (user: not a commonly used tool). Not in git.

Spec agreed with the user:
- Selection: example leaves (1+), then stem, then guides. Stem = first selected path (after an example) that every later object touches with an end (1 mm).
- Or select ONE group holding examples, stem, guides in document order (added 2026-10-27); earlier "frond" output inside it is skipped.
- Examples drawn upright, base at the bottom. Each leaf uses the example closest in length by ratio; stretched along its length only, width unchanged.
- Guides give length and shape (direction along the guide relative to the stem tangent, 64 samples); curved guides bend the leaves (added 2026-10-27; leaf paths get extra nodes when bent, same count per segment so rails match). Each side blends its own guides linearly; past the end guides, values hold. Guide 'touches' within 2 mm.
- Satin detection reads the namespaced inkstitch:satin_column attribute.
- Leaves fill the whole stem base to base, gap setting in mm (default 0).
- Base bends to the curved stem: both satin rails' lower ends (and a center line's lower end) land on the stem.
- Output: group "frond" just under the stem, each leaf a group "leaf n" in stem order.

Made for the Santas logo palm frond ([[project-santas-sunshine-flatten]]).
