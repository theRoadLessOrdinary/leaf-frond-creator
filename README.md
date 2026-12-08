# Leaf/Frond Creator

An Inkscape extension that builds a frond, such as a fern or palm leaf, from an example leaf, a stem and a few guide lines.

![Leaf/Frond Creator demo](docs/demo.gif)

## Using it

1. Draw one or more example leaves upright, with the base at the bottom.
2. Draw the stem as a path.
3. Draw guide lines that touch the stem with one end. Each guide sets how long the leaves are, and which way they point, where it touches the stem.
4. Select, in this order: the example leaves, the stem, then the guides. Or put them all in one group, in that order, and select the group.
5. Pick **Extensions > Map's Edge Tools > Paths > Leaf/Frond Creator**, set the options and click **Apply**.

## How it works

- Leaves fill the whole stem, base to base, on both sides.
- Between 2 guides on the same side, leaf length and angle blend smoothly. Past the last guide, they keep that guide's values.
- A straight guide sets an angle. A curved guide also bends the leaves to follow its curve.
- Each leaf copies the example closest to the length it needs, stretched along its length only, so its width stays the same.
- Each leaf's base bends to lie on the stem. For an Ink/Stitch satin column, both rails' lower ends land on the stem.
- The result is a group named "frond" just under the stem, with one group per leaf, numbered along the stem.

## Options

- **Gap between leaf bases (mm)**: space between neighboring leaves along the stem.
- **Length variation (%)**: makes each leaf randomly up to this much longer or shorter, for a natural look.
- **Delete guides**: removes the guide lines when done.

## Install

1. Copy this folder into Inkscape's user extensions folder. To find it, open **Edit > Preferences > System** and look at **User extensions**.
2. Restart Inkscape.

## Requirements

Inkscape 1.x. Built and tested on Inkscape 1.4 on Linux.
