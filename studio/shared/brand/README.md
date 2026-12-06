# Brand

This folder has the colours, the corner radii and the font stacks of the
materials made with the studio utilities, and a script that checks them.

| File | Content |
|---|---|
| `tokens.css` | The brand tokens as CSS custom properties |
| `check_brand.py` | Compares the tokens with the theme of the site and lists the colours written as literals in a file |

## Tokens

`tokens.css` follows the light theme of the AI for Data site in
`website/src/css/custom.css`. Fourteen of its tokens have a counterpart in
the site theme, in some cases under another name (`--muted` is `--ink-muted`
on the site). The other tokens are used by the materials only: the status
colours, the teal accent, and the font stacks.

A utility imports `tokens.css` and takes its colours from the tokens. The
video stages import it through `studio/videos/kit/stage.css`, so a
stage page needs no link of its own.

## Logos and fonts

The logos are `website/static/img/program-logo.png` for light backgrounds
and `program-logo-dark.png` for dark ones. The materials load them from that
folder, so the repository has one copy of each.

The fonts are Inter for text and JetBrains Mono for code. A page loads them
from Google Fonts in its head. The font stacks in `tokens.css` end with system
fonts, which a browser uses when the fonts cannot be loaded.

## Check

```
python3 studio/shared/brand/check_brand.py
python3 studio/shared/brand/check_brand.py studio/videos/pieces/pcn-explainer/stage.html
```

The first command compares the fourteen shared tokens with the site theme and
exits with status 1 when a value differs. With a file as argument, the script
also lists the hex colours written as literals in that file. For each colour
it prints the token of the same value, if there is one.

## Changing the brand

A team with another brand edits the values in `tokens.css` and replaces the
two logo files. The elements styled with tokens take the new values at the
next recording or build. This does not reach the colours written as
literals. The stage kit has eleven literal colours with no token of the same
value, and the reference stage `pcn.html` has four; `check_brand.py` lists
them with their line numbers. A literal is replaced by a token when its
file is next changed.

The comparison with the site theme applies to this repository. A copy of the
studio folder with another brand fails it by design, and its workflow should
leave the brand check out or compare with that team's own theme.
