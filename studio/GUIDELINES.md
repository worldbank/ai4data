# Guidelines for materials

This document has the rules for the training and knowledge materials made
with the utilities in this folder. A rule is either required or a default.
A required rule applies to every piece, whoever makes it. A default is the
value used when a team has not chosen another one, and section 4 gives the
file in which each default is changed. The guide of a utility adds the
rules of its format.

## 1. Required rules

### Facts

1. A figure, a quotation or a claim in a piece comes from a source, and the
   record of the piece identifies that source.
2. A piece that shows figures has a fact sheet in the format of
   `shared/facts/`. The sheet is written before the piece and is kept next
   to it.
3. Values come from the source data or from a recorded run of the tool
   that the piece explains. A visual that cannot be real has a label that
   says it is an illustration.
4. Before a piece is published, a person who did not write it compares its
   figures with the fact sheet.

### Sources and rights

5. Published material from another organization is shown with a source
   line: the publisher, the title or series, and the year.
6. A file that its owner does not allow to be redistributed stays out of
   the repository. The record of the piece says how the file is obtained.
7. Keys, tokens and passwords stay out of the repository, in files and in
   commit messages.
8. A piece with a synthetic voice or generated images says so in its
   description.

### Writing

9. The text of a piece follows section 2, in the voice that section 3
   assigns to its format. `shared/style/check_style.py` reports no error
   on its files.

### Review and record

10. A piece is published after its author has accepted it. The author is
    the person who requested the piece and chose its source and audience.
11. A piece has a record in its folder with the source and the status,
    and the list of pieces of its utility is written from these records.
    The guide of the utility gives the command that builds a piece again.
12. A review finding that could occur again in a later piece becomes a
    check, a helper or a rule. `CONTRIBUTING.md` describes the route.
13. Publication on a shared channel is done by the owner of the channel.

## 2. Writing

These rules apply to guides, cookbooks, notebooks, descriptions, narration
and text on screen. They describe a neutral, explanatory register.

### Register

- The text says what a thing is or does. It has no teaser headlines, no
  benefit pitches and no slogans. A quantified claim appears only with its
  source.
- A lede, a subtitle, a description or a summary says what the page or the
  piece contains. A reader who has not seen the page can tell from the
  lede what is on it, and nothing in the lede argues for reading it.
- A title is the name of the thing. A statement followed by a comma and a
  tag is not a title ("Three steps, with the program in the third"), and
  neither is a title that ends in "and what", "and how" or a similar tag.
  A serial list is fine.
- A piece describes its subject. It does not present itself as the
  material of a program or a team, and it mentions no colleague by name.

### Sentence forms to avoid

- Antithesis as the usual way to make a claim: "X, not Y", "rather than",
  "instead of", "not just", and a fragment that rebuts the sentence before
  it. A contrast stays where the reader needs the distinction, for example
  for a design choice or a common misreading.
- Intensifiers and hedges: "actually", "simply", "merely", "just", and
  "say," before an example.
- The em-dash as general punctuation. A period, a colon or a semicolon
  shows the relation between two clauses. The em-dash is kept for an
  aside.
- A sentence with several ideas. A sentence that needs a semicolon, an
  aside and a parenthesis is written as two or three sentences.
- Devices of persuasive writing: a rhetorical question, an imagined
  objection in quotation marks, an aphorism, and a closing sentence that
  exists for effect.
- Compressed cadence: two parallel phrases set up for a reveal, a list of
  three kept for rhythm, a tag after a comma at the end of a sentence
  ("figures included"), and a metaphor in the place of a claim.
- Signposting, such as "two questions follow" or "the session rests on
  three ideas".
- A relative clause at the end of a sentence with a pronoun as its subject
  ("the material it supplies"). The subject is written out.
- A vague subject ("something must decide") and "most" or "many" without a
  count.

### Links between sentences

Removing these forms by deletion leaves a list of separate assertions,
which is a second fault. The relation that a removed form expressed is
kept and written plainly.

- A sentence may lean on the one before it with "this", "it" or "these"
  when it continues the same subject.
- Contrast and reasons stay. "But", "while", "because", "since" and "so"
  are ordinary connectives, and a paragraph that reports a result also
  says why the result came out that way.
- "Every", "each" and "only" are for a guarantee or a definition.
  Explanatory prose uses the ordinary sentence.
- Verbs are used in their ordinary sense: "has", "contains", "lists",
  "mentions", "sets", "says", "gives". The verbs "holds", "carries",
  "names", "declares" and "states" in the sense of code documentation are
  replaced by one of these.
- A definition, a requirement or a checklist item may be terse, but the
  prose around it is written in full sentences.

### Check

`shared/style/check_style.py` reports the forms above that a pattern can
match. An error is a form that these rules exclude. A warning is a
candidate, and the writer reads it and decides. The script does not see
shared frames in consecutive sentences or a closing sentence written for
effect, so the writer also reads each paragraph aloud once.

## 3. Voices

| Voice | Formats | Address |
|---|---|---|
| Document | Guides, cookbooks, notebooks, descriptions, summaries | No second person. The actor is written out ("the team", "the operator"), or the passive is used |
| Narration | The spoken text of a video and the text on its stages | No second person. The steps of a how-to are in the imperative |
| Presenter | The slides of a talk or a training session | "We", "you" and "I", in short direct lines with little text. The style check runs with `--voice presenter` |

Prompt text and command-line help address their reader in the second
person in every voice. A prompt shown in a piece is listed in the baseline
of the style check.

## 4. Defaults

A team changes a default in the file below. A change for one piece is made
in the settings of that piece, and a change for one computer in a local
file outside git. A changed default is recorded in the history table of
the utility with its reason.

| Default | Value | File |
|---|---|---|
| Colours, corner radii, font stacks | The tokens of the light theme of the site | `shared/brand/tokens.css` |
| Logos | Two files, for light and for dark backgrounds | `website/static/img/program-logo.png`, `program-logo-dark.png` |
| Voice and speed of narration | Kokoro `af_heart` at speed 1.1 | `videos/settings.json` |
| Music under narration | Gain 0.10 with light ducking, about 25 dB under the voice in speech | `videos/settings.json` |
| Length of a video | 3 to 5 minutes for an explainer, 60 to 90 seconds for a short | `videos/README.md`, sections 4 and 7 |
| Scene sequence and visual rules of a video | Those of the reference piece `pcn-explainer` | `videos/README.md`, sections 4 and 5 |
| Addresses on the closing of a video | Code, paper and program addresses, as section 4 of the video guide describes | `videos/templates/` and the stage of the piece |

A team that works from a copy of this folder keeps the required rules and
may change each default. An improvement that would help other teams is
proposed as a pull request, as `CONTRIBUTING.md` describes.
