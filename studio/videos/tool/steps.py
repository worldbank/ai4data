"""Show the steps of the process for a piece: those that are done, and the next one.

    python video.py steps land-tenure

The command reads the files of the piece (piece.json, facts.csv, outline.md,
script.json, the stage, rounds.md) and the files of its recording in
out/, and prints one line per step with the commands of the next step. The
steps are the eight of README.md, section 3, followed by the review rounds
of PROCESS.md. The command runs no check and changes no file. A step counts
as done from its files. A review of the stage and a recording count while
the script and the stage are the files that they were made from, and a
review of the recording counts when its sheets are newer than the MP4 and
the recording is current. The handover counts when the status is past
"draft", the row of the first recording in rounds.md is filled, and the
list of pieces has the piece as it is now.

QUICKSTART.md goes through the same steps for a first video.

Standard library only.
"""
import argparse
import csv
import json

import captions
import listing
import pieces
import settings as recording
from paths import OUT, REPO, shown

SECONDS = {"explainer": (180, 300), "short": (60, 90)}
WORDS = {"short": (150, 230)}
PY = ".venv/bin/python video.py"


def newest(paths):
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def changed(piece, record, made_at):
    """Whether the script or the stage changed after a review or a recording.

    The record of the review or the recording has a hash of these files. A
    record written before the hash existed is compared by the time of the
    files, and only for a draft, because a checkout of the repository sets a
    new time on files that did not change.
    """
    if record.get("inputs"):
        return record["inputs"] != piece.digest()
    if piece.meta().get("status", "draft") != "draft":
        return False
    return newest([piece.script, *piece.stages()]) > made_at


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def from_root(path):
    """A path as a command run from the root of the repository takes it."""
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def quoted(marks):
    more = f" and {len(marks) - 2} more" if len(marks) > 2 else ""
    return ", ".join(f"\"{m}\"" for m in marks[:2]) + more


def steps(piece):
    """(title, state, detail, lines for the writer) per step. The state is "done", "open" or "none"."""
    meta = piece.meta()
    name, folder = piece.id, piece.folder
    status = meta.get("status", "draft")
    made = bool(meta.get("recorded"))
    stages = piece.stages()
    work = OUT / name
    mp4 = OUT / f"{name}.mp4"
    out = []

    # 1. Source and fact sheet
    sheet = folder / "facts.csv"
    style = f"python3 studio/shared/style/check_style.py {from_root(folder)}"
    facts = f"python3 studio/shared/facts/check_facts.py {from_root(sheet)}"
    if pieces.template_text(piece.record) or not meta.get("source"):
        out.append(("Source and fact sheet", "open", "piece.json has no source yet",
                    [f"Read the source of the video and write it into \"source\" of {shown(piece.record)}:",
                     "the dataset, the document or the recorded run behind the values on screen.",
                     f"Then write the fact sheet {shown(sheet)} (studio/shared/facts/README.md)."]))
    elif sheet.exists():
        with sheet.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        unchecked = sum(1 for r in rows if not (r.get("Checked by") or "").strip())
        detail = f"facts.csv has {len(rows)} row(s), {unchecked} without \"Checked by\"" if rows else \
            "facts.csv has no row, which fits a piece that shows no figure"
        out.append(("Source and fact sheet", "done", detail, []))
    elif made:
        out.append(("Source and fact sheet", "done",
                    "source in piece.json; the piece was recorded before fact sheets were kept as files", []))
    else:
        out.append(("Source and fact sheet", "open", "piece.json has the source; no facts.csv",
                    [f"Write {shown(sheet)} before the narration, with the header",
                     "Fact,Value,Source,Place,Checked by and one row per fact that the video will show or say",
                     "(studio/shared/facts/README.md). A piece that shows no figure keeps the header row only.",
                     "\"Checked by\" has the role of the one who compared the row with the source, for example",
                     "\"Agent that wrote the piece\" for an agent that works alone."]))

    # 2. Outline
    outline = folder / "outline.md"
    if outline.exists():
        marks = pieces.template_text(outline)
        author = next((line.split(":", 1)[1].strip() for line in reversed(outline.read_text(encoding="utf-8").splitlines())
                       if line.startswith("Author:")), "")
        if marks:
            out.append(("Outline", "open", f"outline.md has template text: {quoted(marks)}",
                        [f"Write {shown(outline)}: the audience, the idea, the worked example with real values",
                         "of the source, and one row per scene in the sequence of README.md, section 4."]))
        elif author in ("", "not confirmed"):
            out.append(("Outline", "open", "outline.md is written; its last line says that the author has not confirmed it",
                        [f"Send {shown(outline)} to the author and wait for the answer. Then change the last line",
                         "to \"Author: confirmed, DATE\". When the author cannot answer during the work, write",
                         "\"Author: not available, DATE\", continue, and say so in the note of the handover",
                         "(PROCESS.md, \"First pass\")."]))
        else:
            out.append(("Outline", "done", f"outline.md; author: {author}", []))
    elif made:
        out.append(("Outline", "none", "no outline.md; the piece was recorded before outlines were kept as files", []))
    else:
        out.append(("Outline", "open", "no outline.md",
                    ["Copy templates/outline.md into the piece folder and fill it."]))

    # 3. Narration
    says = [s["say"] for s in piece.spec()["steps"] if s.get("say")] if piece.script.exists() else []
    words = sum(len(s.split()) for s in says)
    marks = pieces.template_text(piece.script) if piece.script.exists() else []
    low, high = WORDS.get(meta.get("kind"), (0, 10 ** 6))
    todo = [f"Write the narration in {shown(piece.script)}, one step per beat (README.md, section 6),",
            "and read it through as a whole. Then, from the root of the repository:",
            f"  {style}",
            f"`{PY} timing {name}` reads the lines with the voice and prints the expected length."]
    if piece.series:
        todo.append(f"`{PY} series {piece.series}` compares the short with the plan of its series.")
    if marks:
        out.append(("Narration", "open", f"script.json has template text: {quoted(marks)}", todo))
    elif not low <= words <= high:
        out.append(("Narration", "open", f"{words} words in {len(says)} lines; a short has {low} to {high} words", todo))
    else:
        out.append(("Narration", "done", f"{words} words in {len(says)} lines", []))

    # 4. Stage
    marks = sorted({m for path in stages for m in pieces.template_text(path)})
    if not stages:
        out.append(("Stage", "none", "a site walkthrough has no stage", []))
    elif marks:
        out.append(("Stage", "open", f"{stages[0].name} has template text: {quoted(marks)}",
                    [f"Build the stage in {shown(stages[0])}: one <section> per scene of the outline and one",
                     "hook per animated beat (README.md, sections 4 and 5).",
                     f"`{PY} check {name}` plays the piece and lists the template texts that are left."]))
    else:
        out.append(("Stage", "done", ", ".join(p.name for p in stages), []))

    # 5. Stage review, with the checks that run before a recording
    sheets = sorted(work.glob("review-stage-*.png"))
    reviewed = read(work / "review-stage.json")
    checks = [f"From the root of the repository: {style}"]
    if sheet.exists():
        checks.append(f"                                 {facts}")
    checks.append(f"From studio/videos:              {PY} check {name}")
    checks.append(f"                                 {PY} timing {name}")
    if not stages:
        out.append(("Stage review", "none", "a site walkthrough has no stage; its checks run before the recording", []))
    elif sheets and not changed(piece, reviewed, newest(sheets)) and reviewed.get("wait") is None:
        out.append(("Stage review", "done", f"{len(sheets)} review sheet(s) of the stage as it is now", []))
    elif made and status != "draft" and not sheets:
        out.append(("Stage review", "none", "no review sheets on this computer", []))
    else:
        detail = "the script or the stage changed after the review sheets were made" if sheets else "no review sheets of the stage"
        if sheets and not changed(piece, reviewed, newest(sheets)):
            detail = "the review sheets are from a fast pass (--wait), which does not keep a step for the time of its line"
        out.append(("Stage review", "open", detail, checks + [
            f"                                 {PY} review {name} --full",
            "The timing gives the expected length and the time of each step. The review takes about as",
            "long as the video, because each step stays for the time of its narration line; its frame",
            "is the picture at the end of the line, so an animation has to be finished in it.",
            f"Read each sheet (out/{name}/review-stage-N.png), the frames at full size (out/{name}/stage/)",
            "and the notes on the layout: overlaps, wrapped identifiers, empty areas and text that",
            "crosses other text are corrected before the recording."]))

    # 6. Recording
    stale = False
    record = ([] if stages else checks) + [
        f"{PY} record {name}",
        "The recording takes about as long as the video. The command prints the pauses that it",
        "extended for the subtitles, the seconds of each narration line, and one line on the",
        "subtitle cues (README.md, section 7)."]
    if mp4.exists():
        rec = read(work / "recording.json")
        detail = f"out/{name}.mp4" + (f", {listing.clock(rec['seconds'])}, {rec['date']}" if rec else "")
        if rec.get("trial"):
            detail += ", a trial"
        low, high = SECONDS.get(meta.get("kind"), (0, 10 ** 6))
        if rec and not low <= rec["seconds"] <= high + 15:
            detail += f"; the guide gives {listing.clock(low)} to {listing.clock(high)} for this kind"
        vtt = OUT / f"{name}.vtt"
        if vtt.exists():
            detail += "; subtitles: " + captions.report(captions.read(vtt))[0]
        if changed(piece, rec, mp4.stat().st_mtime):
            stale = True
            out.append(("Recording", "open", detail + "; the script or the stage changed after it", record))
        else:
            out.append(("Recording", "done", detail, []))
    elif made:
        rec = meta["recorded"]
        out.append(("Recording", "done", f"piece.json has a recording of {rec.get('date')} ({listing.clock(rec.get('seconds', 0))}); "
                    f"out/{name}.mp4 is not on this computer, and `{PY} record {name}` builds it", []))
    else:
        out.append(("Recording", "open", "no recording", record))

    # 7. Video review
    sheets = sorted(work.glob("review-video-*.png"))
    level = meta.get("recorded", {}).get("music_db")
    if stale:
        out.append(("Video review", "open", "the recording is older than the script or the stage; it is reviewed after the new recording",
                    [f"{PY} review {name} --recording", f"{PY} levels {name}"]))
    elif mp4.exists() and sheets and newest(sheets) >= mp4.stat().st_mtime:
        detail = f"{len(sheets)} review sheet(s) of the recording"
        detail += f"; music {level} dB under the voice" if level is not None else f"; `{PY} levels {name}` reports the music level"
        out.append(("Video review", "done", detail, []))
    elif made and not mp4.exists():
        out.append(("Video review", "none", "no recording on this computer", []))
    elif made and status != "draft" and not sheets:
        out.append(("Video review", "none", "no review sheets on this computer", []))
    else:
        out.append(("Video review", "open", "no review sheets of the last recording",
                    [f"{PY} review {name} --recording", f"{PY} levels {name}",
                     "The sheets have one frame per subtitle cue, with the second of the video and the step under",
                     "each frame. Read them against the checklist of README.md, section 8. A frame in the middle",
                     f"of a movement comes from `{PY} review {name} --at SECONDS`; the recorder printed the",
                     "seconds of each narration line. A person listens to the narration once and watches the",
                     "video at full speed, and the handover note says so when no person has done it."]))

    # 8. Handover
    rounds = folder / "rounds.md"
    first = rounds.exists() and any(
        [c.strip() for c in line.strip().strip("|").split("|")] == ["First recording", "", ""]
        for line in rounds.read_text(encoding="utf-8").splitlines())
    root = next((r for r in recording.folders()["pieces"] if r in folder.parents), None)
    listed = root is None or ((root / "README.md").exists() and (root / "README.md").read_text(encoding="utf-8")
                              == listing.markdown(root, [p for p in pieces.find_all() if root in p.folder.parents]))
    send = "Send the author the MP4, the VTT, the length, the music level and the open points of the checklist."
    if status == "draft":
        out.append(("Handover", "open", "the status in piece.json is \"draft\"",
                    [f"Set \"status\" to \"recorded\" in {shown(piece.record)}. Fill the row of the first recording in",
                     "rounds.md: the length, the music level and the subtitle line under \"Feedback or finding\", and",
                     f"the open points of the checklist under \"Change\". Then run `{PY} list --write`, which writes",
                     "the list of pieces again.", send,
                     "The note also says which checks no person has made yet: listening to the narration, and",
                     "watching the video at full speed."]))
    elif first:
        out.append(("Handover", "open", "rounds.md has an empty row for the first recording",
                    ["Fill the row of the first recording in rounds.md: the length, the music level and the subtitle",
                     "line under \"Feedback or finding\", and the open points of the checklist under \"Change\".", send]))
    elif not listed:
        out.append(("Handover", "open", f"{shown(root / 'README.md')} differs from the pieces",
                    [f"{PY} list --write", send]))
    else:
        out.append(("Handover", "done", f"status \"{status}\"", []))

    # After the first pass
    if status in ("accepted", "published"):
        out.append(("Rounds and acceptance", "done", f"status \"{status}\"", []))
    else:
        out.append(("Rounds and acceptance", "open", "the author has not accepted the piece",
                    ["Each round of feedback is handled as PROCESS.md describes and gets a row in rounds.md.",
                     "The author accepts the piece. Before publication a person who did not write it compares",
                     "its figures with facts.csv, and the owner of the channel publishes it (README.md, section 10)."]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video.py steps")
    ap.add_argument("piece", help="id of the piece, or the path of its folder")
    args = ap.parse_args(argv)
    piece = pieces.find(args.piece)
    meta = piece.meta()
    found = steps(piece)
    following = next((i for i, s in enumerate(found) if s[1] == "open"), None)
    print(f"{piece.id}: {listing.kind(piece, meta).replace('`', '')}, status \"{meta.get('status', 'draft')}\" ({shown(piece.folder)})")
    for i, (title, state, detail, _) in enumerate(found):
        mark = {"done": "done", "none": "  - "}.get(state, "next" if i == following else "open")
        number = f"{i + 1}." if i < 8 else "  "
        print(f"  {mark}  {number} {title + ':':23}{detail}")
    if following is None:
        print("Each step is done.")
        return
    title, _, _, lines = found[following]
    print(f"\nNext, " + (f"step {following + 1} ({title.lower()}):" if following < 8 else "after the first pass:"))
    for line in lines:
        print(f"  {line}")


if __name__ == "__main__":
    main()
