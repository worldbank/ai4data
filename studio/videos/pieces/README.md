# Pieces in this folder

This file is written by `video.py list --write` from the `piece.json` and
the `script.json` of each piece, so it is not edited by hand. The words are
counted in the narration. The length and the date were measured on the
last recording. The music level is written by `video.py levels <piece>`,
so the column is empty for a piece whose recording has not been measured
with that command. A piece is recorded again with `video.py record <piece>`,
and section 2 of the guide describes the other commands.

## List

| Piece | Kind | Words | Length | Recorded | Music under the voice | Status |
|---|---|---|---|---|---|---|
| [`data-modelling`](data-modelling/) | How-to on a guide | 866 | 5:46 | 2026-10-26 |  | Recorded. Acceptance not recorded |
| [`document-collection`](document-collection/) | Site walkthrough | 175 | 1:19 | 2026-10-24 |  | Recorded. Acceptance not recorded |
| [`gist-explainer`](gist-explainer/) | Concept explainer | 470 | 2:56 | 2026-10-26 |  | Published (`f-fsbT9q308`) |
| [`model-to-application`](model-to-application/) | Concept explainer | 739 | 4:54 | 2026-10-25 |  | Recorded. Test of the guide. Acceptance not recorded |
| [`pcn-explainer`](pcn-explainer/) | Concept explainer | 704 | 4:35 | 2026-12-02 |  | Accepted. Reference for look and feel. Version 2 replaced it as the published video. Recorded again at the current music level |
| [`pcn-explainer-v2`](pcn-explainer-v2/) | Concept explainer | 530 | 3:25 | 2026-12-02 |  | Published (`9b0AFabyRHU`). Replaces the October 2026 upload (`FakLU10grL4`) on the videos page |
| [`preparing-knowledge`](preparing-knowledge/) | Concept explainer | 741 | 4:46 | 2026-10-25 |  | Recorded. Test of the guide. Acceptance not recorded |
| [`rag-public-reports`](rag-public-reports/) | Concept explainer | 664 | 4:50 | 2026-10-25 |  | Recorded. Found too technical and dense, and the shorts cover its content |
| [`retrieval-augmented-generation`](retrieval-augmented-generation/) | Concept explainer | 703 | 4:57 | 2026-10-25 |  | Recorded. Test of the guide. Found too dense, and the shorts cover its content |
| [`answering-from-a-document-collection`](ai-applications/answering-from-a-document-collection/) | Short in the series `ai-applications` | 195 | 1:29 | 2026-10-26 |  | Pilot. The verdict is open |
| [`dates-in-the-search`](ai-applications/dates-in-the-search/) | Short in the series `ai-applications` | 157 | 1:15 | 2026-10-25 |  | Pilot. Made in the first design of the shorts. The verdict is open. Recorded before the wording changed to "document collection" |
| [`how-search-ranks-passages`](ai-applications/how-search-ranks-passages/) | Short in the series `ai-applications` | 193 | 1:27 | 2026-10-25 |  | Pilot. Made in the first design of the shorts. The verdict is open |
| [`questions-outside-the-collection`](ai-applications/questions-outside-the-collection/) | Short in the series `ai-applications` | 197 | 1:28 | 2026-10-25 |  | Pilot. Made in the first design of the shorts. The verdict is open. Recorded under the earlier name `questions-outside-the-archive` |
| [`steps-of-rag`](ai-applications/steps-of-rag/) | Short in the series `ai-applications` | 230 | 1:45 | 2026-10-26 |  | Pilot. The verdict is open |
| [`testing-search-and-answers`](ai-applications/testing-search-and-answers/) | Short in the series `ai-applications` | 190 | 1:22 | 2026-10-25 |  | Pilot. Made in the first design of the shorts. The verdict is open |
| [`text-from-documents`](ai-applications/text-from-documents/) | Short in the series `ai-applications` | 201 | 1:22 | 2026-10-26 |  | Pilot. The verdict is open |

## Sources and data from outside git

| Piece | Source | Data from outside git |
|---|---|---|
| `data-modelling` | The worked example of the data-modelling guide (learners in Rwanda by sex and type of school). `data/` has the transcribed table and a check of its sums |  |
| `document-collection` | The Document collection page of the published site on the day of the recording | The published site has to answer. A new recording shows the site as it is on that day, so the script is checked against the page first |
| `gist-explainer` | The GISTEmbed paper (arXiv:2402.16829). `data/` has the example batch and the similarities computed with three embedding models. The report passage comes from the report pages | The report pages, built with the commands of `ai-applications/rag-public/README.md` |
| `model-to-application` | The documents and the recorded notebook outputs of the first training session (`training/`). Six figures were also compared with World Development Indicators |  |
| `pcn-explainer` | Internet use in Kenya and Rwanda from World Development Indicators, with the values returned by the PCN notebook. Claims about the library were compared with its code |  |
| `pcn-explainer-v2` | Internet use in Kenya and Rwanda from World Development Indicators, with the values returned by the PCN notebook. Claims about the library were compared with its code. Version 2 shows the response of the World Bank data API |  |
| `preparing-knowledge` | The documents and the recorded notebook outputs of the first training session (`training/`) |  |
| `rag-public-reports` | Thirteen published World Bank economic updates for Kenya and Uganda. `ai-applications/rag-public` has the list of sources with checksums, the retrieval runs and the recorded answers |  |
| `retrieval-augmented-generation` | The documents and the recorded notebook outputs of the first training session (`training/`) |  |
| `answering-from-a-document-collection` | Thirteen published World Bank economic updates for Kenya and Uganda. `ai-applications/rag-public` has the list of sources with checksums, the retrieval runs and the recorded answers | The report pages, built with the commands of `ai-applications/rag-public/README.md` |
| `dates-in-the-search` | Thirteen published World Bank economic updates for Kenya and Uganda. `ai-applications/rag-public` has the list of sources with checksums, the retrieval runs and the recorded answers |  |
| `how-search-ranks-passages` | Thirteen published World Bank economic updates for Kenya and Uganda. `ai-applications/rag-public` has the list of sources with checksums, the retrieval runs and the recorded answers |  |
| `questions-outside-the-collection` | Thirteen published World Bank economic updates for Kenya and Uganda. `ai-applications/rag-public` has the list of sources with checksums, the retrieval runs and the recorded answers |  |
| `steps-of-rag` | Thirteen published World Bank economic updates for Kenya and Uganda. `ai-applications/rag-public` has the list of sources with checksums, the retrieval runs and the recorded answers | The report pages, built with the commands of `ai-applications/rag-public/README.md` |
| `testing-search-and-answers` | Thirteen published World Bank economic updates for Kenya and Uganda. `ai-applications/rag-public` has the list of sources with checksums, the retrieval runs and the recorded answers |  |
| `text-from-documents` | Thirteen published World Bank economic updates for Kenya and Uganda. `ai-applications/rag-public` has the list of sources with checksums, the retrieval runs and the recorded answers | The report pages, built with the commands of `ai-applications/rag-public/README.md` |
