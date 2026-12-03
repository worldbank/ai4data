---
id: glossary
title: Glossary
sidebar_position: 91
description: Terms used in this guide.
---

# Glossary

**Adapter.** A small set of trained parameters added to a model for a task, so that fine-tuning fits on modest hardware (parameter-efficient fine-tuning).

**AI-ready.** Data and metadata that software, including AI systems, can find, retrieve, interpret, and cite without manual steps. See the [AI-ready data framework](/docs/ai-ready-framework).

**API.** Application programming interface: the address at which a program asks a system for data and receives it in a structured form.

**Candidate.** A model shortlisted for a task, with its licence classified and its card checked, to be run on the suite.

**Checksum.** A fingerprint of a file's content (here SHA-256) that changes if one byte of the file changes; used to prove that a file is as released.

**Confidence.** A number between 0 and 1 that a model returns with its output to say how sure it is; the basis of a threshold rule.

**Decision.** A curator's recorded verdict on a suggestion: accept, edit (with the final text), or reject (with a reason).

**Estimated.** The status of an extracted value for which the document offers no check: no printed label, total, or derivation.

**Flagged.** The status of an extracted value that failed a check and awaits correction with the page open. In anomaly detection, a flagged observation is one that at least one detection method marks as unusual.

**Gap.** The distance between a dimension's current level and its target, measured in levels and in the number of questions below the target's value. In a time series, a gap is a year inside the series that has no value.

**Issue.** The review pipeline's output: a detected problem with a category, a severity from 1 to 5, the current value, and a proposed value.

**Label.** The column a model is trained to predict: the occupation code, the transcribed value, the series a question refers to.

**Language model.** A model that reads and writes text; used in these guides to draft, flag, code, explain, and translate, with a person deciding.

**LLM.** Large language model. A model that generates text, used here for drafting metadata, answering questions, and grading.

**Map.** The table of model-assisted tasks with phase, role, review, data sensitivity, model location, and owner.

**Maturity level.** One of three states used in this guide: foundational, AI-ready, AI-native.

**Mention.** A reference to a dataset in a document, named or unnamed.

**Precision and recall.** Precision is the share of what a system found that is right; recall is the share of what is there that the system found. F1 is the average that combines the two.

**Prompt.** The instructions and context given to a language model for one task; kept as a versioned file when it is part of a workflow.

**Provenance.** The record of where a value came from: the series, the release, the source, the document and page, the method, and the version, carried with the value.

**RAG.** Retrieval-augmented generation. A pattern where the system retrieves records first and the model writes the answer from them.

**Recall.** The share of labelled mentions that the extractor found.

**Resource.** Context a server offers to the model or the user, such as code lists or a release calendar, identified by a URI.

**Split.** The division of a dataset into a training part (the model learns from it), a validation part (the model builder chooses settings on it), and a test part (touched once, to report a score).

**Suite.** A question set, the scripts that score it, the required scores, and the record of runs. In the anomaly guide, the detection suite is the set of methods that prepare series and flag unusual values.

**Threshold.** The value of a score (a confidence, a similarity, a garble rate) at which the rule changes what happens to an item; set from measurements.

**Trace.** The logged record of one question: tools called, series used, answer, whether the agent declined, latency.

**Use.** A document whose analysis, decision, or statement depends on the data, as opposed to a mention that cites them as context.

**Verified.** The status of an extracted value that matched a printed label, a total, a derivation, or a catalog value.

**Anomaly.** An observation or a run of observations that departs from the pattern of its own series; the cause can be an error, a real event, or a revision.

**Batch file.** A file of requests to a language model service, one request per line, that the provider processes later and answers with an output file.

**CAPA.** Collective And Point Anomalies, a method that finds runs of shifted values and single outliers by penalised likelihood (Fisch, Eckley, and Fearnhead 2022).

**Collective anomaly.** A run of two or more consecutive values that departs from its series although no single value of the run is extreme.

**Hampel filter.** A rule that flags a value that lies far from the median of its neighbours, scaled by the median absolute deviation of the window (Hampel 1974).

**Imputation.** The filling of a missing value with an estimate; the anomaly guide marks every imputed value and does not send it for explanation.

**Isolation forest.** A method that scores an observation by how few random splits are needed to separate it from the others (Liu, Ting, and Zhou 2008).

**Long format.** A table with one row per observation and columns that identify the series and the period.

**Point anomaly.** A single observation that departs from the pattern of its series.

**Review file.** The JSON file that holds each explanation with the series around its window, which the reviewer application opens.

**Run record.** The file that stores, for one run, the checksum of the data file, the methods, the options, the software version, and the counts, so that the run can be repeated.

**Shortlist.** The ranked list of series that contain an observation flagged by at least a chosen number of methods; these series go to explanation.

**Stand-in answer.** A fixed answer written without a model, in the format of a provider's output file, so that the later steps run without a provider key.

**Standardised score.** The remainder of a series after trend removal, divided by its standard deviation, so that every series has mean 0 and standard deviation 1; also called the z-score.

**Super smoother.** A trend estimator of Friedman (1984) whose span adapts to the data; the detection suite uses it to remove the trend before detection.
