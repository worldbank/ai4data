---
id: standards
title: Standards used in this guide
sidebar_position: 90
hide_table_of_contents: true
description: The published standards each chapter builds on, with the ones the World Bank has adopted marked, and where each is used in the guide.
---

# Standards used in this guide

The recipes use published standards wherever one exists. Where the World
Bank's Development Data Group has adopted a standard, the guide uses that
one.

## Data and identifiers

| Standard | Use | World Bank use | In this guide |
|---|---|---|---|
| [World Development Indicators](https://datatopics.worldbank.org/world-development-indicators/) | The indicator codes and names, such as `SH.MORT.U5`, that identify a series. | The World Bank publishes the indicators under these codes. | The fictional panel uses the pattern of the codes. Its values are invented. |
| [ISO 3166-1](https://www.iso.org/iso-3166-country-codes.html) | The alpha-3 code of a country. | The World Development Indicators identify countries by alpha-3 codes. | The panel uses invented codes, `AAA` to `HHH`, that are not meant to identify countries. |
| [CSV, RFC 4180](https://www.rfc-editor.org/rfc/rfc4180) | The plain-text table format of every input and output file. | A common exchange format for tables. | Chapters 1 to 4. |
| [JSON Lines](https://jsonlines.org/) | One JSON object per line, the format of a batch file and its output. | Not a World Bank standard. The providers of batch services use it. | Chapter 3. |

## Statistical methods

| Method | Use | World Bank use | In this guide |
|---|---|---|---|
| Collective and point anomalies, CAPA ([Fisch, Eckley, and Fearnhead 2022](https://doi.org/10.1002/sam.11586)) | Finds runs of shifted values and single outliers. | The `macroanomaly` package of the World Bank uses it through the R package `anomaly`. | Recipe 2.1. |
| Isolation forest ([Liu, Ting, and Zhou 2008](https://doi.org/10.1109/ICDM.2008.17)) | Scores how easily an observation is separated from the others. | The `macroanomaly` package uses it through the R package `isotree`. | Recipe 2.1. |
| Hampel filter ([Hampel 1974](https://doi.org/10.1080/01621459.1974.10482962)) | Flags a value far from the median of its neighbours. | The `macroanomaly` package uses it through the R package `pracma`. | Recipe 2.1. |
| Super smoother (Friedman 1984, as implemented in [`supsmu`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/supsmu.html)) | Estimates the trend of a series. | The `macroanomaly` package removes the trend with `feasts::STL`, and the suite uses the super smoother for series without a season. | Recipe 1.3. |
| Seasonal-trend decomposition by loess (Cleveland and others 1990, [Journal of Official Statistics](https://www.jos.nu/)) | Removes a seasonal component from quarterly and monthly series. | The same package uses it for series with a season. | Recipe 1.3. |

## Corrections

Standards change versions and URLs. If a reference here is wrong or out of
date, open an [issue](https://github.com/worldbank/ai4data/issues) with the
row and the corrected source.
